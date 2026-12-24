"""HMFDecisionModel against a stub decision server on 127.0.0.1."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from strands.decisions import DecisionModel, Uncertain
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
    StructuredOutputException,
)

from ai_functions.experimental.jit.decision import HMFDecisionModel


class StubServer:
    """A decision server on 127.0.0.1 that records requests and replies with a set status and body."""

    def __init__(self):
        self.requests = []
        self.status = 200
        self.body = {}
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                stub.requests.append((self.path, json.loads(self.rfile.read(length))))
                payload = stub.body if isinstance(stub.body, bytes) else json.dumps(stub.body).encode()
                self.send_response(stub.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server():
    stub = StubServer()
    yield stub
    stub.close()


MOOD = {"question": "How does the customer feel?", "choices": ["happy", "angry"]}
MOOD_ANSWER = {"type": "choice", "choice": "angry", "probabilities": {"happy": 0.1, "angry": 0.9}, "confidence": 0.8}


def reply(**answers):
    return {"model": "stub-decider", "answers": answers, "usage": {"input_tokens": 71, "output_tokens": 1}}


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "ALL_PROXY"])
async def test_server_on_this_machine_is_asked_directly_when_environment_names_proxy(server, monkeypatch, variable):
    for name in ("NO_PROXY", "no_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, "http://127.0.0.1:9")  # a proxy that refuses every connection
    server.body = reply(mood=MOOD_ANSWER)
    result = await HMFDecisionModel(server.url).ask("It broke.", {"mood": MOOD})
    assert result.answers["mood"] == "angry" and len(server.requests) == 1


def test_warm_up_asks_server_on_this_machine_directly_when_environment_names_proxy(server, monkeypatch):
    from ai_functions.experimental.jit.decision.serving import warm_up

    for name in ("NO_PROXY", "no_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    server.body = reply(warm_up={"type": "noul", "noul": 0.9})
    warm_up(server.url)
    assert [path for path, _ in server.requests] == ["/v1/systemone"]


async def test_choice_question_is_sent_and_answered(server):
    server.body = reply(mood=MOOD_ANSWER)
    result = await HMFDecisionModel(server.url).ask("It broke.", {"mood": MOOD})
    assert server.requests == [
        (
            "/v1/systemone",
            {
                "state": "It broke.",
                "questions": {
                    "mood": {
                        "type": "choice",
                        "instructions": "How does the customer feel?",
                        "criteria": {"happy": None, "angry": None},
                    }
                },
            },
        )
    ]
    assert result.answers == {"mood": "angry"}
    assert result.metadata.probabilities == {"mood": {"happy": 0.1, "angry": 0.9}}
    assert result.metadata.confidence == {"mood": 0.8}
    assert result.metadata.provider_name == "hmf"
    assert result.metadata.model_id == "stub-decider"
    assert result.usage == {"inputTokens": 71, "outputTokens": 1, "totalTokens": 72}


async def test_options_are_sent_with_their_descriptions(server):
    server.body = reply(mood=MOOD_ANSWER)
    question = {**MOOD, "descriptions": {"happy": "pleased with the order"}}
    await HMFDecisionModel(server.url).ask("I love it", {"mood": question})
    [(_, request)] = server.requests
    assert request["questions"]["mood"]["criteria"] == {"happy": "pleased with the order", "angry": None}


async def test_boolean_question_is_noul(server):
    server.body = reply(urgent={"type": "noul", "noul": 0.9})
    question = {"question": "The customer needs an answer today.", "choices": "boolean"}
    result = await HMFDecisionModel(server.url).ask("Rent is due tomorrow.", {"urgent": question})
    assert server.requests[0][1]["questions"]["urgent"] == {
        "type": "noul",
        "instructions": "The customer needs an answer today.",
    }
    assert result.answers == {"urgent": True}
    assert result.metadata.probabilities["urgent"] == {"true": 0.9, "false": pytest.approx(0.1)}
    assert result.metadata.confidence["urgent"] == pytest.approx(0.8)


async def test_marked_question_is_score_answered_with_most_probable_level(server):
    probabilities = {"0": 0.1, "1": 0.2, "2": 0.6, "3": 0.1}
    server.body = reply(rating={"type": "score", "score": 1.7, "probabilities": probabilities, "confidence": 0.7})
    question = {"question": "Rate it.", "choices": ["1", "2", "3", "4"], "kind": "score"}
    result = await HMFDecisionModel(server.url).ask("Fine.", {"rating": question})
    assert server.requests[0][1]["questions"]["rating"] == {
        "type": "score",
        "instructions": "Rate it.",
        "criteria": ["1", "2", "3", "4"],
    }
    assert result.answers == {"rating": "3"}
    assert result.metadata.probabilities["rating"] == {"1": 0.1, "2": 0.2, "3": 0.6, "4": 0.1}


async def test_answer_below_minimum_confidence_is_uncertain(server):
    server.body = reply(mood=MOOD_ANSWER)
    question = {**MOOD, "uncertainty": {"min_confidence": 0.85}}
    result = await HMFDecisionModel(server.url).ask("s", {"mood": question})
    assert isinstance(result.answers["mood"], Uncertain)
    assert result.metadata.confidence == {"mood": 0.8}


async def test_default_minimum_confidence_applies_when_uncertainty_is_allowed(server):
    server.body = reply(mood=MOOD_ANSWER)
    result = await HMFDecisionModel(server.url, default_min_confidence=0.9).ask("s", {"mood": MOOD})
    assert isinstance(result.answers["mood"], Uncertain)


async def test_question_without_uncertainty_always_gets_answer(server):
    server.body = reply(mood=MOOD_ANSWER)
    question = {**MOOD, "uncertainty": False}
    result = await HMFDecisionModel(server.url, default_min_confidence=1.0).ask("s", {"mood": question})
    assert result.answers == {"mood": "angry"}


@pytest.mark.parametrize("suffix", ["/", "/v1/systemone", "/v1/systemone/"])
async def test_url_may_include_path(server, suffix):
    server.body = reply(mood=MOOD_ANSWER)
    await HMFDecisionModel(server.url + suffix).ask("s", {"mood": MOOD})
    assert server.requests[0][0] == "/v1/systemone"


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (413, ContextWindowOverflowException),
        (429, ModelThrottledException),
        (503, ModelThrottledException),
        (422, httpx.HTTPStatusError),
        (500, httpx.HTTPStatusError),
    ],
)
async def test_error_status_raises_matching_error(server, status, error):
    server.status = status
    server.body = {"detail": "no"}
    with pytest.raises(error, match=str(status)):
        await HMFDecisionModel(server.url).ask("s", {"mood": MOOD})


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        {"answers": {}},
        {"model": "m"},
        reply(mood="angry"),
        reply(mood={**MOOD_ANSWER, "type": "noul"}),
        reply(mood={**MOOD_ANSWER, "choice": "sad"}),
        reply(mood={**MOOD_ANSWER, "probabilities": {"angry": 1.0}}),
        reply(mood={**MOOD_ANSWER, "confidence": 2.0}),
    ],
)
async def test_reply_that_does_not_answer_question_is_refused(server, body):
    server.body = body
    with pytest.raises(StructuredOutputException):
        await HMFDecisionModel(server.url).ask("s", {"mood": MOOD})


async def test_unreachable_server_raises_http_error(server):
    url = server.url
    server.close()
    with pytest.raises(httpx.HTTPError):
        await HMFDecisionModel(url, timeout=2.0).ask("s", {"mood": MOOD})


async def test_state_must_be_text(server):
    with pytest.raises(ValueError, match="text state"):
        await HMFDecisionModel(server.url).ask([{"text": "s"}], {"mood": MOOD})


async def test_score_question_has_at_most_ten_levels(server):
    question = {"question": "Rate it.", "choices": [str(n) for n in range(11)], "kind": "score"}
    with pytest.raises(ValueError, match="at most 10"):
        await HMFDecisionModel(server.url).ask("s", {"rating": question})


def test_minimum_confidence_must_be_probability():
    with pytest.raises(ValueError):
        HMFDecisionModel("http://127.0.0.1:8099", default_min_confidence=1.5)


def test_hmf_decision_model_is_strands_decision_model():
    assert isinstance(HMFDecisionModel("http://127.0.0.1:8099"), DecisionModel)


GATED = {**MOOD_ANSWER, "take": False}


async def test_server_gate_decides_when_question_sets_no_minimum(server):
    server.body = reply(mood=GATED)
    question = {**MOOD, "uncertainty": True}
    result = await HMFDecisionModel(server.url, default_min_confidence=0.0).ask("s", {"mood": question})
    assert isinstance(result.answers["mood"], Uncertain)
    server.body = reply(mood={**MOOD_ANSWER, "take": True})
    result = await HMFDecisionModel(server.url, default_min_confidence=1.0).ask("s", {"mood": question})
    assert result.answers == {"mood": "angry"}


async def test_question_minimum_overrides_server_gate(server):
    server.body = reply(mood=GATED)
    question = {**MOOD, "uncertainty": {"min_confidence": 0.5}}
    result = await HMFDecisionModel(server.url).ask("s", {"mood": question})
    assert result.answers == {"mood": "angry"}


async def test_server_gate_is_ignored_when_uncertain_is_forbidden(server):
    server.body = reply(mood=GATED)
    result = await HMFDecisionModel(server.url).ask("s", {"mood": {**MOOD, "uncertainty": False}})
    assert result.answers == {"mood": "angry"}


async def test_without_gate_default_minimum_decides(server):
    server.body = reply(mood=MOOD_ANSWER)
    question = {**MOOD, "uncertainty": True}
    assert isinstance(
        (await HMFDecisionModel(server.url, default_min_confidence=0.9).ask("s", {"mood": question})).answers["mood"],
        Uncertain,
    )
