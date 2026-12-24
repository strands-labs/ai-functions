"""Shortening a state that is too long for a decision model's window, to its beginning and its latest part.

A state is shortened the same way in the training rows an export writes and in a request to the
decision model's server, which the cases with a stand-in server check.
"""

import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Annotated, Literal

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ai_functions.experimental.jit.decision import HMFDecisionModel, Score, data, export, labels
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.states import (
    CHARS_PER_TOKEN,
    MIN_KEPT,
    OPTION_TOKENS,
    PROMPT_COPIES,
    PROMPT_TOKENS,
    option_texts,
    shorten_state,
    state_budget,
)


def training_rows(out_dir):
    path = next(out_dir.glob("triage/*/train.jsonl"))
    return [json.loads(line) for line in path.read_text().splitlines()]


def conversation(messages, words=30):
    return "Which team should handle this?\n\n" + "".join(
        f"Message {n}: " + " ".join(f"word{n}_{w}" for w in range(words)) + "\n" for n in range(messages)
    )


def test_budget_leaves_room_for_two_copies_of_prompt_and_question():
    text, names = "Which team?", ["billing", "technical", "sales"]
    question_tokens = -(-(len(text) + sum(map(len, names))) // CHARS_PER_TOKEN) + OPTION_TOKENS * 3
    expected = int((8192 // PROMPT_COPIES - PROMPT_TOKENS - question_tokens) * CHARS_PER_TOKEN)
    assert state_budget(8192, [(text, names)]) == expected


def test_longer_question_and_more_options_leave_less_room():
    short = state_budget(4096, [("Which?", ["a", "b"])])
    assert state_budget(4096, [("Which team should handle this ticket?", ["a", "b"])]) < short
    assert state_budget(4096, [("Which?", ["a", "b", "c", "d"])]) < short
    assert state_budget(4096, [("Which?", ["a", "b"]), ("Urgent?", ["false", "true"])]) < short
    assert state_budget(8192, [("Which?", ["a", "b"])]) > short


def test_descriptions_of_options_leave_less_room():
    names = ["billing", "sales"]
    described = option_texts(names, ["send the ticket to the billing team", None])
    assert described == ["billing send the ticket to the billing team", "sales"]
    assert option_texts(names) == option_texts(names, [None, None]) == names
    assert state_budget(4096, [("Which?", described)]) < state_budget(4096, [("Which?", names)])


def test_window_filled_by_question_leaves_no_room():
    assert state_budget(200, [("Which?" * 200, ["a"])]) == 0


def test_state_within_budget_is_kept_as_it_is():
    state = conversation(3)
    assert shorten_state(state, len(state)) == (state, 0)
    assert shorten_state(state, len(state) + 100) == (state, 0)


def omitted_in(shortened):
    return int(shortened.split("[… ")[1].split()[0])


def test_long_conversation_keeps_its_first_and_latest_messages():
    state = conversation(200)
    shortened, omitted = shorten_state(state, 4000)
    assert len(shortened) <= 4000
    assert shortened.startswith("Which team should handle this?\n\nMessage 0:")
    assert shortened.endswith(state.splitlines(keepends=True)[-1])
    assert omitted_in(shortened) == omitted
    head = shortened.split("[…")[0]
    assert len(head) < len(shortened) / 2


def test_characters_kept_and_left_out_add_up_to_state():
    state = conversation(200)
    shortened, omitted = shorten_state(state, 3000)
    before, after = shortened.split(f"[… {omitted} characters left out …]\n")
    head = before.removesuffix("…\n")
    tail = after.removeprefix("…")
    assert before != head and after != tail
    assert state.startswith(head) and state.endswith(tail)
    assert len(head) + omitted + len(tail) == len(state)
    assert "\n\n[…" not in shortened


def test_short_last_line_does_not_crowd_out_latest_message():
    state = (
        "System: you route support tickets.\n"
        + "".join(f"User: earlier message {n} " + "e" * 80 + "\n" for n in range(40))
        + "User: the latest message, "
        + "the newest problem " * 120
        + "THE END OF IT\n"
        + "Agent: ok"
    )
    shortened, _ = shorten_state(state, 2000)
    assert len(shortened) > 1900
    assert shortened.endswith("THE END OF IT\nAgent: ok")
    assert "the newest problem " * 20 in shortened


def test_state_of_one_long_line_is_cut_inside_it():
    state = "x" * 3000 + "THE END"
    shortened, omitted = shorten_state(state, 1000)
    assert len(shortened) <= 1000
    assert shortened.startswith("xxx") and shortened.endswith("THE END")
    assert f"[… {omitted} characters left out …]" in shortened
    assert len(shortened) > 900


def test_long_last_line_is_cut_inside_state():
    state = "Question?\n" + "short line\n" * 5 + "y" * 5000
    shortened, omitted = shorten_state(state, 1200)
    assert len(shortened) <= 1200 and shortened.endswith("y")
    assert shortened.startswith("Question?\nshort line\n")
    assert "characters left out" in shortened


def test_small_budget_keeps_end_after_marker():
    state = conversation(50)
    shortened, omitted = shorten_state(state, 2 * MIN_KEPT - 1)
    assert len(shortened) <= 2 * MIN_KEPT - 1
    assert shortened.startswith(f"[… {omitted} characters left out …]\n")
    assert state.endswith(shortened.split("…]\n", 1)[1])


def test_budget_too_small_for_marker_keeps_only_end():
    state = conversation(50)
    assert shorten_state(state, 20) == (state[-20:], len(state) - 20)
    assert shorten_state(state, 0) == ("", len(state))


def test_shortening_is_same_every_time():
    state = conversation(120)
    assert shorten_state(state, 2500) == shorten_state(state, 2500)


@settings(max_examples=300, deadline=None)
@given(
    state=st.text(alphabet=st.sampled_from("ab \n"), max_size=3000),
    budget=st.integers(min_value=0, max_value=3500),
)
def test_shortened_state_never_exceeds_its_budget_and_keeps_its_ends(state, budget):
    shortened, omitted = shorten_state(state, budget)
    if len(state) <= budget:
        assert (shortened, omitted) == (state, 0)
        return
    assert len(shortened) <= budget
    assert omitted > 0
    assert shortened.endswith(state[-1]) if budget > 0 else shortened == ""
    if budget >= 2 * MIN_KEPT:
        assert shortened.startswith(state[0])
        marker = f"[… {omitted} characters left out …]\n"
        before, after = shortened.split(marker)
        head = before[:-2] if before.endswith("…\n") else before
        tail = after[1:] if after.startswith("…") else after
        assert state.startswith(head) and state.endswith(tail)
        assert len(head) + omitted + len(tail) == len(state)
    if budget >= 60:
        assert "characters left out …]" in shortened


def answer_to(question):
    """A confident answer to a question of the System One protocol, naming its first option."""
    if question["type"] == "noul":
        return {"type": "noul", "noul": 0.9}
    if question["type"] == "choice":
        names = list(question["criteria"])
        probabilities = {name: (1.0 if n == 0 else 0.0) for n, name in enumerate(names)}
        return {"type": "choice", "choice": names[0], "probabilities": probabilities, "confidence": 1.0}
    levels = [str(level) for level in range(len(question["criteria"]))]
    probabilities = {level: (1.0 if n == 0 else 0.0) for n, level in enumerate(levels)}
    return {"type": "score", "score": 0, "probabilities": probabilities, "confidence": 1.0}


class StubServer:
    """A decision server on 127.0.0.1 that records the states it is asked about, and reports a window or none."""

    def __init__(self, window=None, health_statuses=()):
        self.states = []
        self.questions = []
        self.health_requests = 0
        self.health_statuses = list(health_statuses)
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                stub.health_requests += 1
                body = json.dumps({"status": "ok", "max_length": window} if window else {"status": "ok"}).encode()
                status = stub.health_statuses.pop(0) if stub.health_statuses else 200
                self.send_response(status if self.path == "/health" else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.states.append(request["state"])
                stub.questions.append(request["questions"])
                answers = {name: answer_to(question) for name, question in request["questions"].items()}
                body = json.dumps({"answers": answers}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.mark.parametrize(
    ("returns", "label", "kind"),
    [
        (Literal["billing", "technical", "sales"], "billing", "choice"),
        (bool, "true", "noul"),
        (Annotated[Literal[1, 2, 3], Score], "2", "score"),
    ],
)
async def test_long_state_is_same_in_training_rows_and_request_to_server(tmp_path, returns, label, kind):
    question = question_for(returns)
    state = conversation(400)
    payload = labels.label_payload("triage", "triage", question, state, "session-1", label, None)
    data.write_row(tmp_path / "data", question, data.LLM_ROW, payload)
    summary = export.export(tmp_path / "data", tmp_path / "out", max_len=2048, fractions=(1.0, 0.0, 0.0))
    [row] = training_rows(tmp_path / "out")
    assert len(row["state"]) < len(state)
    assert summary.shortened_rows == {f"triage_{question.fingerprint}_train": 1}

    server = StubServer(window=2048)
    try:
        await HMFDecisionModel(server.url, max_len=2048).ask(state, {"triage": question.to_question()})
        await HMFDecisionModel(server.url).ask(state, {"triage": question.to_question()})
    finally:
        server.close()
    assert server.states == [row["state"], row["state"]]


QUESTION = question_for(Literal["billing", "sales"]).to_question()


async def test_long_state_and_described_options_are_same_in_training_rows_and_request_to_server(tmp_path):
    # Descriptions long enough that a window counting only the options' names would keep more of the state.
    descriptions = ("send the ticket to the billing team " * 20, None, "send the ticket to the sales team " * 20)
    question = dataclasses.replace(question_for(Literal["billing", "technical", "sales"]), descriptions=descriptions)
    state = conversation(400)
    payload = labels.label_payload("triage", "triage", question, state, "session-1", "sales", None)
    data.write_row(tmp_path / "data", question, data.LLM_ROW, payload)
    export.export(tmp_path / "data", tmp_path / "out", max_len=2048, fractions=(1.0, 0.0, 0.0))
    [row] = training_rows(tmp_path / "out")
    names_only = shorten_state(state, state_budget(2048, [(question.text, list(question.names))]))[0]
    assert len(row["state"]) < len(names_only)
    assert row["options"] == [[name, text] for name, text in zip(question.names, descriptions, strict=True)]

    server = StubServer(window=2048)
    try:
        await HMFDecisionModel(server.url).ask(state, {"triage": question.to_question()})
    finally:
        server.close()
    assert server.states == [row["state"]]
    [questions] = server.questions
    assert [[name, text] for name, text in questions["triage"]["criteria"].items()] == row["options"]


async def test_long_state_is_cut_for_options_of_each_call_alike_in_training_rows_and_request(tmp_path):
    base = dataclasses.replace(question_for(Literal["reply", "hand_off"]), options_from='{"made": "lookups"}')
    few = ["reply", "hand_off", "lookup L1"]
    many = few + [f"lookup L{n} " + "with a long description " * 10 for n in range(2, 12)]
    calls = [base.with_options(few, few), base.with_options(many, many)]
    state = conversation(400)
    for n, question in enumerate(calls):
        payload = labels.label_payload("triage", "triage", question, state, f"session-{n}", "reply", None)
        data.write_row(tmp_path / "data", question, data.LLM_ROW, payload)
    export.export(tmp_path / "data", tmp_path / "out", max_len=2048, fractions=(1.0, 0.0, 0.0))
    rows = training_rows(tmp_path / "out")
    assert len(rows[1]["state"]) < len(rows[0]["state"]) < len(state)

    server = StubServer(window=2048)
    try:
        for question in calls:
            await HMFDecisionModel(server.url).ask(state, {"triage": question.to_question()})
    finally:
        server.close()
    assert server.states == [row["state"] for row in rows]


async def test_with_no_window_state_is_sent_as_it_is_without_asking_server():
    server = StubServer(window=2048)
    state = conversation(400)
    try:
        await HMFDecisionModel(server.url, max_len=None).ask(state, {"triage": QUESTION})
    finally:
        server.close()
    assert (server.states, server.health_requests) == ([state], 0)


async def test_window_is_read_from_server_once(tmp_path):
    server = StubServer(window=2048)
    state = conversation(400)
    decisions = HMFDecisionModel(server.url + "/v1/systemone")
    try:
        for _ in range(3):
            await decisions.ask(state, {"triage": QUESTION})
    finally:
        server.close()
    expected, _ = shorten_state(state, state_budget(2048, [(QUESTION["question"], QUESTION["choices"])]))
    assert server.states == [expected] * 3
    assert server.health_requests == 1


async def test_set_window_is_used_without_asking_server():
    server = StubServer(window=8192)
    state = conversation(400)
    try:
        await HMFDecisionModel(server.url, max_len=2048).ask(state, {"triage": QUESTION})
    finally:
        server.close()
    assert server.health_requests == 0
    assert len(server.states[0]) <= state_budget(2048, [(QUESTION["question"], QUESTION["choices"])])


async def test_server_that_reports_no_window_gets_states_whole_with_one_warning(caplog):
    server = StubServer(window=None)
    state = conversation(400)
    decisions = HMFDecisionModel(server.url)
    try:
        with caplog.at_level("WARNING", logger="ai_functions.experimental.jit.decision.hmf_decision_model"):
            await decisions.ask(state, {"triage": QUESTION})
            await decisions.ask(state, {"triage": QUESTION})
    finally:
        server.close()
    assert server.states == [state, state]
    assert server.health_requests == 1
    assert sum("reports no window" in record.getMessage() for record in caplog.records) == 1


EXPECTED_BUDGET = state_budget(2048, [(QUESTION["question"], QUESTION["choices"])])


async def test_server_that_fails_at_first_is_asked_again_until_it_reports_its_window(caplog):
    server = StubServer(window=2048, health_statuses=[503, 500])
    state = conversation(400)
    decisions = HMFDecisionModel(server.url)
    try:
        with caplog.at_level("WARNING", logger="ai_functions.experimental.jit.decision.hmf_decision_model"):
            for _ in range(4):
                await decisions.ask(state, {"triage": QUESTION})
    finally:
        server.close()
    shortened = shorten_state(state, EXPECTED_BUDGET)[0]
    assert server.states == [state, state, shortened, shortened]
    assert server.health_requests == 3
    assert sum("until the server reports a window" in record.getMessage() for record in caplog.records) == 1


@pytest.mark.parametrize("status", [408, 429, 502, 504])
async def test_timed_out_or_throttled_health_check_is_asked_again(status):
    server = StubServer(window=2048, health_statuses=[status])
    state = conversation(400)
    decisions = HMFDecisionModel(server.url)
    try:
        for _ in range(3):
            await decisions.ask(state, {"triage": QUESTION})
    finally:
        server.close()
    shortened = shorten_state(state, EXPECTED_BUDGET)[0]
    assert server.states == [state, shortened, shortened]
    assert server.health_requests == 2


async def test_final_answer_of_no_window_is_warned_about_after_retry(caplog):
    server = StubServer(window=None, health_statuses=[503])
    decisions = HMFDecisionModel(server.url)
    try:
        with caplog.at_level("WARNING", logger="ai_functions.experimental.jit.decision.hmf_decision_model"):
            for _ in range(4):
                await decisions.ask(conversation(400), {"triage": QUESTION})
    finally:
        server.close()
    messages = [record.getMessage() for record in caplog.records]
    assert sum("until the server reports a window" in message for message in messages) == 1
    assert sum("reports no window" in message for message in messages) == 1
    [retrying] = [message for message in messages if "until the server reports a window" in message]
    [final] = [message for message in messages if "reports no window" in message]
    assert "replied with status 503, so long states are sent as they are until the server reports a window." in retrying
    assert "reports no window, so long states are sent as they are" in final and "until" not in final
    assert server.health_requests == 2


async def test_health_check_waits_only_its_short_timeout(monkeypatch):
    from ai_functions.experimental.jit.decision import hmf_decision_model

    timeouts = []
    real_init = httpx.AsyncClient.__init__

    def recording_init(self, *args, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", recording_init)
    server = StubServer(window=2048)
    try:
        await HMFDecisionModel(server.url, timeout=30.0).ask(conversation(5), {"triage": QUESTION})
        await HMFDecisionModel(server.url, timeout=1.0).ask(conversation(5), {"triage": QUESTION})
    finally:
        server.close()
    assert timeouts == [hmf_decision_model.HEALTH_TIMEOUT, 30.0, 1.0, 1.0]


async def test_server_that_cannot_be_reached_yet_is_asked_again(monkeypatch):
    server = StubServer(window=2048)
    state = conversation(400)
    decisions = HMFDecisionModel(server.url)
    real_get = httpx.AsyncClient.get
    failures = [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")]

    async def flaky_get(self, url, **kwargs):
        if failures:
            raise failures.pop(0)
        return await real_get(self, url, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "get", flaky_get)
    try:
        for _ in range(3):
            await decisions.ask(state, {"triage": QUESTION})
    finally:
        server.close()
    assert server.states == [state, state, shorten_state(state, EXPECTED_BUDGET)[0]]


@pytest.mark.parametrize("status", [404, 501])
async def test_server_without_health_endpoint_is_not_asked_again(status):
    server = StubServer(window=2048, health_statuses=[status])
    state = conversation(400)
    decisions = HMFDecisionModel(server.url)
    try:
        for _ in range(3):
            await decisions.ask(state, {"triage": QUESTION})
    finally:
        server.close()
    assert server.states == [state] * 3
    assert server.health_requests == 1


async def test_decision_model_of_server_url_shortens_states_as_training_rows_were(tmp_path):
    server = StubServer(window=2048)
    state = conversation(400)
    try:
        await HMFDecisionModel(server.url).ask(state, {"triage": QUESTION})
    finally:
        server.close()
    assert server.states == [shorten_state(state, state_budget(2048, [(QUESTION["question"], QUESTION["choices"])]))[0]]


def test_without_window_export_keeps_every_state(tmp_path):
    question = question_for(Literal["billing", "technical", "sales"])
    state = conversation(400)
    data.write_row(
        tmp_path / "data",
        question,
        data.LLM_ROW,
        labels.label_payload("triage", "triage", question, state, "session-1", "billing", None),
    )
    summary = export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0))
    [row] = training_rows(tmp_path / "out")
    assert row["state"] == state and summary.shortened_rows == {}


def test_short_states_are_not_counted_as_shortened(tmp_path):
    question = question_for(Literal["billing", "technical", "sales"])
    for n in range(3):
        data.write_row(
            tmp_path / "data",
            question,
            data.LLM_ROW,
            labels.label_payload("triage", "triage", question, conversation(2), f"s{n}", "billing", None),
        )
    assert export.export(tmp_path / "data", tmp_path / "out", max_len=2048).shortened_rows == {}


@pytest.mark.parametrize("max_len", [0, -5, True, 2.5, "8192", "auto"])
def test_window_must_be_positive_integer(tmp_path, max_len):
    with pytest.raises(ValueError, match="max_len must be an integer of at least 1"):
        HMFDecisionModel("http://127.0.0.1:1", max_len=max_len)
    with pytest.raises(ValueError, match="max_len must be an integer of at least 1"):
        export.export(tmp_path, tmp_path / "out", max_len=max_len)
