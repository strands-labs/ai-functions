"""A Strands decision model served by Hybrid Model Factory's decision server.

``hmf decision-serve`` serves a trained decision model over HTTP, in the System One protocol
(``POST /v1/systemone``) that Strands' hosted decision models also use, but at an address of the
user's choosing and without an API key. ``HMFDecisionModel`` asks such a server questions through
Strands' ``DecisionModel`` interface, so the class can be used wherever Strands takes a decision
model.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Literal, NoReturn
from urllib.parse import urlsplit

import httpx
from strands.decisions import DecisionInput, DecisionMetadata, DecisionModel, DecisionResult, Question, Uncertain
from strands.types.event_loop import Usage
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
    StructuredOutputException,
)

from .questions import MAX_SCORE_LEVELS, is_score_question, option_descriptions
from .states import option_texts, shorten_state, state_budget

SYSTEMONE_PATH = "/v1/systemone"
"""The path of the decision server's endpoint."""

PROVIDER_NAME = "hmf"
"""The provider name recorded in each result's metadata."""

HEALTH_PATH = "/health"
"""The path at which the decision server describes the model it serves, with its window."""

SERVER_WINDOW = "server"
"""The ``max_len`` that reads the window from the server."""

HEALTH_TIMEOUT = 3.0
"""The longest wait for ``/health``, in seconds, so that a hanging ``/health`` delays a call only this long."""

RETRIED_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
"""The ``/health`` statuses of a problem that may pass (a timeout, throttling, or a failure).

After one of them, the server is asked again at the next call.
"""

logger = logging.getLogger(__name__)


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def trust_env(url: str) -> bool:
    """Return whether httpx may take proxy settings from the environment for a server's address.

    A decision server on this machine is reached directly, so that requests, which hold users'
    conversations, never pass through a proxy that ``HTTP_PROXY`` or the system's settings name.

    Args:
        url: The server's address, or one of its paths.

    Returns:
        ``False`` for a loopback address, and ``True`` otherwise.
    """
    return urlsplit(url).hostname not in _LOOPBACK_HOSTS


class HMFDecisionModel(DecisionModel):
    """A decision model served by ``hmf decision-serve``, or any server of the System One protocol.

    ``boolean`` questions are asked as ``noul`` questions, lists of choices as ``choice`` questions,
    and questions marked with ``"kind": "score"`` as ``score`` questions over their choices, lowest
    first. An answer is ``Uncertain`` when its confidence is below the question's minimum, as for
    Strands' other System One decision models, where the confidence of a ``noul`` answer is
    ``|2p - 1|``, and that of a ``choice`` or ``score`` answer is the server's. A question that
    allows ``Uncertain`` without its own minimum leaves the choice to the server's gate, when the
    served model was calibrated with one (its replies' ``take`` flag), and to
    ``default_min_confidence`` otherwise.

    ``ask`` raises ``httpx.HTTPError`` when the server cannot be reached or replies with an error
    status, ``ContextWindowOverflowException`` for status 413, ``ModelThrottledException`` for
    status 429, 503, or 529, ``ValueError`` for a request the server cannot be asked, and
    ``StructuredOutputException`` for a reply that does not answer the questions.

    Args:
        url: The server's address, such as ``http://127.0.0.1:8099``, with or without the
            ``/v1/systemone`` path.
        timeout: The longest wait for a reply, in seconds.
        default_min_confidence: The minimum confidence of an answer, in ``[0.0, 1.0]``, for
            questions that allow ``Uncertain`` without setting their own.
        max_len: The served model's window, in tokens, within which a long state is shortened
            before it is sent, by the same rule as the rows the model was trained on (see
            ``ai_functions.experimental.jit.decision.states``). ``"server"``, the default, reads it once from the
            server's ``/health`` (its ``max_length``), which, for a server started with
            ``--max_len auto``, is the model's own, the one its rows were exported with. A number
            sets it and must be the recipe's ``base_model.max_len``, and ``None`` sends every state
            as it is, which the server then shortens or refuses by its own rule. A server without
            ``/health`` is warned about once, and its states are sent as they are.

    Raises:
        ValueError: ``default_min_confidence`` is not a number in ``[0, 1]``, or ``max_len`` is not an
            integer of at least 1, ``"server"``, or ``None``.

    Example:
        decisions = HMFDecisionModel("http://127.0.0.1:8099")
        result = await decisions.ask(
            "My payouts have failed for three days.",
            {"team": {"question": "Which team should handle this?", "choices": ["billing", "sales"]}},
        )
    """

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 30.0,
        default_min_confidence: float = 0.5,
        max_len: int | Literal["server"] | None = SERVER_WINDOW,
    ) -> None:
        if not _is_probability(default_min_confidence):
            raise ValueError(
                f"HMFDecisionModel default_min_confidence must be a number in [0, 1], got {default_min_confidence!r}"
            )
        if max_len is not None and max_len != SERVER_WINDOW and not _is_window(max_len):
            raise ValueError(
                f"HMFDecisionModel max_len must be an integer of at least 1, {SERVER_WINDOW!r}, or None, "
                f"got {max_len!r}"
            )
        self.url = url
        self.timeout = timeout
        self.default_min_confidence = default_min_confidence
        self.max_len = max_len
        self._window: int | None = None if max_len == SERVER_WINDOW else max_len  # type: ignore[assignment]
        self._window_read = max_len != SERVER_WINDOW
        self._warned: set[str] = set()

    def __repr__(self) -> str:
        """Show the server's address."""
        return f"HMFDecisionModel({self.url!r})"

    @property
    def endpoint(self) -> str:
        """The URL questions are sent to."""
        url = self.url.rstrip("/")
        return url if url.endswith(SYSTEMONE_PATH) else url + SYSTEMONE_PATH

    async def _ask(self, state: DecisionInput, questions: dict[str, Question], **kwargs: Any) -> DecisionResult:
        """Ask the server every question in one request, and read its answers."""
        if not isinstance(state, str):
            raise ValueError("HMFDecisionModel answers questions about a text state only")
        window = await self._served_window()
        if window is not None:
            budget = state_budget(window, [(q["question"], _option_texts(q)) for q in questions.values()])
            state, _ = shorten_state(state, budget)
        request = {"state": state, "questions": {name: _wire_question(name, q) for name, q in questions.items()}}

        started = time.perf_counter()
        # A client per request, since an AI function's cycles may run on different event loops,
        # and a client is bound to the loop it first ran on.
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=trust_env(self.endpoint)) as client:
            response = await client.post(self.endpoint, json=request)
        latency_ms = round((time.perf_counter() - started) * 1000)
        if not response.is_success:
            _raise_http_error(response)
        try:
            payload = response.json()
        except ValueError as error:
            raise StructuredOutputException("the decision server replied with a body that is not JSON") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("answers"), dict):
            raise StructuredOutputException("the decision server replied without answers")

        answers: dict[str, bool | str | Uncertain] = {}
        probabilities: dict[str, dict[str, float]] = {}
        confidence: dict[str, float] = {}
        for name, question in questions.items():
            if name not in payload["answers"]:
                raise StructuredOutputException(f"the decision server did not answer question id=<{name}>")
            raw = payload["answers"][name]
            answer, probabilities[name], confidence[name] = _read_answer(name, question, raw)
            answers[name] = Uncertain() if self._is_uncertain(question, raw, confidence[name]) else answer

        model_id = payload.get("model")
        return DecisionResult(
            answers=answers,
            usage=_read_usage(payload.get("usage")),
            metadata=DecisionMetadata(
                latency_ms=latency_ms,
                provider_name=PROVIDER_NAME,
                model_id=model_id if isinstance(model_id, str) else None,
                probabilities=probabilities,
                confidence=confidence,
            ),
        )

    async def _served_window(self) -> int | None:
        """Return the window that states are shortened to, read from the server's ``/health`` the first time it answers.

        Only a definite answer is kept, either a window or a server that has none (a reply without
        ``max_length``, or any other status, such as the 404 or 501 of a server without
        ``/health``). A server that cannot be reached yet, takes longer than ``HEALTH_TIMEOUT``, or
        replies with one of ``RETRIED_STATUSES`` is asked again at the next call, so that a server
        still starting up, or throttling, does not leave every later state unshortened. Until the
        server gives a definite answer, each call's state is sent as it is.
        """
        if self._window_read:
            return self._window
        health = self.endpoint[: -len(SYSTEMONE_PATH)] + HEALTH_PATH
        try:
            async with httpx.AsyncClient(
                timeout=min(self.timeout, HEALTH_TIMEOUT), trust_env=trust_env(health)
            ) as client:
                response = await client.get(health)
        except httpx.HTTPError as error:
            self._warn_once("retry", f"cannot read {health} yet ({type(error).__name__})")
            return None
        if response.status_code in RETRIED_STATUSES:
            self._warn_once("retry", f"{health} replied with status {response.status_code}")
            return None
        window: Any = None
        if response.is_success:
            try:
                body = response.json()
            except ValueError:
                body = None
            window = body.get("max_length") if isinstance(body, dict) else None
        if not _is_window(window):
            self._warn_once("final", f"{health} reports no window")
            window = None
        self._window, self._window_read = window, True
        return window

    def _warn_once(self, kind: str, problem: str) -> None:
        """Warn that long states are sent whole, once while ``/health`` is retried and once for its final answer."""
        if kind in self._warned:
            return
        self._warned.add(kind)
        until = " until the server reports a window" if kind == "retry" else ""
        logger.warning(
            "%s: %s, so long states are sent as they are%s. The server shortens or refuses them by its own "
            "rule, while passing max_len shortens them as the training rows were shortened",
            self,
            problem,
            until,
        )

    def _is_uncertain(self, question: Question, raw: Any, confidence: float) -> bool:
        """Return whether an answer is reported as ``Uncertain``.

        A question that forbids ``Uncertain`` never gets it. One that sets its own minimum
        confidence gets it below that minimum. Otherwise, the server's own gate decides when its
        reply has one (the ``take`` flag of a model calibrated with a gate), and the default minimum
        confidence decides when it has none.
        """
        uncertainty = question.get("uncertainty")
        if uncertainty is False:
            return False
        if isinstance(uncertainty, dict) and uncertainty.get("min_confidence") is not None:
            return confidence < uncertainty["min_confidence"]
        take = raw.get("take") if isinstance(raw, dict) else None
        if isinstance(take, bool):
            return not take
        return confidence < self.default_min_confidence


def _option_texts(question: Question) -> list[str]:
    """Return the text of each of a question's options, its name and any description, as the export counts them."""
    choices = question["choices"]
    if choices == "boolean":
        return option_texts(["false", "true"])
    if is_score_question(question):
        return option_texts([str(choice) for choice in choices])
    described = option_descriptions(question)
    return option_texts(list(described), list(described.values()))


def _wire_question(name: str, question: Question) -> dict[str, Any]:
    """Translate a Strands question into a question of the System One protocol."""
    choices = question["choices"]
    if choices == "boolean":
        return {"type": "noul", "instructions": question["question"]}
    if is_score_question(question):
        if len(choices) > MAX_SCORE_LEVELS:
            raise ValueError(f"question id=<{name}> | a score question has at most {MAX_SCORE_LEVELS} levels")
        return {"type": "score", "instructions": question["question"], "criteria": list(choices)}
    return {"type": "choice", "instructions": question["question"], "criteria": option_descriptions(question)}


def _read_answer(name: str, question: Question, answer: Any) -> tuple[bool | str, dict[str, float], float]:
    """Read the answer to one question, its probability for each option, and its confidence."""
    if not isinstance(answer, dict):
        raise StructuredOutputException(f"the answer to question id=<{name}> is not an object")
    choices = question["choices"]
    if choices == "boolean":
        p = _probability(answer.get("noul"), name)
        _check_type(answer, "noul", name)
        return p >= 0.5, {"true": p, "false": 1 - p}, abs(2 * p - 1)
    if is_score_question(question):
        _check_type(answer, "score", name)
        by_level = _probabilities(answer, [str(level) for level in range(len(choices))], name)
        probabilities = {choice: by_level[str(level)] for level, choice in enumerate(choices)}
        return max(choices, key=probabilities.__getitem__), probabilities, _probability(answer.get("confidence"), name)
    _check_type(answer, "choice", name)
    selected = answer.get("choice")
    if selected not in choices:
        raise StructuredOutputException(
            f"the answer to question id=<{name}> is not one of its choices, got {selected!r}"
        )
    return selected, _probabilities(answer, list(choices), name), _probability(answer.get("confidence"), name)


def _check_type(answer: dict[str, Any], kind: str, name: str) -> None:
    if answer.get("type") != kind:
        raise StructuredOutputException(f"the answer to question id=<{name}> is not a {kind} answer")


def _probabilities(answer: dict[str, Any], keys: list[str], name: str) -> dict[str, float]:
    """Read an answer's probabilities, which must hold exactly the given keys."""
    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != set(keys):
        raise StructuredOutputException(f"the answer to question id=<{name}> needs a probability for each of {keys}")
    return {key: _probability(probabilities[key], name) for key in keys}


def _probability(value: Any, name: str) -> float:
    if not _is_probability(value):
        raise StructuredOutputException(f"the answer to question id=<{name}> has a probability outside [0, 1]")
    return value


def _is_probability(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def _read_usage(usage: Any) -> Usage | None:
    """Read the reply's token counts, if it has them."""
    if not isinstance(usage, dict):
        return None
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in (input_tokens, output_tokens)):
        return None
    return Usage(inputTokens=input_tokens, outputTokens=output_tokens, totalTokens=input_tokens + output_tokens)


def _raise_http_error(response: httpx.Response) -> NoReturn:
    """Raise the error that stands for a reply with an error status."""
    message = f"the decision server replied with status {response.status_code}: {response.text}"
    if response.status_code == 413:
        raise ContextWindowOverflowException(message)
    if response.status_code in (429, 503, 529):
        raise ModelThrottledException(message)
    raise httpx.HTTPStatusError(message, request=response.request, response=response)


def _is_window(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1
