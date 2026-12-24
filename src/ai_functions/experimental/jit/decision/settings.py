"""The checks and choices behind a decision point's calls, such as its name, its question, and its audits."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import httpx
from strands.decisions import DecisionModel, UncertaintyOptions

from .labels import FAILED_CALL, INVALID_ANSWER, TOO_LONG
from .questions import DecisionQuestion, question_for

logger = logging.getLogger(__name__)

NAME_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
"""The names a decision point may be given, which are always one safe folder name."""

MODEL_THRESHOLD = "model"
"""The ``decision_threshold`` that leaves the threshold to the decision model's own gate."""

_holders: dict[str, tuple[str, str]] = {}


def check_decision_point(value: Any) -> None:
    """Check a decision point's name, as ``jit.function``'s ``decision_point`` or the decision points file gives it.

    A name is made of letters, digits, ``_``, ``-``, and ``.``, and does not start with ``.``, so that
    it is always one safe folder name.

    Args:
        value: The name.

    Raises:
        TypeError: ``value`` isn't a string.
        ValueError: ``value`` is a string that is not such a name.
    """
    if not isinstance(value, str):
        raise TypeError(f"decision_point must be a name, got {value!r}")
    if not NAME_PATTERN.fullmatch(value):
        raise ValueError(
            f"decision_point must be a name of letters, digits, '_', '-', and '.', not starting with '.', got {value!r}"
        )


def should_explore(rate: float, seed: int | None, session: str) -> bool:
    """Return whether a session runs without the decision model, so that the LLM labels every one of its calls.

    Each session's choice is a hash of the seed and the session's id, so that every call of a
    session makes the same choice, and about ``rate`` of all sessions are explored. Sessions' ids
    are random, so the explored sessions repeat across runs only where their ids do.

    Args:
        rate: The share of sessions to explore.
        seed: The seed of the choice, or ``None`` for seed 0.
        session: The call's session.

    Returns:
        Whether the session is explored.
    """
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    digest = hashlib.sha256("\0".join(("explore", str(seed or 0), session)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def fallback_reason(error: BaseException) -> str:
    """Return why a decision model that raised did not answer, one of ``labels.FALLBACK_REASONS``.

    A prompt too long for its window is ``too_long``, and an answer or a request that does not fit
    the question is ``invalid``. Anything else, such as a server that cannot be reached, times out,
    is throttled, or fails, is a failed call (``error``), which says nothing about the model.

    Args:
        error: The error the decision model raised.

    Returns:
        The fallback reason, ``too_long``, ``invalid``, or ``error``.
    """
    from strands.types.exceptions import ContextWindowOverflowException, StructuredOutputException

    if isinstance(error, ContextWindowOverflowException):
        return TOO_LONG
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        # HMF's server refuses a prompt longer than its window with 413, or with 422 and a reason
        # that says it exceeds the context window (or, for a segmented prompt, the limit of N
        # tokens), and an invalid request with 422 too.
        text = error.response.text
        if status == 413 or (status == 422 and ("context window" in text or "exceeds the limit" in text)):
            return TOO_LONG
        if 400 <= status < 500 and status not in (408, 429):
            return INVALID_ANSWER
        return FAILED_CALL
    if isinstance(error, StructuredOutputException | ValueError | TypeError):
        return INVALID_ANSWER
    return FAILED_CALL


def should_audit(rate: float, seed: int | None, *keys: str) -> bool:
    """Return whether to send a call that the decision model answered confidently to the LLM anyway, as an audit.

    Args:
        rate: The share of such calls to audit.
        seed: ``None`` for a fresh random choice on every call, or a seed, with which the choice is a
            hash of the seed and ``keys``, so that the same calls are audited on every run.
        keys: What identifies the call, such as its question's fingerprint and its state, which
            are the same on every run (a session is not, since its id is random).

    Returns:
        Whether to audit the call, which holds for about ``rate`` of all calls.
    """
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    if seed is None:
        return random.random() < rate
    digest = hashlib.sha256("\0".join((str(seed), *keys)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def uncertainty_for(threshold: float | str | None) -> bool | UncertaintyOptions:
    """Return the uncertainty a function's gate allows its decision model, as Strands' setting of that name.

    Args:
        threshold: The function's ``decision_threshold`` setting.

    Returns:
        ``False`` without a threshold, so that the decision model always answers, ``True`` for
        ``"model"``, which leaves the threshold to the decision model (for HMF's server, the gate
        its calibration fitted), and ``{"min_confidence": threshold}`` for a number.
    """
    if threshold is None:
        return False
    if threshold == MODEL_THRESHOLD:
        return True
    return {"min_confidence": float(threshold)}


def serves_question(decision_model: DecisionModel, fingerprint: str) -> bool:
    """Return whether a decision model may answer calls of a question, which it always may unless it says otherwise.

    A decision model that follows a decision point's live version (``ServedDecisionModel``) says,
    through its ``serves`` method, whether a version trained on the question is live. When none is,
    the call is the LLM's, as if the function had no decision model, and is collected as a label.

    Args:
        decision_model: The function's decision model.
        fingerprint: The fingerprint of the question the call asks.

    Returns:
        Whether the decision model may answer the call.
    """
    serves = getattr(decision_model, "serves", None)
    return True if not callable(serves) else bool(serves(fingerprint))


def register_decision_point(name: str, holder: tuple[str, str]) -> None:
    """Note which function holds a decision point's name, and warn when a different one takes it.

    Args:
        name: The decision point's name.
        holder: The module and qualified name of the function that takes it. Copies of a function
            made with ``.replace()``, and functions made by one factory, have the same module and
            qualified name, and so share the decision point's name without a warning. When the
            earlier holder's module is no longer loaded (in ``sys.modules``), as with a program
            loaded again under a new module name, the new holder takes the name without a warning. A
            function whose module was never put in ``sys.modules``, as with code run by ``exec``,
            therefore never keeps the name from another one, so two such functions sharing a name
            are not warned about.
    """
    first = _holders.get(name)
    if first is None or first[0] not in sys.modules:
        _holders[name] = holder
        return
    if first != holder:
        logger.warning(
            "two decision points are named %r (%s and %s), so their recorded calls share a data folder (give them "
            'different names with decision_point="..." unless they are meant to share their data)',
            name,
            ".".join(first),
            ".".join(holder),
        )


def decision_question(
    function_name: str,
    output_type: Any,
    result_tool: str | None,
    template: str = "",
    question_setting: str | os.PathLike[str] | None = None,
) -> DecisionQuestion:
    """Return the question a function's decision point asks, checked against the function's other settings.

    Args:
        function_name: The AI function's name, for error messages.
        output_type: The AI function's return type.
        result_tool: Its ``result_tool`` setting, which a decision point can't have, since its decision
            model gives the function's result itself.
        template: Its docstring, which the question's fingerprint covers, or ``""`` for a function
            that builds its prompt in its body.
        question_setting: ``jit.function``'s ``question``, which is the question's text, the path of a
            stored question file (see ``read_question_file``), or ``None`` for the generic question.

    Returns:
        The question for ``output_type``.

    Raises:
        TypeError: The return type can't be asked as a question, or the function sets ``result_tool``.
        ValueError: A stored question file can't be read, or its options or kind are not the return
            type's.
    """
    if result_tool is not None:
        raise TypeError(
            f"jit.function can't wrap {function_name!r}, which sets result_tool, since its decision model gives "
            "the result itself"
        )
    try:
        question = question_for(output_type)
    except TypeError as error:
        raise TypeError(f"jit.function can't wrap {function_name!r}, since {error}") from error
    question = dataclasses.replace(question, template=template)
    if isinstance(question_setting, str):
        return dataclasses.replace(question, text=question_setting)
    if question_setting is not None:
        return dataclasses.replace(question, text=read_question_file(Path(question_setting), question, function_name))
    return question


def read_question_file(path: Path, question: DecisionQuestion, function_name: str) -> str:
    """Read the text of a stored question, and check it against the question its function's return type makes.

    A stored question file is a JSON object with the question's ``text``, and optionally its
    ``options`` and ``kind``, which must then be the return type's. The ``.question.json`` files of
    a data folder are stored question files too, so that any question recorded there can be asked
    again.

    Args:
        path: The file.
        question: The question the function's return type makes, with its options and kind.
        function_name: The AI function's name, for error messages.

    Returns:
        The question's text.

    Raises:
        ValueError: The file cannot be read, has no text, or lists options or a kind that are not
            the return type's.
    """
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"the question file {path} of {function_name!r} can't be read ({error})") from error
    text = stored.get("text") if isinstance(stored, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"the question file {path} of {function_name!r} has no text")
    if "options" in stored and list(stored["options"]) != list(question.names):
        raise ValueError(
            f"the question file {path} of {function_name!r} lists the options {stored['options']}, but the "
            f"return type's are {list(question.names)}"
        )
    if "kind" in stored and stored["kind"] != question.kind:
        raise ValueError(
            f"the question file {path} of {function_name!r} is a {stored['kind']} question, but the return "
            f"type makes a {question.kind} question"
        )
    return text
