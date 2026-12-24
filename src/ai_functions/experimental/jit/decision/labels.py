"""Recording an AI function's calls at a decision point, as labeled data for training a decision model.

At a decision point, every call the LLM answers emits a ``decision_label`` event, which holds the
state the decision model would read, its question, and the LLM's answer as the label. Calls are
grouped into sessions, so that an export can keep every call of one task together. A session is the
coordinator the calls run on, which is one ``ai_functions.scope`` block or one bare call.
"""

from __future__ import annotations

import uuid
import weakref
from typing import Any

from .questions import DecisionQuestion

DECISION_LABEL_EVENT = "decision_label"
"""The ``kind`` of the ``CustomEvent`` each labeled call at a decision point emits."""

COLLECTING = "collecting"
"""The source of a label from a function without a decision model, whose LLM answers every call."""

AUDIT = "audit"
"""The source of a label from a call the decision model answered confidently, sent to the LLM anyway."""

DEFERRED = "deferred"
"""The source of a label from a call the decision model was not confident enough to answer."""

FALLBACK = "fallback"
"""The source of a label from a call the decision model failed, or whose answer failed a post-condition."""

EXPLORATION = "exploration"
"""The source of a label from a session picked at random to run without the decision model.

Audits sample only the calls the decision model is confident about, so once the decision model
answers calls, exploration is what keeps labeling the calls the decision model finds hard.
"""

BACKFILLED = "backfilled"
"""The source of a label given afterwards to a step of a run recorded before its decision point existed.

A run recorded with no decision model has the LLM take every step, so labeling it for a new
decision point's question labels every one of its calls, as ``collecting`` would have.
"""

BACKFILLED_FROM = "backfilled_from"
"""The field of a backfilled label saying which runs it came from, ``read`` or ``scored`` (see ``BACKFILLED``)."""

READ = "read"
"""The runs an agent placing the decision point read, whose backfilled labels are fitted to them."""

SOURCES = (COLLECTING, AUDIT, DEFERRED, FALLBACK, EXPLORATION, BACKFILLED)
"""Every source a label can have."""

NOT_ASKED_SOURCES = (COLLECTING, EXPLORATION, BACKFILLED)
"""The sources of labels of calls no decision model was asked about, which say nothing about one."""

UNBIASED_SOURCES = (COLLECTING, AUDIT, EXPLORATION, BACKFILLED)
"""The sources whose calls are a random sample of a decision point's calls.

A backfilled label is one, since the LLM took every step of the runs it comes from.

Deferred calls and fallbacks are the ones the decision model found hard, so a decision model trained
on them alone would learn to defer more, and become less sure of the routine calls.
"""

ALL = "all"
"""The label policy that counts and trains on every label, with the same weight."""

UNBIASED = "unbiased"
"""The label policy that keeps only the labels of an unbiased sample, those of ``UNBIASED_SOURCES``."""

ALL_WEIGHTED = "all_weighted"
"""The label policy that keeps every label, with each audit weighted by the inverse of its audit rate.

An audit then also stands for the confident calls that were not audited, so that the labels as a
whole stand for every call.
"""

LABEL_POLICIES = (ALL, UNBIASED, ALL_WEIGHTED)
"""Every label policy."""

DEFAULT_LABEL_POLICY = ALL
"""The label policy used unless another is chosen.

Counting and training on every label, deferred calls included, gives each compile the most labels,
but the deferred calls are the hard ones, and training on them can make the next model answer less
(``unbiased`` leaves them out).
"""

FAILED_CALL = "error"
"""The ``fallback_reason`` of a call whose decision model's server failed.

The server could not be reached, timed out, was throttled, or answered with an error of its own.
Only these calls count as failed calls, since they say nothing about the decision model (see
``CompileRules.max_failed_share``).
"""

TOO_LONG = "too_long"
"""The ``fallback_reason`` of a call whose prompt did not fit the decision model's window."""

INVALID_ANSWER = "invalid"
"""The ``fallback_reason`` of a call whose decision model gave an answer that does not fit the question."""

FAILED_POST_CONDITION = "post_condition"
"""The ``fallback_reason`` of a call whose decision model's answer failed one of the function's post-conditions."""

HANDED_OFF = "handed_off"
"""The ``fallback_reason`` of a call whose decision model's answer hands the call to the LLM.

For example, a gate's option without an effect hands the agent's step to the LLM.
"""

BLOCKED = "blocked"
"""The ``fallback_reason`` of a call whose decision model's answer the caller couldn't use at that call.

For example, a gate's option may not fire again until the LLM has taken a step.
"""

HELD = (HANDED_OFF, BLOCKED)
"""The reasons a caller gives, with ``calls.Hold``, for not using a decision model's answer."""

FALLBACK_REASONS = (FAILED_CALL, TOO_LONG, INVALID_ANSWER, FAILED_POST_CONDITION, HANDED_OFF, BLOCKED)
"""Every reason a call can fall back to the LLM for."""

_sessions: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()


def session_of(coordinator: Any) -> str:
    """Return the session of the calls that run on a coordinator.

    Args:
        coordinator: The coordinator a call runs on.

    Returns:
        A random id, given to the coordinator the first time it is asked for, and the same for every
        later call on it.
    """
    session = _sessions.get(coordinator)
    if session is None:
        session = _sessions[coordinator] = uuid.uuid4().hex
    return session


def label_payload(
    function_name: str,
    decision_point: str,
    question: DecisionQuestion,
    state: str,
    session: str,
    label: str,
    decision_model_answer: bool | str | None,
    source: str = COLLECTING,
    cost: dict[str, int | None] | None = None,
    audit_rate: float = 0.0,
    fallback_reason: str | None = None,
    decision_model_confidence: float | None = None,
) -> dict[str, Any]:
    """Build the payload of a ``decision_label`` event, in which every value is JSON-ready.

    Args:
        function_name: The AI function's name.
        decision_point: Its decision point's name, which names its data folder.
        question: Its question.
        state: The call's filled-in prompt, which the decision model reads.
        session: The call's session.
        label: The LLM's answer, as the name of an option.
        decision_model_answer: The decision model's answer, when it was asked before the call fell
            back to the LLM, and ``None`` otherwise.
        source: Where the label came from, one of ``SOURCES``.
        cost: The call's cost, as the LLM's tokens (input, output, and cache) and time, and the
            decision model's time when it was asked, all in tokens and milliseconds, or ``None``
            when the cost was not measured.
        audit_rate: The function's audit rate when the call was made, which the ``all_weighted``
            label policy needs to weigh an audit.
        fallback_reason: For a ``fallback`` label, why the decision model's answer could not be
            used, as one of ``FALLBACK_REASONS``. The payload holds a reason only when one is given.
        decision_model_confidence: The decision model's confidence in its answer, when it was asked,
            and ``None`` otherwise, as for a collected, explored, or backfilled label.

    Returns:
        The payload.
    """
    payload = {
        "function_name": function_name,
        "decision_point": decision_point,
        "fingerprint": question.fingerprint,
        "session": session,
        "question": question.to_question(),
        "state": state,
        "label": label,
        "decision_model_answer": decision_model_answer,
        "decision_model_confidence": decision_model_confidence,
        "source": source,
        "cost": cost,
        "audit_rate": audit_rate,
    }
    if fallback_reason is not None:
        payload["fallback_reason"] = fallback_reason
    return payload


def label_weight(row: dict[str, Any], policy: str = DEFAULT_LABEL_POLICY) -> float | None:
    """Return how much a recorded label counts, under a label policy, both toward compiling and in training.

    This function is the only place that reads a label policy, so that the compile planner, which
    counts labels, and the export, which writes them, always agree, and so that switching policies
    changes nothing else.

    Args:
        row: An ``llm`` row of a data file, with its ``source`` (``collecting`` for a row without
            one) and, for an audit, the ``audit_rate`` in force.
        policy: One of ``LABEL_POLICIES``.

    Returns:
        ``None`` to leave the label out, and otherwise its weight, which is 1 except for an audit
        under ``all_weighted``, where it is the inverse of its audit rate.

    Raises:
        ValueError: ``policy`` is not one of ``LABEL_POLICIES``.
    """
    source = row.get("source", COLLECTING)
    if policy == ALL:
        return 1.0
    if policy == UNBIASED:
        return 1.0 if source in UNBIASED_SOURCES else None
    if policy == ALL_WEIGHTED:
        rate = row.get("audit_rate")
        if source == AUDIT and isinstance(rate, int | float) and rate > 0:
            return 1.0 / rate
        return 1.0
    raise ValueError(f"the label policy must be one of {list(LABEL_POLICIES)}, got {policy!r}")
