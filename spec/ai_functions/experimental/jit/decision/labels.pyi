"""Recording an AI function's calls at a decision point, as labeled data for training a decision model.

At a decision point, every call the LLM answers emits a ``decision_label`` event, which holds the
state the decision model would read, its question, and the LLM's answer as the label. Calls are
grouped into sessions, so that an export can keep every call of one task together. A session is the
coordinator the calls run on, which is one ``ai_functions.scope`` block or one bare call.
"""

from __future__ import annotations

from typing import Any

from .questions import DecisionQuestion

DECISION_LABEL_EVENT: str
"""The ``kind`` of the ``CustomEvent`` each labeled call at a decision point emits."""

COLLECTING: str
"""The source of a label from a function without a decision model, whose LLM answers every call."""

AUDIT: str
"""The source of a label from a call the decision model answered confidently, sent to the LLM anyway."""

DEFERRED: str
"""The source of a label from a call the decision model was not confident enough to answer."""

FALLBACK: str
"""The source of a label from a call the decision model failed, or whose answer failed a post-condition."""

EXPLORATION: str
"""The source of a label from a session picked at random to run without the decision model.

Audits sample only the calls the decision model is confident about, so once the decision model
answers calls, exploration is what keeps labeling the calls the decision model finds hard.
"""

BACKFILLED: str
"""The source of a label given afterwards to a step of a run recorded before its decision point existed.

A run recorded with no decision model has the LLM take every step, so labeling it for a new
decision point's question labels every one of its calls, as ``collecting`` would have.
"""

BACKFILLED_FROM: str
"""The field of a backfilled label saying which runs it came from, ``read`` or ``scored`` (see ``BACKFILLED``)."""

READ: str
"""The runs an agent placing the decision point read, whose backfilled labels are fitted to them."""

SOURCES: tuple[str, ...]
"""Every source a label can have."""

NOT_ASKED_SOURCES: tuple[str, ...]
"""The sources of labels of calls no decision model was asked about, which say nothing about one."""

UNBIASED_SOURCES: tuple[str, ...]
"""The sources whose calls are a random sample of a decision point's calls.

Deferred calls and fallbacks are the ones the decision model found hard, so a decision model trained
on them alone would learn to defer more, and become less sure of the routine calls.
"""

ALL: str
"""The label policy that counts and trains on every label, with the same weight."""

UNBIASED: str
"""The label policy that keeps only the labels of an unbiased sample, those of ``UNBIASED_SOURCES``."""

ALL_WEIGHTED: str
"""The label policy that keeps every label, with each audit weighted by the inverse of its audit rate.

An audit then also stands for the confident calls that were not audited, so that the labels as a
whole stand for every call.
"""

LABEL_POLICIES: tuple[str, ...]
"""Every label policy."""

DEFAULT_LABEL_POLICY: str
"""The label policy used unless another is chosen.

Counting and training on every label, deferred calls included, gives each compile the most labels,
but the deferred calls are the hard ones, and training on them can make the next model answer less
(``unbiased`` leaves them out).
"""

FAILED_CALL: str
"""The ``fallback_reason`` of a call whose decision model's server failed.

The server could not be reached, timed out, was throttled, or answered with an error of its own.
Only these calls count as failed calls, since they say nothing about the decision model (see
``CompileRules.max_failed_share``).
"""

TOO_LONG: str
"""The ``fallback_reason`` of a call whose prompt did not fit the decision model's window."""

INVALID_ANSWER: str
"""The ``fallback_reason`` of a call whose decision model gave an answer that does not fit the question."""

FAILED_POST_CONDITION: str
"""The ``fallback_reason`` of a call whose decision model's answer failed one of the function's post-conditions."""

HANDED_OFF: str
"""The ``fallback_reason`` of a call whose decision model's answer hands the call to the LLM.

For example, a gate's option without an effect hands the agent's step to the LLM.
"""

BLOCKED: str
"""The ``fallback_reason`` of a call whose decision model's answer the caller couldn't use at that call.

For example, a gate's option may not fire again until the LLM has taken a step.
"""

HELD: tuple[str, ...]
"""The reasons a caller gives, with ``calls.Hold``, for not using a decision model's answer."""

FALLBACK_REASONS: tuple[str, ...]
"""Every reason a call can fall back to the LLM for."""

def session_of(coordinator: Any) -> str:
    """Return the session of the calls that run on a coordinator.

    Args:
        coordinator: The coordinator a call runs on.

    Returns:
        A random id, given to the coordinator the first time it is asked for, and the same for every
        later call on it.
    """
    ...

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
    ...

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
    ...
