"""Answering one call at a decision point with its decision model, and recording the LLM's answer when it can't.

A call at a decision point goes through ``decide`` and then ``record_label``, so that whoever makes
the call decides when each one runs.

1. ``decide`` runs before the LLM is called. It leaves the call to the LLM, as a ``Deferral``, when
   no decision model serves the question or the call's session is explored. It also defers the call
   when the decision model fails or isn't confident enough, and when its answer isn't one of the
   options, is held back with ``hold``, fails ``check``, or is chosen for an audit. Otherwise, it
   returns the decision model's ``Answer``, records it, and the LLM isn't called.
2. ``record_label`` runs once the LLM has answered a call that ``decide`` deferred, and records the
   LLM's answer as the call's label, with what the deferral says about why the LLM answered.

An AI function makes both parts within one call. A caller around an agent's model calls may decide
at one model call and record the label once the agent's final answer is known, which may be several
model calls later. A call whose LLM fails after a deferral records no label.

Each part takes the call's session, the function that receives its events, and the data folder its
rows are written to as arguments, so that neither part needs anything of the caller's runtime.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from strands.decisions import DecisionModel

from ai_functions.types import CustomEvent
from .questions import DecisionQuestion

@dataclass(frozen=True)
class CallSettings:
    """How a decision point's calls are answered, from its live settings.

    Args:
        threshold: The decision model's threshold, as ``settings.uncertainty_for`` takes it, or ``None`` for
            an answer at any confidence.
        audit_rate: The share of confident answers sent to the LLM anyway, as audits.
        audit_seed: The seed of the choice of audits, or ``None`` for a fresh choice on each call.
        explore_rate: The share of sessions whose every call the LLM answers.
        explore_seed: The seed of the choice of explored sessions, or ``None`` for seed 0.
    """

    threshold: object = None
    audit_rate: float = 0.0
    audit_seed: int | None = None
    explore_rate: float = 0.0
    explore_seed: int | None = None

@dataclass(frozen=True)
class CallRecord:
    """Where a call's events and rows go, and what names it.

    Args:
        function_name: The name of the AI function the call belongs to, or of whatever else makes the call.
        decision_point: The decision point's name, whose data folder its rows go to, or ``None``
            for a call that isn't at a decision point, which records events but no rows.
        session: The call's session.
        on_event: Receives each event of the call.
        data_dir: The folder its rows are written to, or ``None``, which writes none.
        write_rows: Whether the call writes rows at all. A call that writes none, such as one of a run
            kept only to measure the system, still records its events, and no warning is logged.
        fields: More fields of every event and row of the call, such as the run it belongs to, each
            JSON-ready.
    """

    function_name: str
    decision_point: str | None
    session: str
    on_event: Callable[[CustomEvent], None]
    data_dir: Path | None
    write_rows: bool = True
    fields: Mapping[str, object] = field(default_factory=dict)

@dataclass(frozen=True)
class Answer:
    """The decision model's answer to a call, as a value of the question's type, given when the LLM isn't called.

    Args:
        value: The answer.
    """

    value: Any

@dataclass(frozen=True)
class Hold:
    """Why a caller doesn't use a decision model's answer at a call, which leaves the call to the LLM.

    Args:
        reason: ``handed_off``, for an answer that hands the call to the LLM, or ``blocked``, for
            one the caller can't use at this call (see ``ai_functions.experimental.jit.decision.labels.HELD``).
        why: What keeps the answer from being used, which the call's event records.

    Raises:
        ValueError: ``reason`` is not one of ``ai_functions.experimental.jit.decision.labels.HELD``.
    """

    reason: str
    why: str

    def __post_init__(self) -> None:
        """Refuse a reason that is not one of ``ai_functions.experimental.jit.decision.labels.HELD``."""

@dataclass(frozen=True)
class Deferral:
    """Why ``decide`` left a call to the LLM, which becomes the source of its label.

    Args:
        source: ``collecting`` (no decision model serves the question), ``exploration``,
            ``deferred``, ``audit``, or ``fallback`` (see ``ai_functions.experimental.jit.decision.labels``).
        answer: The decision model's answer, when it gave one that the call could not use (for
            example, one held back or one that failed ``check``), or its most probable option when
            it deferred, and ``None`` otherwise.
        latency_ms: How long the decision model took, when it answered, and ``None`` otherwise.
        reason: For a ``fallback``, why its answer could not be used (one of
            ``ai_functions.experimental.jit.decision.labels.FALLBACK_REASONS``), and ``None`` otherwise.
        confidence: The decision model's confidence in ``answer``, when it gave one, and ``None``
            otherwise.
    """

    source: str
    answer: bool | str | None = None
    latency_ms: int | None = None
    reason: str | None = None
    confidence: float | None = None

async def decide(
    decision_model: DecisionModel | None,
    question: DecisionQuestion,
    state: str,
    settings: CallSettings,
    record: CallRecord,
    check: Callable[[Any], Awaitable[list[str]]] | None = None,
    hold: Callable[[Any], Hold | None] | None = None,
) -> Answer | Deferral:
    """Answer a call with the decision model if it can, or say why the LLM answers it.

    Args:
        decision_model: The decision point's decision model, or ``None`` for none.
        question: The question the decision model is asked.
        state: The call's state, which the decision model reads, such as an AI function's prompt.
        settings: How the decision point's calls are answered.
        record: Where the call's events and rows go.
        check: Checks the decision model's answer, such as an AI function's post-conditions, and
            returns the reasons it fails, or none when it passes, or ``None`` for no check.
        hold: Says why the caller doesn't use the decision model's answer at this call, such as
            an agent's gate whose option hands the step to the LLM, or returns ``None`` to use it,
            or is ``None`` itself to use every answer. A held answer falls back to the LLM with the
            hold's reason, before ``check`` and audits, and without the warning of a failure, since
            a hold is expected.

    Returns:
        The decision model's ``Answer``, which is recorded as an event and a row, or a ``Deferral``
        that says why the LLM answers the call.

    Raises:
        Exception: ``check`` raised, which propagates.
    """
    ...

def record_label(
    question: DecisionQuestion,
    state: str,
    result: object,
    deferral: Deferral,
    settings: CallSettings,
    record: CallRecord,
    cost: Mapping[str, int | None],
    fields: Mapping[str, object] | None = None,
) -> None:
    """Record the LLM's answer to a call that ``decide`` deferred, as the label of that call.

    A call that isn't at a decision point records nothing, and nor does an answer that is none of
    the question's options, for which a warning is logged.

    Args:
        question: The question of the call.
        state: The call's state, as ``decide`` was given it.
        result: The LLM's answer, as a value of the question's type.
        deferral: Why the LLM answered the call, as ``decide`` returned it.
        settings: How the decision point's calls are answered, for the audit rate the label records.
        record: Where the call's events and rows go.
        cost: What the call cost, as the LLM's tokens (input, output, and cache) and time, and the
            decision model's time when it was asked, in tokens and milliseconds.
        fields: More fields of the label's event and row, such as how a caller around an agent
            found the label, each JSON-ready, or ``None`` for none.

    Raises:
        ValueError: A field of ``fields``, or of the record's own ``fields``, has the name of one the
            label records anyway.
    """
    ...
