"""Asking an AI function's decision model for one call's answer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from strands.decisions import DecisionModel, UncertaintyOptions

from .questions import DecisionQuestion

QUESTION_ID: str
"""The id an AI function's question is asked under, since a decision model may be asked several at once."""

DECISION_MODEL_EVENT: str
"""The ``kind`` of the ``CustomEvent`` each call to a decision model emits."""

@dataclass(frozen=True)
class DecisionAnswer:
    """A decision model's answer to one call, as a value of the function's return type.

    Args:
        value: The answer, as a value of the function's return type, or ``None`` when the decision
            model was uncertain.
        record: The decision model's answer, the probability of each option, the confidence, the
            provider and model, and the latency, for the call's event. Every value is JSON-ready.
        uncertain: Whether the decision model was not confident enough to answer.
        most_probable: The option the decision model found most probable, as its name (or a bool,
            for ``noul``), when it reported probabilities. This option is its answer even when it
            was uncertain.
    """

    value: Any
    record: dict[str, Any]
    uncertain: bool = False
    most_probable: bool | str | None = None

async def ask_decision_model(
    decision_model: DecisionModel,
    question: DecisionQuestion,
    state: str,
    uncertainty: bool | UncertaintyOptions = False,
) -> DecisionAnswer:
    """Ask a decision model one AI function call's question.

    Args:
        decision_model: The function's decision model.
        question: The function's question.
        state: The call's rendered prompt.
        uncertainty: Whether the decision model may answer ``Uncertain`` (see
            ``DecisionQuestion.to_question``), which the function's gate sets.

    Returns:
        The answer, as a value of the function's return type, and its record, or an uncertain
        answer, with no value, when the decision model answered ``Uncertain`` and ``uncertainty``
        allowed it.

    Raises:
        StructuredOutputException: The decision model's answer does not fit the question, including
            an ``Uncertain`` answer when ``uncertainty`` forbade it.
        Exception: Whatever the decision model's ``ask`` raises.
    """
    ...
