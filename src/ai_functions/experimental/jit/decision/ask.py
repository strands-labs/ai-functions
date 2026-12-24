"""Asking an AI function's decision model for one call's answer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from strands.decisions import DecisionModel, Uncertain, UncertaintyOptions

from .questions import DecisionQuestion

QUESTION_ID = "decision"
"""The id an AI function's question is asked under, since a decision model may be asked several at once."""

DECISION_MODEL_EVENT = "decision_model"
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
    result = await decision_model.ask(state, {QUESTION_ID: question.to_question(uncertainty)})
    answer = result.answers.get(QUESTION_ID)
    metadata = result.metadata
    probabilities = (metadata.probabilities or {}).get(QUESTION_ID)
    most_probable: bool | str | None = None
    if probabilities:
        top = max(probabilities, key=probabilities.__getitem__)
        most_probable = top == "true" if question.kind == "noul" else top
    record = {
        "answer": answer if isinstance(answer, bool | str) else str(answer),
        "probabilities": probabilities,
        "confidence": (metadata.confidence or {}).get(QUESTION_ID),
        "provider_name": metadata.provider_name,
        "model_id": metadata.model_id,
        "latency_ms": metadata.latency_ms,
    }
    # Uncertain is a deferral only when the gate allowed it. Otherwise, the decision model ignored the
    # question's setting, which parse reports as an error.
    if isinstance(answer, Uncertain) and uncertainty is not False:
        return DecisionAnswer(value=None, record=record, uncertain=True, most_probable=most_probable)
    return DecisionAnswer(value=question.parse(answer), record=record, most_probable=most_probable)
