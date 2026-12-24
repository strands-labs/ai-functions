"""Labeling the LLM's step at a call a gate decides, by the gate's rules and, under ``label: llm``, by its labeler.

A gate's rules label a step first, as a fixed answer, an option's tool call, or an option it names
(see ``Gate.label`` and ``Gate.label_tool_call``). A step they leave goes to the gate's labeler, a
small LLM, which picks one of the options that ``Gate.to_label`` gives, or says it is uncertain.
The labeler answers through Strands' ``LLMDecisionModel``, on the provider its ``provider`` names.
On Bedrock, the default, it runs in strict mode (``strict_tools``), in which Bedrock holds the answer
to its schema as it writes it, so that an answer can't come back in another shape, such as an
option's bare name. The other providers have no such mode in Strands, so an answer in another shape
can come back, and ``LLMDecisionModel`` then raises ``StructuredOutputException``, which leaves the
step without a label, as a failed call does.

``ask_labeler`` returns the label with the labeler's model and tokens, so that the call's cost can
be recorded and priced later.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from strands.decisions import DecisionModel, LLMDecisionModel, Question, Uncertain

from .file import Gate, GateOption, Labeler

COVERAGE_FIELD = "candidates_cover_call"
"""The field of a label row that says whether the LLM's call of a tool an option expands was one of the candidates."""

LABELER_QUESTION = "Which option is the agent's step?"
"""The question a gate's labeler answers, followed by each option it may pick, with its description."""

STEP_ID = "step"
"""The id of the one question a labeler is asked at a time."""

PROVIDER_MODELS: dict[str, tuple[str, str]] = {
    "anthropic": ("strands.models.anthropic", "AnthropicModel"),
    "openai": ("strands.models.openai", "OpenAIModel"),
    "litellm": ("strands.models.litellm", "LiteLLMModel"),
}
"""The Strands model of each labeler provider but Bedrock, as its module and class."""

type Step = str | tuple[str, Mapping[str, object]]
"""The step the LLM took at a model call, its text or its first tool call, as the tool's name and its arguments."""

type Asker = Callable[[Gate, Sequence[GateOption], Step, str], Awaitable[str | None]]
"""Asks a gate's labeler which of the options a step is, with the user's newest words, and returns its label."""


@dataclass(frozen=True)
class LabelerCall:
    """What one call of a gate's labeler answered, and what it cost.

    Args:
        label: The option's id, or ``None`` for an uncertain answer.
        model: The labeler's model id, which prices its tokens.
        tokens: The call's tokens, as ``input_tokens``, ``output_tokens``, ``cache_read_tokens``, and
            ``cache_write_tokens``, each counted once.
        latency_ms: How long the call took, in milliseconds.
    """

    label: str | None
    model: str
    tokens: Mapping[str, int] = field(default_factory=dict[str, int])
    latency_ms: int = 0


async def step_label(
    at_call: Gate, declared: Gate, step: Step, newest: str, ask: Asker | None
) -> tuple[str, dict[str, object]] | None:
    """Label the LLM's step at a call a gate decided, with the label's fields.

    The fields say how the label was found (``labeled_by``), and, for a gate whose options expand,
    whether the LLM's call of such a tool was one of the call's candidates (``COVERAGE_FIELD``).

    Args:
        at_call: The gate with the call's own options (``Gate.at_call``).
        declared: The gate as its gates file declares it, which says which tools its options expand.
        step: The step the LLM took.
        newest: The user's newest words, which the labeler reads with the step.
        ask: Asks the gate's labeler, or ``None`` to label by the rules alone.

    Returns:
        The label and its fields, or ``None`` when the step gets no label.
    """
    label = at_call.label(step) if isinstance(step, str) else at_call.label_tool_call(*step)
    candidates = at_call.to_label(step) if label is None else ()
    how = None if label is None else at_call.labeled_by(step, label)
    if candidates and at_call.labeler is not None and ask is not None:
        label = await ask(at_call, candidates, step, newest)
        how = "llm"
    if label is None or how is None:
        return None
    fields: dict[str, object] = {"labeled_by": how}
    expanded = declared.expanded_tools
    if expanded:
        # Whether the LLM's call of a tool that an option expands was one of the call's candidates, or None for
        # a step that is no such call.
        calls_expanded = not isinstance(step, str) and step[0] in expanded
        fields[COVERAGE_FIELD] = at_call.option(label).made_from is not None if calls_expanded else None
    return label, fields


def build_labeler(labeler: Labeler) -> DecisionModel:
    """Build a gate's labeler, a decision model that its labeler's LLM answers, on its provider.

    Bedrock runs in strict mode. Each provider reads its own credentials, as its SDK does, such as
    from the environment.

    Args:
        labeler: The gate's labeler setting.

    Returns:
        The decision model.

    Raises:
        ImportError: The provider's package isn't installed, with the command that installs it.
    """
    if labeler.provider == "bedrock":
        from strands.models import BedrockModel

        return LLMDecisionModel(model=BedrockModel(model_id=labeler.model, strict_tools=True))
    module, name = PROVIDER_MODELS[labeler.provider]
    try:
        found = getattr(importlib.import_module(module), name)
    except ImportError as error:
        raise ImportError(
            f"the labeler's provider {labeler.provider} needs its package, which "
            f"pip install 'strands-agents[{labeler.provider}]' installs ({error})"
        ) from error
    return LLMDecisionModel(model=found(model_id=labeler.model))


async def ask_labeler(
    decision_model: DecisionModel, gate: Gate, options: Sequence[GateOption], step: Step, newest: str
) -> LabelerCall:
    """Ask a gate's labeler which option the LLM's step is, and return its answer and what the call cost.

    Args:
        decision_model: The gate's labeler, a decision model that an LLM answers (``build_labeler``).
        gate: The gate, which has a labeler.
        options: The options to pick from, as ``Gate.to_label`` gives them.
        step: The LLM's answer, or its tool call, as the tool's name and the call's arguments.
        newest: The user's newest words, which the labeler reads with the step.

    Returns:
        The labeler's answer, its model, and its tokens.

    Raises:
        ValueError: The gate has no labeler.
        Exception: The labeler's call failed.
    """
    if gate.labeler is None:
        raise ValueError(f"the gate {gate.name} has no labeler")
    if isinstance(step, str):
        shown = f"The agent answers: {step}"
    else:
        shown = f"The agent calls {step[0]}({json.dumps(dict(step[1]), sort_keys=True, ensure_ascii=False)})"
    state = f"The user's newest message: {newest}\n\n{shown}"
    listed = "\n".join(f"- {option.id}: {option.shown}" for option in options)
    question = Question(question=f"{LABELER_QUESTION} The options are:\n{listed}", choices=[o.id for o in options])
    result = await decision_model.ask(state, {STEP_ID: question})
    answer = result.answers.get(STEP_ID)
    return LabelerCall(
        answer if isinstance(answer, str) and not isinstance(answer, Uncertain) else None,
        gate.labeler.model,
        usage_tokens(cast("Mapping[str, object]", result.usage or {})),
        int(result.metadata.latency_ms or 0),
    )


def usage_tokens(usage: Mapping[str, object]) -> dict[str, int]:
    """Return the tokens of a Strands ``Usage``, with those read from and written to a cache apart from the input.

    Strands providers differ, since some count the cache's tokens in ``inputTokens`` and some don't.
    ``totalTokens`` always counts them, so when the input and output alone add up to it, the cache's
    tokens are taken out of the input, so that each token is counted once.

    Args:
        usage: The usage.

    Returns:
        The ``input_tokens``, ``output_tokens``, ``cache_read_tokens``, and ``cache_write_tokens``.
    """
    read, write = _tokens(usage, "cacheReadInputTokens"), _tokens(usage, "cacheWriteInputTokens")
    input_tokens, output_tokens = _tokens(usage, "inputTokens"), _tokens(usage, "outputTokens")
    total = usage.get("totalTokens")
    if (read or write) and input_tokens + output_tokens == total and input_tokens >= read + write:
        input_tokens -= read + write
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": read,
        "cache_write_tokens": write,
    }


def _tokens(usage: Mapping[str, object], key: str) -> int:
    """Return a count of tokens of a model's usage, or 0 when it has none."""
    found = usage.get(key)
    return found if isinstance(found, int) and not isinstance(found, bool) else 0
