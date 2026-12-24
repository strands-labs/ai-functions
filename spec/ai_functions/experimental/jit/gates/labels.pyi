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

from .file import Gate as Gate, GateOption as GateOption, Labeler as Labeler
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from strands.decisions import DecisionModel as DecisionModel

COVERAGE_FIELD: str
"""The field of a label row that says whether the LLM's call of a tool an option expands was one of the candidates."""
LABELER_QUESTION: str
"""The question a gate's labeler answers, followed by each option it may pick, with its description."""
STEP_ID: str
"""The id of the one question a labeler is asked at a time."""
PROVIDER_MODELS: dict[str, tuple[str, str]]
"""The Strands model of each labeler provider but Bedrock, as its module and class."""
type Step = str | tuple[str, Mapping[str, object]]
type Asker = Callable[[Gate, Sequence[GateOption], Step, str], Awaitable[str | None]]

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
    latency_ms: int = ...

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
