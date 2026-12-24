"""Gates at run time, which decide an agent's model calls before the model is called, and label its steps after.

Each agent of a run has its own ``AgentGates``, which a ``JITModel`` asks at each model call. Before
the model is called, ``AgentGates.before`` finds the first of the agent's gates that decides the call,
by its ``calls``, whether the call starts a turn, and the user's newest words, and asks ``decide``
about it, with the call's own options when the gate's options expand. A confident pick that no hold
keeps back is the call's answer, which the ``JITModel`` sends as the model's reply, and the LLM isn't
called. The holds, checked in this order after the threshold, are:

- ``handed_off``, for an option without an effect, which hands the step to the LLM;
- ``blocked``, for an option whose tool the call doesn't offer (``tool_not_offered``), that fired last
  with no step of the LLM since (``repeat``), or that its gate's or its own ``max_fires`` stops
  (``cap``);
- ``blocked``, last, for an option in shadow (``shadow``), one with ``shadow: always`` or one that
  the live version's option states (see ``quality``) don't let answer, so that every shadow pick is
  one the option would really have made.

The label row of a blocked pick records which of these held it, as ``held``. Only a reply JIT sends
counts as a fire, never a pick that a hold kept back or an audit sent to the LLM.

After the LLM answers, ``AgentGates.after`` labels its step. A gate of ``every_call`` labels the step
of the call it deferred, and a gate of turns keeps its turn open until the step that answers it, a
text answer or a call of a ``user_tools`` ``messages`` tool. A step is labeled by the gate's rules,
and under ``label: llm`` by its labeler (see ``labels``), and its label records the tokens and the
time of every model call it took. A model call that fails forgets the open turn, so that it gets no
label. The open turn is the agent's own, so that a sub-agent's calls never close it.
"""

from ..decision.calls import (
    Answer as Answer,
    CallRecord as CallRecord,
    CallSettings as CallSettings,
    Deferral as Deferral,
    Hold as Hold,
    decide as decide,
    record_label as record_label,
)
from ..decision.labels import BLOCKED as BLOCKED, HANDED_OFF as HANDED_OFF
from ..decision.questions import DecisionQuestion as DecisionQuestion
from ..records import summarize_stream as summarize_stream
from .file import Gate as Gate, GateOption as GateOption
from .labels import Asker as Asker, Step as Step, step_label as step_label
from .state import gate_state as gate_state
from .user_tools import (
    UserTools as UserTools,
    answers_turn as answers_turn,
    starts_turn as starts_turn,
    user_words as user_words,
)
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from strands.decisions import DecisionModel as DecisionModel
from strands.types.streaming import StreamEvent as StreamEvent
from typing import Any

HELD_FIELD: str
"""The field of a label row that says which rule held the decision model's pick back."""
TOOL_NOT_OFFERED: str
"""The ``held`` of a pick whose tool call the model call doesn't offer."""
REPEAT: str
"""The ``held`` of a pick of the option that fired last, with no step of the LLM since."""
CAP: str
"""The ``held`` of a pick that its gate's or its own ``max_fires`` stops."""
SHADOW: str
"""The ``held`` of a pick of an option in shadow, which never answers."""

@dataclass(frozen=True)
class ActiveGate:
    """A gate as one run uses it, with its question, its settings, and the live version that answers it.

    Args:
        gate: The gate, with each learned ``max_fires`` set from its live version's caps.
        question: The gate's question.
        settings: How its calls are answered.
        decision_model: Its live version's decision model, or ``None`` when no version is live.
        version: Its live version, or ``None``.
        answering: Says whether an option of the live version answers now, by its name, or ``None``
            when every option answers, as for a live version a test or a driver gives.
    """

    gate: Gate
    question: DecisionQuestion
    settings: CallSettings
    decision_model: DecisionModel | None = ...
    version: str | None = ...
    answering: Callable[[str], bool] | None = ...

@dataclass
class Pending:
    """A call or a turn that a gate left to the LLM, whose label is recorded once the LLM's step comes.

    Args:
        active: The gate.
        at_call: The gate with the call's own options (``Gate.at_call``).
        question: The call's question, with its own options for a gate whose options expand.
        deferral: Why the LLM answers, as ``decide`` gave it.
        state: The call's state, which the label row keeps.
        record: Where the call's events and rows go.
        held: The rule that held the decision model's pick back, or ``None``.
        tokens: The tokens of the model calls the step took so far.
        latency_ms: The time of the model calls the step took so far, in milliseconds.
    """

    active: ActiveGate
    at_call: Gate
    question: DecisionQuestion
    deferral: Deferral
    state: str
    record: CallRecord
    held: str | None = ...
    tokens: Counter[str] = field(default_factory=Counter[str])
    latency_ms: int = ...
    def add(self, usage: Mapping[str, int | None], latency_ms: int) -> None:
        """Add a model call's tokens and time to the step's.

        Args:
            usage: The call's tokens, by kind, as ``records.summarize_stream`` gives them.
            latency_ms: The call's time, in milliseconds.
        """

@dataclass
class Decision:
    """What an agent's gates decided at one model call, before the model was called.

    Args:
        newest: The user's newest words at the call, which a labeler reads with the step.
        option: The option whose effect answers the call, or ``None`` when the LLM answers it.
        step: The call that a gate of ``every_call`` left to the LLM, which is labeled by its own step.
    """

    newest: str = ...
    option: GateOption | None = ...
    step: Pending | None = ...

class AgentGates:
    """The gates of one agent in one run, with their guards' fires and the turn a gate left open.

    Args:
        gates: The agent's gates, in the gates file's order.
        call_record: Returns where the events and rows of a gate's call go, given the gate and the call's place.
        ask: Asks a gate's labeler which option a step is, or ``None`` to label by the rules alone.
    """

    gates: tuple[ActiveGate, ...]
    turn: Pending | None
    def __init__(
        self,
        gates: Sequence[ActiveGate],
        call_record: Callable[[ActiveGate, tuple[int, int] | None], CallRecord],
        ask: Asker | None,
    ) -> None: ...
    @property
    def user_tools(self) -> UserTools:
        """The gates file's ``user_tools``, which every gate of the file shares."""
    async def before(
        self,
        messages: Sequence[Mapping[str, Any]],
        tool_specs: Sequence[Mapping[str, Any]] | None,
        call: tuple[int, int] | None = None,
    ) -> Decision:
        """Decide a model call with the first of the agent's gates that takes it, before the model is called.

        Args:
            messages: The call's messages, as Strands messages.
            tool_specs: The tools the call offers.
            call: The call's place in the run's record, its conversation and number, which its rows name, or
                ``None`` when it has none.

        Returns:
            The decision, whose ``option`` answers the call when the gate's decision model picked one
            that no hold kept back.
        """
    async def after(self, decision: Decision, events: Sequence[StreamEvent], latency_ms: int) -> None:
        """Label the LLM's step at a model call, for the call a gate deferred and the turn it ends.

        Args:
            decision: What the gates decided at the call, before the LLM answered it.
            events: The LLM's reply, as the events it streamed.
            latency_ms: How long the call took, in milliseconds.
        """
    def failed(self) -> None:
        """Note that a model call failed, which forgets the open turn, so that it gets no label."""

def taken_step(text: str | None, tool_calls: Sequence[Mapping[str, object]]) -> Step:
    """Return the step the LLM took, its first tool call, as the tool's name and its arguments, or else its text.

    Args:
        text: The reply's text.
        tool_calls: The reply's tool calls, each with its ``name`` and ``input``.

    Returns:
        The step. A tool call whose input isn't a JSON object has no arguments.
    """
