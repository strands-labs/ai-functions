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

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from strands.decisions import DecisionModel
from strands.types.streaming import StreamEvent

from ..decision.calls import Answer, CallRecord, CallSettings, Deferral, Hold, decide, record_label
from ..decision.labels import BLOCKED, HANDED_OFF
from ..decision.questions import DecisionQuestion
from ..records import summarize_stream
from .file import Gate, GateOption
from .labels import Asker, Step, step_label
from .state import gate_state
from .user_tools import UserTools, answers_turn, starts_turn, user_words

_log = logging.getLogger(__name__)

HELD_FIELD = "held"
"""The field of a label row that says which rule held the decision model's pick back."""

TOOL_NOT_OFFERED = "tool_not_offered"
"""The ``held`` of a pick whose tool call the model call doesn't offer."""

REPEAT = "repeat"
"""The ``held`` of a pick of the option that fired last, with no step of the LLM since."""

CAP = "cap"
"""The ``held`` of a pick that its gate's or its own ``max_fires`` stops."""

SHADOW = "shadow"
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
    decision_model: DecisionModel | None = None
    version: str | None = None
    answering: Callable[[str], bool] | None = None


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
    held: str | None = None
    tokens: Counter[str] = field(default_factory=Counter[str])
    latency_ms: int = 0

    def add(self, usage: Mapping[str, int | None], latency_ms: int) -> None:
        """Add a model call's tokens and time to the step's.

        Args:
            usage: The call's tokens, by kind, as ``records.summarize_stream`` gives them.
            latency_ms: The call's time, in milliseconds.
        """
        for kind, count in usage.items():
            self.tokens[kind] += count or 0
        self.latency_ms += latency_ms


@dataclass
class Decision:
    """What an agent's gates decided at one model call, before the model was called.

    Args:
        newest: The user's newest words at the call, which a labeler reads with the step.
        option: The option whose effect answers the call, or ``None`` when the LLM answers it.
        step: The call that a gate of ``every_call`` left to the LLM, which is labeled by its own step.
    """

    newest: str = ""
    option: GateOption | None = None
    step: Pending | None = None


class AgentGates:
    """The gates of one agent in one run, with their guards' fires and the turn a gate left open.

    Args:
        gates: The agent's gates, in the gates file's order.
        call_record: Returns where the events and rows of a gate's call go, given the gate and the call's place.
        ask: Asks a gate's labeler which option a step is, or ``None`` to label by the rules alone.
    """

    def __init__(
        self,
        gates: Sequence[ActiveGate],
        call_record: Callable[[ActiveGate, tuple[int, int] | None], CallRecord],
        ask: Asker | None,
    ) -> None:
        self.gates: tuple[ActiveGate, ...] = tuple(gates)
        self.turn: Pending | None = None
        self._call_record = call_record
        self._ask = ask
        self._last: str | None = None
        self._fires: Counter[tuple[str, str]] = Counter()
        self._warned: set[str] = set()

    @property
    def user_tools(self) -> UserTools:
        """The gates file's ``user_tools``, which every gate of the file shares."""
        return self.gates[0].gate.user_tools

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
        offered = {str(spec.get("name")) for spec in tool_specs or []}
        self._warn_unoffered(offered)
        starts = starts_turn(messages, self.user_tools)
        if starts:
            # A new turn forgets a turn that ended without an answer, such as one whose LLM failed.
            self.turn = None
        decision = Decision(newest=user_words(messages, self.user_tools))
        for active in self.gates:
            if not active.gate.decides(decision.newest, starts):
                continue
            gate = active.gate.at_call(messages, offered)
            question = active.question
            if gate is not active.gate:
                # A gate whose options expand asks each call with its own options, and a call left with
                # fewer than two isn't a choice, so the gate doesn't decide it.
                if len(gate.options) < 2:
                    continue
                names = [option.id for option in gate.options]
                question = question.with_options(names, names, [option.description for option in gate.options])
            state = gate_state(gate, messages)
            record = self._call_record(active, call)
            held: list[str] = []

            def hold(
                value: object, gate: Gate = gate, held: list[str] = held, active: ActiveGate = active
            ) -> Hold | None:
                found = self._hold(gate, gate.option(str(value)), offered, active.answering)
                if found is None:
                    return None
                reason, rule = found
                if rule is not None:
                    held.append(rule)
                return reason

            decided = await decide(active.decision_model, question, state, active.settings, record, hold=hold)
            if isinstance(decided, Answer):
                option = gate.option(str(decided.value))
                self._fired(gate, option)
                decision.option = option
                return decision
            pending = Pending(active, gate, question, decided, state, record, held[0] if held else None)
            if gate.every_call:
                decision.step = pending
            else:
                self.turn = pending
            # Only the first gate that takes a call decides it.
            break
        return decision

    async def after(self, decision: Decision, events: Sequence[StreamEvent], latency_ms: int) -> None:
        """Label the LLM's step at a model call, for the call a gate deferred and the turn it ends.

        Args:
            decision: What the gates decided at the call, before the LLM answered it.
            events: The LLM's reply, as the events it streamed.
            latency_ms: How long the call took, in milliseconds.
        """
        # The LLM took a step, so an option may fire again.
        self._last = None
        summary = summarize_stream(events)
        step = taken_step(summary.text, summary.tool_calls)
        if decision.step is not None:
            decision.step.add(summary.usage, latency_ms)
            await self._finish(decision.step, step, decision.newest)
        turn = self.turn
        if turn is not None:
            # Each model call's own time counts, and not the tools' time between calls, as for an AI function.
            turn.add(summary.usage, latency_ms)
            if answers_turn(step, self.user_tools):
                self.turn = None
                await self._finish(turn, step, decision.newest)

    def failed(self) -> None:
        """Note that a model call failed, which forgets the open turn, so that it gets no label."""
        self.turn = None

    async def _finish(self, pending: Pending, step: Step, newest: str) -> None:
        """Record the LLM's step as the label of a call or turn a gate deferred, when the step has one."""
        found = await step_label(pending.at_call, pending.active.gate, step, newest, self._ask)
        if found is None:
            return
        label, fields = found
        if pending.held is not None:
            fields = {**fields, HELD_FIELD: pending.held}
        cost: dict[str, int | None] = {
            "llm_input_tokens": pending.tokens["input_tokens"],
            "llm_output_tokens": pending.tokens["output_tokens"],
            "llm_cache_read_tokens": pending.tokens["cache_read_tokens"],
            "llm_cache_write_tokens": pending.tokens["cache_write_tokens"],
            "llm_latency_ms": pending.latency_ms,
            "decision_model_latency_ms": pending.deferral.latency_ms,
        }
        record_label(
            pending.question,
            pending.state,
            label,
            pending.deferral,
            pending.active.settings,
            pending.record,
            cost,
            fields,
        )

    def _hold(
        self, gate: Gate, option: GateOption, offered: set[str], answering: Callable[[str], bool] | None = None
    ) -> tuple[Hold, str | None] | None:
        """Return why a gate's decision model can't fire an option at this call, with its rule, or ``None``."""
        if not option.fires:
            return Hold(HANDED_OFF, f"the option {option.id} hands the step to the LLM"), None
        if option.tool_call is not None and option.tool_call.name not in offered:
            return Hold(BLOCKED, f"the call doesn't offer the tool {option.tool_call.name}"), TOOL_NOT_OFFERED
        # A candidate call is guarded as the option that made it, so its fires are that option's.
        guarded = option.guarded_as
        repeat = gate.repeat if option.repeat is None else option.repeat
        if not repeat and self._last == f"{gate.name}.{guarded}":
            return Hold(BLOCKED, f"the option {guarded} fired last, with no step of the LLM since"), REPEAT
        fired = sum(count for (name, _), count in self._fires.items() if name == gate.name)
        if isinstance(gate.max_fires, int) and fired >= gate.max_fires:
            return Hold(BLOCKED, f"the gate fired {fired} times in this run, its max_fires"), CAP
        if isinstance(option.max_fires, int) and self._fires[gate.name, guarded] >= option.max_fires:
            return Hold(BLOCKED, f"the option {guarded} fired {option.max_fires} times in this run, its max_fires"), CAP
        if option.shadow:
            return Hold(BLOCKED, f"the option {guarded} is in shadow, so it never answers"), SHADOW
        if answering is not None and not answering(guarded):
            return Hold(BLOCKED, f"the option {guarded} is in shadow until its picks agree with the LLM"), SHADOW
        return None

    def _fired(self, gate: Gate, option: GateOption) -> None:
        """Note that a gate's option fired, a candidate call as the option that made it."""
        self._last = f"{gate.name}.{option.guarded_as}"
        self._fires[gate.name, option.guarded_as] += 1

    def _warn_unoffered(self, offered: set[str]) -> None:
        """Warn once for each tool that ``user_tools`` names and a call doesn't offer."""
        for name in sorted(self.user_tools.names - offered - self._warned):
            self._warned.add(name)
            _log.warning("the gates file's user_tools names the tool %s, which the agent's call doesn't offer", name)


def taken_step(text: str | None, tool_calls: Sequence[Mapping[str, object]]) -> Step:
    """Return the step the LLM took, its first tool call, as the tool's name and its arguments, or else its text.

    Args:
        text: The reply's text.
        tool_calls: The reply's tool calls, each with its ``name`` and ``input``.

    Returns:
        The step. A tool call whose input isn't a JSON object has no arguments.
    """
    if tool_calls:
        first = tool_calls[0]
        arguments = first.get("input")
        return str(first.get("name")), dict(arguments) if isinstance(arguments, Mapping) else {}
    return text or ""
