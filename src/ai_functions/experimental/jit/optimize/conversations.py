"""The steps of recorded runs, as the gates of a gates file decide them, for coverage, backfill, and the score.

A run's record holds each model call with the messages it was sent (see ``records``), so ``steps``
needs only to read them back, each with the step taken, the call's first tool call or else its text,
who took it, the LLM or a decision model in its place, and what it cost. ``decided_steps`` then
finds the steps that a gates file's gates decide, as they decide them at run time: each step goes to
the first gate whose agent and calls take it and that has at least two options at it. A gate of
turns decides the step that starts a turn, and its label is the turn's answer, while a gate of every
call decides each step, labeled by itself.

A step a decision model took is never the LLM's work, so neither it nor a turn it answers gets a
label, which ``Decided.labeled`` says. Backfill and coverage label only the steps the LLM took.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from ..decision.data import DECISION_MODEL_ROW
from ..gates.file import Gate
from ..gates.labels import Step as Taken
from ..gates.state import rendered
from ..gates.user_tools import answers_turn, starts_turn, user_words
from ..records import ModelCall, RunRecord


@dataclass(frozen=True)
class Step:
    """One model call of a run, as the gates see it.

    Args:
        messages: The messages the call was sent.
        taken: The step taken, the reply's first tool call, as its name and arguments, or else its text.
        agent: The agent whose model made the call.
        answered_by: ``llm``, or ``decision_model`` for a step a decision model took in the LLM's place.
        cost: The call's tokens and latency, as its record has them.
        offered: The tools the call offered, by name, from its tool specs.
        call: The call's conversation and number in the run's record.
        after_failure: Whether the model call before it in its conversation failed, which drops an
            open turn at run time.
    """

    messages: tuple[Mapping[str, Any], ...]
    taken: Taken
    agent: str
    answered_by: str
    cost: Mapping[str, object]
    offered: frozenset[str]
    call: tuple[int, int]
    after_failure: bool = False


def steps(record: RunRecord) -> list[Step]:
    """Return a run's model calls that took a step, in order, each as the gates see it.

    A call that failed took no step, and the call after it is marked ``after_failure``.

    Args:
        record: The run's record.

    Returns:
        The steps.
    """
    found: list[Step] = []
    failed: set[int] = set()
    for call in record.calls:
        if call.error is not None:
            failed.add(call.conversation)
            continue
        found.append(
            Step(
                messages=call.messages,
                taken=taken_of(call),
                agent=call.agent,
                answered_by=call.answered_by,
                cost=call.cost,
                offered=frozenset(_tool_names(call.tool_specs)),
                call=(call.conversation, call.call),
                after_failure=call.conversation in failed,
            )
        )
        failed.discard(call.conversation)
    return found


def known_tools(record: RunRecord) -> set[str]:
    """Return every tool a run's agents were offered, by their calls' tool specs, or that their steps called.

    Args:
        record: The run's record.

    Returns:
        The tools' names.
    """
    names: set[str] = set()
    for step in steps(record):
        names |= step.offered
        if not isinstance(step.taken, str):
            names.add(step.taken[0])
    return names


def transcript(record: RunRecord) -> str:
    """Return a run's conversations as text, as the agent revising its gates reads them.

    The text starts with the run's task, then gives each conversation under the name of the agent
    that had it, in the order the conversations started, one line per message as a gate's state
    reads it (``gates.state.rendered``), the conversation's last reply included.

    Args:
        record: The run's record.

    Returns:
        The text, empty for a run with no model call that answered.
    """
    last: dict[int, ModelCall] = {}
    for call in record.calls:
        if call.error is None:
            last[call.conversation] = call
    if not last:
        return ""
    sections = [f"# task: {record.task}"]
    for number in sorted(last):
        call = last[number]
        sections.append(f"## agent {call.agent}\n{rendered([*call.messages, reply_message(call)])}")
    return "\n".join(sections) + "\n"


def reply_message(call: ModelCall) -> dict[str, object]:
    """Return a model call's reply as the assistant message it adds to its conversation.

    Args:
        call: The model call.

    Returns:
        The message, with the reply's text and each of its tool calls.
    """
    content: list[dict[str, object]] = []
    text = call.reply.get("text")
    if text:
        content.append({"text": text})
    for used in cast("list[Mapping[str, Any]]", call.reply.get("tool_calls") or []):
        content.append({"toolUse": {"toolUseId": used.get("id"), "name": used.get("name"), "input": used.get("input")}})
    return {"role": "assistant", "content": content}


def write_transcripts(records: Sequence[RunRecord], folder: Path) -> list[Path]:
    """Write each run's transcript to ``<folder>/<run>.txt``, passing over a run with none.

    Args:
        records: The runs' records.
        folder: The folder, made when needed.

    Returns:
        The files written, in the runs' order.
    """
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for record in records:
        text = transcript(record)
        if text:
            path = folder / f"{record.run}.txt"
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def taken_of(call: ModelCall) -> Taken:
    """Return the step a model call took, its first tool call, as its name and arguments, or else its text.

    Args:
        call: The model call.

    Returns:
        The step.
    """
    calls = cast("list[Mapping[str, Any]]", call.reply.get("tool_calls") or [])
    if calls:
        arguments = calls[0].get("input")
        return str(calls[0].get("name")), cast(
            "Mapping[str, object]", arguments if isinstance(arguments, Mapping) else {}
        )
    return str(call.reply.get("text") or "")


def _tool_names(specs: Sequence[Any] | None) -> list[str]:
    """Return the names of the tools a call's tool specs offer."""
    names: list[str] = []
    for spec in specs or ():
        if isinstance(spec, Mapping):
            found = cast("Mapping[str, object]", spec)
            name = found.get("name") or cast("Mapping[str, object]", found.get("toolSpec") or {}).get("name")
            if name:
                names.append(str(name))
    return names


@dataclass(frozen=True)
class Decided:
    """A step of a run that a gates file decides, as it is decided at run time.

    Args:
        gate: The index in the gates file of the gate that decides it.
        position: The step's position in the run's steps.
        at_call: The gate with the step's own options (see ``Gate.at_call``).
        words: The user's newest words at the step.
        starts: Whether the step starts a turn.
        answer: The position of the step whose action labels it, the step itself for a gate of every
            call, or the turn's answer for a gate of turns, which is ``None`` when the run ends, a new
            turn starts, or a model call fails before the turn is answered.
        labeled: Whether the step gets a label, which it doesn't when it has no answer, or when a
            decision model took it or its answer, since that step isn't the LLM's.
    """

    gate: int
    position: int
    at_call: Gate
    words: str
    starts: bool
    answer: int | None
    labeled: bool

    @property
    def span(self) -> range:
        """The positions of the steps that the gate's option would replace, none for a turn without an answer."""
        return range(self.position, self.position if self.answer is None else self.answer + 1)


def decided_steps(gates: Sequence[Gate], found: Sequence[Step]) -> list[Decided]:
    """Return the steps of a run that a gates file's gates decide, in their order.

    Args:
        gates: The gates, in the order of their file, which share its ``user_tools``.
        found: The run's steps.

    Returns:
        The decided steps.
    """
    if not gates:
        return []
    tools = gates[0].user_tools
    decided: list[Decided] = []
    for position, step in enumerate(found):
        messages = list(step.messages)
        words, starts = user_words(messages, tools), starts_turn(messages, tools)
        for index, gate in enumerate(gates):
            if gate.agent != step.agent or not gate.decides(words, starts):
                continue
            at_call = gate.at_call(messages, set(step.offered))
            if len(at_call.options) < 2:
                # A call left with fewer than two options isn't a choice, so the gate doesn't decide it.
                continue
            answer = position if gate.every_call else turn_answer(found, position, gate)
            labeled = (
                answer is not None
                and step.answered_by != DECISION_MODEL_ROW
                and found[answer].answered_by != DECISION_MODEL_ROW
            )
            decided.append(Decided(index, position, at_call, words, starts, answer, labeled))
            break
    return decided


def turn_answer(found: Sequence[Step], start: int, gate: Gate) -> int | None:
    """Return the position of the step that answers the turn that starts at ``found[start]``, of the gate's agent.

    The answer is the first of the agent's steps from it on that is a text answer or a call of a
    ``messages`` tool. A turn that the run ends, or that a new turn or a failed model call cuts off
    before that, has none, as at run time.

    Args:
        found: The run's steps.
        start: The position of the step that starts the turn.
        gate: The gate, whose agent and ``user_tools`` tell the turn's steps and its answer.

    Returns:
        The answer's position, or ``None``.
    """
    tools = gate.user_tools
    for position in range(start, len(found)):
        step = found[position]
        if step.agent != gate.agent:
            continue
        if position > start and (step.after_failure or starts_turn(list(step.messages), tools)):
            return None
        if answers_turn(step.taken, tools):
            return position
    return None
