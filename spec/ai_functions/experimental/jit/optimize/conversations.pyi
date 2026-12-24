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

from ..decision.data import DECISION_MODEL_ROW as DECISION_MODEL_ROW
from ..gates.file import Gate as Gate
from ..gates.labels import Step as Taken
from ..gates.state import rendered as rendered
from ..gates.user_tools import answers_turn as answers_turn, starts_turn as starts_turn, user_words as user_words
from ..records import ModelCall as ModelCall, RunRecord as RunRecord
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    after_failure: bool = ...

def steps(record: RunRecord) -> list[Step]:
    """Return a run's model calls that took a step, in order, each as the gates see it.

    A call that failed took no step, and the call after it is marked ``after_failure``.

    Args:
        record: The run's record.

    Returns:
        The steps.
    """

def known_tools(record: RunRecord) -> set[str]:
    """Return every tool a run's agents were offered, by their calls' tool specs, or that their steps called.

    Args:
        record: The run's record.

    Returns:
        The tools' names.
    """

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

def reply_message(call: ModelCall) -> dict[str, object]:
    """Return a model call's reply as the assistant message it adds to its conversation.

    Args:
        call: The model call.

    Returns:
        The message, with the reply's text and each of its tool calls.
    """

def write_transcripts(records: Sequence[RunRecord], folder: Path) -> list[Path]:
    """Write each run's transcript to ``<folder>/<run>.txt``, passing over a run with none.

    Args:
        records: The runs' records.
        folder: The folder, made when needed.

    Returns:
        The files written, in the runs' order.
    """

def taken_of(call: ModelCall) -> Taken:
    """Return the step a model call took, its first tool call, as its name and arguments, or else its text.

    Args:
        call: The model call.

    Returns:
        The step.
    """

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

def decided_steps(gates: Sequence[Gate], found: Sequence[Step]) -> list[Decided]:
    """Return the steps of a run that a gates file's gates decide, in their order.

    Args:
        gates: The gates, in the order of their file, which share its ``user_tools``.
        found: The run's steps.

    Returns:
        The decided steps.
    """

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
