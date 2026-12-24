"""The record of each run, written to ``state/runs/<run>.jsonl`` as the run goes, and read back.

A run's record has one JSON object a line, in the order things happened, each with the time it was
written (``at``) and its ``kind``, which is one of these:

- ``run_started``: the run's id, its session and task, whether it is an evaluation run, and whether
  its session is explored, so that the LLM answers every one of its calls;
- ``model_call``: one call of an agent's model, with the messages the call added to its
  conversation, its system prompt and tool specs when they changed, the reply, who gave the reply
  (``llm``, or ``decision_model`` for a reply JIT sent in the LLM's place), and what the call cost;
- ``decision``: an event of a call at a decision point, which is a decision model's answer, or why it
  didn't answer, or the LLM's label;
- ``labeler``: a call of a gate's labeler, with its model, its label, its tokens, and its time;
- ``reward``: a reward the driver reported for the run;
- ``run_ended``: how the run ended, and its totals.

A model call records only the messages that are new since its conversation's last call, which are
the earlier reply as the agent kept it, the tool results, and the user's next words. So a record grows
with the run, not with its square, and ``read_record`` rebuilds each call's whole messages from the
calls before it. A call whose messages don't continue any conversation of the run, such as a
sub-agent's first call, or a call after the agent shortened its conversation, starts a conversation of
its own.

Values that JSON can't hold are written in a form that says so. Bytes, such as an image's, are
written as ``{"__bytes__": <base64>}``, which reads back as bytes, and any other value as its text.
"""

from .store import read_json_lines as read_json_lines
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from strands.types.streaming import StreamEvent as StreamEvent
from typing import Any

RUN_STARTED: str
"""The kind of a record's first line, which says what the run is."""
MODEL_CALL: str
"""The kind of a line that records one call of an agent's model."""
DECISION: str
"""The kind of a line that records an event of a call at a decision point."""
LABELER: str
"""The kind of a line that records a call of a gate's labeler."""
REWARD: str
"""The kind of a line that records a reward the driver reported."""
RUN_ENDED: str
"""The kind of a record's last line, which says how the run ended."""
KINDS: tuple[str, ...]
"""Every kind of line a run's record has."""
BYTES_KEY: str
"""The key of the object that stands for bytes in a record, whose value is the bytes in base64."""
Message = dict[str, Any]
"""A Strands message, with its ``role`` and its ``content`` blocks."""

class RecordError(ValueError):
    """A run's record can't be read, such as a file whose first line isn't a run's start."""

def encode(value: object) -> str:
    """Return a value as one line of JSON, with bytes in base64 and any other value JSON can't hold as its text.

    Args:
        value: The value.

    Returns:
        The JSON text, without a newline.
    """

def decode(text: str) -> object:
    """Return the value of a line that ``encode`` wrote, with its bytes read back as bytes.

    Args:
        text: The JSON text.

    Returns:
        The value.

    Raises:
        json.JSONDecodeError: The text isn't JSON.
    """

@dataclass(frozen=True)
class StreamSummary:
    """What a model's stream of events says, for a run's record.

    Args:
        text: The reply's text, or ``None`` for a reply of tool calls alone.
        tool_calls: Each tool call of the reply, with its ``id``, ``name``, and ``input``, the input as
            the JSON object it was sent as, or as its text when it isn't JSON.
        stop_reason: Why the reply stopped, or ``None`` when the stream didn't say.
        usage: The tokens the call used, as ``input_tokens``, ``output_tokens``, ``cache_read_tokens``,
            and ``cache_write_tokens``, or ``None`` each when the stream didn't say.
    """

    text: str | None
    tool_calls: tuple[Mapping[str, object], ...]
    stop_reason: str | None
    usage: Mapping[str, int | None]
    @property
    def reply(self) -> dict[str, object]:
        """The reply, as a run's record keeps it, with its ``text`` and ``tool_calls``."""

def summarize_stream(events: Sequence[StreamEvent]) -> StreamSummary:
    """Return the reply, the stop reason, and the usage that a model's stream of events gives.

    Args:
        events: The stream's events, as far as it got.

    Returns:
        The summary.
    """

class RecordWriter:
    """The writer of one run's record, which never lets a failed write fail the run.

    Each line is written whole, under a lock, so that the calls of one run that end at the same time
    never mix their lines. A write that fails is logged once, as a warning, and the run goes on.

    Args:
        path: The record's file, ``state/runs/<run>.jsonl``.
    """

    path: Path
    def __init__(self, path: Path) -> None: ...
    def write(self, kind: str, **fields: object) -> dict[str, object]:
        """Append one line to the record, with its kind and the time it was written.

        Args:
            kind: One of ``KINDS``.
            fields: What the line records.

        Returns:
            The line's object, as it was written, or as it would have been when the write failed.
        """

@dataclass
class _Conversation:
    """One conversation of a run, as far as its calls so far have sent it."""

    number: int
    messages: list[Message] = field(default_factory=list)
    calls: int = ...
    system_prompt: str | None = ...
    tool_specs: list[Any] | None = ...
    reply_ids: frozenset[object] = ...
    failed: bool = ...

class Conversations:
    """The conversations of one run, which tell each model call the messages that are new to it."""
    def __init__(self) -> None: ...
    def place(
        self,
        messages: Sequence[Message],
        system_prompt: str | None,
        tool_specs: Sequence[Any] | None,
        failed: bool = False,
    ) -> dict[str, object]:
        """Return the fields of a model call's line that say which conversation it continues, and what it adds.

        A call continues the conversation whose messages so far start its own, and are fewer, since a
        conversation's next call has at least the reply of its last. When two conversations do, as
        when two sub-agents were given the same first message, the one whose last reply's tool-use ids
        are those of the call's next message wins, and otherwise the one with more messages. A call
        whose messages are those of a conversation whose last call failed is that call's retry, as
        when the model was throttled, so it continues that conversation and adds no messages. A call
        that continues none starts a conversation of its own.

        Args:
            messages: The messages the call was sent.
            system_prompt: Its system prompt.
            tool_specs: Its tool specs.
            failed: Whether the call failed, so that a next call with the same messages is its retry.

        Returns:
            The call's ``conversation`` and ``call`` numbers, its new ``messages``, and its
            ``system_prompt`` and ``tool_specs`` when they changed since its conversation's last call,
            or always on a conversation's first call.
        """
    def finished(self, conversation: int, tool_call_ids: Sequence[object], failed: bool) -> None:
        """Note how a call that was placed as it started ended, its reply's tool-use ids and whether it failed.

        A call is placed (``place``) as it starts, so that its number is reserved before another call
        that starts at the same time takes it, and this notes the rest once it ends.

        Args:
            conversation: The call's conversation.
            tool_call_ids: The ids of its reply's tool calls.
            failed: Whether it failed, so that a next call with the same messages is its retry.
        """
    def replied(self, conversation: int, tool_call_ids: Sequence[object]) -> None:
        """Note the tool-use ids of a conversation's last reply, which tell its next call from another's.

        Args:
            conversation: The conversation's number.
            tool_call_ids: The ids of the reply's tool calls.
        """

@dataclass(frozen=True)
class ModelCall:
    """One call of an agent's model, as a run's record rebuilds it.

    Args:
        conversation: The number of the conversation the call belongs to, from 1.
        call: The call's number within its conversation, from 1.
        messages: Every message the call was sent.
        system_prompt: The call's system prompt.
        tool_specs: The call's tool specs, or ``None`` for none.
        reply: The reply, with its ``text`` and ``tool_calls``.
        answered_by: ``llm``, or ``decision_model`` for a reply JIT sent in the LLM's place.
        stop_reason: Why the reply stopped, or ``None`` when the stream didn't say.
        cost: The call's tokens and its latency in milliseconds.
        at: When the call ended, in UTC, as ISO 8601.
        error: Why the call failed, or ``None`` when it didn't.
        agent: The agent whose model made the call, as its ``JITModel`` names it, ``main`` for a
            record that doesn't say.
    """

    conversation: int
    call: int
    messages: tuple[Message, ...]
    system_prompt: str | None
    tool_specs: tuple[Any, ...] | None
    reply: Mapping[str, object]
    answered_by: str
    stop_reason: str | None
    cost: Mapping[str, object]
    at: str
    error: str | None = ...
    agent: str = ...

@dataclass(frozen=True)
class RunRecord:
    """A run's record, as ``read_record`` reads it back.

    Args:
        run: The run's id.
        session: The run's session.
        task: The run's task, as the driver gave it.
        evaluation: Whether the run is an evaluation run.
        explored: Whether the run's session is explored, so that the LLM answered every one of its calls.
        started_at: When the run started, in UTC, as ISO 8601.
        calls: The run's model calls, in the order they ended.
        decisions: The run's ``decision`` lines, in order.
        labeler_calls: The run's ``labeler`` lines, in order.
        reward: The last reward the driver reported, or ``None`` for none.
        ended: The run's ``run_ended`` line, or ``None`` for a run that hasn't ended, or whose process
            ended before it did.
    """

    run: str
    session: str
    task: object
    evaluation: bool
    explored: bool
    started_at: str
    calls: tuple[ModelCall, ...]
    decisions: tuple[Mapping[str, object], ...]
    reward: float | None
    ended: Mapping[str, object] | None
    labeler_calls: tuple[Mapping[str, object], ...] = ...

def read_record(path: Path) -> RunRecord:
    """Read a run's record back, with each model call's whole messages rebuilt.

    A last line that a crash cut off, or that the run is still writing, is skipped, as is a line
    before it that a crash cut off, with a warning.

    Args:
        path: The record's file.

    Returns:
        The record.

    Raises:
        RecordError: The file has no lines, its first line isn't a ``run_started`` line or gives a
            run id that isn't a plain name, or a line isn't an object, has a kind that isn't one of
            ``KINDS``, or continues a conversation that no earlier line started.
    """

def read_records(folder: Path) -> list[RunRecord]:
    """Read every run's record in a folder, in the order the runs started.

    Args:
        folder: The folder of run records, ``state/runs/``.

    Returns:
        The records, ordered by run id, which starts with the time the run started.

    Raises:
        RecordError: A record can't be read, as ``read_record`` says.
    """

def first_line(path: Path) -> dict[str, Any] | None:
    """Return a record's first line, its ``run_started`` line, without reading the rest of the file.

    Args:
        path: The record's file.

    Returns:
        The line's object, or ``None`` when the file can't be read or its first line isn't a whole
        ``run_started`` line.
    """
