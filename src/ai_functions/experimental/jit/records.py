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

from __future__ import annotations

import base64
import copy
import json
import logging
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from strands.types.streaming import StreamEvent

from .store import read_json_lines

_log = logging.getLogger(__name__)

_RUN_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
"""The shape of a run's id that a record may give, a plain name that can name a file."""

RUN_STARTED = "run_started"
"""The kind of a record's first line, which says what the run is."""

MODEL_CALL = "model_call"
"""The kind of a line that records one call of an agent's model."""

DECISION = "decision"
"""The kind of a line that records an event of a call at a decision point."""

LABELER = "labeler"
"""The kind of a line that records a call of a gate's labeler."""

REWARD = "reward"
"""The kind of a line that records a reward the driver reported."""

RUN_ENDED = "run_ended"
"""The kind of a record's last line, which says how the run ended."""

KINDS = (RUN_STARTED, MODEL_CALL, DECISION, LABELER, REWARD, RUN_ENDED)
"""Every kind of line a run's record has."""

BYTES_KEY = "__bytes__"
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
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def decode(text: str) -> object:
    """Return the value of a line that ``encode`` wrote, with its bytes read back as bytes.

    Args:
        text: The JSON text.

    Returns:
        The value.

    Raises:
        json.JSONDecodeError: The text isn't JSON.
    """
    return json.loads(text, object_hook=_object_hook)


def _json_default(value: object) -> object:
    """Return what JSON writes for a value it can't hold itself."""
    if isinstance(value, bytes | bytearray):
        return {BYTES_KEY: base64.b64encode(value).decode("ascii")}
    return str(value)


def _object_hook(found: dict[str, Any]) -> object:
    """Return bytes for the object that ``_json_default`` writes for them, and any other object as it is."""
    if len(found) == 1 and isinstance(found.get(BYTES_KEY), str):
        return base64.b64decode(found[BYTES_KEY])
    return found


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
        return {"text": self.text, "tool_calls": [dict(call) for call in self.tool_calls]}


def summarize_stream(events: Sequence[StreamEvent]) -> StreamSummary:
    """Return the reply, the stop reason, and the usage that a model's stream of events gives.

    Args:
        events: The stream's events, as far as it got.

    Returns:
        The summary.
    """
    texts: list[str] = []
    calls: list[dict[str, object]] = []
    inputs: list[list[str]] = []
    stop_reason: str | None = None
    usage: Mapping[str, object] = {}
    for event in events:
        if "contentBlockStart" in event:
            start = event["contentBlockStart"].get("start", {})
            if "toolUse" in start:
                calls.append({"id": start["toolUse"].get("toolUseId"), "name": start["toolUse"].get("name")})
                inputs.append([])
        elif "contentBlockDelta" in event:
            delta = event["contentBlockDelta"].get("delta", {})
            if "text" in delta:
                texts.append(delta["text"])
            elif "toolUse" in delta and inputs:
                inputs[-1].append(str(delta["toolUse"].get("input", "")))
        elif "messageStop" in event:
            stop_reason = event["messageStop"].get("stopReason")
        elif "metadata" in event:
            usage = cast("Mapping[str, object]", event["metadata"].get("usage", {}))
    for call, parts in zip(calls, inputs, strict=True):
        text = "".join(parts)
        try:
            call["input"] = json.loads(text) if text else {}
        except json.JSONDecodeError:
            call["input"] = text
    keys = {
        "input_tokens": "inputTokens",
        "output_tokens": "outputTokens",
        "cache_read_tokens": "cacheReadInputTokens",
        "cache_write_tokens": "cacheWriteInputTokens",
    }
    counted = {name: _count(usage.get(key)) for name, key in keys.items()}
    return StreamSummary("".join(texts) or None, tuple(calls), stop_reason, counted)


def _count(value: object) -> int | None:
    """Return a token count of a stream's usage, or ``None`` when it isn't one."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class RecordWriter:
    """The writer of one run's record, which never lets a failed write fail the run.

    Each line is written whole, under a lock, so that the calls of one run that end at the same time
    never mix their lines. A write that fails is logged once, as a warning, and the run goes on.

    Args:
        path: The record's file, ``state/runs/<run>.jsonl``.
    """

    def __init__(self, path: Path) -> None:
        self.path: Path = path
        self._lock: threading.Lock = threading.Lock()
        self._warned: bool = False

    def write(self, kind: str, **fields: object) -> dict[str, object]:
        """Append one line to the record, with its kind and the time it was written.

        Args:
            kind: One of ``KINDS``.
            fields: What the line records.

        Returns:
            The line's object, as it was written, or as it would have been when the write failed.
        """
        entry: dict[str, object] = {"kind": kind, "at": datetime.now(UTC).isoformat(), **fields}
        with self._lock:
            try:
                line = encode(entry) + "\n"
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as file:
                    file.write(line)
            except (OSError, ValueError, TypeError) as error:
                if not self._warned:
                    self._warned = True
                    _log.warning(
                        "the record %s could not be written, so the run goes on unrecorded (%s)", self.path, error
                    )
        return entry


@dataclass
class _Conversation:
    """One conversation of a run, as far as its calls so far have sent it."""

    number: int
    messages: list[Message] = field(default_factory=list)
    calls: int = 0
    system_prompt: str | None = None
    tool_specs: list[Any] | None = None
    reply_ids: frozenset[object] = frozenset()
    failed: bool = False


class Conversations:
    """The conversations of one run, which tell each model call the messages that are new to it."""

    def __init__(self) -> None:
        self._known: list[_Conversation] = []
        self._lock: threading.Lock = threading.Lock()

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
        with self._lock:
            found = self._continued(messages)
            if found is None:
                found = _Conversation(number=len(self._known) + 1)
                self._known.append(found)
            new = copy.deepcopy(list(messages[len(found.messages) :]))
            found.messages.extend(new)
            found.calls += 1
            found.failed = failed
            fields: dict[str, object] = {"conversation": found.number, "call": found.calls, "messages": new}
            specs = None if tool_specs is None else copy.deepcopy(list(tool_specs))
            if found.calls == 1 or system_prompt != found.system_prompt:
                fields["system_prompt"] = found.system_prompt = system_prompt
            if found.calls == 1 or specs != found.tool_specs:
                fields["tool_specs"] = found.tool_specs = specs
            return fields

    def finished(self, conversation: int, tool_call_ids: Sequence[object], failed: bool) -> None:
        """Note how a call that was placed as it started ended, its reply's tool-use ids and whether it failed.

        A call is placed (``place``) as it starts, so that its number is reserved before another call
        that starts at the same time takes it, and this notes the rest once it ends.

        Args:
            conversation: The call's conversation.
            tool_call_ids: The ids of its reply's tool calls.
            failed: Whether it failed, so that a next call with the same messages is its retry.
        """
        with self._lock:
            known = self._known[conversation - 1]
            known.reply_ids = frozenset(tool_call_ids)
            known.failed = failed

    def replied(self, conversation: int, tool_call_ids: Sequence[object]) -> None:
        """Note the tool-use ids of a conversation's last reply, which tell its next call from another's.

        Args:
            conversation: The conversation's number.
            tool_call_ids: The ids of the reply's tool calls.
        """
        with self._lock:
            self._known[conversation - 1].reply_ids = frozenset(tool_call_ids)

    def _continued(self, messages: Sequence[Message]) -> _Conversation | None:
        """Return the conversation a call with these messages continues, or ``None`` when it continues none."""
        best: _Conversation | None = None
        best_rank: tuple[bool, int] = (False, -1)
        for known in self._known:
            if known.failed and list(messages) == known.messages:
                return known
            size = len(known.messages)
            if not size or size >= len(messages) or list(messages[:size]) != known.messages:
                continue
            rank = (bool(known.reply_ids) and _tool_use_ids(messages[size]) == known.reply_ids, size)
            if rank > best_rank:
                best, best_rank = known, rank
        return best


def _tool_use_ids(message: Message) -> frozenset[object]:
    """Return the tool-use ids of a message's tool calls."""
    content = message.get("content")
    blocks = cast("list[object]", content) if isinstance(content, list) else []
    return frozenset(
        cast("dict[str, Any]", block)["toolUse"].get("toolUseId")
        for block in blocks
        if isinstance(block, dict) and isinstance(cast("dict[str, Any]", block).get("toolUse"), dict)
    )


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
    error: str | None = None
    agent: str = "main"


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
    labeler_calls: tuple[Mapping[str, object], ...] = ()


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
    lines = read_json_lines(path, _object_hook)
    if not lines:
        raise RecordError(f"{path}: the record has no lines")
    head: dict[str, Any] = {}
    calls: list[ModelCall] = []
    decisions: list[Mapping[str, object]] = []
    labeler_calls: list[Mapping[str, object]] = []
    reward: float | None = None
    ended: Mapping[str, object] | None = None
    conversations: dict[int, tuple[list[Message], str | None, tuple[Any, ...] | None]] = {}
    for number, value in lines:
        if not isinstance(value, dict):
            raise RecordError(f"{path}: line {number} isn't a JSON object")
        entry = cast("dict[str, Any]", value)
        kind = entry.get("kind")
        if not head:
            if kind != RUN_STARTED:
                raise RecordError(f"{path}: line {number} isn't a run's start, so the file isn't a run's record")
            head = entry
        elif kind == MODEL_CALL:
            calls.append(_model_call(entry, conversations, f"{path}: line {number}"))
        elif kind == DECISION:
            decisions.append(entry)
        elif kind == LABELER:
            labeler_calls.append(entry)
        elif kind == REWARD:
            reward = cast("float", entry.get("value"))
        elif kind == RUN_ENDED:
            ended = entry
        elif kind != RUN_STARTED:
            raise RecordError(f"{path}: line {number} has the kind {kind!r}, which isn't one of {list(KINDS)}")
    run = str(head.get("run"))
    if not _RUN_ID.fullmatch(run):
        # A run's id names files, such as its transcript's, so one that is a path is refused.
        raise RecordError(f"{path}: the run id {run!r} isn't a plain name, as JIT gives runs, so the record isn't read")
    return RunRecord(
        run=run,
        session=str(head.get("session")),
        task=head.get("task"),
        evaluation=bool(head.get("evaluation")),
        explored=bool(head.get("explored")),
        started_at=str(head.get("at")),
        calls=tuple(calls),
        decisions=tuple(decisions),
        reward=reward,
        ended=ended,
        labeler_calls=tuple(labeler_calls),
    )


def _model_call(
    entry: dict[str, Any],
    conversations: dict[int, tuple[list[Message], str | None, tuple[Any, ...] | None]],
    where: str,
) -> ModelCall:
    """Return the model call a ``model_call`` line records, rebuilding its messages from its conversation's."""
    number = int(entry.get("conversation", 0))
    call = int(entry.get("call", 0))
    if call == 1:
        conversations[number] = ([], None, None)
    elif number not in conversations:
        raise RecordError(f"{where} continues conversation {number}, which no earlier line started")
    messages, system_prompt, tool_specs = conversations[number]
    messages.extend(cast("list[Message]", entry.get("messages") or []))
    if "system_prompt" in entry:
        system_prompt = entry["system_prompt"]
    if "tool_specs" in entry:
        tool_specs = None if entry["tool_specs"] is None else tuple(entry["tool_specs"])
    conversations[number] = (messages, system_prompt, tool_specs)
    return ModelCall(
        conversation=number,
        call=call,
        messages=tuple(messages),
        system_prompt=system_prompt,
        tool_specs=tool_specs,
        reply=cast("Mapping[str, object]", entry.get("reply") or {}),
        answered_by=str(entry.get("answered_by")),
        stop_reason=entry.get("stop_reason"),
        cost=cast("Mapping[str, object]", entry.get("cost") or {}),
        at=str(entry.get("at")),
        error=entry.get("error"),
        agent=str(entry.get("agent") or "main"),
    )


def read_records(folder: Path) -> list[RunRecord]:
    """Read every run's record in a folder, in the order the runs started.

    Args:
        folder: The folder of run records, ``state/runs/``.

    Returns:
        The records, ordered by run id, which starts with the time the run started.

    Raises:
        RecordError: A record can't be read, as ``read_record`` says.
    """
    if not folder.exists():
        return []
    return [read_record(path) for path in sorted(folder.glob("*.jsonl"))]


def first_line(path: Path) -> dict[str, Any] | None:
    """Return a record's first line, its ``run_started`` line, without reading the rest of the file.

    Args:
        path: The record's file.

    Returns:
        The line's object, or ``None`` when the file can't be read or its first line isn't a whole
        ``run_started`` line.
    """
    try:
        with path.open(encoding="utf-8", errors="replace") as file:
            line = file.readline()
    except OSError:
        return None
    if not line.endswith("\n"):
        return None
    try:
        value = decode(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or cast("dict[str, Any]", value).get("kind") != RUN_STARTED:
        return None
    return cast("dict[str, Any]", value)
