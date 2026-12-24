"""How a new gates file differs from the applied one, and the rules every new gates file must keep.

``gate_changes`` compares each gate of a new gates file with the applied file's gate of its name, by
the fingerprints of their questions, as ``gate_question`` builds them, so that a change to a gate's
question is exactly a change to what its decision model was trained on.

Each of these rules gives one line for each reason a gates file breaks it:

- ``moved_live_gates``: a gate with a live version may not change its ``calls``, ``agent``, or
  ``state`` under its own name, or the lists of ``user_tools`` that tell what it reads, since its
  fingerprint would stay, and its version would answer inputs it was never trained or checked on. A
  gate moves by getting a new name.
- ``decision_points_changes``: in the decision points file, a proposal may add an entry for a new
  gate and change an entry's ``question``, and nothing else, since the other settings, such as a
  threshold or a recipe's acceptance, are the person's.
- ``run_data``: no fixed message or fixed call input may hold an id-like value found in the
  tool results or user messages of a recorded run, since a fixed text goes to every user whose step
  it is. Runs share users, so a value found in several runs is still a user's. Only values in what
  the agent is always given, its system prompt and its tools' specs, as the runs recorded them, and
  the values of ``config.yaml``'s ``allowed_fixed_values``, are exempt.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from .. import _yaml
from ..config import ConfigError
from ..records import RunRecord
from .file import Gate, LoadedGate

UNCHANGED = "unchanged"
"""A gate whose question, fixed actions, and place are those of the applied file."""

CHANGED = "changed"
"""A gate whose question changed, so that a version trained on the applied one no longer answers it."""

FIXED = "fixed"
"""A gate whose question stays, but some of whose options' fixed messages or call inputs changed."""

MOVED = "moved"
"""A gate whose question stays, but whose ``calls``, ``agent``, ``state``, or ``user_tools`` changed what it reads."""

REMOVED = "removed"
"""A gate of the applied file that the new one doesn't have."""

ADDED = "added"
"""A gate of the new file that the applied one doesn't have."""

PLACE_KEYS = ("calls", "agent", "state")
"""The settings that place a gate, which calls it decides and what it reads, beside the lists of ``user_tools``."""

ID_LIKE = re.compile(r"[\w.%+@-]*\d{4,}[\w.%+@-]*|[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")
"""An id-like value, a word with a run of four or more digits (an id, a phone number, an amount), or an email."""

REDACTED = "<redacted>"
"""What ``redact_run_data`` puts in place of a run's value."""


@dataclass(frozen=True)
class GateChange:
    """How one gate of a new gates file differs from the applied one.

    Args:
        name: The gate's name.
        kinds: What changed, one or more of ``CHANGED``, ``FIXED``, and ``MOVED``, or only
            ``UNCHANGED``, ``REMOVED``, or ``ADDED``.
        live: The gate's live version, or ``None``.
        moved: For a ``MOVED`` gate, which of ``PLACE_KEYS`` changed, and which of ``user_tools``'s
            lists changed what the gate reads or labels (see ``gate_moves``).
        fixed: For a ``FIXED`` gate, the ids of the options whose fixed message or call input changed.
    """

    name: str
    kinds: tuple[str, ...]
    live: str | None = None
    moved: tuple[str, ...] = ()
    fixed: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunText:
    """What the recorded runs' users and tools said, and what their agents are always given, as one text each.

    Args:
        seen: Each run's user messages and tool results, one text a run.
        given: The runs' system prompts and tool specs.
        recorded: Whether any run recorded a system prompt or tool specs, so that ``given`` can tell
            apart the values the agent is always given.
    """

    seen: tuple[str, ...]
    given: str
    recorded: bool


def gate_changes(
    current: Sequence[LoadedGate], revised: Sequence[LoadedGate], live: Mapping[str, str | None]
) -> list[GateChange]:
    """Compare each gate of a new gates file with the applied file's gate of its name.

    Args:
        current: The applied file's gates, as ``gates_file`` loads them.
        revised: The new file's gates, loaded the same way.
        live: Each gate's live version, by its name, or ``None``.

    Returns:
        One change per gate of either file, the new file's gates first, in its order, then those it
        removed.
    """
    before = {loaded.gate.name: loaded for loaded in current}
    found: list[GateChange] = []
    for loaded in revised:
        name = loaded.gate.name
        old = before.get(name)
        if old is None:
            found.append(GateChange(name, (ADDED,), live.get(name)))
            continue
        kinds: list[str] = []
        if old.question.fingerprint != loaded.question.fingerprint:
            kinds.append(CHANGED)
        fixed = _fixed_changes(old.gate, loaded.gate)
        if fixed:
            kinds.append(FIXED)
        moved = gate_moves(old.gate, loaded.gate)
        if moved:
            kinds.append(MOVED)
        found.append(GateChange(name, tuple(kinds) or (UNCHANGED,), live.get(name), moved, fixed))
    kept = {loaded.gate.name for loaded in revised}
    found += [GateChange(name, (REMOVED,), live.get(name)) for name in before if name not in kept]
    return found


def gate_moves(old: Gate, new: Gate) -> tuple[str, ...]:
    """Return what moved a gate from where it was, the ``PLACE_KEYS`` and the lists of ``user_tools`` that changed.

    A change to ``user_tools.replies`` changes the user's words, which a gate of turns matches and
    starts its turns at, and a gate with ``state: last_user_message`` reads. A change to
    ``user_tools.messages`` changes a turn's answer, which labels a gate of turns. A gate of every
    call that reads every message reads and is labeled the same either way, though its labeler then
    reads the user's real words.

    Args:
        old: The gate where it was.
        new: The gate where it is now.

    Returns:
        The names of what moved it, in the order of ``PLACE_KEYS``, then ``user_tools.replies`` and
        ``user_tools.messages``, or none when it is where it was.
    """
    moved = [key for key in PLACE_KEYS if _place(old, key) != _place(new, key)]
    turns = not new.every_call
    if old.user_tools.replies != new.user_tools.replies and (turns or new.state == "last_user_message"):
        moved.append("user_tools.replies")
    if old.user_tools.messages != new.user_tools.messages and turns:
        moved.append("user_tools.messages")
    return tuple(moved)


def _place(gate: Gate, key: str) -> object:
    """Return one of ``PLACE_KEYS`` of a gate, as a value that compares equal exactly when the setting is the same."""
    if key == "calls":
        return (gate.every_call, gate.user_message.pattern if gate.user_message is not None else None)
    return gate.agent if key == "agent" else gate.state


def _fixed_changes(old: Gate, new: Gate) -> tuple[str, ...]:
    """Return the ids of the options both gates have whose fixed message or call input differs."""
    before = {option.id: option for option in old.options}
    return tuple(
        option.id
        for option in new.options
        if option.id in before
        and (option.reply, option.tool_call) != (before[option.id].reply, before[option.id].tool_call)
    )


def moved_live_gates(changes: Iterable[GateChange]) -> list[str]:
    """Return a reason for each gate with a live version that moved under its own name.

    Args:
        changes: What ``gate_changes`` returned.

    Returns:
        The reasons, one line each, or none.
    """
    return [
        moved_reason(change.name, change.moved, change.live)
        for change in changes
        if MOVED in change.kinds and change.live is not None
    ]


def moved_reason(name: str, moved: Sequence[str], version: str) -> str:
    """Return the reason that a gate with a live version may not move under its own name.

    Args:
        name: The gate's name.
        moved: What moved it, as ``gate_moves`` gives it.
        version: Its live version.

    Returns:
        The reason, one line.
    """
    return (
        f"the gate {name} moved under its own name ({', '.join(moved)} changed) while {version} is live, so "
        f"{version} would answer calls it was never trained on; give the moved gate a new name, so that it trains "
        "from the start, or move it back"
    )


def decision_points_changes(current: str, revised: str, gates: Iterable[str], name: str) -> list[str]:
    """Return a reason for each change to a decision points file other than a new gate's entry or a question.

    A proposal may add an entry for a gate the current file has no entry for, holding only its
    ``question``, may change an entry's ``question``, and may remove the entry of a gate the
    proposal no longer has. Every other setting stays as the current file has it.

    Args:
        current: The current decision points file's text.
        revised: The proposal's.
        gates: The names of the proposal's gates.
        name: The file's name, for the reasons.

    Returns:
        The reasons, one line each, or none.
    """
    try:
        old = _mapping(_yaml.load(current, name))
        new = _mapping(_yaml.load(revised, name))
    except ConfigError as error:
        return [str(error)]
    reasons: list[str] = []
    for key in sorted({*old, *new} - {"points"}):
        if old.get(key) != new.get(key):
            reasons.append(f"{name}: {key} changed; only a gate's question may change")
    old_points, new_points = _mapping(old.get("points")), _mapping(new.get("points"))
    kept = set(gates)
    for point in sorted({*old_points, *new_points}):
        if point not in new_points:
            if point in kept:
                reasons.append(f"{name}: the entry of the gate {point} was removed, though the gate stays")
            continue
        entry = _mapping(new_points[point])
        before = _mapping(old_points.get(point))
        for setting in sorted({*before, *entry} - {"question"}):
            if before.get(setting) != entry.get(setting):
                where = "added" if point not in old_points else "changed"
                reasons.append(f"{name}: points.{point}.{setting} {where}; only a gate's question may change")
    return reasons


def _mapping(value: object) -> dict[str, object]:
    """Return a YAML mapping, or an empty one for anything else, such as an empty file."""
    if isinstance(value, Mapping):
        return {str(key): item for key, item in cast("Mapping[object, object]", value).items()}
    return {}


def run_text(records: Iterable[RunRecord]) -> RunText:
    """Gather what the recorded runs' users and tools said, and what their agents are always given.

    Args:
        records: The run records.

    Returns:
        Their text, for ``run_data`` and ``redact_run_data``.
    """
    seen: list[str] = []
    given: list[str] = []
    for record in records:
        parts: list[str] = []
        # A conversation's last call was sent every message of its earlier calls.
        last = {call.conversation: call for call in record.calls}
        for call in last.values():
            parts += _user_and_tool_text(call.messages)
        seen.append("\n".join(parts))
        for call in record.calls:
            if call.system_prompt:
                given.append(call.system_prompt)
            if call.tool_specs:
                given.append(json.dumps(list(call.tool_specs), ensure_ascii=False, default=str))
    return RunText(tuple(seen), "\n".join(given), bool(given))


def _user_and_tool_text(messages: Sequence[Mapping[str, object]]) -> list[str]:
    """Return the texts and tool results of a call's user messages, which hold what its user and tools said."""
    parts: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        for block in cast("Sequence[object]", message.get("content") or []):
            if not isinstance(block, Mapping):
                continue
            found = cast("Mapping[str, object]", block)
            if "text" in found:
                parts.append(str(found["text"]))
            result = found.get("toolResult")
            if isinstance(result, Mapping):
                parts.append(json.dumps(result, ensure_ascii=False, default=str))
    return parts


def run_data(gates: Iterable[Gate], runs: RunText, allowed: Iterable[str] = ()) -> list[str]:
    """Return a reason for each id-like value of a fixed text that some run's tool results or user messages hold.

    Args:
        gates: The new file's gates.
        runs: The recorded runs' text, as ``run_text`` gathers it.
        allowed: Values a fixed text may hold, as ``config.yaml``'s ``allowed_fixed_values`` gives them.

    Returns:
        The reasons, one line each, or none.
    """
    exempt = set(allowed)
    reasons: list[str] = []
    for gate in gates:
        patterns = _expand_patterns(gate)
        for option in gate.options:
            values: set[str] = set()
            for text in _fixed_texts(option.reply, option.tool_call.input if option.tool_call else None):
                values.update(match.group().strip(".-") for match in ID_LIKE.finditer(text))
                values.update(match.group() for pattern in patterns for match in pattern.finditer(text))
            for value in sorted(values):
                if not value or value in exempt or value in runs.given:
                    continue
                count = sum(1 for text in runs.seen if value in text)
                if count:
                    prompt = (
                        "the runs recorded the agent's system prompt and tools, which don't hold it"
                        if runs.recorded
                        else "the runs didn't record the agent's system prompt and tools, so a value from them "
                        "can't be told apart"
                    )
                    reasons.append(
                        f"a run's data in fixed text: the option {option.id} of the gate {gate.name} holds {value!r}, "
                        f"which the tool results or user messages of {count} recorded runs hold ({prompt}); a value "
                        "every user may see goes in allowed_fixed_values"
                    )
    return reasons


def redact_run_data(text: str, runs: RunText, allowed: Iterable[str] = (), gates: Iterable[Gate] = ()) -> str:
    """Replace each id-like value of a text that some run's tool results or user messages hold, as fixed text may not.

    A value is id-like as in ``run_data``, a word with four or more digits, an email, or a match
    of one of the gates' ``expand`` patterns.

    Args:
        text: The text, such as the notes that the agent placing gates wrote while reading runs.
        runs: The recorded runs' text, as ``run_text`` gathers it.
        allowed: Values the text may hold, as ``config.yaml``'s ``allowed_fixed_values`` gives them.
        gates: The gates whose ``expand`` patterns find more values, such as the applied file's and a try's.

    Returns:
        The text, with each such value replaced by ``REDACTED``.
    """
    exempt = set(allowed)

    def replace(match: re.Match[str]) -> str:
        value = match.group().strip(".-")
        if not value or value in exempt or value in runs.given or not any(value in found for found in runs.seen):
            return match.group()
        return match.group().replace(value, REDACTED)

    text = ID_LIKE.sub(replace, text)
    for pattern in {pattern.pattern: pattern for gate in gates for pattern in _expand_patterns(gate)}.values():
        text = pattern.sub(replace, text)
    return text


def _fixed_texts(*values: object) -> list[str]:
    """Return every string in a fixed message and a fixed call's input, however deep."""
    found: list[str] = []
    for value in values:
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, Mapping):
            found += _fixed_texts(*cast("Mapping[object, object]", value).values())
        elif isinstance(value, list | tuple):
            found += _fixed_texts(*cast("Sequence[object]", value))
    return found


def _expand_patterns(gate: Gate) -> list[re.Pattern[str]]:
    """Return the patterns with which the gate's options that expand find their arguments."""
    return [
        argument.pattern
        for option in gate.options
        if option.expand is not None
        for argument in option.expand.arguments
        if argument.pattern is not None
    ]
