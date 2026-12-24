"""The review commands of a JIT folder, which make it, check and apply its gates file, and review proposals.

``check`` runs the rules of ``gates.revise`` on the folder's gates file and applies it, so that runs
use it. Every new gates file goes through it, whether a person edited it by hand or a command wrote
it, and the runner checks a new one at its next tick. A check compares the file with the applied
one, and holds each gate that breaks a rule:

- a gate with a live version that moved under its own name, since its version would then answer
  calls it was never trained on. A version answers only at the place it went live at, which the
  applied file keeps as the gate's anchor, the hash of the gates file that placed it, so that a gate
  moved away and back is found where it was, and one moved twice is still held;
- a gate whose fixed message or call input holds an id-like value that the user messages or tool
  results of one of the ``CHECKED_RUNS`` newest runs hold, evaluation runs included, unless
  ``config.yaml``'s ``allowed_fixed_values`` allows it.

Runs leave a held gate out, as if the file didn't have it, so that it writes no label rows that mix
two kinds of input under one fingerprint, and sends no fixed text. The runner doesn't compile it. A
hold ends at the first check that finds the gate fixed, and keeps the gate's version as it is.

A gates file that isn't valid, such as one an editor is still saving, isn't applied, and runs leave
every gate to the LLM until a valid one is checked.

The other commands each take the JIT folder first. ``diff``, ``approve``, and ``reject`` review a
proposal. ``approve`` refuses a proposal that breaks a rule, since it is an agent's work, or that
was made before the gates file or the decision points file changed, unless forced, and it applies a
proposal's files before it settles the proposal. ``rollback`` makes a kept gates file the gates file
again, holding a gate that breaks a rule as a hand edit does, since a person chose the file.
``serve`` makes a version live on a server that a person started, as a manual backend needs.
``stop`` takes a live version down, and ``resume`` serves it again with every option in shadow.
``status`` and ``history`` show where things stand and the log. ``jit init`` is in the ``init``
module.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import shlex
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import yaml
from rich.console import Console
from rich.text import Text

from ._style import Styled, outcome, render
from .config import Config, ConfigError, load_config
from .decision.jobs import Recipe
from .decision.loop import MAX_JOB_FAILURES, MAX_SERVE_FAILURES, failed_in_a_row, newest_to_serve
from .decision.registry import ACCEPTED, RETIRED, Registry, RegistryError
from .decision.registry import STOPPED as STOPPED_STAGE
from .decision.serving import ServingError, load_serving, stop_serving, use_server
from .decision_points import load_decision_points
from .gates.file import Gate, GatesFile, LoadedGate, gate_question, gates_file, load_gates, parse_gates
from .gates.revise import (
    ADDED,
    CHANGED,
    FIXED,
    MOVED,
    REMOVED,
    UNCHANGED,
    GateChange,
    decision_points_changes,
    gate_changes,
    gate_moves,
    moved_reason,
    run_data,
    run_text,
)
from .init import Backend, InitError, init, kind_name
from .quality import STOPPED, option_names, read_states, starting_states, write_states
from .records import RecordError, RunRecord, read_record
from .store import APPROVED, REJECTED, AppliedGates, Proposal, Store, StoreError, gates_hash, write_atomically

_log = logging.getLogger(__name__)

CHECKED_RUNS = 500
"""How many of the newest runs a check reads for values of fixed text, so that checks stay quick as runs pile up."""

GATES_APPLIED = "gates_applied"
"""The log entry of a gates file that a check applied."""


@dataclass(frozen=True)
class GatesCheck:
    """What one check of a JIT folder's gates file found, and whether it applied the file.

    Args:
        hash: The checked file's hash, or ``None`` when the folder has no gates file, or it can't be read.
        previous: The hash of the gates file applied before, or ``None`` for none.
        changes: How each gate differs from the gates file applied before.
        held: The reasons each held gate is held, by its name.
        runs: How many run records the check read for values of fixed text.
        unreadable: How many of those run records couldn't be read, and were passed over.
        error: Why the file wasn't applied, or ``None`` when it was, or there is none.
        gates: The gates file the check applied, or ``None``.
        answered: The gates whose question in the checked file a live version answers.
    """

    hash: str | None = None
    previous: str | None = None
    changes: tuple[GateChange, ...] = ()
    held: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])
    runs: int = 0
    unreadable: int = 0
    error: str | None = None
    gates: GatesFile | None = None
    answered: frozenset[str] = frozenset()

    @property
    def applied(self) -> bool:
        """Whether the check applied the gates file, so that runs that start from now on use it."""
        return self.gates is not None

    def lines(self) -> list[str]:
        """Return what the check found, as the terminal shows it, one line for each gate.

        Returns:
            The lines.
        """
        if self.error is not None:
            name = "the gates file" if self.hash is None else f"the gates file {self.hash}"
            return [
                f"{name} isn't applied, since it isn't valid ({self.error}), so runs leave every gate to the LLM "
                "until a valid one is checked"
            ]
        if self.hash is None:
            return ["the folder has no gates file yet, so there is nothing to check"]
        against = "no earlier gates file" if self.previous is None else self.previous
        if self.previous == self.hash:
            against = "itself, applied already"
        runs = f"the {self.runs} newest runs" if self.runs != 1 else "the 1 newest run"
        if self.unreadable:
            runs += f" ({self.unreadable} of them couldn't be read)"
        lines = [f"gates file {self.hash} applied, checked against {against} and {runs}:"]
        lines += _change_lines(self.changes, self.held, self.answered)
        lines.append("runs that start from now on use it")
        return lines


def _change_lines(
    changes: Sequence[GateChange], held: Mapping[str, Sequence[str]], answered: frozenset[str]
) -> list[str]:
    """Return one line for each gate's change, and the reasons each held gate is held."""
    lines: list[str] = []
    width = max((len(change.name) for change in changes), default=0)
    for change in changes:
        reasons = held.get(change.name)
        if reasons:
            lines.append(f"  {change.name:<{width}}  held, so runs leave it out and it doesn't compile:")
            lines += [f"    - {reason}" for reason in reasons]
        else:
            lines.append(f"  {change.name:<{width}}  {_described(change, change.name in answered)}")
    return lines


def check(folder: str | Path, config: Config | None = None) -> GatesCheck:
    """Run the rules on a JIT folder's gates file, and apply it, holding each gate that breaks one.

    The check holds the folder's gates lock, so that no other check or command writes the gates file
    meanwhile, and logs each file it applies.

    Args:
        folder: The JIT folder.
        config: The folder's settings, or ``None`` to read them from its ``config.yaml``.

    Returns:
        What the check found. A folder without a gates file has nothing to check, and a gates file
        that isn't valid isn't applied.

    Raises:
        ConfigError: ``config.yaml`` can't be read.
        StoreError: The applied gates file's record can't be read.
    """
    root = Path(folder)
    store = Store(root)
    with store.gates_lock():
        return _check(store, config or load_config(root))


def _check(store: Store, settings: Config) -> GatesCheck:
    """Check and apply a folder's gates file, as ``check`` does, while the caller holds the gates lock."""
    root = store.folder
    try:
        new = load_gates(root, settings)
    except ConfigError as error:
        return GatesCheck(hash=_hash_of(root / settings.gates), error=str(error))
    if new is None:
        return GatesCheck()
    found = _evaluate(store, settings, new)
    questions = {loaded.gate.name: loaded.question.fingerprint for loaded in new.gates}
    store.apply_gates(new.text, found.held, found.anchors, questions)
    try:
        store.log(
            GATES_APPLIED,
            gates=new.hash,
            previous=found.previous,
            held={name: list(reasons) for name, reasons in found.held.items()},
            runs=found.runs,
        )
    except OSError as error:
        _log.warning("the log of %s could not be written (%s)", root, error)
    return found.check


@dataclass(frozen=True)
class _Evaluation:
    """What the rules found of a gates file, before it is applied, with the anchors to apply it with."""

    check: GatesCheck
    anchors: dict[str, tuple[str, str]]

    @property
    def held(self) -> Mapping[str, tuple[str, ...]]:
        return self.check.held

    @property
    def previous(self) -> str | None:
        return self.check.previous

    @property
    def runs(self) -> int:
        return self.check.runs


def _evaluate(store: Store, settings: Config, new: GatesFile) -> _Evaluation:
    """Compare a gates file with the applied one and run the rules on it, without applying it."""
    previous = store.applied()
    current = () if previous is None else _kept_gates(store, previous.hash, store.folder, settings)
    live = _live_versions(store, [loaded.gate.name for loaded in (*new.gates, *current)])
    changes = gate_changes(current, new.gates, _answering(live, current, new.gates))
    if previous is not None:
        changes = [_with_question_change(change, previous.questions, new) for change in changes]
    held: dict[str, list[str]] = {}
    anchors = _anchors(store, previous, new, live, held)
    records, unreadable = _newest_records(store.runs_dir, CHECKED_RUNS)
    text = run_text(records)
    for loaded in new.gates:
        for reason in run_data([loaded.gate], text, settings.allowed_fixed_values):
            held.setdefault(loaded.gate.name, []).append(reason)
    answered = frozenset(
        loaded.gate.name
        for loaded in new.gates
        if loaded.gate.name in live and live[loaded.gate.name][1] == loaded.question.fingerprint
    )
    found = GatesCheck(
        hash=new.hash,
        previous=None if previous is None else previous.hash,
        changes=tuple(changes),
        held={name: tuple(reasons) for name, reasons in held.items()},
        runs=len(records),
        unreadable=unreadable,
        gates=new,
        answered=answered,
    )
    return _Evaluation(found, anchors)


def _with_question_change(change: GateChange, before: Mapping[str, str], new: GatesFile) -> GateChange:
    """Return a gate's change, marked ``CHANGED`` when its question differs from the one it had when last applied.

    The applied gates file is loaded with the folder's decision points file as it is now, so a
    question changed there alone looks the same in both files, but for the fingerprint the applied
    record kept.
    """
    fingerprint = next((loaded.question.fingerprint for loaded in new.gates if loaded.gate.name == change.name), None)
    old = before.get(change.name)
    if fingerprint is None or old is None or old == fingerprint or CHANGED in change.kinds:
        return change
    kinds = (CHANGED, *(kind for kind in change.kinds if kind != UNCHANGED))
    return replace(change, kinds=kinds)


def _hash_of(path: Path) -> str | None:
    """Return the hash of a file's text, or ``None`` when it can't be read."""
    try:
        return gates_hash(path.read_text(encoding="utf-8"))
    except OSError:
        return None


def _kept_gates(store: Store, found: str, folder: Path, config: Config) -> tuple[LoadedGate, ...]:
    """Return the gates of a kept gates file, with the questions the folder gives them now where it can.

    A gate that ``decision_points.yaml`` no longer has an entry for gets a question without text, so
    that it shows as changed, and a kept file that can't be read at all gives no gates.
    """
    try:
        text = store.gates_text(found)
    except StoreError:
        return ()
    try:
        return gates_file(folder, text, config).gates
    except ConfigError:
        pass
    try:
        gates = parse_gates(text, config.gates)
    except ConfigError:
        return ()
    return tuple(LoadedGate(gate, gate_question(gate), config.live) for gate in gates)


def _live_versions(store: Store, names: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Return each gate's live version, its id and the fingerprint it was trained on, by the gate's name."""
    found: dict[str, tuple[str, str]] = {}
    for name in dict.fromkeys(names):
        version = Registry.load(store.models_dir, name).active_version()
        if version is not None:
            found[name] = (version.id, version.fingerprint)
    return found


def _answering(
    live: Mapping[str, tuple[str, str]], current: Sequence[LoadedGate], new: Sequence[LoadedGate]
) -> dict[str, str | None]:
    """Return each gate's live version that answers its question in either file, or a removed gate's live version."""
    before = {loaded.gate.name: loaded.question.fingerprint for loaded in current}
    after = {loaded.gate.name: loaded.question.fingerprint for loaded in new}
    return {
        name: version if name not in after or fingerprint in (before.get(name), after[name]) else None
        for name, (version, fingerprint) in live.items()
    }


def _anchors(
    store: Store,
    previous: AppliedGates | None,
    new: GatesFile,
    live: Mapping[str, tuple[str, str]],
    held: dict[str, list[str]],
) -> dict[str, tuple[str, str]]:
    """Return each live gate's anchor, and hold each gate that moved from it while its version would answer.

    A gate's anchor is its live version and the hash of the gates file whose place of the gate the
    version answers at. It carries over from the applied file while the same version is live, and is
    otherwise the applied file, under which the version went live.
    """
    before = {} if previous is None else previous.anchors
    anchors: dict[str, tuple[str, str]] = {}
    for loaded in new.gates:
        name = loaded.gate.name
        if name not in live:
            continue
        version, fingerprint = live[name]
        kept = before.get(name)
        if kept is not None and kept[0] == version:
            anchor = kept[1]
        else:
            anchor = new.hash if previous is None else previous.hash
        anchors[name] = (version, anchor)
        if fingerprint != loaded.question.fingerprint:
            continue
        placed = _gate_in(store, anchor, name)
        moved = () if placed is None else gate_moves(placed, loaded.gate)
        if moved:
            held.setdefault(name, []).append(moved_reason(name, moved, version))
    return anchors


def _gate_in(store: Store, found: str, name: str) -> Gate | None:
    """Return the gate of a name in a kept gates file, or ``None`` when the file can't be read or hasn't it."""
    try:
        gates = parse_gates(store.gates_text(found), "the kept gates file")
    except (StoreError, ConfigError):
        return None
    return next((gate for gate in gates if gate.name == name), None)


def _newest_records(folder: Path, count: int) -> tuple[list[RunRecord], int]:
    """Return the records of the ``count`` newest runs, and how many of them couldn't be read.

    A run's id starts with the time it started, so the newest runs are the last ones by their ids.
    """
    if not folder.is_dir():
        return [], 0
    records: list[RunRecord] = []
    unreadable = 0
    for path in sorted(folder.glob("*.jsonl"))[-count:]:
        try:
            records.append(read_record(path))
        except (RecordError, OSError) as error:
            _log.warning("the run record %s couldn't be read, so the check passes over it (%s)", path, error)
            unreadable += 1
    return records, unreadable


def _described(change: GateChange, answered: bool) -> str:
    """Return what changed of a gate that isn't held, and what its live version does now, which ``answered`` tells."""
    live = change.live
    if ADDED in change.kinds:
        return "added" + (f", and {live} answers it" if live else ", so it collects labels")
    if REMOVED in change.kinds:
        return "removed" + (f", so {live} answers no more" if live else "")
    parts: list[str] = []
    if CHANGED in change.kinds:
        parts.append("its question changed, so its labels start over")
    if FIXED in change.kinds:
        parts.append(f"fixed text changed ({', '.join(change.fixed)})")
    if MOVED in change.kinds:
        parts.append(f"moved ({', '.join(change.moved)} changed)")
    text = ", ".join(parts) or "unchanged"
    if live and CHANGED in change.kinds:
        return f"{text}, and {live} answers it" if answered else f"{text}, and {live} no longer answers it"
    return f"{text}, and {live} keeps answering" if live else text


class ReviewError(RuntimeError):
    """A review command can't do what it was asked, such as approving a proposal that breaks a rule."""


ROLLED_BACK = "rolled_back"
"""The log entry of a rollback of the gates file."""

SERVED = "served"
"""The log entry of a version that ``jit serve`` made live."""

RESUMED = "resumed"
"""The log entry of a decision point that ``jit resume`` let serve again."""


def diff(folder: str | Path, proposal_id: str) -> list[str]:
    """Return what a proposal would change, for a person to review before approving or rejecting it.

    The lines are the proposal's notes, a unified diff of each of its files against the folder's,
    each gate's change against the applied gates file, any rule the proposal breaks, and the
    commands that approve and reject it.

    Args:
        folder: The JIT folder.
        proposal_id: The proposal's id.

    Returns:
        The lines.

    Raises:
        StoreError: No proposal has the id.
    """
    root = Path(folder)
    store = Store(root)
    settings = load_config(root)
    proposal = store.proposal(proposal_id)
    lines = [f"proposal {proposal.id}, {proposal.status}, made {proposal.created_at}"]
    if proposal.notes.strip():
        lines += ["", *proposal.notes.rstrip().splitlines()]
    for name, text in sorted(proposal.files.items()):
        path = root / name
        now = path.read_text(encoding="utf-8") if path.exists() else ""
        lines += [
            "",
            *difflib.unified_diff(
                now.splitlines(), text.splitlines(), f"{name} (now)", f"{name} (proposed)", lineterm=""
            ),
        ]
    try:
        gates = _proposal_gates(root, settings, proposal.files)
    except ConfigError as error:
        lines += ["", f"its files aren't valid ({error})"]
        gates = None
    if gates is not None:
        found = _evaluate(store, settings, gates).check
        lines += [
            "",
            "its gates, against the applied gates file:",
            *_change_lines(found.changes, found.held, found.answered),
        ]
    reasons = _proposal_reasons(store, settings, proposal)
    stale = proposal.stale(root)
    if stale:
        reasons.insert(0, f"it was made before {', '.join(stale)} changed, so approving it may undo that change")
    if reasons:
        lines += ["", "it can't be approved as it is:", *[f"  - {reason}" for reason in reasons]]
    lines += [
        "",
        f"python -m ai_functions.experimental.jit approve {shlex.quote(str(root))} {proposal.id}",
        f"python -m ai_functions.experimental.jit reject {shlex.quote(str(root))} {proposal.id}",
    ]
    return lines


def approve(folder: str | Path, proposal_id: str, force: bool = False) -> list[str]:
    """Apply a pending proposal's files, check and apply its gates file, and settle it as approved.

    A proposal that breaks a rule is refused, since it is an agent's work. Its files are applied
    first, its backfilled labels moved in next, each row once (see ``optimize.backfill.move_labels``),
    and it is settled as approved only after, so that a crash between them is repaired by approving
    it again, which applies an approved proposal's files again when they don't match the folder's.

    Args:
        folder: The JIT folder.
        proposal_id: The proposal's id.
        force: Whether to approve a stale proposal, one made before the folder's gates file or decision
            points file changed. It never skips a rule.

    Returns:
        What it did, one line each.

    Raises:
        ReviewError: The proposal was rejected, is stale without ``force``, or breaks a rule.
        StoreError: No proposal has the id.
    """
    root = Path(folder)
    store = Store(root)
    with store.gates_lock():
        settings = load_config(root)
        proposal = store.proposal(proposal_id)
        if proposal.status == REJECTED:
            raise ReviewError(f"the proposal {proposal.id} was rejected, so it can't be approved")
        if proposal.status == APPROVED:
            if _applied(root, proposal):
                return [f"the proposal {proposal.id} is approved, and its files are the folder's already"]
            _write(root, proposal)
            found = _check(store, settings)
            _move_labels(store, proposal, found)
            return [
                f"the proposal {proposal.id} was approved, but the folder lacks its files, so they are applied again",
                *found.lines(),
            ]
        # A crash between writing the files and settling leaves them in the folder, with nothing to undo.
        stale = [] if _applied(root, proposal) else proposal.stale(root)
        if stale and not force:
            raise ReviewError(
                f"the proposal {proposal.id} was made before {', '.join(stale)} changed, so approving it may undo "
                "that change; see it with `jit diff`, and approve it with --force to apply it anyway"
            )
        reasons = _proposal_reasons(store, settings, proposal)
        if reasons:
            listed = "\n".join(f"  - {reason}" for reason in reasons)
            raise ReviewError(f"the proposal {proposal.id} breaks the rules, so it isn't applied:\n{listed}")
        _write(root, proposal)
        found = _check(store, settings)
        moved = _move_labels(store, proposal, found)
        store.settle(proposal.id, APPROVED)
    lines = [f"approved the proposal {proposal.id}", *found.lines()]
    lines += [f"{point}  {count} backfilled labels moved in" for point, count in sorted(moved.items())]
    return lines


def reject(folder: str | Path, proposal_id: str) -> list[str]:
    """Settle a pending proposal as rejected, leaving the folder's files as they are.

    Args:
        folder: The JIT folder.
        proposal_id: The proposal's id.

    Returns:
        What it did, one line.

    Raises:
        StoreError: No proposal has the id, or it isn't pending.
    """
    Store(Path(folder)).settle(proposal_id, REJECTED)
    return [f"rejected the proposal {proposal_id}"]


def rollback(folder: str | Path, found_hash: str) -> list[str]:
    """Make a kept gates file the folder's gates file again, check it as any new one, and say what each gate serves.

    A gate that breaks a rule is held, as after a hand edit, since a person chose the file. For each
    gate whose registry has no live version, the registry is told the question the rollback restored
    (``Registry.restore``), so that the runner serves that question's newest accepted or retired
    version, as it does after a rollback with a version of another question live. A stopped decision
    point stays stopped.

    Args:
        folder: The JIT folder.
        found_hash: The kept gates file's hash, all ``HASH_LENGTH`` hexadecimal digits of it.

    Returns:
        What it did, one line each.

    Raises:
        ReviewError: The kept file no longer loads with the folder's decision points file.
        StoreError: No gates file is kept under the hash.
    """
    root = Path(folder)
    store = Store(root)
    with store.gates_lock():
        settings = load_config(root)
        text = store.gates_text(found_hash)
        try:
            gates_file(root, text, settings)
        except ConfigError as error:
            raise ReviewError(
                f"the gates file {found_hash} doesn't load with the folder's files now ({error})"
            ) from error
        write_atomically(root / settings.gates, text)
        found = _check(store, settings)
        lines = [f"rolled the gates file back to {found_hash}", *found.lines()]
        manual = _is_manual(root, settings)
        assert found.gates is not None
        for loaded in found.gates.gates:
            line = _restore(store, loaded, manual)
            if line:
                lines.append(line)
        store.log(ROLLED_BACK, gates=found_hash, previous=found.previous)
    return lines


def serve(folder: str | Path, point: str, version_id: str, url: str) -> list[str]:
    """Make a version live on a server that a person started, so that the runs that start from then on use it.

    The version must be accepted, and trained on the decision point's current question, and the
    server must serve it, as ``decision.serving.use_server`` checks. The current question is the
    gate's in the applied gates file, or a function's, by its newest rows.

    Args:
        folder: The JIT folder.
        point: The decision point.
        version_id: The version.
        url: The server's address, such as ``http://127.0.0.1:8100``.

    Returns:
        What it did, one line.

    Raises:
        ReviewError: The decision point has no current question, or the version can't go live there.
    """
    root = Path(folder)
    store = Store(root)
    fingerprint = _current_fingerprint(store, load_config(root), point)
    if fingerprint is None:
        raise ReviewError(
            f"{point} has no current question, since it is neither a gate of the applied gates file nor a function "
            "with labels"
        )
    try:
        Registry.load(store.models_dir, point).version(version_id)
        use_server(store.models_dir, point, version_id, fingerprint, url)
    except (RegistryError, ServingError) as error:
        raise ReviewError(f"{point} {version_id} can't go live ({error})") from error
    store.log(SERVED, point=point, version=version_id, url=url)
    return [f"{point}  {version_id} is live, served at {url}, and the runs that start from now on use it"]


def stop(folder: str | Path, point: str) -> list[str]:
    """Take a decision point's live version down, so that the LLM answers every call until ``jit resume``.

    The version is ``stopped``, and the decision point paused, so that the runner neither serves nor
    compiles it, through the backend's serving manager, which stops its servers too, or, for a
    manual backend, through the registry and the serving file alone.

    Args:
        folder: The JIT folder.
        point: The decision point.

    Returns:
        What it did, one line.

    Raises:
        ReviewError: The decision point has no live version, or the backend can't be read.
    """
    root = Path(folder)
    store = Store(root)
    settings = load_config(root)
    live = Registry.load(store.models_dir, point).active_version()
    if live is None:
        raise ReviewError(f"{point} has no live version to stop")
    if _is_manual(root, settings):
        stop_serving(store.models_dir, point)
    else:
        try:
            manager = load_serving(root / settings.backend)
        except Exception as error:  # noqa: BLE001 -- a backend that can't be read stops nothing
            raise ReviewError(f"{settings.backend} can't be read, so nothing is stopped ({error})") from error
        manager.stop(store.models_dir, point)
    store.log(STOPPED, point=point, version=live.id, detail="stopped by a person")
    return [
        f"{point}  {live.id} stopped, so the LLM answers every call until "
        f"`python -m ai_functions.experimental.jit resume {shlex.quote(str(root))} {point}`"
    ]


def resume(folder: str | Path, point: str) -> list[str]:
    """Serve a stopped decision point's version again, with every option in shadow, or lift its failed jobs' block.

    Its options then answer again only as their shadow picks agree with the LLM (see ``quality``). A
    stopped version of another question than the decision point's current one isn't served, and the
    decision point compiles again instead. A decision point whose current question's last
    ``MAX_JOB_FAILURES`` jobs failed in a row submits no more until a person checks the machine that
    trains and resumes it, which lifts that block, so that it compiles again when due.

    Args:
        folder: The JIT folder.
        point: The decision point.

    Returns:
        What it did, one line.

    Raises:
        ReviewError: The decision point is neither stopped nor blocked by failed jobs.
    """
    root = Path(folder)
    store = Store(root)
    settings = load_config(root)
    registry = Registry.load(store.models_dir, point)
    fingerprint = _current_fingerprint(store, settings, point)
    failed = 0 if fingerprint is None else failed_in_a_row(registry, fingerprint)
    if failed >= MAX_JOB_FAILURES:
        newest = next(version for version in reversed(registry.versions) if version.fingerprint == fingerprint)
        with Registry.edit(store.models_dir, point) as edited:
            edited.lift_failures(newest.id)
        store.log(RESUMED, point=point, version=None, failures_lifted=newest.id)
        lifted = [f"{point}  the block after {failed} failed jobs is lifted, so it compiles again when due"]
        if not registry.paused:
            return lifted
    elif not registry.paused:
        raise ReviewError(f"{point} isn't stopped, and no failed jobs block it, so there is nothing to resume")
    else:
        lifted = []
    stopped = next((version for version in reversed(registry.versions) if version.stage == STOPPED_STAGE), None)
    if stopped is None or stopped.fingerprint != fingerprint:
        with Registry.edit(store.models_dir, point) as edited:
            edited.resume()
        store.log(RESUMED, point=point, version=None)
        return [*lifted, f"{point}  resumed with no version of its current question to serve, so it compiles again"]
    options, pinned = _point_options(store, settings, point)
    recipe = Recipe.load(root / settings.recipe)
    try:
        recipe = load_decision_points(root, settings).point(point).recipe(recipe)
    except (ConfigError, ValueError):
        pass
    before = read_states(store.models_dir, point)
    write_states(
        store.models_dir,
        point,
        starting_states(
            stopped, options, recipe, True, pinned, None if before is None else before.returns, resumed=True
        ),
    )
    with Registry.edit(store.models_dir, point) as edited:
        edited.resume(stopped.id)
    store.log(RESUMED, point=point, version=stopped.id)
    if _is_manual(root, settings):
        return [*lifted, f"{point}  {stopped.id} waits to be served with `jit serve`, with every option in shadow"]
    return [*lifted, f"{point}  {stopped.id} is served again at the runner's next tick, with every option in shadow"]


def _point_options(store: Store, settings: Config, point: str) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return a decision point's options that answer and those with ``shadow: always``, a gate's or a function's."""
    try:
        applied = store.applied()
        if applied is not None:
            for loaded in gates_file(store.folder, store.gates_text(applied.hash), settings).gates:
                if loaded.gate.name == point:
                    return option_names(loaded.gate.options), frozenset(
                        option.id for option in loaded.gate.options if option.shadow
                    )
    except (StoreError, ConfigError):
        pass
    from .runner import current_fingerprint, stored_question  # the runner checks gates files with this module's check

    folder = store.data_dir / point
    fingerprint = current_fingerprint(folder) if folder.is_dir() else None
    question = None if fingerprint is None else stored_question(folder / f"{fingerprint}.question.json")
    return (() if question is None else tuple(question.names)), frozenset()


def status(folder: str | Path) -> list[str]:
    """Return what is applied, held, live, training, waiting, and pending in a JIT folder, as ``jit status`` prints it.

    The lines come from ``status.status``, the structured status that a driver reads, so the two never
    disagree.

    Args:
        folder: The JIT folder.

    Returns:
        The lines, the gates file's first, then one for each decision point, then the pending
        proposals.
    """
    from .status import status as folder_status  # the status module reads this module's helpers

    return folder_status(folder).lines()


def history(folder: str | Path, count: int = 20) -> list[str]:
    """Return the log's newest entries, newest first, one line each.

    Args:
        folder: The JIT folder.
        count: How many entries.

    Returns:
        The lines.
    """
    lines: list[str] = []
    for entry in reversed(Store(Path(folder)).entries()[-count:] if count > 0 else []):
        fields = ", ".join(
            f"{key}={value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
            for key, value in entry.items()
            if key not in ("at", "kind")
        )
        lines.append(
            Styled(
                (str(entry.get("at")), "time"), "  ", outcome(str(entry.get("kind"))), f"  {fields}" if fields else ""
            )
        )
    return lines


def _proposal_gates(root: Path, settings: Config, files: Mapping[str, str]) -> GatesFile | None:
    """Return the gates file the folder would have with a proposal's files, loaded in a scratch folder, or ``None``."""
    with tempfile.TemporaryDirectory() as scratch:
        where = Path(scratch)
        for name in (settings.gates, settings.decision_points):
            text = files.get(name)
            if text is None and (root / name).exists():
                text = (root / name).read_text(encoding="utf-8")
            if text is not None:
                (where / name).parent.mkdir(parents=True, exist_ok=True)
                (where / name).write_text(text, encoding="utf-8")
        return load_gates(where, settings)


def _proposal_reasons(store: Store, settings: Config, proposal: Proposal) -> list[str]:
    """Return the reasons a proposal breaks the rules, the decision points rule's and those a check would hold for."""
    root = store.folder
    try:
        gates = _proposal_gates(root, settings, proposal.files)
    except ConfigError as error:
        return [f"its files aren't valid ({error})"]
    reasons: list[str] = []
    name = settings.decision_points
    if name in proposal.files:
        path = root / name
        now = path.read_text(encoding="utf-8") if path.exists() else ""
        names = [] if gates is None else [loaded.gate.name for loaded in gates.gates]
        reasons += decision_points_changes(now, proposal.files[name], names, name)
    if gates is not None:
        held = _evaluate(store, settings, gates).held
        reasons += [reason for reasons_of in held.values() for reason in reasons_of]
    return reasons


def _move_labels(store: Store, proposal: Proposal, found: GatesCheck) -> dict[str, int]:
    """Move an applied proposal's backfilled labels into the data folder, for the questions its gates file asks."""
    from .optimize.backfill import move_labels  # the optimize package reads this module's check

    asked = [] if found.gates is None else [loaded.question.fingerprint for loaded in found.gates.gates]
    return move_labels(store.proposal_labels(proposal.id), store.data_dir, asked)


def _applied(root: Path, proposal: Proposal) -> bool:
    """Return whether the folder's files are a proposal's."""
    return all(
        (root / name).exists() and (root / name).read_text(encoding="utf-8") == text
        for name, text in proposal.files.items()
    )


def _write(root: Path, proposal: Proposal) -> None:
    """Write a proposal's files into the folder, each atomically, once all of them are files a proposal may change.

    Raises:
        StoreError: A file isn't the gates file or the decision points file that ``config.yaml`` names.
    """
    config = load_config(root)
    others = sorted(set(proposal.files) - {config.gates, config.decision_points})
    if others:
        raise StoreError(
            f"the proposal {proposal.id} changes {', '.join(others)}, but a proposal may change only "
            f"{config.gates} and {config.decision_points}, the files config.yaml names"
        )
    for name, text in proposal.files.items():
        write_atomically(root / name, text)


def _is_manual(root: Path, settings: Config) -> bool:
    """Return whether the folder's backend is manual, so that a person serves its versions."""
    try:
        found = yaml.safe_load((root / settings.backend).expanduser().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(found, dict) and cast("dict[str, object]", found).get("kind") == "manual"


def _restore(store: Store, loaded: LoadedGate, manual: bool) -> str:
    """Tell a gate's registry the question a rollback restored, and return what the gate serves now."""
    name = loaded.gate.name
    if not (store.models_dir / f"{name}.json").exists():
        return ""
    fingerprint = loaded.question.fingerprint
    with Registry.edit(store.models_dir, name) as registry:
        live = registry.active_version()
        once_live = any(
            version.fingerprint == fingerprint and version.accepted and version.stage in (ACCEPTED, RETIRED, None)
            for version in registry.versions
        )
        registry.restore(fingerprint if live is None and once_live else None)
        candidate = newest_to_serve(registry, fingerprint, MAX_SERVE_FAILURES)
        paused = registry.paused
    if live is not None and live.fingerprint == fingerprint:
        return f"{name}  {live.id} keeps answering"
    if paused:
        return f"{name}  is stopped, so it serves nothing until it is resumed"
    if candidate is None:
        return f"{name}  has no version of this question to serve, so it collects labels"
    if manual:
        return f"{name}  {candidate.id} waits to be served with `jit serve`"
    return f"{name}  {candidate.id} is served again at the runner's next tick"


def _current_fingerprint(store: Store, settings: Config, point: str) -> str | None:
    """Return the fingerprint of a decision point's current question, a gate's in the applied file, or a function's."""
    try:
        applied = store.applied()
        if applied is not None:
            for loaded in gates_file(store.folder, store.gates_text(applied.hash), settings).gates:
                if loaded.gate.name == point:
                    return loaded.question.fingerprint
    except (StoreError, ConfigError):
        pass
    from .runner import current_fingerprint  # the runner checks gates files with this module's check

    folder = store.data_dir / point
    return current_fingerprint(folder) if folder.is_dir() else None


def _applied_gate_names(store: Store, settings: Config) -> list[str]:
    """Return the names of the applied gates file's gates, or none when it can't be read."""
    try:
        applied = store.applied()
        return (
            []
            if applied is None
            else [gate.name for gate in parse_gates(store.gates_text(applied.hash), settings.gates)]
        )
    except (StoreError, ConfigError):
        return []


COMMANDS = ("init", "check", "diff", "approve", "reject", "rollback", "status", "history", "serve", "stop", "resume")
"""The review commands, by name."""


def main(command: str, argv: Sequence[str] | None = None, console: Console | None = None) -> int:
    """Run one of the review commands, each as ``jit <command> <folder> ...``.

    Args:
        command: The command, one of ``COMMANDS``.
        argv: Its arguments, or ``None`` for the process's.
        console: Where its lines go, or ``None`` for the terminal, where a diff's lines are colored.

    Returns:
        The exit status, 0 when the command did what it was asked, 1 when it couldn't, such as for a
        gates file that isn't valid or a proposal that breaks a rule, and 2 for a command that isn't
        one of ``COMMANDS`` or arguments that aren't the command's.
    """
    if command not in COMMANDS:
        print(f"{command} isn't a review command, which are {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    parser = _parser(command)
    try:
        arguments = parser.parse_args(argv)
    except SystemExit as error:
        return int(error.code or 0)
    out = console or Console(highlight=False)
    try:
        lines, ok = _run(command, arguments)
    except (ReviewError, InitError, StoreError, ConfigError) as error:
        Console(stderr=True, highlight=False).print(Text(f"jit {command}: {error}", style="red"), soft_wrap=True)
        return 1
    for line in lines:
        if command == "diff":
            style = "green" if line.startswith("+") and not line.startswith("+++") else None
            style = "red" if line.startswith("-") and not line.startswith("---") else style
            out.print(Text(line, style=style or ""), highlight=False, soft_wrap=True)
        else:
            out.print(render(line), highlight=False, soft_wrap=True)
    return 0 if ok else 1


def _parser(command: str) -> argparse.ArgumentParser:
    """Return the argument parser of a review command."""
    descriptions = {
        "init": "Make a JIT folder, with every setting written out, and one backend.",
        "check": "Check the gates file of a JIT folder, and apply it, so that runs use it.",
        "diff": "Show what a proposal would change.",
        "approve": "Apply a proposal, and check its gates file.",
        "reject": "Reject a proposal.",
        "rollback": "Make a kept gates file the gates file again.",
        "status": "Show what is applied, held, live, training, waiting, and pending.",
        "history": "Show the log, newest first.",
        "serve": "Make a version live on a server started by hand.",
        "stop": "Take a decision point's live version down, so that the LLM answers every call.",
        "resume": "Serve a stopped decision point's version again, with every option in shadow.",
    }
    parser = argparse.ArgumentParser(prog=f"jit {command}", description=descriptions[command])
    parser.add_argument("folder", type=Path, help="the JIT folder, such as my_project/jit")
    if command == "init":
        kinds = parser.add_mutually_exclusive_group(required=True)
        kinds.add_argument("--local", action="store_true", help="train and serve on your machine")
        kinds.add_argument("--ssh", metavar="HOST", help="train and serve on another machine, as ssh takes it")
        kinds.add_argument("--manual", action="store_true", help="train and serve by hand")
        kinds.add_argument("--backend-file", type=Path, help="copy a backend file that exists")
        parser.add_argument("--hmf-dir", help="HMF's training/ folder, here for --local, on the machine for --ssh")
        parser.add_argument("--remote-root", help="with --ssh, the folder on the machine to run jobs in")
        parser.add_argument("--image", help="with --ssh, the HMF image on the machine to run jobs and servers in")
    elif command in ("diff", "approve", "reject"):
        parser.add_argument("proposal", help="the proposal's id")
        if command == "approve":
            parser.add_argument("--force", action="store_true", help="approve a stale proposal; never skips a rule")
    elif command == "rollback":
        parser.add_argument("hash", help="the kept gates file's hash, all 16 digits, as `jit history` shows it")
    elif command == "history":
        parser.add_argument("-n", type=int, default=20, help="how many entries (default 20)")
    elif command in ("stop", "resume"):
        parser.add_argument("point", help="the decision point")
    elif command == "serve":
        parser.add_argument("point", help="the decision point")
        parser.add_argument("version", help="the version, such as v3")
        parser.add_argument("--url", required=True, help="the server's address, such as http://127.0.0.1:8100")
    return parser


def _run(command: str, arguments: argparse.Namespace) -> tuple[list[str], bool]:
    """Run a review command on its parsed arguments, and return its lines and whether it did what it was asked."""
    folder: Path = arguments.folder
    if command == "init":
        return init(folder, _backend(arguments)), True
    if command == "check":
        found = check(folder)
        return found.lines(), found.error is None
    if command == "diff":
        return diff(folder, arguments.proposal), True
    if command == "approve":
        return approve(folder, arguments.proposal, arguments.force), True
    if command == "reject":
        return reject(folder, arguments.proposal), True
    if command == "rollback":
        return rollback(folder, arguments.hash), True
    if command == "status":
        return status(folder), True
    if command == "history":
        return history(folder, arguments.n), True
    if command == "stop":
        return stop(folder, arguments.point), True
    if command == "resume":
        return resume(folder, arguments.point), True
    return serve(folder, arguments.point, arguments.version, arguments.url), True


def _backend(arguments: argparse.Namespace) -> Backend:
    """Return the backend that ``jit init``'s flags ask for, refusing a flag of another kind."""
    if arguments.local:
        kind = "local"
    elif arguments.ssh is not None:
        kind = "ssh"
    elif arguments.manual:
        kind = "manual"
    else:
        kind = "file"
    allowed = {"local": {"hmf_dir"}, "ssh": {"hmf_dir", "remote_root", "image"}, "manual": set(), "file": set()}[kind]
    extra = [
        name
        for name in ("hmf_dir", "remote_root", "image")
        if getattr(arguments, name) is not None and name not in allowed
    ]
    if extra:
        flags = ", ".join(f"--{name.replace('_', '-')}" for name in extra)
        raise InitError(f"{flags} isn't a setting of {kind_name(kind)}")
    return Backend(
        kind,
        hmf_dir=arguments.hmf_dir,
        host=arguments.ssh,
        remote_root=arguments.remote_root,
        image=arguments.image,
        file=arguments.backend_file,
    )
