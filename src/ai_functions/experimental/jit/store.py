"""The state a JIT folder keeps in its ``state/`` folder, which only JIT writes.

A ``Store`` opens a JIT folder, such as ``my_project/jit/``, and keeps five things in its ``state/``
folder, writing each of their files atomically, through a file beside it that is then renamed:

- the log (``log.jsonl``), one JSON object a line, appended under a lock, so that many runs can
  write at once, and read back in order, skipping a line that a crash cut off;
- gates files by hash (``gates/<hash>.yaml``), each gates file JIT has checked, under the hash of
  its text, so that a rollback can restore any of them;
- the applied gates file (``gates/applied.json``), the hash of the gates file that the last check
  applied, with the gates it holds, so that a run uses a gates file only while it is the applied one,
  and a hand edit back to an older gates file is checked again against what is live now;
- proposals (``proposals/<id>/``), each with its files, which may only be the gates file and the
  decision points file that ``config.yaml`` names, its notes, and its status, which is ``pending``
  until a person, or auto-approve, approves or rejects it;
- the runner's lock (``runner.lock``), held by the one ``jit run`` of the folder.

Run records, label rows, models, and jobs have subfolders of ``state/`` too, which this module names
and the code that fills them writes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import filelock

from .config import STATE, load_config

_log = logging.getLogger(__name__)

PENDING = "pending"
"""The status of a proposal no one has approved or rejected yet."""

APPROVED = "approved"
"""The status of a proposal that was applied."""

REJECTED = "rejected"
"""The status of a proposal that was turned down."""

STATUSES = (PENDING, APPROVED, REJECTED)
"""Every status a proposal can have."""

HASH_LENGTH = 16
"""The hexadecimal digits of a gates file's hash, enough that two gates files never share one."""

APPLIED_FILE = "applied.json"
"""The applied gates file's record, in ``state/gates/``."""

_PROPOSAL_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
_HASH = re.compile(rf"[0-9a-f]{{{HASH_LENGTH}}}")


class StoreError(RuntimeError):
    """A JIT folder's state can't be read or written as asked, such as a proposal that doesn't exist."""


@dataclass(frozen=True)
class Proposal:
    """A proposed change to the JIT folder's files, which a person, or auto-approve, approves or rejects.

    Args:
        id: The proposal's id, which also names its folder.
        created_at: When it was made, in UTC, as ISO 8601.
        status: One of ``STATUSES``.
        files: Each proposed file's text, by its path relative to the JIT folder.
        notes: What the proposal's author wrote for the person reviewing it.
        bases: The hash of each of the folder's gates file and decision points file when the proposal
            was made, by its name, ``None`` for a file the folder didn't have, or ``None`` for a
            proposal that recorded none, so that ``jit approve`` can tell a stale proposal, made
            before a hand edit, from a current one.
    """

    id: str
    created_at: str
    status: str
    files: Mapping[str, str]
    notes: str
    bases: Mapping[str, str | None] | None = None

    def stale(self, folder: Path) -> list[str]:
        """Return the files of the folder that changed since the proposal was made, which make it stale.

        A proposal that recorded no hashes is stale, since nothing tells that the folder is as it was.

        Args:
            folder: The JIT folder.

        Returns:
            The names of the changed files, or every file the proposal recorded none for, or none.
        """
        if self.bases is None:
            return _review_files(folder)
        return [name for name, found in file_hashes(folder).items() if self.bases.get(name, found) != found]


@dataclass(frozen=True)
class AppliedGates:
    """The gates file that runs use, as the last check applied it.

    Args:
        hash: The gates file's hash.
        held: The reasons each held gate is held, by its name. Runs leave a held gate out, and the
            runner doesn't compile it, until a later check finds it fixed.
        anchors: For each gate with a live version, that version's id and the hash of the gates file
            whose place of the gate the version answers at, by the gate's name (see ``review.check``).
        at: When it was applied, in UTC, as ISO 8601.
        questions: Each gate's question's fingerprint when it was applied, by the gate's name, so that a
            question changed in the decision points file alone shows as changed at the next check.
    """

    hash: str
    held: Mapping[str, tuple[str, ...]]
    anchors: Mapping[str, tuple[str, str]]
    at: str
    questions: Mapping[str, str] = field(default_factory=dict[str, str])


def write_atomically(path: Path, text: str) -> None:
    """Write a file whole, so that a reader sees the old text or the new, never part of either.

    The text goes to a file beside ``path`` first, which then replaces ``path``.

    Args:
        path: The file.
        text: Its new text.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, scratch = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(scratch, path)
    except BaseException:
        Path(scratch).unlink(missing_ok=True)
        raise


def read_json_lines(
    path: Path, object_hook: Callable[[dict[str, Any]], object] | None = None
) -> list[tuple[int, object]]:
    """Return the values of a file of one JSON value a line, each with its line's number, skipping cut-off lines.

    A last line without its newline is skipped quietly, since another process may still be writing
    it, or a crash cut it off. A line before it that isn't JSON is skipped with a warning, since a
    crash cut it off and the next line's newline closed it. Empty lines are skipped.

    Args:
        path: The file, which may not exist.
        object_hook: Turns each JSON object read into the value it stands for, as ``json.loads``
            takes it, or ``None`` to keep every object a ``dict``.

    Returns:
        Each value with the number of its line, in the file's order, or none when the file doesn't
        exist.
    """
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    found: list[tuple[int, object]] = []
    # The text after the last newline is a line still being written, or cut off by a crash.
    for number, line in enumerate(lines[:-1], 1):
        if not line:
            continue
        try:
            value: object = json.loads(line, object_hook=object_hook)
        except json.JSONDecodeError:
            _log.warning("%s: line %d was cut off, as by a crash during a write, so it is skipped", path, number)
            continue
        found.append((number, value))
    return found


def file_hashes(folder: Path) -> dict[str, str | None]:
    """Return the hash of each of a JIT folder's gates file and decision points file, by its name.

    Args:
        folder: The JIT folder.

    Returns:
        Each file's hash (see ``gates_hash``), or ``None`` for a file the folder doesn't have.
    """
    found: dict[str, str | None] = {}
    for name in _review_files(folder):
        path = folder / name
        found[name] = gates_hash(path.read_text(encoding="utf-8")) if path.exists() else None
    return found


def _review_files(folder: Path) -> list[str]:
    """Return the names of the files a proposal may change, the gates file and the decision points file."""
    config = load_config(folder)
    return [config.gates, config.decision_points]


def gates_hash(text: str) -> str:
    """Return the hash a gates file is kept under, from its text.

    Args:
        text: The gates file's text.

    Returns:
        The first ``HASH_LENGTH`` hexadecimal digits of the text's SHA-256.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_LENGTH]


class Store:
    """The state of one JIT folder.

    Args:
        folder: The JIT folder, such as ``my_project/jit/``, whose ``state/`` folder this keeps.
    """

    def __init__(self, folder: Path) -> None:
        self.folder: Path = folder
        self.state: Path = folder / STATE

    @property
    def log_path(self) -> Path:
        """The log, ``state/log.jsonl``."""
        return self.state / "log.jsonl"

    @property
    def gates_dir(self) -> Path:
        """The folder of gates files by hash, ``state/gates/``."""
        return self.state / "gates"

    @property
    def proposals_dir(self) -> Path:
        """The folder of proposals, ``state/proposals/``."""
        return self.state / "proposals"

    @property
    def runs_dir(self) -> Path:
        """The folder of run records, ``state/runs/``."""
        return self.state / "runs"

    @property
    def data_dir(self) -> Path:
        """The folder of label rows, ``state/data/``."""
        return self.state / "data"

    @property
    def models_dir(self) -> Path:
        """The folder of the registries, serving files, and caps, ``state/models/``."""
        return self.state / "models"

    @property
    def jobs_dir(self) -> Path:
        """The folder of training jobs, ``state/jobs/``."""
        return self.state / "jobs"

    def log(self, kind: str, **fields: object) -> dict[str, object]:
        """Append an entry to the log, with the time it was written.

        The entry is one line, written under the log's lock in a single write, so that entries that
        many processes append at once never mix. A log that doesn't end with a newline, as a crash
        during a write leaves it, gets one first, so that the cut-off text stays on a line of its own.

        Args:
            kind: What happened, such as ``approved`` or ``compiled``.
            fields: What the entry also records, each JSON-ready.

        Returns:
            The entry, as it was written.

        Raises:
            StoreError: A field is named ``at`` or ``kind``, which every entry has.
        """
        taken = sorted({"at", "kind"} & set(fields))
        if taken:
            raise StoreError(f"a log entry's fields can't be named {', '.join(taken)}, which every entry has")
        entry: dict[str, object] = {"at": datetime.now(UTC).isoformat(), "kind": kind, **fields}
        line = json.dumps(entry, ensure_ascii=False, sort_keys=False) + "\n"
        self.state.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(f"{self.log_path}.lock"):
            if self.log_path.exists() and self.log_path.stat().st_size > 0:
                with self.log_path.open("rb") as file:
                    file.seek(-1, os.SEEK_END)
                    if file.read(1) != b"\n":
                        line = "\n" + line
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(line)
                file.flush()
                os.fsync(file.fileno())
        return entry

    def entries(self) -> list[dict[str, object]]:
        """Return the log's entries, oldest first.

        A last line without its newline is skipped quietly, since another process may still be writing
        it, or a crash cut it off. A line before it that isn't JSON is skipped with a warning, since a
        crash cut it off and the next entry's newline closed it.

        Returns:
            The entries.

        Raises:
            StoreError: A line is JSON but not a JSON object, which neither a write of this module nor
                a crash leaves.
        """
        found: list[dict[str, object]] = []
        for number, entry in read_json_lines(self.log_path):
            if not isinstance(entry, dict):
                raise StoreError(f"{self.log_path}: line {number} isn't a JSON object")
            found.append(cast("dict[str, object]", entry))
        return found

    def keep_gates(self, text: str) -> str:
        """Keep a checked gates file under its hash, and return the hash.

        Keeping the same text again changes nothing.

        Args:
            text: The gates file's text, which has passed the checks.

        Returns:
            The hash it is kept under.
        """
        found = gates_hash(text)
        path = self.gates_dir / f"{found}.yaml"
        if not path.exists():
            write_atomically(path, text)
        return found

    def apply_gates(
        self,
        text: str,
        held: Mapping[str, Sequence[str]] | None = None,
        anchors: Mapping[str, tuple[str, str]] | None = None,
        questions: Mapping[str, str] | None = None,
    ) -> AppliedGates:
        """Keep a checked gates file under its hash, and make it the applied one, which runs use.

        The file is kept before it is applied, so that the applied hash always names a kept file.

        Args:
            text: The gates file's text, which has passed the checks.
            held: The reasons each gate that the check holds is held, by its name, or ``None`` for none.
            anchors: Each live gate's version and the hash of the gates file whose place of the gate it
                answers at, by the gate's name, or ``None`` for none.
            questions: Each gate's question's fingerprint, by the gate's name, or ``None`` for none.

        Returns:
            What is applied now.
        """
        applied = AppliedGates(
            self.keep_gates(text),
            {name: tuple(reasons) for name, reasons in (held or {}).items()},
            dict(anchors or {}),
            datetime.now(UTC).isoformat(),
            dict(questions or {}),
        )
        record = {
            "hash": applied.hash,
            "held": {name: list(reasons) for name, reasons in applied.held.items()},
            "anchors": {name: list(anchor) for name, anchor in applied.anchors.items()},
            "at": applied.at,
            "questions": dict(applied.questions),
        }
        write_atomically(self.gates_dir / APPLIED_FILE, json.dumps(record, indent=1, ensure_ascii=False) + "\n")
        return applied

    def applied(self) -> AppliedGates | None:
        """Return the applied gates file, or ``None`` when no check has applied one yet.

        Returns:
            What is applied.

        Raises:
            StoreError: The record can't be read, or isn't what ``apply_gates`` writes.
        """
        path = self.gates_dir / APPLIED_FILE
        if not path.exists():
            return None
        try:
            record = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
            return AppliedGates(
                str(record["hash"]),
                {str(name): tuple(str(reason) for reason in reasons) for name, reasons in record["held"].items()},
                {str(name): (str(anchor[0]), str(anchor[1])) for name, anchor in record["anchors"].items()},
                str(record["at"]),
                {str(name): str(found) for name, found in record.get("questions", {}).items()},
            )
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            raise StoreError(f"{path} can't be read ({type(error).__name__}: {error})") from error

    def is_applied(self, text: str) -> bool:
        """Return whether a gates file's text is that of the applied gates file, which runs use.

        Args:
            text: The gates file's text.

        Returns:
            Whether its hash is the applied one.
        """
        applied = self.applied()
        return applied is not None and applied.hash == gates_hash(text)

    @contextmanager
    def gates_lock(self) -> Iterator[None]:
        """Hold the lock that a change of the gates file and its check hold, for as long as the ``with`` block runs.

        Every check holds it, as does every command that writes the gates file, so that no check reads
        a gates file that is being written.

        Yields:
            Nothing, once the lock is held.
        """
        self.state.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(self.state / "gates.lock"):
            yield

    def gates_text(self, found: str) -> str:
        """Return the text of a gates file kept under a hash.

        Args:
            found: The hash.

        Returns:
            The gates file's text.

        Raises:
            StoreError: The hash isn't ``HASH_LENGTH`` hexadecimal digits, or no gates file is kept
                under it.
        """
        if not _HASH.fullmatch(found):
            raise StoreError(f"a gates hash is {HASH_LENGTH} hexadecimal digits, got {found!r}")
        path = self.gates_dir / f"{found}.yaml"
        if not path.exists():
            raise StoreError(f"no gates file is kept under the hash {found!r}")
        return path.read_text(encoding="utf-8")

    def propose(
        self, files: Mapping[str, str], notes: str = "", bases: Mapping[str, str | None] | None = None
    ) -> Proposal:
        """Write a new proposal, pending, with its files and notes.

        A proposal may change only the gates file and the decision points file that ``config.yaml``
        names, so that applying one never writes JIT's own state, its settings, or its recipe.

        Args:
            files: Each proposed file's text, by its path relative to the JIT folder.
            notes: What its author wrote for the person reviewing it.
            bases: The hashes of the gates file and the decision points file it was made against, as
                ``file_hashes`` gives them, or ``None`` for the folder's now. An update passes those of
                its start, so that a hand edit made while it ran makes its proposal stale.

        Returns:
            The proposal.

        Raises:
            StoreError: The proposal has no files, or a file that isn't one of those two.
        """
        if not files:
            raise StoreError("a proposal needs at least one file")
        config = load_config(self.folder)
        allowed = {config.gates, config.decision_points}
        others = sorted(set(files) - allowed)
        if others:
            raise StoreError(
                f"a proposal may change only {config.gates} and {config.decision_points}, the files config.yaml "
                f"names, got {', '.join(others)}"
            )
        now = datetime.now(UTC)
        proposal_id = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        folder = self.proposals_dir / proposal_id
        for name, text in files.items():
            write_atomically(folder / "files" / name, text)
        write_atomically(folder / "notes.md", notes)
        created_at = now.isoformat()
        bases = dict(file_hashes(self.folder) if bases is None else bases)
        meta = {"id": proposal_id, "created_at": created_at, "status": PENDING, "files": sorted(files), "bases": bases}
        write_atomically(folder / "proposal.json", json.dumps(meta, indent=1) + "\n")
        return Proposal(proposal_id, created_at, PENDING, dict(files), notes, bases)

    def proposal(self, proposal_id: str) -> Proposal:
        """Read a proposal back.

        Args:
            proposal_id: The proposal's id.

        Returns:
            The proposal.

        Raises:
            StoreError: The id isn't a proposal id, no proposal has it, or its record names a file
                outside the JIT folder or under ``state/``.
        """
        _check_id(proposal_id)
        folder = self.proposals_dir / proposal_id
        meta_path = folder / "proposal.json"
        if not meta_path.exists():
            raise StoreError(f"no proposal has the id {proposal_id!r}")
        meta: dict[str, object] = json.loads(meta_path.read_text(encoding="utf-8"))
        names = [str(name) for name in meta["files"]]  # pyright: ignore[reportGeneralTypeIssues]
        for name in names:
            _check_file_name(proposal_id, name)
        files = {name: (folder / "files" / name).read_text(encoding="utf-8") for name in names}
        notes = (folder / "notes.md").read_text(encoding="utf-8")
        found = meta.get("bases")
        bases = (
            {str(name): None if value is None else str(value) for name, value in found.items()}  # pyright: ignore[reportUnknownVariableType]
            if isinstance(found, dict)
            else None
        )
        return Proposal(str(meta["id"]), str(meta["created_at"]), str(meta["status"]), files, notes, bases)

    def proposal_labels(self, proposal_id: str) -> Path:
        """Return the folder of a proposal's backfilled labels, laid out as ``state/data/`` is.

        Args:
            proposal_id: The proposal's id.

        Returns:
            The folder, ``state/proposals/<id>/labels/``, which may not exist.

        Raises:
            StoreError: The id isn't a proposal id.
        """
        _check_id(proposal_id)
        return self.proposals_dir / proposal_id / "labels"

    def proposals(self) -> list[Proposal]:
        """Return every proposal, oldest first.

        Returns:
            The proposals.
        """
        if not self.proposals_dir.exists():
            return []
        found = [self.proposal(path.name) for path in self.proposals_dir.iterdir() if (path / "proposal.json").exists()]
        return sorted(found, key=lambda proposal: (proposal.created_at, proposal.id))

    def settle(self, proposal_id: str, status: str) -> Proposal:
        """Mark a pending proposal approved or rejected, and log it.

        Only the status changes. Applying an approved proposal's files is the caller's part.

        Args:
            proposal_id: The proposal's id.
            status: ``APPROVED`` or ``REJECTED``.

        Returns:
            The proposal, with its new status.

        Raises:
            StoreError: The id isn't a proposal id, no proposal has it, it isn't pending, or ``status``
                is neither.
        """
        _check_id(proposal_id)
        if status not in (APPROVED, REJECTED):
            raise StoreError(f"a proposal is settled as {APPROVED!r} or {REJECTED!r}, got {status!r}")
        with filelock.FileLock(f"{self.proposals_dir / proposal_id}.lock"):
            current = self.proposal(proposal_id)
            if current.status != PENDING:
                raise StoreError(f"the proposal {proposal_id!r} is {current.status}, not {PENDING}")
            meta_path = self.proposals_dir / proposal_id / "proposal.json"
            meta: dict[str, object] = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["status"] = status
            write_atomically(meta_path, json.dumps(meta, indent=1) + "\n")
        self.log(status, proposal=proposal_id)
        return replace(current, status=status)

    @contextmanager
    def runner_lock(self) -> Iterator[None]:
        """Hold the folder's runner lock for as long as the ``with`` block runs.

        Yields:
            Nothing, once the lock is held.

        Raises:
            StoreError: Another runner holds it.
        """
        self.state.mkdir(parents=True, exist_ok=True)
        lock = filelock.FileLock(self.state / "runner.lock", timeout=0)
        try:
            lock.acquire()
        except filelock.Timeout as error:
            raise StoreError(f"another `jit run` already runs on {self.folder}") from error
        try:
            yield
        finally:
            lock.release()


def _check_file_name(proposal_id: str, name: str) -> None:
    """Refuse a proposal's file name that would leave the JIT folder or reach its state, as no proposal makes."""
    path = Path(name)
    if not name or path.is_absolute() or ".." in path.parts or (path.parts and path.parts[0] == STATE):
        raise StoreError(
            f"the proposal {proposal_id} names the file {name!r}, which isn't a file a proposal may change"
        )


def _check_id(proposal_id: str) -> None:
    """Refuse a proposal id that isn't the shape ``propose`` makes, such as one that would leave the folder."""
    if not _PROPOSAL_ID.fullmatch(proposal_id):
        raise StoreError(f"a proposal id is YYYYMMDD-HHMMSS- and 6 hexadecimal digits, got {proposal_id!r}")
