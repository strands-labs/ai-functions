"""Sessions and their traces: what a harness reports, kept in the worktree's state on this machine.

A harness reports each session's start (``start_session``), its turns as traces (``record_turn``)
and its end (``end_session``). The core adds to each turn what the harness can't know:

- **its version**, the worktree's tree at ``HEAD`` when the turn started;
- **a ``workspace.changed`` event** for each file of the worktree that changed since the session's
  last turn (path, sha256 before and after, the text up to 256 KiB).

While a session runs, the workspace's files are its: a change made meanwhile, by its agent or not,
is the session's (edit them by hand between sessions).

In ``<state>/sessions/<session>/``: ``traces.jsonl`` (its turns, one trace per line), ``start.json``,
``seen.json`` (the files as the last turn left them) and ``end.json``.

**At a session's end** (``end_session``) its changed files are one commit on the worktree's own
branch, but for those uncommitted already when it started; ``commits.jsonl`` names the session of
each such commit (and what else made one, as ``undo`` or an update module) and ``left.json`` what
was left uncommitted, and why. That commit is the only write in the worktree; nothing is written in the
project, nothing is pushed, and nothing leaves this machine.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Literal, cast

from . import harness, repos
from .repos import WorkspaceError

CHANGED = "workspace.changed"
"""The kind of the event for a file of the worktree changed during a turn."""
TEXT_LIMIT = 256 * 1024
"""A changed file's text is kept up to this many bytes."""
TRACES = "traces.jsonl"
"""A session's traces, in its folder."""
SESSIONS = "sessions"
START = "start.json"
SEEN = "seen.json"
COMMITS = "commits.jsonl"
"""In the state: one line per commit a session made, naming the session."""
LEFT = "left.json"
"""In the state: what sessions' ends left uncommitted, and why, for the next start to name."""
_KINDS = {"skills": "skill", "agents": "agent", "commands": "command"}
END = "end.json"
GIT_TIMEOUT = 20.0
"""Seconds any one git command may take here; one that takes longer is stopped and its work left."""
QUIET_GIT = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false")
"""Before every git command here: none of the person's git hooks (any of them) or fsmonitor runs."""
_SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


@dataclass(frozen=True)
class Cost:
    """What a turn cost: tokens, dollars if known, seconds."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    dollars: float | None = None
    seconds: float = 0.0

    def __add__(self, other: Cost) -> Cost:
        """The two costs together; dollars stay unknown only when both are."""
        dollars = None if self.dollars is None and other.dollars is None else (self.dollars or 0) + (other.dollars or 0)
        return Cost(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            dollars,
            self.seconds + other.seconds,
        )


@dataclass(frozen=True)
class Event:
    """One thing that happened in a turn: ``model_call``, ``tool_call`` or ``workspace.changed``."""

    kind: str
    at: float
    data: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Trace:
    """One turn: the person's prompt and what the agent did."""

    id: str
    session: str
    harness: str
    version: str
    """The worktree's tree at ``HEAD`` when the turn started; ``record_turn`` sets it."""
    task: str
    status: Literal["ok", "error", "cancelled"]
    result: str | None
    events: tuple[Event, ...]
    cost: Cost
    environment: Mapping[str, object]
    started_at: float
    ended_at: float


# --- the boundary ------------------------------------------------------------------------------


def start_session(worktree: Path, session: str, *, harness: str, environment: Mapping[str, object]) -> None:
    """Record that ``session`` of ``harness`` started in ``worktree``: the worktree's files as they are now.

    Again for a session that hasn't ended does nothing. For one that ended (resumed), its end is
    dropped and its files are taken as they are now: what changed meanwhile wasn't its.
    """
    state = _state(worktree)
    folder = session_folder(state, session)
    with _locked(state):
        if (folder / START).is_file():
            if (folder / END).is_file():
                (folder / END).unlink()
                start = cast("dict[str, object]", json.loads((folder / START).read_text()))
                _write_json(folder / START, {**start, UNCOMMITTED: _uncommitted_now(worktree)})
                _write_json(folder / SEEN, {"version": _tree(worktree), "files": files_now(worktree)})
            return
        _start(folder, worktree, harness, environment, time.time(), files_now(worktree))


def record_turn(worktree: Path, session: str, *traces: Trace) -> None:
    """Keep ``traces``, turns of ``session`` in order, in ``worktree``'s state.

    Each gets the version its turn started on, and the last of them a ``workspace.changed`` event per
    file changed since the session's earlier turns (several turns are given at once when a hook that
    failed is caught up by the next one; their changes can't be told apart, so they go on the last).
    One already kept (by id) is skipped when it is the same, and replaced when the harness gives
    more of it (the rest of a turn, written after its hook ran): its version and ``workspace.changed``
    events stay the kept one's. A session whose start wasn't reported (its first hook failed)
    starts from ``HEAD``'s files.
    """
    state = _state(worktree)
    folder = session_folder(state, session)
    with _locked(state):
        kept = {trace.id: trace for trace in read_traces(worktree, session)}
        new: list[Trace] = []
        for trace in traces:
            earlier = kept.get(trace.id)
            if earlier is not None:
                added = tuple(event for event in earlier.events if event.kind == CHANGED)
                trace = replace(trace, version=earlier.version, events=(*trace.events, *added))
                if _line(trace) == _line(earlier):
                    continue
            new.append(trace)
        if not new:
            return
        if not (folder / START).is_file():
            first = new[0]
            _start(
                folder,
                worktree,
                first.harness,
                first.environment,
                first.started_at,
                _head_files(worktree),
                reported=False,
            )
        seen = cast("dict[str, object]", json.loads((folder / SEEN).read_text()))
        before = cast("dict[str, str]", seen.get("files") or {})
        now = files_now(worktree)
        at = time.time()
        events: list[Event] = []
        for path in sorted(set(before) | set(now)):
            if before.get(path) == now.get(path):
                continue
            data: dict[str, object] = {
                "path": path,
                "before": before.get(path),
                "after": now.get(path),
                "text": _text(worktree / path) if path in now else None,
            }
            events.append(Event(CHANGED, at, MappingProxyType(data)))
        version = str(seen.get("version") or "")
        done = [trace if trace.id in kept else replace(trace, version=version) for trace in new]
        done[-1] = replace(done[-1], events=(*done[-1].events, *events))
        replacing = {trace.id: _line(trace) for trace in done if trace.id in kept}
        if replacing:
            _replace_lines(folder / TRACES, replacing)
        with (folder / TRACES).open("a", encoding="utf-8") as handle:
            for trace in done:
                if trace.id not in replacing:
                    handle.write(_line(trace) + "\n")
        _write_json(folder / SEEN, {"version": _tree(worktree), "files": now})


def _line(trace: Trace) -> str:
    return json.dumps(_trace_data(trace), default=_plain, sort_keys=True)


def _replace_lines(path: Path, lines: Mapping[str, str]) -> None:
    """``path``'s traces with these ids replaced by these lines, in place; every other line as it was."""
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            ident = json.loads(line).get("id")
        except (ValueError, AttributeError):
            ident = None
        out.append(lines.get(ident, line) if isinstance(ident, str) else line)
    scratch = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    scratch.write_text("".join(line + "\n" for line in out), encoding="utf-8")
    os.replace(scratch, path)


def end_session(worktree: Path, session: str) -> None:
    """Record that ``session`` ended in ``worktree``, and commit its changes on the worktree's own branch.

    The files its ``workspace.changed`` events name, as they are now, are one commit, by the
    person's git identity, titled from the files; which session made it is kept in ``commits.jsonl``
    of the state, never in the message. Left uncommitted, and kept in ``left.json`` for the next
    session's start to name: a file uncommitted already when the session started (the person's), a
    frozen one (``ai-workspace.yaml`` at ``HEAD`` and the harness's own files), and everything while
    the worktree is mid-merge or not on its own branch.
    Never amends, rewrites or pushes; a commit git refuses is left, named, and the end still kept.
    """
    state = _state(worktree)
    folder = session_folder(state, session)
    with _locked(state):
        folder.mkdir(parents=True, exist_ok=True)
        commit, left, committed = _commit_session(worktree, folder, session)
        _write_json(folder / END, {"ended_at": time.time(), "commit": commit, "left": left})
        if commit is not None:
            _append_commit(state, {"commit": commit, "session": session, "harness": _harness_of(folder)})
        if left or committed:
            kept = {p: r for p, r in _read_left(state).items() if p not in committed}
            _write_json(state / LEFT, {**kept, **left})


def record_commit(worktree: Path, commit: str, by: str, **data: object) -> None:
    """Keep in ``commits.jsonl`` that ``by`` (``undo``, an update module) made ``commit``, for ``log`` to say."""
    state = _state(worktree)
    with _locked(state):
        _append_commit(state, {**data, "commit": commit, "by": by})


def _append_commit(state: Path, record: Mapping[str, object]) -> None:
    with (state / COMMITS).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**record, "at": time.time()}, sort_keys=True) + "\n")


def title(paths: Sequence[str]) -> str:
    """A commit's title from the files it changes: ``update release skill``, ``update docs/a.md``, ``update 3 files``.

    The files of one skill (``skills/<name>/``), agent or command are named by it.
    """
    named = {_named(path) for path in paths}
    return f"update {named.pop()}" if len(named) == 1 else f"update {len(paths)} files"


def _named(path: str) -> str:
    top, _, rest = path.partition("/")
    kind = _KINDS.get(top) if rest else None
    if kind is None:
        return path
    first, _, deeper = rest.partition("/")
    return f"{first if deeper else PurePosixPath(first).stem} {kind}"


REFUSED = "git refused the commit"
BEFORE = "uncommitted when the session started"
UNCOMMITTED = "uncommitted"
"""In ``start.json``: the worktree's files uncommitted when the session started (or was resumed)."""


def _commit_session(worktree: Path, folder: Path, session: str) -> tuple[str | None, dict[str, str], set[str]]:
    """Commit what of ``session``'s changes may be: the commit (or ``None``), what is left and why, what went in.

    A git command that fails or is stopped (``GIT_TIMEOUT``) leaves all the session's files.
    """
    changed = sorted(
        {
            str(event.data.get("path"))
            for found in read_traces(worktree, session)
            for event in found.events
            if event.kind == CHANGED
        }
    )
    try:
        return _commit_changes(worktree, folder, changed)
    except WorkspaceError:
        return None, dict.fromkeys(changed, REFUSED), set()


def _commit_changes(
    worktree: Path, folder: Path, changed: Sequence[str]
) -> tuple[str | None, dict[str, str], set[str]]:
    pending = sorted(uncommitted(worktree, changed) if changed else ())
    if not pending:
        return None, {}, set()
    found_worktree = repos.find_worktree(worktree)
    own = found_worktree.own_branch if found_worktree is not None else None
    whole: str | None = None
    if repos.mid_merge(worktree):
        whole = "mid-merge"
    elif own is None or repos.current_branch(worktree) != own:
        whole = "not on its own branch"
    else:
        try:
            frozen = _harness_frozen(folder)
            config = repos.parse_config(at_head(worktree, repos.CONFIG_FILE), frozen)
        except WorkspaceError:
            whole = f"{repos.CONFIG_FILE} isn't valid"
    if whole is not None:
        return None, dict.fromkeys(pending, whole), set()
    start = cast("dict[str, object]", json.loads((folder / START).read_text())) if (folder / START).is_file() else {}
    before = set(cast("list[str]", start.get(UNCOMMITTED) or []))
    left: dict[str, str] = {}
    paths: list[str] = []
    for path in pending:
        if config.is_frozen(path):
            left[path] = "frozen"
        elif path in before:
            left[path] = BEFORE
        else:
            paths.append(path)
    if not paths:
        return None, left, set()
    try:
        made = commit_paths(worktree, paths, title(paths))
    except WorkspaceError:
        return None, {**left, **dict.fromkeys(paths, REFUSED)}, set()
    return made, left, set(paths)


def commit_paths(worktree: Path, paths: Sequence[str], message: str) -> str:
    """Commit ``paths`` (as they are now, deleted ones too) and only them on the worktree's branch; the commit.

    What else is staged stays staged; no git hook runs, nothing is signed, each git command is
    stopped after ``GIT_TIMEOUT``. Never amends. ``WorkspaceError`` if git refuses or is stopped.
    """
    literal = ("--literal-pathspecs",)
    lock = Path(_git(worktree, "rev-parse", "--path-format=absolute", "--git-path", "index").decode().strip() + ".lock")
    _git(worktree, *literal, "add", "-A", "--", *paths, index_lock=lock)
    _git(
        worktree,
        *literal,
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--no-verify",
        "--only",
        "-m",
        message,
        "--",
        *paths,
        index_lock=lock,
    )
    return _git(worktree, "rev-parse", "HEAD").decode().strip()


def _harness_of(folder: Path) -> str:
    """The harness the session's start record names (``record_turn`` makes one if its start wasn't reported)."""
    try:
        start: object = json.loads((folder / START).read_text())
    except (OSError, ValueError):
        return ""
    name = cast("dict[str, object]", start).get("harness") if isinstance(start, dict) else None
    return name if isinstance(name, str) else ""


def _harness_frozen(folder: Path) -> tuple[str, ...]:
    """The session's harness's own files, when it is installed (else only ``ai-workspace.yaml``'s are frozen)."""
    try:
        frozen = harness.load_harness(_harness_of(folder)).frozen
    except (WorkspaceError, ImportError, AttributeError):
        return ()
    return tuple(frozen)


def at_head(worktree: Path, path: str) -> str | None:
    """The file's text at ``HEAD``; ``None`` when it isn't there."""
    result = git_quietly(worktree, "show", f"HEAD:{path}")
    return result.stdout.decode("utf-8", errors="replace") if result.returncode == 0 else None


# --- reading what is kept ----------------------------------------------------------------------


def commits(worktree: Path) -> dict[str, Mapping[str, object]]:
    """What made the commits ``worktree``'s sessions and commands made, by id.

    A session's has ``session`` and ``harness``; any other's ``by`` (``undo``, with ``reverted``).
    """
    try:
        lines = (_state(worktree) / COMMITS).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    found: dict[str, Mapping[str, object]] = {}
    for line in lines:
        try:
            record: object = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and isinstance(record.get("commit"), str):
            found[str(record["commit"])] = MappingProxyType(cast("dict[str, object]", record))
    return found


def left_uncommitted(worktree: Path) -> dict[str, str]:
    """What a session's end left uncommitted, and why, of what still is."""
    left = _read_left(_state(worktree))
    still = uncommitted(worktree, sorted(left)) if left else set()
    return {path: reason for path, reason in sorted(left.items()) if path in still}


def uncommitted(worktree: Path, paths: Sequence[str] = ()) -> set[str]:
    """The worktree's files (of ``paths`` only, if given) that differ from ``HEAD``, untracked ones included."""
    listing = _git(
        worktree,
        "--literal-pathspecs",
        "status",
        "--porcelain",
        "-z",
        "--no-renames",
        "--untracked-files=all",
        "--",
        *paths,
    )
    return {entry[3:] for entry in listing.decode("utf-8", errors="surrogateescape").split("\0") if len(entry) > 3}


def _uncommitted_now(worktree: Path) -> list[str]:
    """The person's uncommitted files as a session starts: not those a session's end left (theirs to commit).

    Nothing, when git can't say (the start is still kept).
    """
    try:
        found = uncommitted(worktree)
    except WorkspaceError:
        return []
    left = _read_left(_state(worktree))
    return sorted(path for path in found if left.get(path, BEFORE) == BEFORE)


def _read_left(state: Path) -> dict[str, str]:
    try:
        data: object = json.loads((state / LEFT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in cast("dict[object, object]", data).items()} if isinstance(data, dict) else {}


# --- reading what is kept, traces --------------------------------------------------------------


def read_traces(worktree: Path, session: str | None = None) -> list[Trace]:
    """The traces kept for ``worktree`` (of ``session`` only, if given: its file alone is read), oldest first."""
    state = _state(worktree)
    root = state / SESSIONS
    if session is not None:
        files = [session_folder(state, session) / TRACES]
    else:
        files = [folder / TRACES for folder in (sorted(root.iterdir()) if root.is_dir() else ())]
    found: list[Trace] = []
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (FileNotFoundError, NotADirectoryError):
            continue
        for line in lines:
            try:
                trace = _trace_of(cast("dict[str, object]", json.loads(line)))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue  # a line cut short by a crash: the rest are still read
            found.append(trace)
    return found if session is not None else sorted(found, key=lambda trace: trace.started_at)


def open_sessions(worktree: Path) -> dict[str, Mapping[str, object]]:
    """The sessions of ``worktree`` whose start is recorded and not their end: their start records, by id."""
    found: dict[str, Mapping[str, object]] = {}
    root = _state(worktree) / SESSIONS
    for folder in sorted(root.iterdir()) if root.is_dir() else ():
        if (folder / START).is_file() and not (folder / END).is_file():
            try:
                found[folder.name] = cast("dict[str, object]", json.loads((folder / START).read_text()))
            except ValueError:
                continue
    return found


def session_folder(state: Path, session: str) -> Path:
    """``<state>/sessions/<session>/``; ``WorkspaceError`` for an id that can't name a folder."""
    if not _SESSION.fullmatch(session):
        raise WorkspaceError(f"{session!r} can't name a session")
    return state / SESSIONS / session


# --- the worktree's files ----------------------------------------------------------------------


def files_now(worktree: Path) -> dict[str, str]:
    """Each file of the worktree (tracked, or untracked and not ignored) by its sha256."""
    listing = _git(worktree, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    found: dict[str, str] = {}
    for path in sorted(set(listing.decode().split("\0")) - {""}):
        target = worktree / path
        if target.is_file() and not target.is_symlink():
            found[path] = hashlib.sha256(target.read_bytes()).hexdigest()
    return found


def _head_files(worktree: Path) -> dict[str, str]:
    """Each file of ``HEAD`` by the sha256 of its bytes."""
    listing = _git(worktree, "ls-tree", "-r", "-z", "HEAD").decode()
    blobs: dict[str, str] = {}
    for line in listing.split("\0"):
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob" and parts[0] != "120000":
            blobs[path] = parts[2]
    if not blobs:
        return {}
    batch = _git(worktree, "cat-file", "--batch", stdin="".join(f"{oid}\n" for oid in blobs.values()).encode())
    contents: dict[str, bytes] = {}
    at = 0
    while at < len(batch):
        header_end = batch.index(b"\n", at)
        oid, _, size = batch[at:header_end].decode().split()
        contents[oid] = batch[header_end + 1 : header_end + 1 + int(size)]
        at = header_end + 1 + int(size) + 1
    return {path: hashlib.sha256(contents[oid]).hexdigest() for path, oid in sorted(blobs.items())}


def _text(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) > TEXT_LIMIT:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


# --- the state folder --------------------------------------------------------------------------


def _state(worktree: Path) -> Path:
    found = repos.find_worktree(worktree)
    if found is None:
        raise WorkspaceError(f"{worktree} isn't a workspace's worktree")
    found.state.mkdir(parents=True, exist_ok=True)
    return found.state


@contextmanager
def _locked(state: Path) -> Iterator[None]:
    """Held while the state is read and written: two sessions' hooks in one worktree take turns."""
    with (state / "lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _start(
    folder: Path,
    worktree: Path,
    harness: str,
    environment: Mapping[str, object],
    at: float,
    files: Mapping[str, str],
    *,
    reported: bool = True,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    version = _tree(worktree)
    start = {
        "harness": harness,
        "environment": dict(environment),
        "started_at": at,
        "version": version,
        UNCOMMITTED: _uncommitted_now(worktree) if reported else [],
    }
    _write_json(folder / START, start)
    _write_json(folder / SEEN, {"version": version, "files": dict(files)})


def _tree(worktree: Path) -> str:
    return _git(worktree, "rev-parse", "HEAD^{tree}").decode().strip()


def _write_json(path: Path, data: object) -> None:
    scratch = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    scratch.write_text(json.dumps(data, default=_plain, sort_keys=True), encoding="utf-8")
    os.replace(scratch, path)


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return dict(cast("Mapping[str, object]", value))
    raise TypeError(f"{type(value).__name__} isn't JSON")


def _trace_data(trace: Trace) -> dict[str, object]:
    return {
        "id": trace.id,
        "session": trace.session,
        "harness": trace.harness,
        "version": trace.version,
        "task": trace.task,
        "status": trace.status,
        "result": trace.result,
        "events": [{"kind": e.kind, "at": e.at, "data": e.data} for e in trace.events],
        "cost": vars(trace.cost),
        "environment": trace.environment,
        "started_at": trace.started_at,
        "ended_at": trace.ended_at,
    }


def _trace_of(data: dict[str, object]) -> Trace:
    events = cast("list[dict[str, object]]", data["events"])
    return Trace(
        id=str(data["id"]),
        session=str(data["session"]),
        harness=str(data["harness"]),
        version=str(data["version"]),
        task=str(data["task"]),
        status=cast("Literal['ok', 'error', 'cancelled']", data["status"]),
        result=cast("str | None", data["result"]),
        events=tuple(
            Event(str(e["kind"]), float(cast("float", e["at"])), MappingProxyType(cast("dict[str, object]", e["data"])))
            for e in events
        ),
        cost=Cost(**cast("dict[str, int]", data["cost"])),
        environment=MappingProxyType(cast("dict[str, object]", data["environment"])),
        started_at=float(cast("float", data["started_at"])),
        ended_at=float(cast("float", data["ended_at"])),
    )


def git_quietly(
    folder: Path, *args: str, stdin: bytes | None = None, index_lock: Path | None = None, stop: bool = True
) -> subprocess.CompletedProcess[bytes]:
    """``git args`` in ``folder``: no hook of the person's runs; stopped after ``GIT_TIMEOUT`` (``WorkspaceError``).

    A command the person runs and waits on (``stop=False``: ``undo``'s revert) isn't stopped.

    It takes no optional lock (``git status`` doesn't write the index), so stopping it leaves none.
    A command that must lock the index names its ``index_lock``: stopped, the lock it took is removed.
    """
    held = index_lock is not None and index_lock.exists()
    command = ["git", *QUIET_GIT, *args]
    with subprocess.Popen(
        command,
        cwd=folder,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        start_new_session=True,
    ) as process:
        try:
            out, err = process.communicate(stdin if stdin is not None else b"", timeout=GIT_TIMEOUT if stop else None)
        except subprocess.TimeoutExpired as error:
            # what git started (a filter) goes too, else it keeps the pipes open
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            if index_lock is not None and not held:
                index_lock.unlink(missing_ok=True)
            raise WorkspaceError(f"git {' '.join(args)}: took over {GIT_TIMEOUT:g}s, stopped") from error
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def _git(folder: Path, *args: str, stdin: bytes | None = None, index_lock: Path | None = None) -> bytes:
    result = git_quietly(folder, *args, stdin=stdin, index_lock=index_lock)
    if result.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args)}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout
