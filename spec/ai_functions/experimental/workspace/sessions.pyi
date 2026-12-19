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

CHANGED: str
"""The kind of the event for a file of the worktree changed during a turn."""
TEXT_LIMIT: int
"""A changed file's text is kept up to this many bytes."""
TRACES: str
"""A session's traces, in its folder."""
SESSIONS: str
START: str
SEEN: str
COMMITS: str
"""In the state: one line per commit a session made, naming the session."""
LEFT: str
"""In the state: what sessions' ends left uncommitted, and why, for the next start to name."""
END: str
GIT_TIMEOUT: float
"""Seconds any one git command may take here; one that takes longer is stopped and its work left."""
QUIET_GIT: tuple[str, ...]
"""Before every git command here: none of the person's git hooks (any of them) or fsmonitor runs."""

@dataclass(frozen=True)
class Cost:
    """What a turn cost: tokens, dollars if known, seconds."""

    input_tokens: int = ...
    output_tokens: int = ...
    cache_read_tokens: int = ...
    cache_write_tokens: int = ...
    dollars: float | None = ...
    seconds: float = ...

    def __add__(self, other: Cost) -> Cost:
        """The two costs together; dollars stay unknown only when both are."""
        ...

@dataclass(frozen=True)
class Event:
    """One thing that happened in a turn: ``model_call``, ``tool_call`` or ``workspace.changed``."""

    kind: str
    at: float
    data: Mapping[str, object] = ...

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

def start_session(worktree: Path, session: str, *, harness: str, environment: Mapping[str, object]) -> None:
    """Record that ``session`` of ``harness`` started in ``worktree``: the worktree's files as they are now.

    Again for a session that hasn't ended does nothing. For one that ended (resumed), its end is
    dropped and its files are taken as they are now: what changed meanwhile wasn't its.
    """
    ...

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
    ...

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
    ...

def record_commit(worktree: Path, commit: str, by: str, **data: object) -> None:
    """Keep in ``commits.jsonl`` that ``by`` (``undo``, an update module) made ``commit``, for ``log`` to say."""
    ...

def title(paths: Sequence[str]) -> str:
    """A commit's title from the files it changes: ``update release skill``, ``update docs/a.md``, ``update 3 files``.

    The files of one skill (``skills/<name>/``), agent or command are named by it.
    """
    ...

REFUSED: str
BEFORE: str
UNCOMMITTED: str
"""In ``start.json``: the worktree's files uncommitted when the session started (or was resumed)."""

def commit_paths(worktree: Path, paths: Sequence[str], message: str) -> str:
    """Commit ``paths`` (as they are now, deleted ones too) and only them on the worktree's branch; the commit.

    What else is staged stays staged; no git hook runs, nothing is signed, each git command is
    stopped after ``GIT_TIMEOUT``. Never amends. ``WorkspaceError`` if git refuses or is stopped.
    """
    ...

def at_head(worktree: Path, path: str) -> str | None:
    """The file's text at ``HEAD``; ``None`` when it isn't there."""
    ...

def commits(worktree: Path) -> dict[str, Mapping[str, object]]:
    """What made the commits ``worktree``'s sessions and commands made, by id.

    A session's has ``session`` and ``harness``; any other's ``by`` (``undo``, with ``reverted``).
    """
    ...

def left_uncommitted(worktree: Path) -> dict[str, str]:
    """What a session's end left uncommitted, and why, of what still is."""
    ...

def uncommitted(worktree: Path, paths: Sequence[str] = ...) -> set[str]:
    """The worktree's files (of ``paths`` only, if given) that differ from ``HEAD``, untracked ones included."""
    ...

def read_traces(worktree: Path, session: str | None = ...) -> list[Trace]:
    """The traces kept for ``worktree`` (of ``session`` only, if given: its file alone is read), oldest first."""
    ...

def open_sessions(worktree: Path) -> dict[str, Mapping[str, object]]:
    """The sessions of ``worktree`` whose start is recorded and not their end: their start records, by id."""
    ...

def session_folder(state: Path, session: str) -> Path:
    """``<state>/sessions/<session>/``; ``WorkspaceError`` for an id that can't name a folder."""
    ...

def files_now(worktree: Path) -> dict[str, str]:
    """Each file of the worktree (tracked, or untracked and not ignored) by its sha256."""
    ...

def git_quietly(
    folder: Path, *args: str, stdin: bytes | None = ..., index_lock: Path | None = ..., stop: bool = ...
) -> subprocess.CompletedProcess[bytes]:
    """``git args`` in ``folder``: no hook of the person's runs; stopped after ``GIT_TIMEOUT`` (``WorkspaceError``).

    A command the person runs and waits on (``stop=False``: ``undo``'s revert) isn't stopped.

    It takes no optional lock (``git status`` doesn't write the index), so stopping it leaves none.
    A command that must lock the index names its ``index_lock``: stopped, the lock it took is removed.
    """
    ...
