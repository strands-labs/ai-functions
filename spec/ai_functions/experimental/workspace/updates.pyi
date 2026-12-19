"""Update modules: a module improves a workspace from many sessions, on a scratch copy.

``ai-workspace update <module>`` (``propose``, then ``Proposal.commit`` or ``Proposal.put_back``):

1. refuses while a session is running in the worktree (any harness set up for it says so), and
   off the worktree's own branch or mid-merge, where nothing is committed;
2. runs the module on a scratch copy of the worktree's files, outside any repo, with the
   worktree's traces;
3. refuses if it changed a frozen file (``ai-workspace.yaml`` at ``HEAD``, the harnesses' own
   files), a file with uncommitted edits in the worktree (or changed there while it ran), an
   ignored one, or one under a symlinked folder;
4. writes its changes into the worktree, for the diff and its notes to be shown; then commits only
   those files on the own branch (yes), or puts them back (anything else). A file someone edited
   meanwhile is never overwritten: it is left as it is, and not committed.

The module's state folder is given to each run as a copy, kept only when the run's changes are
committed or it changed nothing.

``improve`` is built in; any other module is named in ``ai-workspace.yaml`` with an ``entrypoint``
of an installed package (``package.module:NAME``, an ``UpdateModule``).
"""

from __future__ import annotations
import asyncio
import difflib
import fcntl
import hashlib
import importlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import IO, Protocol, cast
from . import harness as harnesses
from . import repos, sessions
from .repos import WorkspaceError
from .sessions import Trace

IMPROVE: str
MODULES: str
"""The folder of a worktree's state holding each module's own folder (``UpdateContext.state``)."""
SEEN_FILE: str
"""In a module's state folder: the ids of the turns ``improve`` has read, one per line."""
MAX_SESSIONS: int
"""The most sessions ``improve`` gives its agent in one run (the newest; the others wait for the next)."""
DEFAULT_COMMAND: tuple[str, ...]
"""``improve``'s command by default; ``{instructions}`` is replaced (without it, they go on stdin), and
``{sessions}`` by the folder of the sessions' files."""
DEFAULT_TIMEOUT: float
GOAL_VARIABLE: str
SESSIONS_VARIABLE: str
ARGUMENTS_LIMIT: int
"""A tool call's arguments are given ``improve``'s agent up to this many characters (a big Write's)."""

@dataclass(frozen=True)
class WorkspaceCopy:
    """A scratch copy of the worktree's files for one run of a module: its folder, and the commit it is of."""

    root: Path
    base: str

@dataclass(frozen=True)
class Option:
    """A setting a module reads from its ``config``, declared so a person can see it."""

    name: str
    description: str = ...
    default: object = ...

class UpdateContext(Protocol):
    """What a module's strategy may use for one run."""

    @property
    def goal(self) -> str | None:
        """What the person asked for (``-p TEXT``), if anything."""
        ...

    @property
    def config(self) -> Mapping[str, object]:
        """Its ``config`` in ``ai-workspace.yaml``, with this run's options (``session``) over it."""
        ...

    @property
    def frozen(self) -> tuple[str, ...]:
        """What it must not change (``dir/`` for a folder, globs allowed); a run that does is refused."""
        ...

    def traces(self, *, limit: int | None = ..., session: str | None = ...) -> Sequence[Trace]:
        """The worktree's traces (of ``session`` only, if given), newest first, at most ``limit``."""
        ...

    @property
    def state(self) -> Path:
        """Its own folder on this machine, kept between runs: a run's, if its changes are committed or it made none."""
        ...

    def note(self, text: str) -> None:
        """Say something to the person, shown with the diff."""
        ...

class UpdateStrategy(Protocol):
    """Edits the copy (or makes another) and returns it; returned unchanged, there is no update."""

    async def __call__(self, copy: WorkspaceCopy, context: UpdateContext) -> WorkspaceCopy:
        """Run the update on ``copy``; the copy to keep."""
        ...

@dataclass(frozen=True)
class UpdateModule:
    """An update module: its name, version and strategy, and the options it reads."""

    name: str
    version: str
    strategy: UpdateStrategy
    description: str = ...
    options: tuple[Option, ...] = ...

INSTRUCTIONS: str
SESSIONS: str

async def improve(copy: WorkspaceCopy, context: UpdateContext) -> WorkspaceCopy:
    """The built-in module: an agent (``config.command``, ``claude -p`` by default) edits the copy from sessions.

    The sessions it gives the agent are files in a folder of their own, outside the copy, removed after.
    """
    ...

IMPROVE_MODULE: UpdateModule

def load_module(name: str, config: repos.Config) -> UpdateModule:
    """The module ``ai-workspace.yaml`` calls ``name`` (``improve`` is built in); ``WorkspaceError`` if none."""
    ...

@dataclass
class Proposal:
    """A module's changes, written into the worktree, waiting for the person's yes."""

    worktree: repos.Worktree
    module: UpdateModule
    paths: tuple[str, ...]
    before: dict[str, _Saved | None]
    written: dict[str, _Key | None]
    notes: tuple[str, ...]
    made: list[Path] = ...
    state: tuple[Path, Path] | None = ...
    """The module's state as this run left it, and its folder: kept only if the changes are committed."""
    lock: IO[str] | None = ...
    """Held until the run is settled: another ``update`` of the module waits for none, it is refused."""

    def diff(self) -> str:
        """The changes, file by file, as a unified diff (a binary file or link only named)."""
        ...

    def put_back(self) -> list[str]:
        """Each file as it was, unless someone changed it since it was written; those, left as they are.

        The module's state is as it was before the run, too.
        """
        ...

    def commit(self) -> str:
        """Commit the files on the own branch (only them); the commit.

        Until the commit is made, anything that stops it (a refusal, an error, ^C) puts every file back
        first, and the files it couldn't put back (changed since) are named. Once made, nothing is put back.
        """
        ...

@dataclass(frozen=True)
class Unchanged:
    """A module's run that changed nothing, and what it said."""

    notes: tuple[str, ...] = ...

def propose(
    worktree: repos.Worktree, name: str, *, goal: str | None = ..., options: Mapping[str, object] | None = ...
) -> Proposal | Unchanged:
    """Steps 1-4 up to the yes: run module ``name`` on a scratch copy, check, write; ``Unchanged`` if nothing to."""
    ...
