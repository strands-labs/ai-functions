"""The Claude Code harness: the workspace repo is a plugin, loaded in place from the worktree.

``setup`` gives the project:

- ``CLAUDE.md``: ``@.ai-workspace/imports/<name>/INSTRUCTIONS.md``, when the workspace has that file;
- ``.claude/settings.json`` (committed with the project): the repo's own marketplace (its git URL)
  and its plugin enabled, so a teammate without the tool gets it read-only;
- ``.ai-workspace/imports/.claude-plugin/marketplace.json``: the project's own marketplace, its
  imports folder, named for the project (``ai-workspace-<hash of its path>``), listing each
  import's plugin (``"source": "./<import>"``);
- ``.claude/settings.local.json`` (the person's own): that marketplace, as a local directory, with
  the plugin enabled from it and turned off from the repo's marketplace, and the hooks that run
  ``ai-workspace native-hook`` on ``SessionStart``, ``Stop`` and ``SessionEnd``.

Claude Code keeps one marketplace per name on a machine (``~/.claude/plugins/known_marketplaces.json``),
and a session loads the source it knew when it started: under the repo's own name, a project would
load whichever copy was known last (another project's worktree, or a read-only install). A name of
the project's own is always this worktree. Claude Code takes a marketplace only under the name its
``marketplace.json`` gives, and a plugin only from inside its folder (no ``..`` or links), hence the
imports folder. What an earlier ``add`` wrote instead (the worktree under the repo's name) is taken
out, when it is still as written.

A workspace without ``.claude-plugin/marketplace.json`` gets one listing the plugin itself
(``"source": "./"``), committed alone on the worktree's own branch; never on another branch,
while git is mid-merge there, or over a deletion of it that isn't committed.

**Observing** (``native_hook``): each hook's input names the session and its transcript. For each
import of the project set up for Claude Code, ``SessionStart`` reports the session's start and
returns the start line and the context; ``Stop`` and ``SessionEnd`` read the transcript's whole
lines since the offset recorded for that worktree (advanced only once its turns are kept, so a
hook that failed is caught up by the next) and report each of the person's prompts, with what
followed, as a turn; ``SessionEnd`` then reports the end. Claude Code runs ``Stop`` before the
turn's last messages are in the transcript, so at ``Stop`` the offset stays at the last turn's
prompt: the next hook reads that turn again, whole, and ``record_turn`` replaces it (a last turn
with no events yet is kept with the turns before it, all read again). A turn with no events (a
command such as ``/reload-plugins``) is dropped. What it
keeps of a session, besides the core's, is ``<state>/sessions/<session>/claude-code.json``: the
transcripts' offsets and the pid of the ``claude`` that ran the hook (its parent), for ``running``.
"""

from __future__ import annotations
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast
from . import repos, sessions
from .harness import AddLines, MergeJson, ProjectFile
from .repos import WorkspaceError
from .sessions import Cost, Event, Trace

PLUGIN: str
MARKETPLACE: str
MARKETPLACE_MESSAGE: str
INSTRUCTIONS: str
MEMORY: str
SETTINGS: str
SETTINGS_LOCAL: str
HOOK_EVENTS: tuple[str, ...]
COMMANDS: tuple[str, ...]

def hook_command() -> str:
    """What the hooks run: ``native-hook`` of this very ``ai-workspace``, by its full path.

    Claude Code runs hooks with its own PATH (another app's, a terminal without the virtual
    environment), where a bare ``ai-workspace`` may not be found; a hook that isn't found fails
    silently, and nothing would be observed. So: the command that is running now (as invoked, not
    resolved, so ``~/.local/bin/ai-workspace`` survives an upgrade), else the one on PATH, else the bare name.
    """
    ...

DISABLE: str
"""``AI_WORKSPACE_DISABLE=1 claude``: the hooks do nothing in that session."""
OWN: str
"""What this harness keeps of a session, in its folder of the worktree's state."""
RESULT_LIMIT: int
"""A tool result's text is kept up to this many characters."""

class ClaudeCode:
    """The ``claude-code`` harness."""

    name: str
    frozen: tuple[str, ...]

    def workspace_name(self, read: Callable[[str], str | None]) -> str | None:
        """The plugin's ``name`` in ``.claude-plugin/plugin.json``; ``WorkspaceError`` when there is none."""
        ...

    def setup(self, project: Path, worktree: Path, name: str) -> Sequence[ProjectFile]:
        """What loading this import into Claude Code writes in the project."""
        ...

    def scaffold(self, name: str) -> Mapping[str, str]:
        """An empty plugin that lists itself as its marketplace, with ``INSTRUCTIONS.md`` and a ``skills/`` folder."""
        ...

    def running(self, worktree: Path) -> bool:
        """Whether a Claude Code session whose start was reported, with no end, is running in ``worktree`` now."""
        ...

HARNESS: ClaudeCode

def refuse_a_second(project: Path, plugin: str, name: str) -> None:
    """``WorkspaceError`` if the project's marketplace lists ``plugin`` from another import than ``name``.

    Claude Code loads one plugin of a name in a project; ``add`` asks before it makes the worktree.
    """
    ...

def project_marketplace(project: Path) -> str:
    """The name of the project's own marketplace: ``ai-workspace-`` and a hash of its path, the same on each ``add``."""
    ...

def native_hook(payload: Mapping[str, object], environ: Mapping[str, str]) -> str:
    """Observe a hook's event in each import of the project set up for Claude Code; what to print (maybe nothing).

    Under ``AI_WORKSPACE_DISABLE`` (anything but empty or ``0``) it does nothing. An import that
    fails is skipped (its next hook catches up) and the others are still observed.
    """
    ...

def imports_of(project: Path) -> dict[str, repos.Worktree]:
    """The project's imports set up for Claude Code, by name."""
    ...

def observe(worktree: Path, name: str, event: str, session: str, payload: Mapping[str, object]) -> str | None:
    """Report ``event`` of ``session`` in ``worktree`` (imported as ``name``); at ``SessionStart``, its start line."""
    ...

def start_line(worktree: Path, name: str, session: str | None = ...) -> str:
    """``ai-workspace: observing; team-agent 1a2b3c4 on person/app (1 uncommitted file; 2 new upstream commits)``.

    What a session's end left uncommitted, and still is, is named too: ``left uncommitted: a.md (frozen)``;
    and a Claude Code session running in the worktree other than ``session``.
    """
    ...

def context(found: Mapping[str, repos.Worktree], project: Path) -> str:
    """The session's context for the agent: where the workspaces' and the project's files are; edit them if asked."""
    ...

def read_entries(path: Path, offset: int) -> tuple[list[Mapping[str, object]], list[int], int]:
    """The transcript's whole lines from ``offset`` as entries (a line that isn't a JSON object is skipped).

    With them, the offset each starts at, and their end. A line still being written is left for the
    next hook. A transcript shorter than ``offset`` (rewritten) is read from its start.
    """
    ...

def prompt_of(entry: Mapping[str, object]) -> str | None:
    """The person's prompt, if ``entry`` is one: a ``user`` text, not a tool's result, meta or an interrupt."""
    ...
