"""Harnesses and what they set up in a project.

A harness's ``setup`` returns ``ProjectFile`` changes: lines added if missing, keys merged into a
JSON file, a file created if it doesn't exist. ``plan`` works out, file by file, what of them is
still missing, without writing; ``write`` writes that after the person's yes, and refuses a file
that changed since it was shown. A key the person set differently is shown and kept; one an earlier
version wrote and no longer wants is removed, only if it is still exactly as written. Nothing here
commits, stages or pushes.

Harnesses are installed packages, found by name in the ``ai_functions.experimental.workspace.harnesses``
entry point group.
"""

from __future__ import annotations
import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol, cast
from .repos import WorkspaceError

ENTRY_POINTS: str
DEFAULT: str

@dataclass(frozen=True)
class AddLines:
    """Add each of these lines to the file if it hasn't it (making the file if missing)."""

    lines: tuple[str, ...]

@dataclass(frozen=True)
class MergeJson:
    """Merge these keys into the JSON object in the file: missing keys and list items are added, nothing else."""

    keys: Mapping[str, object]
    stale: Mapping[tuple[str, ...], object] = ...
    """Keys an earlier version wrote, by their path (``("enabledPlugins", "a@b")``): removed first, each only if
    its value is still this one."""

@dataclass(frozen=True)
class CreateFile:
    """Create the file with this text, only if it doesn't exist."""

    text: str

@dataclass(frozen=True)
class ProjectFile:
    """A file of the project (``path`` relative to its top, with ``/``) and the change to it."""

    path: str
    change: AddLines | MergeJson | CreateFile

class Harness(Protocol):
    """The agent's program: how a workspace is loaded in a project, and whether a session of it runs in a worktree.

    It reports its sessions itself, from its own program or hooks: ``start_session``,
    ``record_turn`` and ``end_session`` (``ai_functions.experimental.workspace.sessions``).
    """

    name: str
    frozen: tuple[str, ...]
    """Its own files in a workspace repo (``dir/`` for a folder): always frozen (sessions and modules leave them)."""

    def workspace_name(self, read: Callable[[str], str | None]) -> str | None:
        """The workspace's name by this harness (``None``: it gives none); ``WorkspaceError`` if it can't load it.

        ``read`` gives the text of a file of the workspace repo (a path relative to its top), or ``None``.
        """
        ...

    def setup(self, project: Path, worktree: Path, name: str) -> Sequence[ProjectFile]:
        """What the project needs to load the worktree, imported as ``name``."""
        ...

    def running(self, worktree: Path) -> bool:
        """Whether a session of this harness is running in ``worktree`` now."""
        ...

    def scaffold(self, name: str) -> Mapping[str, str]:
        """The starting files of a new, empty workspace called ``name``: path (relative, with ``/``) to text."""
        ...

def load_harness(name: str) -> Harness:
    """The installed harness called ``name``; ``WorkspaceError`` naming the installed ones if there is none."""
    ...

@dataclass(frozen=True)
class Planned:
    """What ``write`` will do to one file: its text before (``None``: missing) and after, what is added and kept."""

    path: str
    before: str | None
    after: str
    added: tuple[str, ...]
    kept: tuple[str, ...] = ...
    """Keys the person set differently from what the harness wanted: shown, left as they are."""
    removed: tuple[str, ...] = ...
    """Keys an earlier version wrote, still as it wrote them, that are taken out."""

def plan(project: Path, files: Sequence[ProjectFile]) -> list[Planned]:
    """What of ``files`` is still missing in ``project``, one entry per file (in order) with something to add or show.

    ``WorkspaceError``, writing nothing, if a file to merge into isn't a JSON object.
    """
    ...

def write(project: Path, planned: Sequence[Planned]) -> list[str]:
    """Write ``planned`` in ``project``; the paths written. ``WorkspaceError``, writing nothing, if one changed."""
    ...
