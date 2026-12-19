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

ENTRY_POINTS = "ai_functions.experimental.workspace.harnesses"
DEFAULT = "claude-code"


@dataclass(frozen=True)
class AddLines:
    """Add each of these lines to the file if it hasn't it (making the file if missing)."""

    lines: tuple[str, ...]


@dataclass(frozen=True)
class MergeJson:
    """Merge these keys into the JSON object in the file: missing keys and list items are added, nothing else."""

    keys: Mapping[str, object]
    stale: Mapping[tuple[str, ...], object] = field(default_factory=dict)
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
    found = {point.name: point for point in entry_points(group=ENTRY_POINTS)}
    if name not in found:
        raise WorkspaceError(f"no harness {name!r} is installed (installed: {', '.join(sorted(found)) or 'none'})")
    return cast("Harness", found[name].load())


@dataclass(frozen=True)
class Planned:
    """What ``write`` will do to one file: its text before (``None``: missing) and after, what is added and kept."""

    path: str
    before: str | None
    after: str
    added: tuple[str, ...]
    kept: tuple[str, ...] = field(default=())
    """Keys the person set differently from what the harness wanted: shown, left as they are."""
    removed: tuple[str, ...] = field(default=())
    """Keys an earlier version wrote, still as it wrote them, that are taken out."""


def plan(project: Path, files: Sequence[ProjectFile]) -> list[Planned]:
    """What of ``files`` is still missing in ``project``, one entry per file (in order) with something to add or show.

    ``WorkspaceError``, writing nothing, if a file to merge into isn't a JSON object.
    """
    paths: dict[str, list[ProjectFile]] = {}
    for file in files:
        paths.setdefault(file.path, []).append(file)
    found: list[Planned] = []
    for path, changes in paths.items():
        target = _inside(project, path)
        before = target.read_text(encoding="utf-8") if target.is_file() else None
        text = before
        added: list[str] = []
        kept: list[str] = []
        removed: list[str] = []
        for file in changes:
            text = _apply(path, text, file.change, added, kept, removed)
        if added or kept or removed:
            found.append(Planned(path, before, text or "", tuple(added), tuple(kept), tuple(removed)))
    return found


def write(project: Path, planned: Sequence[Planned]) -> list[str]:
    """Write ``planned`` in ``project``; the paths written. ``WorkspaceError``, writing nothing, if one changed."""
    for entry in planned:
        target = _inside(project, entry.path)
        now = target.read_text(encoding="utf-8") if target.is_file() else None
        if now != entry.before:
            raise WorkspaceError(f"{entry.path} changed since it was shown; nothing was written: run it again")
    written: list[str] = []
    for entry in planned:
        if entry.after == entry.before:
            continue
        target = _inside(project, entry.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(entry.after, encoding="utf-8")
        written.append(entry.path)
    return written


def _inside(project: Path, path: str) -> Path:
    if path.startswith("/") or ".." in path.split("/") or not path:
        raise WorkspaceError(f"{path!r} isn't a path inside the project")
    return project / path


def _apply(
    path: str,
    text: str | None,
    change: AddLines | MergeJson | CreateFile,
    added: list[str],
    kept: list[str],
    removed: list[str],
) -> str | None:
    if isinstance(change, CreateFile):
        if text is not None:
            return text
        added.append("(new file)")
        return change.text
    if isinstance(change, AddLines):
        have = {line.strip() for line in (text or "").splitlines()}
        missing = [line for line in dict.fromkeys(change.lines) if line not in have]
        if not missing:
            return text
        out = text or ""
        if out and not out.endswith("\n"):
            out += "\n"
        added.extend(missing)
        return out + "".join(line + "\n" for line in missing)
    try:
        data: object = json.loads(text) if text is not None and text.strip() else {}
    except ValueError as error:
        raise WorkspaceError(f"{path} isn't JSON ({error}); fix it, then run it again") from error
    if not isinstance(data, dict):
        raise WorkspaceError(f"{path} isn't a JSON object; fix it, then run it again")
    count = len(added) + len(removed)
    _remove(cast("dict[str, object]", data), change.stale, removed)
    _merge(cast("dict[str, object]", data), change.keys, "", added, kept)
    return text if len(added) + len(removed) == count else json.dumps(data, indent=2) + "\n"


def _remove(have: dict[str, object], stale: Mapping[tuple[str, ...], object], removed: list[str]) -> None:
    for path, value in stale.items():
        parent: object = have
        for key in path[:-1]:
            parent = cast("dict[str, object]", parent).get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict) and path and path[-1] in parent and parent[path[-1]] == value:
            del cast("dict[str, object]", parent)[path[-1]]
            removed.append(f"{'.'.join(path)}: {json.dumps(value)}")


def _merge(have: dict[str, object], want: Mapping[str, object], where: str, added: list[str], kept: list[str]) -> None:
    for key, value in want.items():
        here = f"{where}.{key}" if where else key
        if key not in have:
            if isinstance(value, Mapping) and value:
                have[key] = {}
            elif isinstance(value, list) and value:
                have[key] = []
            else:
                have[key] = copy.deepcopy(value)
                added.append(f"{here}: {json.dumps(value)}")
                continue
        now = have[key]
        if isinstance(value, Mapping) and isinstance(now, dict):
            _merge(cast("dict[str, object]", now), cast("Mapping[str, object]", value), here, added, kept)
        elif isinstance(value, list) and isinstance(now, list):
            items = cast("list[object]", now)
            for item in cast("list[object]", value):
                if item not in items:
                    items.append(copy.deepcopy(item))
                    added.append(f"{here}: + {json.dumps(item)}")
        elif now != value:
            kept.append(f"{here}: kept {json.dumps(now)} (it would be {json.dumps(value)})")
