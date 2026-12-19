"""Workspace repos on this machine: ``ai-workspace.yaml``, the bare clones, the worktrees.

- **The clone** of a workspace repo is ``$XDG_STATE_HOME/ai-workspace/repos/<name>-<hash>/``: bare,
  one per repo (the hash is of its URL or path), shared by every project. Its remote ``origin`` is
  fetched into ``refs/remotes/origin/*`` only, so a fetch never moves a branch of the person's.
- **A worktree** of the clone is an import: the files only, on a branch of its own
  (``<user>/<project>`` by default). Deleting its folder loses only uncommitted edits;
  ``add_worktree`` makes it again on the same branch.
- **Its state** is ``$XDG_STATE_HOME/ai-workspace/worktrees/<worktree-id>/``, the id a hash of the
  worktree's path and its clone: two projects importing one repo keep their state apart, and none
  of it is ever in a repo.

Nothing here commits, rewrites or pushes: the clone is fetched and a worktree made on its branch.
"""

from __future__ import annotations
import fnmatch
import hashlib
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import cast
import yaml

CONFIG_FILE: str
"""The one file of a workspace repo the core reads; always frozen."""
REMOTE: str
"""The clone's remote: the workspace repo."""
IMPORTS: str
"""Where a project's imports are: ``<project>/.ai-workspace/imports/<name>/``, each a worktree."""
BRANCH_FILE: str
"""The file of a worktree's state that names its own branch, the one ``add_worktree`` made it on."""
HARNESSES_FILE: str
"""The file of a worktree's state that lists the harnesses set up for it (by ``add``), one per line."""
FOLDER_FILE: str
"""The file of a worktree's state that names its folder, so an import whose folder was deleted is still listed."""

class WorkspaceError(Exception):
    """A workspace repo, its config or git refused something; the message says what to do."""

@dataclass(frozen=True)
class Config:
    """A workspace repo's ``ai-workspace.yaml``: what is frozen, and its update modules' settings."""

    frozen: tuple[str, ...] = ...
    updates: Mapping[str, Mapping[str, object]] = ...
    harness: tuple[str, ...] = ...
    """The harnesses whose format the workspace's files are in (``harness:``, one name or a list); ``()``: unsaid."""

    def is_frozen(self, path: str) -> bool:
        """Whether sessions and modules must leave ``path`` (relative, with ``/``) as it is."""
        ...

def parse_config(text: str | None, always_frozen: Sequence[str] = ...) -> Config:
    """``ai-workspace.yaml``'s text (``None`` when the repo has none) as a ``Config``.

    ``harness`` names the harness (or harnesses) whose format the files are in. ``frozen`` lists
    paths (``dir/`` for a folder, globs allowed); ``ai-workspace.yaml`` and
    ``always_frozen`` (the harness's own files) are frozen whatever it says. ``updates`` maps each
    module's name to its settings: ``entrypoint`` (``package.module:NAME``) or ``uses`` (a built-in
    module's name, for another instance of it), and ``config`` (a mapping), all optional.
    ``WorkspaceError`` naming the key for anything else.
    """
    ...

def load_config(worktree: Path, always_frozen: Sequence[str] = ...) -> Config:
    """The worktree's ``ai-workspace.yaml`` as it is on disk (see ``parse_config``)."""
    ...

def state_home() -> Path:
    """``$XDG_STATE_HOME/ai-workspace``; ``~/.local/state/ai-workspace`` when it is unset or relative."""
    ...

def repos_home() -> Path:
    """Where the bare clones are."""
    ...

@dataclass(frozen=True)
class Worktree:
    """A worktree of a workspace repo's clone: its folder, the clone and its id."""

    folder: Path
    clone: Path
    id: str

    @property
    def state(self) -> Path:
        """Its state folder on this machine (not made here)."""
        ...

    @property
    def own_branch(self) -> str | None:
        """The branch ``add_worktree`` made or found it on; ``None`` if none is recorded."""
        ...

    @property
    def harnesses(self) -> tuple[str, ...]:
        """The harnesses ``add`` set up for it, in order."""
        ...

def import_folder(project: Path, name: str) -> Path:
    """Where the import ``name`` of ``project`` is: ``.ai-workspace/imports/<name>/``."""
    ...

def worktree_id(folder: Path, clone: Path) -> str:
    """16 hex digits of a hash of the worktree's path and its clone's."""
    ...

def find_worktree(folder: Path) -> Worktree | None:
    """``folder`` as a worktree of a clone in ``repos_home()``, if it is the top of one; else ``None``."""
    ...

def imports(project: Path) -> dict[str, Worktree | None]:
    """The project's imports by name (``.ai-workspace/imports/<name>/``); ``None`` for a folder that isn't one.

    A folder whose name can't be an import's (``.claude-plugin/``) isn't listed.

    An import whose folder was deleted is listed too (``None``), from the folder its state on this
    machine records, so it isn't forgotten: ``add`` makes it again on its branch.
    """
    ...

def check_name(name: str) -> str:
    """``name`` if it can name a folder (letters, digits, ``.``, ``_``, ``-``; at most 64), else ``WorkspaceError``."""
    ...

def repo_name(repo: str) -> str:
    """A repo's name from its URL or path: its last part without ``.git`` (``team-agent.git`` gives ``team-agent``)."""
    ...

def default_branch_name(project: Path) -> str:
    """``<user>/<project>``: the local part of the person's git email (else ``$USER``) and the project's folder name."""
    ...

def check_branch(branch: str) -> str:
    """``branch`` if git can name a branch so, else ``WorkspaceError``."""
    ...

def clone_folder(repo: str, name: str) -> Path:
    """The clone of ``repo`` on this machine: ``repos/<name>-<12 hex digits of repo>/``."""
    ...

def clone_or_fetch(repo: str, name: str) -> Path:
    """The bare clone of ``repo``, made if it isn't there, else fetched; its folder.

    A clone left half-made is completed. ``origin/HEAD`` follows the repo's default branch.
    ``WorkspaceError`` if git can't reach the repo.
    """
    ...

def default_branch(clone: Path) -> str:
    """The repo's default branch as last fetched (``main``, say); ``WorkspaceError`` if it has none."""
    ...

def add_worktree(clone: Path, folder: Path, branch: str) -> Worktree:
    """The worktree of ``clone`` at ``folder`` on ``branch``, made if it isn't there.

    A new branch starts at the repo's default branch, without tracking it. A branch the clone has
    already (a worktree whose folder was deleted) is checked out as it is. An existing worktree of
    ``clone`` at ``folder`` is kept as it is, whatever it has checked out. ``WorkspaceError`` if
    ``folder`` is something else, or ``branch`` is checked out in another worktree.
    """
    ...

def current_branch(folder: Path) -> str | None:
    """The branch checked out at ``folder``; ``None`` when ``HEAD`` is detached."""
    ...

def mid_merge(folder: Path) -> bool:
    """Whether the repo or worktree at ``folder`` is in the middle of a merge (a cherry-pick or revert too)."""
    ...
