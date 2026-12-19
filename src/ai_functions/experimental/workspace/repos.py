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

CONFIG_FILE = "ai-workspace.yaml"
"""The one file of a workspace repo the core reads; always frozen."""
REMOTE = "origin"
"""The clone's remote: the workspace repo."""
IMPORTS = ".ai-workspace/imports"
"""Where a project's imports are: ``<project>/.ai-workspace/imports/<name>/``, each a worktree."""
BRANCH_FILE = "branch"
"""The file of a worktree's state that names its own branch, the one ``add_worktree`` made it on."""
HARNESSES_FILE = "harnesses"
"""The file of a worktree's state that lists the harnesses set up for it (by ``add``), one per line."""
FOLDER_FILE = "folder"
"""The file of a worktree's state that names its folder, so an import whose folder was deleted is still listed."""
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class WorkspaceError(Exception):
    """A workspace repo, its config or git refused something; the message says what to do."""


# --- ai-workspace.yaml -------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """A workspace repo's ``ai-workspace.yaml``: what is frozen, and its update modules' settings."""

    frozen: tuple[str, ...] = (CONFIG_FILE,)
    updates: Mapping[str, Mapping[str, object]] = field(default_factory=lambda: MappingProxyType({}))
    harness: tuple[str, ...] = ()
    """The harnesses whose format the workspace's files are in (``harness:``, one name or a list); ``()``: unsaid."""

    def is_frozen(self, path: str) -> bool:
        """Whether sessions and modules must leave ``path`` (relative, with ``/``) as it is."""
        return any(_matches(pattern, path) for pattern in self.frozen)


def _matches(pattern: str, path: str) -> bool:
    """``dir/`` matches everything below it; any other pattern the path itself, as a glob."""
    if pattern.endswith("/"):
        return fnmatch.fnmatchcase(path, pattern + "*")
    return fnmatch.fnmatchcase(path, pattern)


def parse_config(text: str | None, always_frozen: Sequence[str] = ()) -> Config:
    """``ai-workspace.yaml``'s text (``None`` when the repo has none) as a ``Config``.

    ``harness`` names the harness (or harnesses) whose format the files are in. ``frozen`` lists
    paths (``dir/`` for a folder, globs allowed); ``ai-workspace.yaml`` and
    ``always_frozen`` (the harness's own files) are frozen whatever it says. ``updates`` maps each
    module's name to its settings: ``entrypoint`` (``package.module:NAME``) or ``uses`` (a built-in
    module's name, for another instance of it), and ``config`` (a mapping), all optional.
    ``WorkspaceError`` naming the key for anything else.
    """
    base = (CONFIG_FILE, *always_frozen)
    if text is None:
        return Config(frozen=base)
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise WorkspaceError(f"{CONFIG_FILE}: not valid YAML: {error}") from error
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise WorkspaceError(f"{CONFIG_FILE}: expected a mapping of keys")
    raw = cast("dict[object, object]", data)
    if "modules" in raw:
        raise WorkspaceError(f"{CONFIG_FILE}: `modules` is now called `updates` (the update modules)")
    unknown = sorted(str(key) for key in raw if key not in {"harness", "frozen", "updates"})
    if unknown:
        raise WorkspaceError(f"{CONFIG_FILE}: unknown key(s) {', '.join(unknown)}")
    named = raw.get("harness")
    harness = [named] if isinstance(named, str) else named if named is not None else []
    if (
        not isinstance(harness, list)
        or not harness
        and named is not None
        or not all(isinstance(h, str) and h for h in cast("list[object]", harness))
    ):
        raise WorkspaceError(f"{CONFIG_FILE}.harness: expected a harness's name, or a list of them")
    frozen = raw.get("frozen") or []
    if not isinstance(frozen, list) or not all(isinstance(p, str) and p for p in cast("list[object]", frozen)):
        raise WorkspaceError(f"{CONFIG_FILE}.frozen: expected a list of paths")
    for pattern in cast("list[str]", frozen):
        if pattern.startswith("/") or ".." in pattern.split("/"):
            raise WorkspaceError(f"{CONFIG_FILE}.frozen: {pattern!r} must be a path inside the repo")
    modules = raw.get("updates") or {}
    if not isinstance(modules, dict):
        raise WorkspaceError(f"{CONFIG_FILE}.updates: expected a mapping of update modules' names to settings")
    found: dict[str, Mapping[str, object]] = {}
    for name, settings in cast("dict[object, object]", modules).items():
        where = f"{CONFIG_FILE}.updates.{name}"
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise WorkspaceError(f"{where}: a module's name is letters, digits, '.', '_' or '-'")
        settings = {} if settings is None else settings
        if not isinstance(settings, dict):
            raise WorkspaceError(f"{where}: expected a mapping (entrypoint or uses, config)")
        given = cast("dict[object, object]", settings)
        extra = sorted(str(key) for key in given if key not in {"entrypoint", "uses", "config"})
        if extra:
            raise WorkspaceError(f"{where}: unknown key(s) {', '.join(extra)}")
        entrypoint = given.get("entrypoint")
        if entrypoint is not None and (not isinstance(entrypoint, str) or ":" not in entrypoint):
            raise WorkspaceError(f"{where}.entrypoint: expected 'package.module:NAME'")
        kept: dict[str, object] = {} if entrypoint is None else {"entrypoint": entrypoint}
        if "uses" in given:
            if not isinstance(given["uses"], str):
                raise WorkspaceError(f"{where}.uses: expected the name of a built-in module")
            kept["uses"] = given["uses"]
        if "config" in given:
            config = {} if given["config"] is None else given["config"]
            if not isinstance(config, dict):
                raise WorkspaceError(f"{where}.config: expected a mapping")
            kept["config"] = config
        found[name] = MappingProxyType(kept)
    extra_frozen = tuple(dict.fromkeys(p for p in cast("list[str]", frozen) if p not in base))
    return Config(
        frozen=base + extra_frozen,
        updates=MappingProxyType(found),
        harness=tuple(dict.fromkeys(cast("list[str]", harness))),
    )


def load_config(worktree: Path, always_frozen: Sequence[str] = ()) -> Config:
    """The worktree's ``ai-workspace.yaml`` as it is on disk (see ``parse_config``)."""
    path = worktree / CONFIG_FILE
    try:
        text: str | None = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        text = None
    return parse_config(text, always_frozen)


# --- where things are --------------------------------------------------------------------------


def state_home() -> Path:
    """``$XDG_STATE_HOME/ai-workspace``; ``~/.local/state/ai-workspace`` when it is unset or relative."""
    value = os.environ.get("XDG_STATE_HOME", "")
    base = Path(value) if value and Path(value).is_absolute() else Path.home() / ".local" / "state"
    return base.resolve() / "ai-workspace"


def repos_home() -> Path:
    """Where the bare clones are."""
    return state_home() / "repos"


@dataclass(frozen=True)
class Worktree:
    """A worktree of a workspace repo's clone: its folder, the clone and its id."""

    folder: Path
    clone: Path
    id: str

    @property
    def state(self) -> Path:
        """Its state folder on this machine (not made here)."""
        return state_home() / "worktrees" / self.id

    @property
    def own_branch(self) -> str | None:
        """The branch ``add_worktree`` made or found it on; ``None`` if none is recorded."""
        try:
            found = (self.state / BRANCH_FILE).read_text().strip()
        except OSError:
            return None
        return found or None

    @property
    def harnesses(self) -> tuple[str, ...]:
        """The harnesses ``add`` set up for it, in order."""
        try:
            return tuple((self.state / HARNESSES_FILE).read_text().split())
        except OSError:
            return ()


def import_folder(project: Path, name: str) -> Path:
    """Where the import ``name`` of ``project`` is: ``.ai-workspace/imports/<name>/``."""
    return project.resolve() / IMPORTS / check_name(name)


def worktree_id(folder: Path, clone: Path) -> str:
    """16 hex digits of a hash of the worktree's path and its clone's."""
    return hashlib.sha256(f"{folder.resolve()}\n{clone.resolve()}".encode()).hexdigest()[:16]


def find_worktree(folder: Path) -> Worktree | None:
    """``folder`` as a worktree of a clone in ``repos_home()``, if it is the top of one; else ``None``."""
    folder = folder.resolve()
    if not (folder / ".git").is_file():
        return None
    result = _run(folder, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if result.returncode != 0:
        return None
    common = Path(result.stdout.decode().strip()).resolve()
    if common.parent != repos_home():
        return None
    return Worktree(folder, common, worktree_id(folder, common))


def imports(project: Path) -> dict[str, Worktree | None]:
    """The project's imports by name (``.ai-workspace/imports/<name>/``); ``None`` for a folder that isn't one.

    A folder whose name can't be an import's (``.claude-plugin/``) isn't listed.

    An import whose folder was deleted is listed too (``None``), from the folder its state on this
    machine records, so it isn't forgotten: ``add`` makes it again on its branch.
    """
    root = project.resolve() / IMPORTS
    folders = [f for f in root.iterdir() if f.is_dir() and _NAME.fullmatch(f.name)] if root.is_dir() else []
    found = {folder.name: find_worktree(folder) for folder in folders}  # not .claude-plugin/, the project's marketplace
    for name in _deleted_worktrees(root):
        found.setdefault(name, None)
    return dict(sorted(found.items()))


def _deleted_worktrees(root: Path) -> list[str]:
    """The names of imports under ``root`` whose recorded folder is gone (read from their state, no git run)."""
    names = []
    for record in sorted((state_home() / "worktrees").glob(f"*/{FOLDER_FILE}")):
        try:
            folder = Path(record.read_text().strip())
        except OSError:
            continue
        if folder.is_absolute() and not folder.exists() and _NAME.fullmatch(folder.name) and folder.parent == root:
            names.append(folder.name)
    return names


# --- names -------------------------------------------------------------------------------------


def check_name(name: str) -> str:
    """``name`` if it can name a folder (letters, digits, ``.``, ``_``, ``-``; at most 64), else ``WorkspaceError``."""
    if not _NAME.fullmatch(name):
        raise WorkspaceError(f"{name!r} can't name a workspace: use letters, digits, '.', '_' or '-' (at most 64)")
    return name


def repo_name(repo: str) -> str:
    """A repo's name from its URL or path: its last part without ``.git`` (``team-agent.git`` gives ``team-agent``)."""
    last = repo.rstrip("/").replace("\\", "/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    return check_name(last.removesuffix(".git"))


def default_branch_name(project: Path) -> str:
    """``<user>/<project>``: the local part of the person's git email (else ``$USER``) and the project's folder name."""
    result = _run(project, "var", "GIT_AUTHOR_IDENT")
    ident = result.stdout.decode()
    email = ident[ident.find("<") + 1 : ident.find(">")] if "<" in ident and ">" in ident else ""
    user = email.split("@", 1)[0] or os.environ.get("USER") or os.environ.get("USERNAME") or "me"

    def clean(text: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip(".-") or "x"

    return f"{clean(user)}/{clean(project.resolve().name)}"


def check_branch(branch: str) -> str:
    """``branch`` if git can name a branch so, else ``WorkspaceError``."""
    if not branch or branch.startswith("-") or _run(Path.cwd(), "check-ref-format", "--branch", branch).returncode:
        raise WorkspaceError(f"{branch!r} can't name a branch")
    return branch


# --- the clone and its worktrees ---------------------------------------------------------------


def clone_folder(repo: str, name: str) -> Path:
    """The clone of ``repo`` on this machine: ``repos/<name>-<12 hex digits of repo>/``."""
    return repos_home() / f"{check_name(name)}-{hashlib.sha256(repo.encode()).hexdigest()[:12]}"


def clone_or_fetch(repo: str, name: str) -> Path:
    """The bare clone of ``repo``, made if it isn't there, else fetched; its folder.

    A clone left half-made is completed. ``origin/HEAD`` follows the repo's default branch.
    ``WorkspaceError`` if git can't reach the repo.
    """
    folder = clone_folder(repo, name)
    if not (folder / "HEAD").is_file():
        folder.mkdir(parents=True, exist_ok=True)
        _git(folder, "init", "-q", "--bare")
    if REMOTE not in _git(folder, "remote").split():
        _git(folder, "remote", "add", REMOTE, repo)
    _git(folder, "fetch", "-q", "--prune", REMOTE)
    _run(folder, "remote", "set-head", REMOTE, "--auto")  # an empty repo has none: default_branch says so
    return folder


def default_branch(clone: Path) -> str:
    """The repo's default branch as last fetched (``main``, say); ``WorkspaceError`` if it has none."""
    result = _run(clone, "symbolic-ref", "--short", f"refs/remotes/{REMOTE}/HEAD")
    found = result.stdout.decode().strip()
    if result.returncode or not found:
        raise WorkspaceError(f"{clone}: the workspace repo has no commit on a default branch (is it empty?)")
    return found.removeprefix(f"{REMOTE}/")


def add_worktree(clone: Path, folder: Path, branch: str) -> Worktree:
    """The worktree of ``clone`` at ``folder`` on ``branch``, made if it isn't there.

    A new branch starts at the repo's default branch, without tracking it. A branch the clone has
    already (a worktree whose folder was deleted) is checked out as it is. An existing worktree of
    ``clone`` at ``folder`` is kept as it is, whatever it has checked out. ``WorkspaceError`` if
    ``folder`` is something else, or ``branch`` is checked out in another worktree.
    """
    folder = folder.resolve()
    found = find_worktree(folder)
    if found is not None:
        if found.clone != clone.resolve():
            raise WorkspaceError(f"{folder} is a worktree of another workspace repo ({found.clone})")
        if found.own_branch is None and current_branch(folder) == branch:
            _record_branch(found, branch)
        _record_folder(found)
        return found
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise WorkspaceError(f"{folder} is in the way: it isn't a worktree of the workspace repo; move it away first")
    _git(clone, "worktree", "prune")
    if _run(clone, "rev-parse", "--verify", "-q", f"refs/heads/{branch}").returncode == 0:
        _git(clone, "worktree", "add", "-q", str(folder), branch)
    else:
        start = f"refs/remotes/{REMOTE}/{default_branch(clone)}"
        _git(clone, "worktree", "add", "-q", "--no-track", "-b", branch, str(folder), start)
    made = find_worktree(folder)
    if made is None:  # pragma: no cover - git made it, so it is one
        raise WorkspaceError(f"{folder}: git made no worktree there")
    _record_branch(made, branch)
    _record_folder(made)
    return made


def _record_branch(worktree: Worktree, branch: str) -> None:
    worktree.state.mkdir(parents=True, exist_ok=True)
    (worktree.state / BRANCH_FILE).write_text(branch + "\n")


def _record_folder(worktree: Worktree) -> None:
    record = worktree.state / FOLDER_FILE
    if not record.is_file():
        worktree.state.mkdir(parents=True, exist_ok=True)
        record.write_text(f"{worktree.folder}\n")


def current_branch(folder: Path) -> str | None:
    """The branch checked out at ``folder``; ``None`` when ``HEAD`` is detached."""
    result = _run(folder, "symbolic-ref", "-q", "--short", "HEAD")
    found = result.stdout.decode().strip()
    return found if result.returncode == 0 and found else None


def mid_merge(folder: Path) -> bool:
    """Whether the repo or worktree at ``folder`` is in the middle of a merge (a cherry-pick or revert too)."""
    heads = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD")
    return any(_run(folder, "rev-parse", "-q", "--verify", head).returncode == 0 for head in heads)


def _run(folder: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=folder, capture_output=True, check=False, stdin=subprocess.DEVNULL)


def _git(folder: Path, *args: str) -> str:
    result = _run(folder, *args)
    if result.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args)}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout.decode()
