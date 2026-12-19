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

IMPROVE = "improve"
MODULES = "modules"
"""The folder of a worktree's state holding each module's own folder (``UpdateContext.state``)."""
SEEN_FILE = "seen"
"""In a module's state folder: the ids of the turns ``improve`` has read, one per line."""
MAX_SESSIONS = 200
"""The most sessions ``improve`` gives its agent in one run (the newest; the others wait for the next)."""
DEFAULT_COMMAND = ("claude", "-p", "--permission-mode", "acceptEdits", "--add-dir={sessions}", "{instructions}")
"""``improve``'s command by default; ``{instructions}`` is replaced (without it, they go on stdin), and
``{sessions}`` by the folder of the sessions' files."""
DEFAULT_TIMEOUT = 600.0
GOAL_VARIABLE = "AI_WORKSPACE_GOAL"
SESSIONS_VARIABLE = "AI_WORKSPACE_SESSIONS"
ARGUMENTS_LIMIT = 4000
"""A tool call's arguments are given ``improve``'s agent up to this many characters (a big Write's)."""


# --- the protocol ------------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceCopy:
    """A scratch copy of the worktree's files for one run of a module: its folder, and the commit it is of."""

    root: Path
    base: str


@dataclass(frozen=True)
class Option:
    """A setting a module reads from its ``config``, declared so a person can see it."""

    name: str
    description: str = ""
    default: object = None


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

    def traces(self, *, limit: int | None = None, session: str | None = None) -> Sequence[Trace]:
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
    description: str = ""
    options: tuple[Option, ...] = ()


@dataclass
class _Context:
    goal: str | None
    config: Mapping[str, object]
    frozen: tuple[str, ...]
    state: Path
    worktree: Path
    notes: list[str] = field(default_factory=list)

    def traces(self, *, limit: int | None = None, session: str | None = None) -> Sequence[Trace]:
        found = sorted(sessions.read_traces(self.worktree, session), key=lambda t: t.started_at, reverse=True)
        return found if limit is None else found[: max(limit, 0)]

    def note(self, text: str) -> None:
        self.notes.append(str(text))


# --- improve -----------------------------------------------------------------------------------

INSTRUCTIONS = """\
The current folder is an AI agent's workspace: the files (skills, scripts, docs, instructions)
it works from. Improve them, from the person's sessions, so the agent does better next time.

Goal: {goal}

{sessions}

- Change as little as it takes; leave everything else as it is.
- Don't change these (frozen): {frozen}.
- When you are done, say in a few lines what you changed and why, for the person who reviews it.
"""

SESSIONS = """\
The sessions are in {folder}: {count}, one file each, named by when it started, {new} not read in
an earlier run (marked [new]). Each turn has the person's prompt, the agent's tool calls with their
results, the workspace files that changed (`changed:`) and the agent's answer. Start with the newest.
Search them for what went wrong: turns marked (error) or (cancelled), the person correcting the
agent, the workspace files it changed."""


async def improve(copy: WorkspaceCopy, context: UpdateContext) -> WorkspaceCopy:
    """The built-in module: an agent (``config.command``, ``claude -p`` by default) edits the copy from sessions.

    The sessions it gives the agent are files in a folder of their own, outside the copy, removed after.
    """
    config = context.config
    command = _command(config.get("command", DEFAULT_COMMAND))
    timeout = config.get("timeout", DEFAULT_TIMEOUT)
    if not isinstance(timeout, int | float) or isinstance(timeout, bool) or timeout <= 0:
        raise WorkspaceError("improve's timeout: expected seconds, a positive number")
    configured = config.get("goal")
    if configured is not None and not isinstance(configured, str):
        raise WorkspaceError("improve's goal: expected text")
    seen_file = context.state / SEEN_FILE
    seen = _seen(seen_file)
    chosen = _chosen(context, seen)
    if not chosen and context.goal is None and configured is None:  # nothing new, and nothing asked
        context.note("no new sessions since its last run (`--all` reads them again)")
        return copy
    goal = context.goal or configured or "fix what went wrong in these sessions, if the workspace's files are why"
    folder = Path(tempfile.mkdtemp(prefix="ai-workspace-sessions-", dir=context.state))  # removed before it is kept
    try:
        for turns in chosen:
            (folder / _file_name(turns)).write_text(_session_text(turns, seen), encoding="utf-8")
        new = sum(1 for turns in chosen if any(trace.id not in seen for trace in turns))
        count = f"{len(chosen)} session{'s' if len(chosen) != 1 else ''}"
        about = SESSIONS.format(folder=folder, count=count, new=new) if chosen else "No new session to read."
        text = INSTRUCTIONS.format(goal=goal, frozen=", ".join(context.frozen), sessions=about)
        filled = [part.replace("{sessions}", str(folder)).replace("{instructions}", text) for part in command]
        given = any("{instructions}" in part for part in command)
        environment = {
            **os.environ,
            GOAL_VARIABLE: context.goal or "",
            SESSIONS_VARIABLE: str(folder),
            "GIT_CEILING_DIRECTORIES": str(copy.root.parent),
        }
        try:
            done = await asyncio.to_thread(
                subprocess.run,
                filled,
                cwd=copy.root,
                input="" if given else text,
                capture_output=True,
                text=True,
                timeout=float(timeout),
                env=environment,
                check=False,
            )
        except FileNotFoundError as error:
            raise WorkspaceError(f"improve's command {command[0]!r} isn't installed") from error
        except subprocess.TimeoutExpired as error:
            raise WorkspaceError(f"improve's command took over {timeout:g}s, stopped") from error
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if done.returncode:
        why = (done.stderr or done.stdout)[-500:]
        raise WorkspaceError(f"improve's command failed (exit {done.returncode}): {why}")
    if done.stdout.strip():
        context.note(done.stdout.strip()[-4000:])
    with seen_file.open("a", encoding="utf-8") as kept:  # kept by the core only if its changes are committed
        kept.write("".join(f"{trace.id}\n" for turns in chosen for trace in turns if trace.id not in seen))
    if chosen:
        context.note(f"read {count} ({sum(len(turns) for turns in chosen)} turns)")
    return copy


def _chosen(context: UpdateContext, seen: set[str]) -> list[list[Trace]]:
    """The sessions to give the agent, newest first (by their last turn), each its turns oldest first.

    ``--session ID``'s; with ``--all`` every session kept; else those with a turn not read before. At
    most ``MAX_SESSIONS``: the others are left for the next run, and a note says so.
    """
    session = context.config.get("session")
    if session is not None:
        turns = list(context.traces(session=str(session)))
        if not turns:
            raise WorkspaceError(f"no session {session} is recorded in this worktree")
        return [turns[::-1]]
    found: dict[str, list[Trace]] = {}
    for trace in context.traces():  # newest first: a session comes in at its last turn
        found.setdefault(trace.session, []).append(trace)
    every = context.config.get("all")
    chosen = [turns[::-1] for turns in found.values() if every or any(trace.id not in seen for trace in turns)]
    if len(chosen) > MAX_SESSIONS:
        left = len(chosen) - MAX_SESSIONS
        context.note(f"{left} older sessions not given" if every else f"{left} older sessions left for the next run")
    return chosen[:MAX_SESSIONS]


def _file_name(turns: Sequence[Trace]) -> str:
    session = re.sub(r"[^A-Za-z0-9._-]", "_", turns[0].session)
    return f"{time.strftime('%Y-%m-%d-%H%M%S', time.localtime(turns[0].started_at))}-{session}.md"


def _when(at: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(at))


def _session_text(turns: Sequence[Trace], seen: set[str]) -> str:
    """A session as the agent reads it: each turn's prompt, tool calls, changed files and answer."""
    first = turns[0]
    lines = [
        f"# Session {first.session}",
        f"{first.harness}, {len(turns)} turn{'s' if len(turns) != 1 else ''}, "
        f"{_when(first.started_at)} to {_when(turns[-1].ended_at)}",
    ]
    for number, trace in enumerate(turns, 1):
        new = "" if trace.id in seen else " [new]"
        lines += [
            "",
            f"## Turn {number} ({trace.status}){new}, {_when(trace.started_at)}",
            "prompt:",
            _indent(trace.task),
        ]
        for event in trace.events:
            if event.kind == "tool_call":
                arguments = json.dumps(event.data.get("arguments") or {}, ensure_ascii=False, default=str)
                arguments = arguments if len(arguments) <= ARGUMENTS_LIMIT else arguments[:ARGUMENTS_LIMIT] + " (cut)"
                lines.append(f"tool: {event.data.get('name') or '?'} {arguments}")
                for key in ("error", "result"):
                    if key in event.data:
                        lines += [f"  {key}:", _indent(str(event.data[key]), "    ")]
            elif event.kind == sessions.CHANGED:
                lines.append(f"changed: {event.data.get('path')}")
        lines += ["answer:", _indent(trace.result or "(none)")]
    return "\n".join(lines) + "\n"


def _indent(text: str, prefix: str = "  ") -> str:
    """``text``, each line after ``prefix``, its own indentation kept."""
    return "\n".join(prefix + line for line in (text.strip("\n").rstrip() or "(empty)").splitlines())


def _seen(path: Path) -> set[str]:
    try:
        return set(path.read_text(encoding="utf-8").split())
    except FileNotFoundError:
        return set()


def _command(value: object) -> list[str]:
    if isinstance(value, str):
        value = shlex.split(value)
    if not isinstance(value, list | tuple) or not value or not all(isinstance(p, str) for p in value):
        raise WorkspaceError("improve's command: expected a command line or a list of its words")
    return list(cast("Sequence[str]", value))


IMPROVE_MODULE = UpdateModule(
    name=IMPROVE,
    version="1",
    strategy=improve,
    description="An agent reads your recent sessions and edits the workspace's files.",
    options=(
        Option(
            "command",
            "the agent's command; {instructions} and {sessions} (the sessions' folder) are replaced",
            " ".join(DEFAULT_COMMAND),
        ),
        Option("timeout", "seconds it may take", DEFAULT_TIMEOUT),
        Option("goal", "what to improve when -p isn't given"),
        Option("session", "only this session (--session ID)"),
        Option("all", "every session kept, the ones it has read before included (--all)"),
    ),
)


def load_module(name: str, config: repos.Config) -> UpdateModule:
    """The module ``ai-workspace.yaml`` calls ``name`` (``improve`` is built in); ``WorkspaceError`` if none."""
    settings = config.updates.get(name)
    entrypoint = settings.get("entrypoint") if settings is not None else None
    uses = settings.get("uses") if settings is not None else None
    if uses is not None:
        if uses != IMPROVE or entrypoint is not None:
            raise WorkspaceError(
                f"{repos.CONFIG_FILE}.updates.{name}: `uses` names a built-in module ({IMPROVE}), "
                "and goes without an entrypoint"
            )
        return replace(IMPROVE_MODULE, name=name)  # another improve, with its own config (its goal, say)
    if entrypoint is None:
        if name == IMPROVE:
            return IMPROVE_MODULE
        named = ", ".join(sorted({IMPROVE, *config.updates}))
        if settings is None:
            raise WorkspaceError(f"no module {name!r} in {repos.CONFIG_FILE} (it has {named})")
        raise WorkspaceError(f"{repos.CONFIG_FILE}.updates.{name}: no entrypoint (package.module:NAME)")
    where, _, attribute = str(entrypoint).partition(":")
    try:
        found: object = getattr(importlib.import_module(where), attribute)
    except (ImportError, AttributeError) as error:
        raise WorkspaceError(f"module {name}: can't load {entrypoint} ({error})") from error
    if not isinstance(found, UpdateModule):
        raise WorkspaceError(f"module {name}: {entrypoint} isn't an UpdateModule")
    return found


# --- the four steps ----------------------------------------------------------------------------

_Key = tuple[str, str, bool]
"""A file as compared: ``("file", sha256, executable)`` or ``("link", target, False)``."""


@dataclass(frozen=True)
class _Saved:
    data: bytes
    mode: int
    link: bool


@dataclass
class Proposal:
    """A module's changes, written into the worktree, waiting for the person's yes."""

    worktree: repos.Worktree
    module: UpdateModule
    paths: tuple[str, ...]
    before: dict[str, _Saved | None]
    written: dict[str, _Key | None]
    notes: tuple[str, ...]
    made: list[Path] = field(default_factory=list)
    state: tuple[Path, Path] | None = None
    """The module's state as this run left it, and its folder: kept only if the changes are committed."""
    lock: IO[str] | None = None
    """Held until the run is settled: another ``update`` of the module waits for none, it is refused."""

    def diff(self) -> str:
        """The changes, file by file, as a unified diff (a binary file or link only named)."""
        out: list[str] = []
        for path in self.paths:
            old, new = self.before[path], _saved(self.worktree.folder / path)
            texts = [_as_text(saved) for saved in (old, new)]
            if texts[0] is None or texts[1] is None:
                out.append(f"{path}: changed (not text)\n")
                continue
            a = "/dev/null" if old is None else f"a/{path}"
            b = "/dev/null" if new is None else f"b/{path}"
            lines = difflib.unified_diff(texts[0].splitlines(True), texts[1].splitlines(True), a, b)
            out.extend(line if line.endswith("\n") else line + "\n" for line in lines)
        return "".join(out)

    def put_back(self) -> list[str]:
        """Each file as it was, unless someone changed it since it was written; those, left as they are.

        The module's state is as it was before the run, too.
        """
        if self.state is not None:
            shutil.rmtree(self.state[0], ignore_errors=True)
            self.state = None
        _unlock(self)
        folder = self.worktree.folder
        left: list[str] = []
        for path in self.paths:
            target = folder / path
            if _key(target) != self.written[path]:
                left.append(path)
                continue
            _remove(target)
            saved = self.before[path]
            if saved is not None:
                _restore(target, saved)
        for made in sorted(self.made, key=lambda p: len(p.parts), reverse=True):
            try:
                made.rmdir()
            except OSError:
                pass
        return left

    def commit(self) -> str:
        """Commit the files on the own branch (only them); the commit.

        Until the commit is made, anything that stops it (a refusal, an error, ^C) puts every file back
        first, and the files it couldn't put back (changed since) are named. Once made, nothing is put back.
        """
        folder = self.worktree.folder
        staging = False
        changed: list[str] = []
        try:
            changed = [path for path in self.paths if _key(folder / path) != self.written[path]]
            if changed:
                raise WorkspaceError(
                    f"nothing committed: {', '.join(changed)} changed since it was shown; left as it is"
                )
            _refuse_off_branch(self.worktree, "nothing committed")
            message = f"{self.module.name}: {sessions.title(self.paths)}"
            staging = True
            try:
                made = sessions.commit_paths(folder, self.paths, message)
            except WorkspaceError as error:
                raise WorkspaceError(f"nothing committed, the files put back: {error}") from error
        except BaseException as error:
            if staging:
                sessions.git_quietly(folder, "--literal-pathspecs", "reset", "-q", "--", *self.paths)
            left = [path for path in self.put_back() if path not in changed]
            note = f"; also left as they are (changed since): {', '.join(left)}" if left else ""
            if isinstance(error, WorkspaceError):
                raise WorkspaceError(f"{error}{note}") from error
            if left:
                error.add_note(f"put back, but for {', '.join(left)} (changed since)")
            raise
        sessions.record_commit(folder, made, "update", module=self.module.name, version=self.module.version)
        if self.state is not None:
            _keep_state(*self.state)
            self.state = None
        _unlock(self)
        return made


@dataclass(frozen=True)
class Unchanged:
    """A module's run that changed nothing, and what it said."""

    notes: tuple[str, ...] = ()


def propose(
    worktree: repos.Worktree, name: str, *, goal: str | None = None, options: Mapping[str, object] | None = None
) -> Proposal | Unchanged:
    """Steps 1-4 up to the yes: run module ``name`` on a scratch copy, check, write; ``Unchanged`` if nothing to."""
    folder = worktree.folder
    _refuse_off_branch(worktree, "not run")
    for harness in _harnesses(worktree):
        if harness.running(folder):
            raise WorkspaceError(f"not run: a {harness.name} session is running in it; run it after the session ends")
    frozen_own = tuple(p for harness in _harnesses(worktree) for p in harness.frozen)
    config = repos.parse_config(sessions.at_head(folder, repos.CONFIG_FILE), frozen_own)
    module = load_module(name, config)
    settings = config.updates.get(name) or {}
    merged = {**cast("Mapping[str, object]", settings.get("config") or {}), **(options or {})}
    base = _head(folder)
    own = worktree.state / MODULES / name
    lock = _lock(own)
    try:
        state = _run_state(own)
    except BaseException:
        lock.close()
        raise
    context = _Context(goal=goal, config=MappingProxyType(merged), frozen=config.frozen, state=state, worktree=folder)
    scratch = Path(tempfile.mkdtemp(prefix="ai-workspace-update-"))
    kept = False
    try:
        root = scratch / folder.name
        original = _copy(folder, root)
        try:
            result = asyncio.run(module.strategy(WorkspaceCopy(root, base), context))
        except WorkspaceError as error:
            raise WorkspaceError(f"nothing changed: {name}: {error}") from error
        except Exception as error:  # noqa: BLE001 - whatever a module does, the worktree is left as it is
            raise WorkspaceError(f"nothing changed: {name} failed: {type(error).__name__}: {error}") from error
        if not isinstance(result, WorkspaceCopy):
            raise WorkspaceError(f"nothing changed: {name} returned {type(result).__name__}, not a WorkspaceCopy")
        after = _walk(result.root)
        paths = tuple(sorted(p for p in set(original) | set(after) if original.get(p) != after.get(p)))
        if not paths:
            _keep_state(state, own)
            return Unchanged(tuple(context.notes))
        _check(worktree, config, paths, original, base)
        proposal = _write(worktree, module, paths, result.root, after, tuple(context.notes))
        proposal.state, proposal.lock = (state, own), lock
        kept = True
        return proposal
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if not kept:
            shutil.rmtree(state, ignore_errors=True)
            lock.close()


def _lock(folder: Path) -> IO[str]:
    """The module's lock, held until its run is settled; ``WorkspaceError`` while another run holds it."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    handle = (folder.parent / f".{folder.name}.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise WorkspaceError(f"not run: another `update {folder.name}` is running in it") from error
    return handle


def _unlock(proposal: Proposal) -> None:
    if proposal.lock is not None:
        proposal.lock.close()
        proposal.lock = None


def _run_state(folder: Path) -> Path:
    """A copy of a module's state folder for one run (``folder`` itself is changed only by ``_keep_state``).

    Under the module's lock: a copy left by a run that was stopped is removed, and a state that a stop
    halfway through ``_keep_state`` left aside is put back.
    """
    old = sorted(folder.parent.glob(f".{folder.name}.old-*"), key=lambda p: p.stat().st_mtime)
    if not folder.exists() and old:
        old.pop().rename(folder)
    for stale in [*old, *folder.parent.glob(f".{folder.name}.run-*")]:
        shutil.rmtree(stale, ignore_errors=True)
    run = Path(tempfile.mkdtemp(prefix=f".{folder.name}.run-", dir=folder.parent))
    if folder.is_dir():
        shutil.copytree(folder, run, symlinks=True, dirs_exist_ok=True)
    return run


def _keep_state(run: Path, folder: Path) -> None:
    """The run's copy of the module's state becomes its state (a stop halfway is undone by ``_run_state``)."""
    old = folder.with_name(f".{folder.name}.old-{os.getpid()}")
    if folder.exists():
        folder.rename(old)
    run.rename(folder)
    shutil.rmtree(old, ignore_errors=True)


def _refuse_off_branch(worktree: repos.Worktree, what: str) -> None:
    own = worktree.own_branch
    if own is None or repos.current_branch(worktree.folder) != own:
        raise WorkspaceError(f"{what}: it isn't on its own branch {own or '(none recorded)'}")
    if repos.mid_merge(worktree.folder):
        raise WorkspaceError(f"{what}: it is in the middle of a merge; finish or abort it first")


def _harnesses(worktree: repos.Worktree) -> list[harnesses.Harness]:
    """The harnesses set up for the worktree, or whose sessions are open in it, that are installed."""
    names = [*worktree.harnesses, *(str(s.get("harness")) for s in sessions.open_sessions(worktree.folder).values())]
    found: list[harnesses.Harness] = []
    for name in dict.fromkeys(names):
        try:
            found.append(harnesses.load_harness(name))
        except (WorkspaceError, ImportError, AttributeError):
            continue
    return found


def _check(
    worktree: repos.Worktree, config: repos.Config, paths: Sequence[str], original: Mapping[str, _Key], base: str
) -> None:
    folder = worktree.folder
    bad = [p for p in paths if p.startswith("/") or {"", ".", "..", ".git"} & set(p.split("/"))]
    if bad:
        raise WorkspaceError(f"refused, nothing changed: {', '.join(bad)} isn't a file it may change")
    frozen = [p for p in paths if config.is_frozen(p)]
    if frozen:
        raise WorkspaceError(f"refused, nothing changed: it changed {', '.join(frozen)} (frozen)")
    if _head(folder) != base:
        raise WorkspaceError("refused, nothing changed: the worktree's HEAD moved while it ran; run it again")
    dirty = sorted(sessions.uncommitted(folder, paths))
    moved = [p for p in paths if p not in dirty and _key(folder / p) != original.get(p)]
    if dirty or moved:
        raise WorkspaceError(
            f"refused, nothing changed: {', '.join(dirty + moved)} has uncommitted edits in the worktree; "
            "commit or discard them, then run it again"
        )
    linked = [p for p in paths if _links(folder, p)]
    if linked:
        raise WorkspaceError(f"refused, nothing changed: {', '.join(linked)} is under a symlinked folder")
    ignored = sessions.git_quietly(folder, "check-ignore", "-z", "--stdin", stdin="\0".join(paths).encode())
    if ignored.returncode == 0:
        names = sorted(p for p in ignored.stdout.decode(errors="replace").split("\0") if p)
        raise WorkspaceError(f"refused, nothing changed: {', '.join(names)} is ignored by the repo")


def _links(folder: Path, path: str) -> list[Path]:
    found: list[Path] = []
    here = folder
    for part in path.split("/")[:-1]:
        here = here / part
        if here.is_symlink():
            found.append(here)
    return found


def _write(
    worktree: repos.Worktree,
    module: UpdateModule,
    paths: tuple[str, ...],
    root: Path,
    after: Mapping[str, _Key],
    notes: tuple[str, ...],
) -> Proposal:
    folder = worktree.folder
    proposal = Proposal(
        worktree, module, paths, {p: _saved(folder / p) for p in paths}, {p: after.get(p) for p in paths}, notes
    )
    try:
        for path in paths:  # removals first: a folder may become a file
            if path not in after:
                _remove(folder / path)
        for path in paths:
            if path in after:
                target = folder / path
                missing = [p for p in [target.parent, *target.parent.parents] if p != folder and not p.exists()]
                missing = [p for p in missing if p.is_relative_to(folder)]
                target.parent.mkdir(parents=True, exist_ok=True)
                proposal.made.extend(missing)
                _remove(target)
                _copy_one(root / path, target)
    except OSError as error:
        proposal.put_back()
        raise WorkspaceError(f"refused, nothing changed: can't write it into the worktree ({error})") from error
    return proposal


# --- files -------------------------------------------------------------------------------------


def _copy(folder: Path, root: Path) -> dict[str, _Key]:
    """Copy the worktree's files (tracked, or untracked and not ignored) to ``root``; them, by path."""
    listing = sessions.git_quietly(folder, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if listing.returncode:
        raise WorkspaceError(f"git ls-files: {listing.stderr.decode(errors='replace').strip()}")
    root.mkdir(parents=True)
    for path in sorted(set(listing.stdout.decode(errors="surrogateescape").split("\0")) - {""}):
        source = folder / path
        if _key(source) is None:
            continue  # deleted, or a submodule's folder
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        _copy_one(source, root / path)
    return _walk(root)


def _walk(root: Path) -> dict[str, _Key]:
    """Every file and symlink below ``root`` (none in a ``.git``), by its path relative to it, with ``/``."""
    found: dict[str, _Key] = {}
    for top, folders, files in os.walk(root):
        here = Path(top)
        for name in list(folders):
            if name == ".git":
                folders.remove(name)
            elif (here / name).is_symlink():
                files.append(name)
        for name in files:
            key = _key(here / name)
            if key is not None:
                found[(here / name).relative_to(root).as_posix()] = key
    return found


def _key(path: Path) -> _Key | None:
    try:
        info = path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode):
        return ("link", os.readlink(path), False)
    if not stat.S_ISREG(info.st_mode):
        return None
    return ("file", hashlib.sha256(path.read_bytes()).hexdigest(), bool(info.st_mode & 0o111))


def _saved(path: Path) -> _Saved | None:
    try:
        info = path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode):
        return _Saved(os.readlink(path).encode(errors="surrogateescape"), 0, True)
    if not stat.S_ISREG(info.st_mode):
        return None
    return _Saved(path.read_bytes(), stat.S_IMODE(info.st_mode), False)


def _restore(target: Path, saved: _Saved) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if saved.link:
        os.symlink(saved.data.decode(errors="surrogateescape"), target)
        return
    target.write_bytes(saved.data)
    os.chmod(target, saved.mode)


def _copy_one(source: Path, target: Path) -> None:
    if source.is_symlink():
        os.symlink(os.readlink(source), target)
    else:
        shutil.copy2(source, target)


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()


def _as_text(saved: _Saved | None) -> str | None:
    if saved is None:
        return ""
    if saved.link:
        return None
    try:
        return saved.data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _head(folder: Path) -> str:
    result = sessions.git_quietly(folder, "rev-parse", "HEAD")
    if result.returncode:
        raise WorkspaceError(f"git rev-parse HEAD: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout.decode().strip()
