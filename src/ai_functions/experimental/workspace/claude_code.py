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

PLUGIN = ".claude-plugin/plugin.json"
MARKETPLACE = ".claude-plugin/marketplace.json"
MARKETPLACE_MESSAGE = "add marketplace.json listing the plugin itself"
INSTRUCTIONS = "INSTRUCTIONS.md"
MEMORY = "CLAUDE.md"
SETTINGS = ".claude/settings.json"
SETTINGS_LOCAL = ".claude/settings.local.json"
HOOK_EVENTS = ("SessionStart", "Stop", "SessionEnd")
COMMANDS = ("ai-workspace",)


def hook_command() -> str:
    """What the hooks run: ``native-hook`` of this very ``ai-workspace``, by its full path.

    Claude Code runs hooks with its own PATH (another app's, a terminal without the virtual
    environment), where a bare ``ai-workspace`` may not be found; a hook that isn't found fails
    silently, and nothing would be observed. So: the command that is running now (as invoked, not
    resolved, so ``~/.local/bin/ai-workspace`` survives an upgrade), else the one on PATH, else the bare name.
    """
    invoked = Path(sys.argv[0])
    if invoked.name in COMMANDS and invoked.is_file():
        found: str | None = str(invoked.absolute())
    else:
        found = shutil.which(COMMANDS[0])
    return f"{shlex.quote(found or COMMANDS[0])} native-hook"


DISABLE = "AI_WORKSPACE_DISABLE"
"""``AI_WORKSPACE_DISABLE=1 claude``: the hooks do nothing in that session."""
OWN = "claude-code.json"
"""What this harness keeps of a session, in its folder of the worktree's state."""
RESULT_LIMIT = 4000
"""A tool result's text is kept up to this many characters."""
_INTERRUPTED = "[Request interrupted by user"


class ClaudeCode:
    """The ``claude-code`` harness."""

    name = "claude-code"
    frozen = (".claude-plugin/", "hooks/")

    def workspace_name(self, read: Callable[[str], str | None]) -> str | None:
        """The plugin's ``name`` in ``.claude-plugin/plugin.json``; ``WorkspaceError`` when there is none."""
        return _plugin_name(read(PLUGIN))

    def setup(self, project: Path, worktree: Path, name: str) -> Sequence[ProjectFile]:
        """What loading this import into Claude Code writes in the project."""
        plugin = _plugin_name(_read(worktree / PLUGIN))
        # One marketplace name, the one its marketplace.json gives (Claude Code matches the two): in the
        # committed settings it is the repo (for teammates), in the local ones this worktree, which wins.
        marketplace = _marketplace(worktree, plugin)
        url = _git_url(
            subprocess.run(
                ["git", "remote", "get-url", repos.REMOTE], cwd=worktree, capture_output=True, text=True, check=False
            ).stdout.strip()
        )
        files: list[ProjectFile] = []
        if (worktree / INSTRUCTIONS).is_file():
            files.append(ProjectFile(MEMORY, AddLines((f"@{repos.IMPORTS}/{name}/{INSTRUCTIONS}",))))
        files.append(
            ProjectFile(
                SETTINGS,
                MergeJson(
                    {
                        "extraKnownMarketplaces": {marketplace: {"source": {"source": "git", "url": url}}},
                        "enabledPlugins": {f"{plugin}@{marketplace}": True},
                    }
                ),
            )
        )
        hook = {"hooks": [{"type": "command", "command": hook_command()}]}
        own = project_marketplace(project)
        imports = (project / repos.IMPORTS).resolve()
        refuse_a_second(project, plugin, name)
        listing = project / repos.IMPORTS / MARKETPLACE
        declared = _local_marketplaces(project)
        stale: dict[tuple[str, ...], object] = {}
        if declared.get(marketplace) == _in_place(worktree):  # an earlier add: the worktree under the repo's name
            stale[("extraKnownMarketplaces", marketplace)] = _in_place(worktree)
            stale[("enabledPlugins", f"{plugin}@{marketplace}")] = True
        before = _json_object(listing).get("name")
        renamed: dict[tuple[str, ...], object] = {}
        if isinstance(before, str) and before.startswith(f"{COMMANDS[0]}-") and before != own:  # the project moved
            renamed[("name",)] = before
            if before in declared:
                stale[("extraKnownMarketplaces", before)] = declared[before]
            for listed in _listed(listing):
                stale[("enabledPlugins", f"{listed}@{before}")] = True
        files.append(
            ProjectFile(
                f"{repos.IMPORTS}/{MARKETPLACE}",
                MergeJson(
                    {"name": own, "owner": {"name": COMMANDS[0]}, "plugins": [{"name": plugin, "source": f"./{name}"}]},
                    stale=renamed,
                ),
            )
        )
        files.append(
            ProjectFile(
                SETTINGS_LOCAL,
                MergeJson(
                    {
                        "extraKnownMarketplaces": {own: _in_place(imports)},
                        "enabledPlugins": {f"{plugin}@{own}": True, f"{plugin}@{marketplace}": False},
                        "hooks": {event: [hook] for event in HOOK_EVENTS},
                    },
                    stale=stale,
                ),
            )
        )
        return files

    def scaffold(self, name: str) -> Mapping[str, str]:
        """An empty plugin that lists itself as its marketplace, with ``INSTRUCTIONS.md`` and a ``skills/`` folder."""
        plugin = {"name": name, "version": "0.1.0", "description": f"{name}: an AI workspace"}
        listing = _listing(name)
        return {
            PLUGIN: json.dumps(plugin, indent=2) + "\n",
            MARKETPLACE: json.dumps(listing, indent=2) + "\n",
            INSTRUCTIONS: f"# {name}\n\nAlways-on instructions: short rules that hold in every project.\n",
            "skills/README.md": (
                "# Skills\n\nEach skill is a folder with a `SKILL.md`: a `name` and a `description` (when to use it)\n"
                "in its frontmatter, then the procedure. Ask the agent to add one when it learns something.\n"
            ),
        }

    def running(self, worktree: Path) -> bool:
        """Whether a Claude Code session whose start was reported, with no end, is running in ``worktree`` now."""
        return _others_running(worktree, None)


HARNESS = ClaudeCode()


def refuse_a_second(project: Path, plugin: str, name: str) -> None:
    """``WorkspaceError`` if the project's marketplace lists ``plugin`` from another import than ``name``.

    Claude Code loads one plugin of a name in a project; ``add`` asks before it makes the worktree.
    """
    listed = _listed(project / repos.IMPORTS / MARKETPLACE).get(plugin)
    if listed is not None and listed != f"./{name}":
        raise WorkspaceError(
            f"this project already loads a plugin {plugin}, from {listed}: Claude Code loads one plugin of a name "
            f"in a project (if that import is gone, take it out of {repos.IMPORTS}/{MARKETPLACE})"
        )


def project_marketplace(project: Path) -> str:
    """The name of the project's own marketplace: ``ai-workspace-`` and a hash of its path, the same on each ``add``."""
    return f"{COMMANDS[0]}-{hashlib.sha256(str(project.resolve()).encode()).hexdigest()[:12]}"


def _in_place(folder: Path) -> dict[str, object]:
    """A local-directory marketplace's source in settings."""
    return {"source": {"source": "directory", "path": str(folder.resolve())}}


def _json_object(path: Path) -> dict[str, object]:
    """The JSON object in ``path``; empty when it is missing or isn't one."""
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cast("dict[str, object]", data) if isinstance(data, dict) else {}


def _listed(path: Path) -> dict[str, str]:
    """The plugins a marketplace.json lists, by name: their sources (``./x``)."""
    plugins = _json_object(path).get("plugins")
    found: dict[str, str] = {}
    for entry in cast("list[object]", plugins) if isinstance(plugins, list) else []:
        if isinstance(entry, dict):
            item = cast("dict[str, object]", entry)
            if isinstance(item.get("name"), str) and isinstance(item.get("source"), str):
                found[str(item["name"])] = str(item["source"])
    return found


def _loaded_under_the_repo_s_name(worktree: Path) -> bool:
    """Whether the project's local settings declare ``worktree`` itself as a marketplace (as an earlier ``add`` did)."""
    project = worktree.parent.parent.parent  # .ai-workspace/imports/<name>
    return any(found == _in_place(worktree) for found in _local_marketplaces(project).values())


def _local_marketplaces(project: Path) -> dict[str, object]:
    """The marketplaces the project's ``settings.local.json`` declares, by name."""
    found = _json_object(project / SETTINGS_LOCAL).get("extraKnownMarketplaces")
    return cast("dict[str, object]", found) if isinstance(found, dict) else {}


# --- observing ---------------------------------------------------------------------------------


def native_hook(payload: Mapping[str, object], environ: Mapping[str, str]) -> str:
    """Observe a hook's event in each import of the project set up for Claude Code; what to print (maybe nothing).

    Under ``AI_WORKSPACE_DISABLE`` (anything but empty or ``0``) it does nothing. An import that
    fails is skipped (its next hook catches up) and the others are still observed.
    """
    if environ.get(DISABLE, "").strip() not in ("", "0"):
        return ""
    event, session = payload.get("hook_event_name"), payload.get("session_id")
    if event not in HOOK_EVENTS or not isinstance(session, str) or not session:
        return ""
    cwd = payload.get("cwd")
    here = environ.get("CLAUDE_PROJECT_DIR") or (cwd if isinstance(cwd, str) and cwd else os.getcwd())
    project = _project_of(Path(here))
    if project is None:
        return ""
    found = imports_of(project)
    lines: list[str] = []
    for name, worktree in found.items():
        try:
            line = observe(worktree.folder, name, str(event), session, payload)
        except Exception:  # noqa: BLE001 - this import's next hook catches up; the others go on
            continue
        if line:
            lines.append(line)
    if event != "SessionStart" or not found:
        return ""
    output = {
        "systemMessage": "\n".join(lines),
        "hookSpecificOutput": {"hookEventName": event, "additionalContext": context(found, project)},
    }
    return json.dumps(output)


def imports_of(project: Path) -> dict[str, repos.Worktree]:
    """The project's imports set up for Claude Code, by name."""
    return {
        name: worktree
        for name, worktree in repos.imports(project).items()
        if worktree is not None and ClaudeCode.name in worktree.harnesses
    }


def observe(worktree: Path, name: str, event: str, session: str, payload: Mapping[str, object]) -> str | None:
    """Report ``event`` of ``session`` in ``worktree`` (imported as ``name``); at ``SessionStart``, its start line."""
    state = _state_of(worktree)
    own = _own(state, session)
    cursors = cast("dict[str, int]", own.get("cursors") or {})
    transcript = payload.get("transcript_path")
    path = transcript if isinstance(transcript, str) and transcript else None
    if event == "SessionStart":
        sessions.start_session(worktree, session, harness=ClaudeCode.name, environment={})
        if path is not None and path not in cursors:  # what it holds already ran before (a resumed session)
            cursors[path] = _size(Path(path))
        _write_own(state, session, cursors)
        return start_line(worktree, name, session)
    if path is not None:
        cursor = cursors.get(path, 0)
        entries, starts, end = read_entries(Path(path), cursor)
        groups = _groups(entries)
        found = [_trace(group, session) for _, group in groups]
        if event != "SessionEnd" and groups:
            # Claude Code runs Stop before the turn's last messages are in the transcript: the last turn
            # is read again, whole, at the next hook (record_turn replaces it). One with nothing yet waits
            # with the turns before it, so that what changes meanwhile isn't put on them.
            end = starts[groups[-1][0]] if found[-1].events else cursor
            found = found if found[-1].events else []
        traces = [trace for trace in found if trace.events]  # a command such as /reload-plugins has none
        if traces:
            sessions.record_turn(worktree, session, *traces)
        cursors[path] = end
    _write_own(state, session, cursors)
    if event == "SessionEnd":
        sessions.end_session(worktree, session)
    return None


def start_line(worktree: Path, name: str, session: str | None = None) -> str:
    """``ai-workspace: observing; team-agent 1a2b3c4 on person/app (1 uncommitted file; 2 new upstream commits)``.

    What a session's end left uncommitted, and still is, is named too: ``left uncommitted: a.md (frozen)``;
    and a Claude Code session running in the worktree other than ``session``.
    """
    head = sessions.git_quietly(worktree, "rev-parse", "--short", "HEAD").stdout.decode().strip()
    branch = repos.current_branch(worktree) or "a detached HEAD"
    notes: list[str] = []
    status = sessions.git_quietly(worktree, "status", "--porcelain", "-z", "--untracked-files=all").stdout.decode()
    changed = len([entry for entry in status.split("\0") if len(entry) > 3])
    if changed:
        notes.append(f"{changed} uncommitted file{'s' if changed != 1 else ''}")
    found = repos.find_worktree(worktree)
    try:
        upstream = f"refs/remotes/{repos.REMOTE}/{repos.default_branch(found.clone)}" if found else None
    except WorkspaceError:
        upstream = None
    if upstream is not None:
        count = sessions.git_quietly(worktree, "rev-list", "--count", f"HEAD..{upstream}").stdout.decode().strip()
        if count.isdigit() and int(count):
            notes.append(f"{count} new upstream commit{'s' if int(count) != 1 else ''}")
    left = sessions.left_uncommitted(worktree)
    if left:
        notes.append("left uncommitted: " + ", ".join(f"{path} ({why})" for path, why in left.items()))
    if _loaded_under_the_repo_s_name(worktree):
        notes.append("under the repo's marketplace name, another copy may load: run `ai-workspace add` again")
    if session is not None and _others_running(worktree, session):
        notes.append("another session is open in it: what either changes is committed when one of them ends")
    extra = f" ({'; '.join(notes)})" if notes else ""
    return f"ai-workspace: observing; {name} {head} on {branch}{extra}"


def context(found: Mapping[str, repos.Worktree], project: Path) -> str:
    """The session's context for the agent: where the workspaces' and the project's files are; edit them if asked."""
    workspaces = "; ".join(f"{name} in {worktree.folder}" for name, worktree in found.items())
    return "\n".join(
        [
            f"ai-workspace: the workspace files (Claude Code plugins, loaded in place) are {workspaces}. "
            f"This project's own files are its CLAUDE.md and .claude/ in {project}.",
            "Edit the workspace's files only when the person asks you to: what goes wrong in a session is fixed "
            "afterwards, from its record (ai-workspace update improve), so just do the work and take corrections.",
            "When asked, put what holds for any project in the workspace's files, and this project's specifics in "
            "its own; after editing a workspace file, say it takes effect after /reload-plugins.",
        ]
    )


# --- the transcript ----------------------------------------------------------------------------


def read_entries(path: Path, offset: int) -> tuple[list[Mapping[str, object]], list[int], int]:
    """The transcript's whole lines from ``offset`` as entries (a line that isn't a JSON object is skipped).

    With them, the offset each starts at, and their end. A line still being written is left for the
    next hook. A transcript shorter than ``offset`` (rewritten) is read from its start.
    """
    try:
        with path.open("rb") as handle:
            if offset > os.fstat(handle.fileno()).st_size:
                offset = 0
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return [], [], offset
    whole = data.rfind(b"\n") + 1
    entries: list[Mapping[str, object]] = []
    starts: list[int] = []
    at = offset
    for line in data[:whole].splitlines(keepends=True):
        start, at = at, at + len(line)
        try:
            entry: object = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(cast("dict[str, object]", entry))
            starts.append(start)
    return entries, starts, offset + whole


def prompt_of(entry: Mapping[str, object]) -> str | None:
    """The person's prompt, if ``entry`` is one: a ``user`` text, not a tool's result, meta or an interrupt."""
    if entry.get("type") != "user" or entry.get("isSidechain") or entry.get("isMeta"):
        return None
    content = _content(entry)
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        blocks = _blocks(content)
        if any(block.get("type") == "tool_result" for block in blocks):
            return None
        text = "\n".join(str(b["text"]) for b in blocks if b.get("type") == "text" and isinstance(b.get("text"), str))
    else:
        return None
    return None if text.startswith(_INTERRUPTED) else text


def _groups(entries: Sequence[Mapping[str, object]]) -> list[tuple[int, list[Mapping[str, object]]]]:
    """The turns of ``entries``, each a prompt of the person's and what followed it, with its first entry's index.

    Entries before the first prompt (a resumed session's, read from its end) are no turn.
    """
    found: list[tuple[int, list[Mapping[str, object]]]] = []
    for index, entry in enumerate(entries):
        if prompt_of(entry) is not None:
            found.append((index, [entry]))
        elif found:
            found[-1][1].append(entry)
    return found


def _trace(entries: Sequence[Mapping[str, object]], session: str) -> Trace:
    """One turn: a ``model_call`` per assistant message, a ``tool_call`` per tool use with its result."""
    first = entries[0]
    task = prompt_of(first) or ""
    events: list[Event] = []
    calls: dict[str, int] = {}
    messages: set[str] = set()
    result: str | None = None
    status: Literal["ok", "error", "cancelled"] = "ok"
    cost = Cost()
    stamps: list[float] = []
    versions: list[str] = []
    for entry in entries:
        at = _at(entry)
        stamps.append(at)
        if isinstance(entry.get("version"), str):
            versions.append(str(entry["version"]))
        content = _content(entry)
        blocks = _blocks(content) if isinstance(content, list) else []
        if entry.get("type") == "assistant":
            given = entry.get("message")
            message = cast("Mapping[str, object]", given) if isinstance(given, Mapping) else {}
            if entry.get("isApiErrorMessage"):
                status = "error"
            key = str(message.get("id") or entry.get("uuid") or len(events))
            if key not in messages:  # Claude Code writes each block of a message as an entry of its own
                messages.add(key)
                usage = message.get("usage")
                spent = _cost(cast("Mapping[str, object]", usage)) if isinstance(usage, Mapping) else Cost()
                cost = cost + spent
                data = {"model": message.get("model"), "message": key, "usage": usage or {}}
                events.append(Event("model_call", at, MappingProxyType(data)))
            texts = [str(b["text"]) for b in blocks if b.get("type") == "text" and isinstance(b.get("text"), str)]
            if texts:
                result = "\n".join(texts)
            for block in blocks:
                if block.get("type") == "tool_use":
                    name = str(block.get("name") or "")
                    arguments = block.get("input") if isinstance(block.get("input"), Mapping) else {}
                    data = {
                        "id": block.get("id"),
                        "name": name,
                        "arguments": arguments,
                    }
                    calls[str(block.get("id"))] = len(events)
                    events.append(Event("tool_call", at, MappingProxyType(data)))
        elif entry.get("type") == "user":
            if isinstance(content, str) and content.startswith(_INTERRUPTED):
                status = "cancelled"
            for block in blocks:
                if block.get("type") == "text" and str(block.get("text", "")).startswith(_INTERRUPTED):
                    status = "cancelled"
                if block.get("type") != "tool_result":
                    continue
                index = calls.get(str(block.get("tool_use_id")))
                if index is None:  # its use isn't in this turn's entries
                    events.append(Event("tool_call", at, MappingProxyType({"id": block.get("tool_use_id")})))
                    index = len(events) - 1
                earlier = events[index]
                key = "error" if block.get("is_error") else "result"
                events[index] = Event(
                    earlier.kind, earlier.at, MappingProxyType({**earlier.data, key: _result(block.get("content"))})
                )
    started, ended = min(stamps), max(stamps)
    ident = first.get("uuid")
    if not isinstance(ident, str) or not ident:
        ident = hashlib.sha256(json.dumps(first, sort_keys=True, default=str).encode()).hexdigest()[:32]
    return Trace(
        id=ident,
        session=session,
        harness=ClaudeCode.name,
        version="",
        task=task,
        status=status,
        result=result,
        events=tuple(events),
        cost=replace(cost, seconds=ended - started),
        environment=MappingProxyType({"claude_code": versions[-1]} if versions else {}),
        started_at=started,
        ended_at=ended,
    )


def _content(entry: Mapping[str, object]) -> object:
    message = entry.get("message")
    return cast("Mapping[str, object]", message).get("content") if isinstance(message, Mapping) else None


def _blocks(content: list[object]) -> list[Mapping[str, object]]:
    return [cast("Mapping[str, object]", block) for block in content if isinstance(block, Mapping)]


def _at(entry: Mapping[str, object]) -> float:
    stamp = entry.get("timestamp")
    if isinstance(stamp, str):
        try:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return time.time()


def _cost(usage: Mapping[str, object]) -> Cost:
    def count(key: str) -> int:
        value = usage.get(key)
        return value if isinstance(value, int) else 0

    return Cost(
        count("input_tokens"),
        count("output_tokens"),
        count("cache_read_input_tokens"),
        count("cache_creation_input_tokens"),
    )


def _result(content: object) -> str:
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(str(b.get("text", "")) for b in _blocks(content) if b.get("type") == "text")
    else:
        text = ""
    return text[:RESULT_LIMIT]


# --- this harness's own state ------------------------------------------------------------------


def _others_running(worktree: Path, session: str | None) -> bool:
    """Whether a Claude Code session other than ``session`` is open in ``worktree`` and its ``claude`` alive."""
    state = _state_of(worktree)
    for other, start in sessions.open_sessions(worktree).items():
        if other == session or start.get("harness") != ClaudeCode.name:
            continue
        pid = _own(state, other).get("pid")
        if isinstance(pid, int) and _alive(pid):
            return True
    return False


def _project_of(here: Path) -> Path | None:
    """The project ``here`` is in; from inside an import's worktree, the project importing it."""
    result = _git(here, "rev-parse", "--show-toplevel")
    if result.returncode != 0:
        return None
    top = Path(result.stdout.strip()).resolve()
    if repos.find_worktree(top) is not None and top.parent.as_posix().endswith("/" + repos.IMPORTS):
        return top.parent.parent.parent
    return top


def _state_of(worktree: Path) -> Path:
    found = repos.find_worktree(worktree)
    if found is None:
        raise WorkspaceError(f"{worktree} isn't a workspace's worktree")
    return found.state


def _own(state: Path, session: str) -> dict[str, object]:
    try:
        data: object = json.loads((sessions.session_folder(state, session) / OWN).read_text())
    except (OSError, ValueError):
        return {}
    return cast("dict[str, object]", data) if isinstance(data, dict) else {}


def _write_own(state: Path, session: str, cursors: Mapping[str, int]) -> None:
    """The transcripts' offsets, and the pid of the ``claude`` running this hook (its parent)."""
    folder = sessions.session_folder(state, session)
    folder.mkdir(parents=True, exist_ok=True)
    scratch = folder / f".{OWN}.{os.getpid()}.tmp"
    scratch.write_text(json.dumps({"pid": os.getppid(), "cursors": dict(cursors)}, sort_keys=True))
    os.replace(scratch, folder / OWN)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _plugin_name(text: str | None) -> str:
    try:
        data: object = json.loads(text) if text is not None else None
    except ValueError:
        data = None
    name = cast("dict[str, object]", data).get("name") if isinstance(data, dict) else None
    if not isinstance(name, str) or not name:
        raise WorkspaceError(f"not a workspace Claude Code can load: it needs {PLUGIN} with a name")
    return name


def _listing(plugin: str) -> dict[str, object]:
    """A marketplace that lists the plugin itself, so a worktree of it loads in place."""
    return {"name": plugin, "owner": {"name": plugin}, "plugins": [{"name": plugin, "source": "./"}]}


def _git_url(url: str) -> str:
    """A URL Claude Code accepts for a git marketplace: a local path as ``file://`` (it refuses a bare path)."""
    if "://" in url or (":" in url.split("/", 1)[0] and not url.startswith("/")):  # a URL, or user@host:path
        return url
    return Path(url).expanduser().resolve().as_uri()


def _marketplace(worktree: Path, plugin: str) -> str:
    """The name of the plugin's marketplace, after writing and committing one if it has none and that is safe."""
    path = worktree / MARKETPLACE
    text = _read(path)
    if text is not None:
        try:
            data: object = json.loads(text)
        except ValueError:
            data = None
        found = cast("dict[str, object]", data).get("name") if isinstance(data, dict) else None
        return found if isinstance(found, str) and found else plugin
    found_worktree = repos.find_worktree(worktree)
    own = found_worktree.own_branch if found_worktree is not None else None
    tracked = _git(worktree, "cat-file", "-e", f"HEAD:{MARKETPLACE}").returncode == 0
    if own is None or repos.current_branch(worktree) != own or repos.mid_merge(worktree) or tracked:
        return plugin
    listing = _listing(plugin)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(listing, indent=2) + "\n", encoding="utf-8")
    for args in (("add", "--", MARKETPLACE), ("commit", "-q", "-m", MARKETPLACE_MESSAGE, "--", MARKETPLACE)):
        result = _git(worktree, *args)
        if result.returncode != 0:
            raise WorkspaceError(f"git {' '.join(args)}: {result.stderr.strip()}")
    sessions.record_commit(worktree, _git(worktree, "rev-parse", "HEAD").stdout.strip(), "add")
    return plugin


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, check=False)
