"""The ``ai-workspace`` command."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from . import claude_code, repos, sessions, updates
from . import harness as harnesses
from .repos import WorkspaceError

COMMAND = "ai-workspace"
HARNESSES_FILE = repos.HARNESSES_FILE
NATIVE_HOOK = "native-hook"
NO_TERMINAL = "not written: stdin isn't a terminal, so nobody can say yes; run it again in a terminal"


def main(argv: list[str] | None = None) -> int:
    """Run the command line; returns the exit code."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == [NATIVE_HOOK]:
        return native_hook()
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return int(stop.code or 0)
    if not hasattr(args, "run"):
        parser.print_usage(sys.stderr)
        return 2
    try:
        return int(args.run(args))
    except WorkspaceError as error:
        print(f"{COMMAND}: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt as stop:
        notes = "".join(f"; {note}" for note in getattr(stop, "__notes__", ()))
        print(f"{COMMAND}: interrupted{notes}", file=sys.stderr)
        return 130


def native_hook() -> int:
    """``native-hook``: what the Claude Code harness's hooks run, their JSON on stdin (``claude_code.native_hook``).

    It never blocks or fails a session, so it returns 0 always: it's handled before argparse, so no
    argument makes it exit otherwise, and whatever goes wrong is caught. It prints only what Claude
    Code is meant to read (``SessionStart``'s line and context), never anything on stderr.
    """
    try:
        text = sys.stdin.read()
        payload: object = json.loads(text) if text.strip() else {}
        if isinstance(payload, dict):
            out = claude_code.native_hook(cast("dict[str, object]", payload), os.environ)
            if out:
                print(out, flush=True)
    except BaseException:  # noqa: BLE001 - a hook must not fail, whatever goes wrong
        pass
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=COMMAND, description="Agents whose sessions improve them.")
    sub = parser.add_subparsers(metavar="COMMAND")
    new = sub.add_parser("new", help="start a new, empty workspace repo in a folder")
    new.add_argument("folder", help="the folder to make (new, or empty; not inside another git repo)")
    new.add_argument("--name", help="the workspace's name (default: the folder's)")
    new.add_argument("--harness", default=harnesses.DEFAULT, help="whose starting files (default: %(default)s)")
    new.set_defaults(run=_new)
    add = sub.add_parser("add", help="import a workspace repo in this project (once per project and workspace)")
    add.add_argument("repo", help="the workspace repo: anything `git clone` can reach")
    add.add_argument("--name", help="the import's name (default: the harness's, else the repo's)")
    add.add_argument("--branch", help="the worktree's branch (default: <user>/<project>)")
    add.add_argument("--harness", help=f"the harness to set up (default: the workspace's, else {harnesses.DEFAULT})")
    add.set_defaults(run=_add)
    status = sub.add_parser("status", help="what's imported, uncommitted, unpushed, new upstream")
    status.add_argument("-w", dest="workspace", metavar="NAME", help="only this import")
    status.set_defaults(run=_status)
    log = sub.add_parser("log", help="your branch's versions, and what made each")
    log.add_argument("-w", dest="workspace", metavar="NAME", help="the import, when the project has several")
    log.set_defaults(run=_log)
    undo = sub.add_parser("undo", help="revert a commit on your branch (a new commit)")
    undo.add_argument("commit", nargs="?", help="the commit to revert (default: your branch's last)")
    undo.add_argument("-w", dest="workspace", metavar="NAME", help="the import, when the project has several")
    undo.set_defaults(run=_undo)
    update = sub.add_parser("update", help="run an update module on a copy; commit its changes if you say yes")
    update.add_argument("module", help=f"the module: {updates.IMPROVE}, or one named in {repos.CONFIG_FILE}")
    update.add_argument("-w", dest="workspace", metavar="NAME", help="the import, when the project has several")
    update.add_argument("-p", dest="goal", metavar="TEXT", help="what you want it to improve")
    update.add_argument("--session", metavar="ID", help="only this session")
    update.add_argument("--all", action="store_true", help="improve: every session, the ones it has read before too")
    update.set_defaults(run=_update)
    return parser


NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")
CONFIG_TEMPLATE = """\
# This workspace's settings (optional). People edit this file; sessions and modules never do.
harness: {harness}   # the agent program whose format these files are in
frozen: []        # files sessions and modules must not change, e.g. a script people or CI run
updates:          # update modules, run with `ai-workspace update <name>`
  improve: {}
"""


def _new(args: argparse.Namespace) -> int:
    """``new <folder>``: the harness's starting files and ``ai-workspace.yaml``, as the first commit of a new repo."""
    folder = Path(args.folder).expanduser().absolute()
    name = args.name or folder.name.lower()
    if not name or not set(name) <= NAME_CHARS or name.startswith("-"):
        raise WorkspaceError(
            f"{name!r} can't name a workspace: use lowercase letters, digits and -, e.g. --name my-skills"
        )
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise WorkspaceError(f"{folder}: not an empty folder; `new` starts a workspace from nothing")
    above = folder.parent
    while not above.exists():
        above = above.parent
    inside = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=above, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    if inside.returncode == 0:
        raise WorkspaceError(
            f"{folder} is inside the git repo {inside.stdout.strip()}: a workspace is a repo of its own; "
            "make it elsewhere, then `ai-workspace add` it there"
        )
    config = CONFIG_TEMPLATE.replace("{harness}", args.harness)
    files = {**harnesses.load_harness(args.harness).scaffold(name), repos.CONFIG_FILE: config}
    folder.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding="utf-8")
    for git in (("init", "-q", "-b", "main"), ("add", "-A"), ("commit", "-q", "-m", f"a new workspace: {name}")):
        result = subprocess.run(["git", *git], cwd=folder, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            raise WorkspaceError(f"git {' '.join(git)} in {folder}: {result.stderr.strip()}")
    print(f"{name}: a new workspace in {folder} ({', '.join(sorted(files))})")
    print(f"next: push it where others can reach it, or keep it here; then `{COMMAND} add {folder}` in a project")
    return 0


def _add(args: argparse.Namespace) -> int:
    """``add <repo>``: the clone, the worktree on its branch, then the harness's setup, shown and written after yes."""
    top = _project_top(Path.cwd())
    if repos.find_worktree(top) is not None:
        raise WorkspaceError(f"{top} is a workspace's worktree: run `{COMMAND} add` in the project")
    if repos.mid_merge(top):
        raise WorkspaceError(f"{top} is in the middle of a merge: finish or abort it, then run it again")
    if args.name is not None:
        repos.check_name(args.name)
    if args.branch is not None:
        repos.check_branch(args.branch)
    repo = _repo_location(args.repo)
    try:
        clone_name = repos.repo_name(repo)
    except WorkspaceError:
        clone_name = "workspace"
    made = not repos.clone_folder(repo, clone_name).exists()
    try:
        clone, harness, name, folder, branch = _import(args, top, repo, clone_name)
        worktree = repos.add_worktree(clone, folder, branch)
    except WorkspaceError:
        if made:  # refused before the worktree was made: so is a clone made just now (one there already is shared)
            shutil.rmtree(repos.clone_folder(repo, clone_name), ignore_errors=True)
        raise
    on = repos.current_branch(worktree.folder)
    print(f"{repos.IMPORTS}/{name}/: a worktree of {repo}, on {on or 'a detached HEAD'}")
    if on != branch:
        print(f"  kept as it is: it isn't on {branch}")
    before = _git(worktree.folder, "rev-parse", "HEAD").stdout.strip()
    files = [harnesses.ProjectFile(".gitignore", harnesses.AddLines((f"{repos.IMPORTS}/",)))]
    files.extend(harness.setup(top, worktree.folder, name))
    for line in _git(worktree.folder, "log", "--format=%h %s", f"{before}..HEAD").stdout.splitlines():
        print(f"  committed on {on}: {line}")
    planned = harnesses.plan(top, files)
    if not any(entry.added or entry.removed for entry in planned):
        _show(planned)
        print("the project's files have everything already: nothing to write")
        _record_harness(worktree, harness.name)
        return 0
    print("to write in the project (nothing is committed; commit the shared files with your code):")
    _show(planned)
    if not sys.stdin.isatty():
        print(NO_TERMINAL)
        return 0
    if not _yes("Write these? [y/N] "):
        print("nothing written")
        return 0
    written = harnesses.write(top, planned)
    print(f"written: {', '.join(written)}")
    _record_harness(worktree, harness.name)
    if harness.name == claude_code.HARNESS.name and not claude_code.hook_command().startswith("/"):
        print(
            f"warning: `{COMMAND}` isn't installed on your PATH, so Claude Code can't run the hooks and sessions "
            f"won't be observed: install it (`uv tool install ...`), then run `{COMMAND} add` again",
            file=sys.stderr,
        )
    return 0


def _import(
    args: argparse.Namespace, top: Path, repo: str, clone_name: str
) -> tuple[Path, harnesses.Harness, str, Path, str]:
    """``add`` up to the worktree: the clone, the harness, and the import's name, folder and branch."""
    clone = repos.clone_or_fetch(repo, clone_name)
    ref = f"refs/remotes/{repos.REMOTE}/{repos.default_branch(clone)}"
    if args.branch is not None and _has_branch(clone, args.branch):
        ref = f"refs/heads/{args.branch}"

    def read(path: str) -> str | None:
        result = _git(clone, "show", f"{ref}:{path}")
        return result.stdout if result.returncode == 0 else None

    declared = repos.parse_config(read(repos.CONFIG_FILE)).harness
    if args.harness is not None and declared and args.harness not in declared:
        raise WorkspaceError(
            f"the workspace's {repos.CONFIG_FILE} says its files are for {', '.join(declared)}, "
            f"not {args.harness}: add it without --harness, or with one of those"
        )
    harness = harnesses.load_harness(args.harness or (declared[0] if declared else harnesses.DEFAULT))
    plugin = harness.workspace_name(read)
    name = args.name or plugin or repos.repo_name(repo)
    if harness.name == claude_code.HARNESS.name and plugin:
        claude_code.refuse_a_second(top, plugin, name)  # before the worktree is made
    folder = repos.import_folder(top, name)
    recorded = repos.Worktree(folder, clone, repos.worktree_id(folder, clone)).own_branch
    branch = args.branch or recorded or repos.default_branch_name(top)
    if args.branch is None and recorded is None and repos.find_worktree(folder) is None and _has_branch(clone, branch):
        raise WorkspaceError(f"the branch {branch} is another import's already: choose one with --branch")
    return clone, harness, name, folder, branch


# --- status, log, undo ---------------------------------------------------------------------------


def _status(args: argparse.Namespace) -> int:
    """``status``: each import's version and branch, what is uncommitted (and left by a session), unpushed, upstream."""
    failed = 0
    for name, worktree in _imports(args, every=True):
        try:
            _status_of(name, worktree)
        except WorkspaceError as error:  # one import's git failing doesn't hide the others
            print(f"{COMMAND}: {name}: {error}", file=sys.stderr)
            failed = 1
    return failed


def _status_of(name: str, worktree: repos.Worktree | None) -> None:
    if worktree is None:
        why = (
            "not a worktree of a workspace repo"
            if (_project() / repos.IMPORTS / name).exists()
            else "its folder is gone"
        )
        print(f"{name}: {why}: run `{COMMAND} add <repo>` again to make it")
        return
    folder = worktree.folder
    head = _quiet(folder, "rev-parse", "--short", "HEAD")
    on = repos.current_branch(folder)
    print(f"{name}: {head} on {on or 'a detached HEAD'} ({repos.IMPORTS}/{name}/)")
    own = worktree.own_branch
    if repos.mid_merge(folder):
        print("  in the middle of a merge: sessions' changes aren't committed until it's finished or aborted")
    if own is not None and on != own:
        print(f"  not on its own branch {own}: sessions' changes aren't committed while it isn't")
    changed = sorted(sessions.uncommitted(folder))
    if changed:
        print(f"  uncommitted: {', '.join(changed)}")
    left = sessions.left_uncommitted(folder)
    if left:
        print("  left uncommitted by a session: " + ", ".join(f"{path} ({why})" for path, why in left.items()))
    upstream = _upstream(worktree)
    branch = upstream.removeprefix("refs/remotes/") if upstream is not None else None
    git_here = f"git -C {_relative(folder)}"
    unpushed = _quiet(folder, "rev-list", "--count", "HEAD", "--not", f"--remotes={repos.REMOTE}")
    if unpushed != "0":
        review = f"diff {branch}..." if branch is not None else f"log -p HEAD --not --remotes={repos.REMOTE}"
        print(f"  unpushed: {_commits(unpushed)}")
        print(f"    review: {git_here} {review}")
        print(f"    share:  {git_here} push {repos.REMOTE} HEAD, then a code review")
    if upstream is not None and branch is not None:
        new = _quiet(folder, "rev-list", "--count", f"HEAD..{upstream}")
        if new != "0":
            print(f"  new upstream: {_commits(new)} on {branch}, as last fetched")
            print(f"    get them: {git_here} pull {repos.REMOTE} {branch.removeprefix(repos.REMOTE + '/')}")


def _log(args: argparse.Namespace) -> int:
    """``log``: the own branch's commits since it left the repo's default branch, newest first, and what made each."""
    name, worktree = _one_import(args)
    folder = worktree.folder
    branch = worktree.own_branch or repos.current_branch(folder)
    tip = f"refs/heads/{branch}" if branch is not None else "HEAD"
    upstream = _upstream(worktree)
    since = f" since {upstream.removeprefix('refs/remotes/')}" if upstream is not None else ""
    print(f"{name}: {branch or 'a detached HEAD'}{since}, newest first")
    made = sessions.commits(folder)
    listing = _quiet(folder, "log", "--format=%H%x1f%h%x1f%an%x1f%s", tip, *(["--not", upstream] if upstream else []))
    lines = [line.split("\x1f", 3) for line in listing.splitlines() if line]
    for commit, short, author, subject in lines:
        print(f"  {short} {subject} ({_made_by(made.get(commit), author)})")
    if not lines:
        print("  no commits of its own yet")
    if upstream is not None:
        base = _quiet(folder, "merge-base", tip, upstream)
        if base:
            print(f"  from {_quiet(folder, 'log', '-1', '--format=%h %s', base)} (the repo's)")
    return 0


def _made_by(record: Mapping[str, object] | None, author: str) -> str:
    """What made a commit, from its record in ``commits.jsonl``; a person's (its author) without one."""
    found = record or {}
    if "session" in found:
        harness = f", {found['harness']}" if found.get("harness") else ""
        return f"session {found['session']}{harness}"
    if found.get("by") == "undo":
        return f"undo of {str(found.get('reverted', ''))[:7]}, by {author}"
    if found.get("by") == "update":
        return f"update {found.get('module', '')}, by {author}"
    if found.get("by") == "add":
        return f"{COMMAND} add, by {author}"
    return f"by {author}"


def _undo(args: argparse.Namespace) -> int:
    """``undo [COMMIT]``: revert a commit of the own branch (its last by default) with a new commit; never a rewrite.

    Refused off the own branch, mid-merge, for a commit not on the branch or a merge, without
    ``COMMIT`` when the branch has none of its own, and when a file the commit changed has
    uncommitted edits. No git hook of the person's runs, nothing is signed or pushed.
    """
    name, worktree = _one_import(args)
    folder = worktree.folder
    own = worktree.own_branch
    if own is None or repos.current_branch(folder) != own:
        raise WorkspaceError(f"nothing reverted: {name} isn't on its own branch {own or '(none recorded)'}")
    if repos.mid_merge(folder):
        raise WorkspaceError(f"nothing reverted: {name} is in the middle of a merge; finish or abort it first")
    given = args.commit or "HEAD"
    found = sessions.git_quietly(folder, "rev-parse", "--verify", "-q", f"{given}^{{commit}}")
    commit = found.stdout.decode().strip()
    if found.returncode or not commit:
        raise WorkspaceError(f"nothing reverted: {given} isn't a commit")
    if sessions.git_quietly(folder, "merge-base", "--is-ancestor", commit, "HEAD").returncode:
        raise WorkspaceError(f"nothing reverted: {given} isn't a commit on {own}")
    upstream = _upstream(worktree)
    if args.commit is None and upstream is not None:
        if sessions.git_quietly(folder, "merge-base", "--is-ancestor", commit, upstream).returncode == 0:
            raise WorkspaceError(f"nothing reverted: {own} has no commit of its own (name one to revert the repo's)")
    if len(_quiet(folder, "rev-list", "--parents", "-n", "1", commit).split()) > 2:
        raise WorkspaceError(f"nothing reverted: {commit[:7]} is a merge; revert it with git, choosing its parent")
    touched = set(
        _quiet(folder, "diff-tree", "--root", "--no-commit-id", "-r", "-z", "--name-only", commit).split("\0")
    )
    dirty = sorted(sessions.uncommitted(folder) & touched)
    if dirty:
        raise WorkspaceError(
            f"nothing reverted: {', '.join(dirty)} has uncommitted edits; commit or discard them first"
        )
    try:  # the person waits on it, so it isn't stopped: stopped, it could leave files half checked out
        result = sessions.git_quietly(folder, "-c", "commit.gpgsign=false", "revert", "--no-edit", commit, stop=False)
    finally:  # a conflict, or ^C: backed out, so the worktree is as it was
        if sessions.git_quietly(folder, "rev-parse", "-q", "--verify", "REVERT_HEAD").returncode == 0:
            sessions.git_quietly(folder, "revert", "--abort")
    if result.returncode:
        why = (result.stderr or result.stdout).decode(errors="replace").strip()
        raise WorkspaceError(f"nothing reverted: git revert {commit[:7]}: {why}")
    made = _quiet(folder, "rev-parse", "HEAD")
    sessions.record_commit(folder, made, "undo", reverted=commit)
    subject = _quiet(folder, "log", "-1", "--format=%s", commit)
    print(f"{name}: reverted {commit[:7]} ({subject}) with {made[:7]} on {own}")
    return 0


def _update(args: argparse.Namespace) -> int:
    """``update <module>``: run it on a scratch copy, write and show its changes; commit them on yes, else put back."""
    name, worktree = _one_import(args)
    options: dict[str, object] = {"session": args.session} if args.session is not None else {}
    if args.all:
        options["all"] = True
    proposal = updates.propose(worktree, args.module, goal=args.goal, options=options)
    if isinstance(proposal, updates.Unchanged):
        print(f"{name}: {args.module} changed nothing")
        for note in proposal.notes:
            print(f"{args.module} says: {note}")
        return 0
    committed = False
    try:
        print(f"{name}: {args.module} changed {', '.join(proposal.paths)} (written in the worktree, not committed):")
        print(proposal.diff(), end="")
        for note in proposal.notes:
            print(f"{args.module} says: {note}")
        if not sys.stdin.isatty():
            print("not committed: stdin isn't a terminal, so nobody can say yes; run it again in a terminal")
        elif _yes(f"Commit these on {worktree.own_branch}? [y/N] "):
            committed = True  # settled either way: until it commits, anything that stops commit() puts all back
            made = proposal.commit()
            print(f"{name}: committed {made[:7]} on {worktree.own_branch} (to share: `git push {repos.REMOTE} HEAD`)")
            return 0
    finally:
        if not committed:
            left = proposal.put_back()
            but = f", but for {', '.join(left)} (changed since)" if left else ""
            print(f"put back: the worktree is as it was{but}")
    return 0


def _yes(question: str) -> bool:
    print(question, end="", file=sys.stderr, flush=True)
    try:
        answer = input()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    return answer.strip().lower() in ("y", "yes")


def _imports(args: argparse.Namespace, *, every: bool = False) -> list[tuple[str, repos.Worktree | None]]:
    """The imports ``-w`` names, else (``every``) all the project's, else the one whose worktree the cwd is in."""
    project = _project()
    top = _project_top(Path.cwd())
    here = repos.find_worktree(top)
    found = repos.imports(project)
    if not found:
        raise WorkspaceError(f"no workspace is imported in {project}: run `{COMMAND} add <repo>` there")
    wanted = args.workspace or (here.folder.name if here is not None and here.folder.name in found else None)
    if wanted is not None:
        if wanted not in found:
            raise WorkspaceError(f"no import {wanted!r} in {project}: it has {', '.join(found)}")
        return [(wanted, found[wanted])]
    if not every and len(found) > 1:
        raise WorkspaceError(f"{project} imports several workspaces ({', '.join(found)}): name one with -w")
    return list(found.items())


def _project() -> Path:
    """The project the cwd is in: from an import's worktree, the project that imports it."""
    top = _project_top(Path.cwd())
    if repos.find_worktree(top) is not None and top.parent == top.parents[2] / repos.IMPORTS:
        return top.parents[2]
    return top


def _relative(folder: Path) -> str:
    """``folder`` as a path from the current folder, for a command a person can copy (absolute if that's shorter)."""
    relative = os.path.relpath(folder, Path.cwd())
    return relative if len(relative) <= len(str(folder)) else str(folder)


def _one_import(args: argparse.Namespace) -> tuple[str, repos.Worktree]:
    [(name, worktree)] = _imports(args)
    if worktree is None:
        raise WorkspaceError(
            f"{name} isn't a worktree of a workspace repo: run `{COMMAND} add <repo>` again to make it"
        )
    return name, worktree


def _upstream(worktree: repos.Worktree) -> str | None:
    """The repo's default branch as last fetched (``refs/remotes/origin/main``); ``None`` if it has none."""
    try:
        return f"refs/remotes/{repos.REMOTE}/{repos.default_branch(worktree.clone)}"
    except WorkspaceError:
        return None


def _commits(count: str) -> str:
    return f"{count} commit{'' if count == '1' else 's'}"


def _quiet(folder: Path, *args: str) -> str:
    """``git args``' output, stripped, with no hook or fsmonitor of the person's; ``WorkspaceError`` if it fails."""
    result = sessions.git_quietly(folder, *args)
    if result.returncode:
        raise WorkspaceError(f"git {' '.join(args)}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout.decode(errors="replace").strip()


def _show(planned: list[harnesses.Planned]) -> None:
    for entry in planned:
        print(f"  {entry.path}{' (new)' if entry.before is None else ''}:")
        for line in entry.removed:
            print(f"    - {line} (an earlier `add` wrote it)")
        for line in entry.added:
            print(f"    + {line}")
        for line in entry.kept:
            print(f"    = {line}")


def _record_harness(worktree: repos.Worktree, name: str) -> None:
    have = worktree.harnesses
    if name not in have:
        worktree.state.mkdir(parents=True, exist_ok=True)
        (worktree.state / HARNESSES_FILE).write_text("".join(f"{line}\n" for line in [*have, name]))


def _project_top(folder: Path) -> Path:
    result = _git(folder, "rev-parse", "--show-toplevel")
    top = result.stdout.strip()
    if result.returncode != 0:
        raise WorkspaceError(f"{folder} isn't in a git repository: run `{COMMAND} add` in a project's repo")
    return Path(top).resolve()


def _repo_location(repo: str) -> str:
    """A path that exists, made absolute (the clone fetches from elsewhere); anything else as given."""
    path = Path(repo).expanduser()
    return str(path.resolve()) if path.exists() else repo


def _has_branch(clone: Path, branch: str) -> bool:
    return _git(clone, "rev-parse", "-q", "--verify", f"refs/heads/{branch}").returncode == 0


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=folder, capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL
    )
