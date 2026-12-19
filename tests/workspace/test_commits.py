"""The commit at session end: the session's files, one commit on the own branch, and what is left."""

import json
import time
from pathlib import Path

import pytest
from test_observing import Hook, Transcript, hook, project, remote, transcript, worktree  # noqa: F401
from test_repos import git, remote_repo, worktree_in
from test_sessions import trace

from ai_functions.experimental.workspace import (
    claude_code,
    end_session,
    harness,
    record_turn,
    repos,
    sessions,
    start_session,
)

SKILL = "skills/release/SKILL.md"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    files = {"ai-workspace.yaml": "frozen: [scripts/release.sh]\n", "scripts/release.sh": "echo release\n"}
    return worktree_in(tmp_path, remote_repo(tmp_path, files), "app").folder


def head(folder: Path) -> str:
    return git(folder, "rev-parse", "HEAD").strip()


def committed(folder: Path) -> list[str]:
    return git(folder, "show", "--name-only", "--format=", "HEAD").split()


def status(folder: Path) -> str:
    return git(folder, "status", "--porcelain", "--untracked-files=all")


def a_session(folder: Path, *paths: str, session: str = "s1") -> None:
    """``session`` starts, writes ``paths`` (``x`` in each) in one turn, and ends."""
    start_session(folder, session, harness="scripted", environment={})
    for path in paths:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(f"{session} wrote {path}\n")
    record_turn(folder, session, trace(f"{session}-t1", session=session))
    end_session(folder, session)


def merging(folder: Path, ref: str = "MERGE_HEAD") -> None:
    gitdir = Path(git(folder, "rev-parse", "--absolute-git-dir").strip())
    (gitdir / ref).write_text(head(folder) + "\n")


# --- the commit ------------------------------------------------------------------------------------


def test_the_session_s_files_are_one_commit_on_the_own_branch(folder: Path) -> None:
    before = head(folder)
    a_session(folder, SKILL, "skills/release/notes.md")
    assert git(folder, "rev-list", "--count", f"{before}..HEAD").strip() == "1"
    assert git(folder, "rev-parse", "HEAD^").strip() == before
    assert (
        git(folder, "log", "-1", "--format=%s%n%b%an <%ae>").strip()
        == "update release skill\nTest Person <person@example.com>"
    )
    assert committed(folder) == [
        "skills/release/SKILL.md",
        "skills/release/notes.md",
    ]
    assert repos.current_branch(folder) == "p/project" and status(folder) == ""
    [(commit, made)] = sessions.commits(folder).items()
    assert commit == head(folder) and (made["session"], made["harness"]) == ("s1", "scripted")
    assert (
        json.loads((sessions.session_folder(repos.find_worktree(folder).state, "s1") / sessions.END).read_text())[
            "commit"
        ]
        == commit
    )
    assert "s1" not in git(folder, "log", "-1", "--format=%B")


def test_new_and_deleted_files_are_committed_and_the_person_s_staged_files_stay_out(folder: Path) -> None:
    (folder / "mine.md").write_text("staged by the person\n")
    git(folder, "add", "mine.md")
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / "docs").mkdir()
    (folder / "docs/new.md").write_text("new\n")
    (folder / "INSTRUCTIONS.md").unlink()
    record_turn(folder, "s1", trace("t1", True))
    end_session(folder, "s1")
    assert git(folder, "show", "--name-status", "--format=", "HEAD").split() == [
        "D",
        "INSTRUCTIONS.md",
        "A",
        "docs/new.md",
    ]
    assert git(folder, "log", "-1", "--format=%s").strip() == "update 2 files"
    assert status(folder) == "A  mine.md\n"


def test_files_changed_before_the_session_are_not_its_own(folder: Path) -> None:
    (folder / "INSTRUCTIONS.md").write_text("the person's edit\n")
    a_session(folder, SKILL)
    assert committed(folder) == [SKILL]
    assert status(folder) == " M INSTRUCTIONS.md\n"


def test_no_change_or_a_change_undone_makes_no_commit(folder: Path) -> None:
    before = head(folder)
    a_session(folder)
    start_session(folder, "s2", harness="scripted", environment={})
    original = (folder / SKILL).read_text()
    (folder / SKILL).write_text("changed\n")
    record_turn(folder, "s2", trace("t1", True, session="s2"))
    (folder / SKILL).write_text(original)
    record_turn(folder, "s2", trace("t2", True, session="s2"))
    end_session(folder, "s2")
    assert head(folder) == before and sessions.commits(folder) == {}


def test_ending_twice_commits_once(folder: Path) -> None:
    a_session(folder, SKILL)
    after = head(folder)
    end_session(folder, "s1")
    assert head(folder) == after and len(sessions.commits(folder)) == 1


def test_a_resumed_session_commits_again_what_it_changed_since(folder: Path) -> None:
    a_session(folder, SKILL)
    first = head(folder)
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / "notes.md").write_text("later\n")
    record_turn(folder, "s1", trace("t2", True))
    end_session(folder, "s1")
    assert git(folder, "rev-parse", "HEAD^").strip() == first
    assert committed(folder) == ["notes.md"]
    assert len(sessions.commits(folder)) == 2


def test_no_git_hook_or_signing_of_the_person_s_runs(folder: Path, tmp_path: Path) -> None:
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "pre-commit").write_text("#!/bin/sh\nexit 1\n")
    (hooks / "pre-commit").chmod(0o755)
    for key, value in [("core.hooksPath", str(hooks)), ("commit.gpgsign", "true"), ("gpg.program", "false")]:
        git(folder, "config", key, value)
    a_session(folder, SKILL)
    assert committed(folder) == [SKILL]


def test_no_git_hook_of_any_kind_runs_at_the_commit(folder: Path, tmp_path: Path) -> None:
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    ran = tmp_path / "ran"
    names = ["prepare-commit-msg", "post-commit", "post-index-change", "reference-transaction", "pre-push"]
    for name in names:
        (hooks / name).write_text(f"#!/bin/sh\necho {name} >> '{ran}'\nsleep 30\n")
        (hooks / name).chmod(0o755)
    git(folder, "config", "core.hooksPath", str(hooks))
    fsmonitor = tmp_path / "fsmonitor"
    fsmonitor.write_text(f"#!/bin/sh\necho fsmonitor >> '{ran}'\nsleep 30\n")
    fsmonitor.chmod(0o755)
    git(folder, "config", "core.fsmonitor", str(fsmonitor))
    begun = time.monotonic()
    a_session(folder, SKILL)
    assert time.monotonic() - begun < 15
    assert committed(folder) == [SKILL]
    assert not ran.exists()


def test_a_git_command_that_hangs_is_stopped_and_its_files_left(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow_filter(folder)
    monkeypatch.setattr(sessions, "GIT_TIMEOUT", 2.0)
    before = head(folder)
    begun = time.monotonic()
    a_session(folder, SKILL)
    assert time.monotonic() - begun < 20
    assert head(folder) == before
    assert sessions.left_uncommitted(folder) == {SKILL: "git refused the commit"}
    end = json.loads((sessions.session_folder(sessions._state(folder), "s1") / sessions.END).read_text())
    assert end["commit"] is None
    assert not index_lock(folder).exists()


def index_lock(folder: Path) -> Path:
    return Path(git(folder, "rev-parse", "--path-format=absolute", "--git-path", "index").strip() + ".lock")


def slow_filter(folder: Path) -> None:
    common = Path(git(folder, "rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    (common / "info").mkdir(exist_ok=True)
    (common / "info" / "attributes").write_text("*.md filter=slow\n")
    git(folder, "config", "filter.slow.clean", "sleep 30; cat")


def test_a_stopped_git_command_removes_the_index_lock_it_took(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    begun = time.monotonic()
    (folder / "x.md").write_text("x\n")
    slow_filter(folder)
    monkeypatch.setattr(sessions, "GIT_TIMEOUT", 1.0)
    lock = index_lock(folder)
    with pytest.raises(repos.WorkspaceError, match="stopped"):
        sessions.git_quietly(folder, "add", "--", "x.md", index_lock=lock)
    assert not lock.exists()
    git(folder, "config", "--unset", "filter.slow.clean")
    git(folder, "add", "--", "x.md")
    assert time.monotonic() - begun < 15


def test_git_status_here_takes_no_lock(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (folder / "x.md").write_text("x\n")
    slow_filter(folder)
    git(folder, "config", "core.trustctime", "false")
    monkeypatch.setattr(sessions, "GIT_TIMEOUT", 1.0)
    (folder / "scripts/release.sh").touch()
    with pytest.raises(repos.WorkspaceError, match="stopped"):
        sessions.git_quietly(folder, "status", "--porcelain")
    assert not index_lock(folder).exists()


def test_paths_are_taken_literally(folder: Path) -> None:
    (folder / "x.md").write_text("the person's\n")
    a_session(folder, "[x].md")
    assert committed(folder) == ["[x].md"]
    assert status(folder) == "?? x.md\n"


def test_a_harness_that_fails_to_load_freezes_nothing_more(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr(harness, "load_harness", broken)
    a_session(folder, "hooks/hooks.json")
    assert committed(folder) == ["hooks/hooks.json"]


def test_a_line_cut_short_in_the_records_is_skipped(folder: Path) -> None:
    a_session(folder, SKILL)
    state = repos.find_worktree(folder).state
    with (state / sessions.COMMITS).open("a") as handle:
        handle.write('{"commit": "abc", "sess\n[1]\n')
    assert list(sessions.commits(folder)) == [head(folder)]
    (state / sessions.LEFT).write_text("[1]")
    assert sessions.left_uncommitted(folder) == {}


# --- what is left uncommitted --------------------------------------------------------------------------


def test_while_a_session_runs_the_workspace_s_files_are_its(folder: Path) -> None:
    """A change made during the session, by its tool calls or not, is the session's: edit by hand between sessions."""
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / SKILL).write_text("by the agent\n")
    (folder / "INSTRUCTIONS.md").write_text("in another editor\n")
    record_turn(folder, "s1", trace("t1"))
    (folder / SKILL).write_text("changed again\n")
    end_session(folder, "s1")
    assert committed(folder) == ["INSTRUCTIONS.md", SKILL] and status(folder) == ""
    assert (folder / SKILL).read_text() == "changed again\n" and sessions.left_uncommitted(folder) == {}


def test_a_file_uncommitted_when_the_session_started_is_left(folder: Path) -> None:
    (folder / SKILL).write_text("the person's, between sessions\n")
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / SKILL).write_text("the person's, then the agent's\n")
    (folder / "notes.md").write_text("the agent's\n")
    record_turn(folder, "s1", trace("t1"))
    end_session(folder, "s1")
    assert committed(folder) == ["notes.md"]
    assert sessions.left_uncommitted(folder) == {SKILL: "uncommitted when the session started"}
    git(folder, "commit", "-qam", "the person commits it")
    start_session(folder, "s1", harness="scripted", environment={})  # resumed: as things are now
    (folder / SKILL).write_text("the agent's, resumed\n")
    record_turn(folder, "s1", trace("t2"))
    end_session(folder, "s1")
    assert committed(folder) == [SKILL] and sessions.left_uncommitted(folder) == {}


def test_two_sessions_each_commit_their_own(folder: Path) -> None:
    start_session(folder, "a", harness="scripted", environment={})
    start_session(folder, "b", harness="scripted", environment={})
    (folder / SKILL).write_text("a's\n")
    record_turn(folder, "a", trace("a1", [SKILL], session="a"))
    (folder / "notes.md").write_text("b's\n")
    record_turn(folder, "b", trace("b1", ["notes.md"], session="b"))
    end_session(folder, "a")
    assert committed(folder) == [SKILL]
    end_session(folder, "b")
    assert committed(folder) == ["notes.md"]
    assert sorted(m["session"] for m in sessions.commits(folder).values()) == ["a", "b"]


def test_frozen_files_are_left_as_head_s_config_says(folder: Path) -> None:
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / "ai-workspace.yaml").write_text("frozen: []\n")  # the session's edit unfreezes nothing
    (folder / "scripts/release.sh").write_text("echo changed\n")
    (folder / SKILL).write_text("changed\n")
    record_turn(folder, "s1", trace("t1", True))
    end_session(folder, "s1")
    assert committed(folder) == [SKILL]
    assert sessions.left_uncommitted(folder) == {"ai-workspace.yaml": "frozen", "scripts/release.sh": "frozen"}


def test_the_harness_s_own_files_are_frozen(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Scripted:
        name = "scripted"
        frozen = ("hooks/",)

    monkeypatch.setattr(harness, "load_harness", lambda name: Scripted())
    a_session(folder, "hooks/hooks.json", SKILL)
    assert committed(folder) == [SKILL]
    assert sessions.left_uncommitted(folder) == {"hooks/hooks.json": "frozen"}


def test_claude_code_s_own_files_are_frozen() -> None:
    assert claude_code.HARNESS.frozen == (".claude-plugin/", "hooks/")
    assert harness.load_harness("claude-code").frozen == (".claude-plugin/", "hooks/")


def test_an_invalid_config_at_head_leaves_everything(tmp_path: Path) -> None:
    folder = worktree_in(tmp_path, remote_repo(tmp_path, {"ai-workspace.yaml": "frozen: nope\n"}), "app").folder
    before = head(folder)
    a_session(folder, SKILL)
    assert head(folder) == before
    assert sessions.left_uncommitted(folder) == {SKILL: "ai-workspace.yaml isn't valid"}


@pytest.mark.parametrize("ref", ["MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD"])
def test_mid_merge_everything_is_left(folder: Path, ref: str) -> None:
    before = head(folder)
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / SKILL).write_text("x\n")
    record_turn(folder, "s1", trace("t1", True))
    merging(folder, ref)
    end_session(folder, "s1")
    assert head(folder) == before
    assert sessions.left_uncommitted(folder) == {SKILL: "mid-merge"}


def test_what_a_session_left_mid_merge_is_committed_by_a_later_one(folder: Path) -> None:
    """What a session's end left is the sessions', not the person's: the next session to change it commits it."""
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / SKILL).write_text("x\n")
    record_turn(folder, "s1", trace("t1"))
    merging(folder)
    end_session(folder, "s1")
    gitdir = Path(git(folder, "rev-parse", "--absolute-git-dir").strip())
    (gitdir / "MERGE_HEAD").unlink()  # the merge is done
    a_session(folder, SKILL, session="s2")
    assert committed(folder) == [SKILL] and sessions.left_uncommitted(folder) == {}


@pytest.mark.parametrize("move", [("checkout", "-q", "-b", "other"), ("checkout", "-q", "--detach")])
def test_on_another_branch_everything_is_left(folder: Path, move: tuple[str, ...]) -> None:
    start_session(folder, "s1", harness="scripted", environment={})
    git(folder, *move)
    before = head(folder)
    (folder / SKILL).write_text("x\n")
    record_turn(folder, "s1", trace("t1", True))
    end_session(folder, "s1")
    assert head(folder) == before and git(folder, "rev-parse", "p/project").strip() == before
    assert sessions.left_uncommitted(folder) == {SKILL: "not on its own branch"}


def test_a_commit_git_refuses_is_left_and_the_end_still_kept(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(key)
    git(folder, "config", "user.useConfigOnly", "true")
    before = head(folder)
    a_session(folder, SKILL)
    assert head(folder) == before and sessions.open_sessions(folder) == {}
    assert sessions.left_uncommitted(folder) == {SKILL: "git refused the commit"}


def test_what_is_left_is_dropped_once_committed_or_undone(folder: Path) -> None:
    a_session(folder, "scripts/release.sh", SKILL)
    assert sessions.left_uncommitted(folder) == {"scripts/release.sh": "frozen"}
    git(folder, "checkout", "--", "scripts/release.sh")
    assert sessions.left_uncommitted(folder) == {}
    (folder / "scripts/release.sh").write_text("again\n")
    assert sessions.left_uncommitted(folder) == {"scripts/release.sh": "frozen"}
    git(folder, "checkout", "--", "scripts/release.sh")
    start_session(folder, "s0", harness="scripted", environment={})
    (folder / SKILL).write_text("by the agent\n")
    record_turn(folder, "s0", trace("s0-t1", session="s0"))
    git(folder, "checkout", "-q", "--detach")  # the edit comes along, the branch doesn't
    end_session(folder, "s0")
    git(folder, "checkout", "-q", "p/project")
    assert sessions.left_uncommitted(folder) == {SKILL: "not on its own branch"}
    git(folder, "checkout", "--", SKILL)
    a_session(folder, SKILL, session="s2")  # a later session commits it
    assert sessions.left_uncommitted(folder) == {}
    assert SKILL not in json.loads((repos.find_worktree(folder).state / sessions.LEFT).read_text())


def test_what_each_session_left_is_kept(folder: Path) -> None:
    (folder / "INSTRUCTIONS.md").write_text("the person's\n")
    start_session(folder, "s1", harness="scripted", environment={})
    (folder / "INSTRUCTIONS.md").write_text("the person's, then the agent's\n")
    record_turn(folder, "s1", trace("t1"))
    end_session(folder, "s1")
    a_session(folder, "scripts/release.sh", session="s2")
    assert sessions.left_uncommitted(folder) == {
        "INSTRUCTIONS.md": "uncommitted when the session started",
        "scripts/release.sh": "frozen",
    }
    end = sessions.session_folder(repos.find_worktree(folder).state, "s2") / sessions.END
    assert json.loads(end.read_text())["left"] == {"scripts/release.sh": "frozen"}


# --- the title -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        ([SKILL], "update release skill"),
        ([SKILL, "skills/release/scripts/tag.sh"], "update release skill"),
        (["commands/ship.md"], "update ship command"),
        (["agents/reviewer.md"], "update reviewer agent"),
        (["docs/a.md"], "update docs/a.md"),
        (["skills"], "update skills"),
        ([SKILL, "docs/a.md", "x.md"], "update 3 files"),
    ],
)
def test_the_title_is_from_the_files(paths: list[str], expected: str) -> None:
    assert sessions.title(paths) == expected


# --- with Claude Code ------------------------------------------------------------------------------


def test_session_end_commits_and_the_next_start_names_what_was_left(
    hook: Hook,  # noqa: F811
    worktree: repos.Worktree,  # noqa: F811
    transcript: Transcript,  # noqa: F811
) -> None:
    hook("SessionStart")
    transcript.prompt("fix the release skill and the plugin's description")
    plugin = worktree.folder / ".claude-plugin/plugin.json"
    (worktree.folder / SKILL).write_text("Tag it, then push the tag.\n")
    plugin.write_text('{"name": "team-agent", "description": "changed"}\n')
    transcript.edit(worktree.folder / SKILL)
    transcript.edit(plugin, ident="call2", message="m3")
    transcript.answer("Done.")
    hook("Stop")
    hook("SessionEnd")
    folder = worktree.folder
    assert git(folder, "log", "-1", "--format=%s").strip() == "update release skill"
    assert committed(folder) == [SKILL]
    assert sessions.commits(folder)[head(folder)]["harness"] == "claude-code"
    line = json.loads(hook("SessionStart", "s2"))["systemMessage"]
    assert line.endswith("(1 uncommitted file; left uncommitted: .claude-plugin/plugin.json (frozen))")


def test_an_assistant_entry_without_a_message_doesn_t_stop_the_session(
    hook: Hook,  # noqa: F811
    worktree: repos.Worktree,  # noqa: F811
    transcript: Transcript,  # noqa: F811
) -> None:
    hook("SessionStart")
    transcript.prompt("one")
    with transcript.path.open("a") as handle:
        handle.write(json.dumps({"type": "assistant", "uuid": "odd", "message": "not an object"}) + "\n")
    (worktree.folder / SKILL).write_text("by a shell\n")
    transcript.add("assistant", [{"type": "tool_use", "id": "c", "name": "Bash", "input": {}}], message={"id": "m"})
    hook("Stop")
    hook("SessionEnd")
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["one"]
    assert git(worktree.folder, "log", "-1", "--format=%s").strip() == "update release skill"


def test_the_start_line_runs_no_fsmonitor_of_the_person_s(folder: Path, tmp_path: Path) -> None:
    ran = tmp_path / "ran"
    fsmonitor = tmp_path / "fsmonitor"
    fsmonitor.write_text(f"#!/bin/sh\necho fsmonitor >> '{ran}'\n")
    fsmonitor.chmod(0o755)
    git(folder, "config", "core.fsmonitor", str(fsmonitor))
    (folder / "notes.md").write_text("x\n")
    assert "1 uncommitted file" in claude_code.start_line(folder, "team-agent")
    assert not ran.exists()
