"""``status``, ``log`` and ``undo``, with ``-w`` when a project imports several workspaces."""

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from test_add import project_at
from test_commits import a_session, merging
from test_observing import a_remote, add_import
from test_repos import git, push_change, remote_repo

from ai_functions.experimental.workspace import cli, repos, sessions

SKILL = "skills/release/SKILL.md"
MARKETPLACE = ".claude-plugin/marketplace.json"
Run = Callable[..., tuple[int, str, str]]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return project_at(tmp_path / "app")


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    files = {"ai-workspace.yaml": "frozen: [scripts/release.sh]\n", "scripts/release.sh": "x\n", MARKETPLACE: "{}"}
    return remote_repo(tmp_path, files)


@pytest.fixture
def folder(project: Path, remote: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return add_import(project, remote, monkeypatch).folder


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], project: Path) -> Run:
    def go(*args: str, cwd: Path | None = None) -> tuple[int, str, str]:
        monkeypatch.chdir(cwd or project)
        capsys.readouterr()
        code = cli.main(list(args))
        out, err = capsys.readouterr()
        return code, out, err

    return go


def short(folder: Path, ref: str = "HEAD") -> str:
    return git(folder, "rev-parse", "--short", ref).strip()


def head(folder: Path) -> str:
    return git(folder, "rev-parse", "HEAD").strip()


def commit_by_person(folder: Path, path: str, text: str, message: str) -> str:
    (folder / path).parent.mkdir(parents=True, exist_ok=True)
    (folder / path).write_text(text)
    git(folder, "add", "--", path)
    git(folder, "commit", "-qm", message)
    return head(folder)


# --- status ----------------------------------------------------------------------------------------


def test_status_of_a_clean_import_is_its_version_and_branch(run: Run, folder: Path) -> None:
    assert run("status") == (0, f"team-agent: {short(folder)} on person/app (.ai-workspace/imports/team-agent/)\n", "")


def test_status_says_what_is_uncommitted_left_unpushed_and_new_upstream(
    run: Run, folder: Path, remote: Path, tmp_path: Path
) -> None:
    a_session(folder, SKILL, "scripts/release.sh")  # the skill is committed, the frozen script left
    (folder / "notes.md").write_text("mine\n")
    push_change(tmp_path, remote, "INSTRUCTIONS.md", "new\n")
    git(repos.find_worktree(folder).clone, "fetch", "-q", "origin")
    code, out, _ = run("status")
    assert code == 0
    assert out.splitlines()[1:] == [
        "  uncommitted: notes.md, scripts/release.sh",
        "  left uncommitted by a session: scripts/release.sh (frozen)",
        "  unpushed: 1 commit",
        "    review: git -C .ai-workspace/imports/team-agent diff origin/main...",
        "    share:  git -C .ai-workspace/imports/team-agent push origin HEAD, then a code review",
        "  new upstream: 1 commit on origin/main, as last fetched",
        "    get them: git -C .ai-workspace/imports/team-agent pull origin main",
    ]
    review = out.splitlines()[4].split("review: ")[1].split()  # the command works as printed, from the project
    shown = subprocess.run(review, cwd=folder.parent.parent.parent, capture_output=True, text=True, check=True)
    assert shown.stdout.startswith("diff --git a/skills/release/SKILL.md")
    code, out, _ = run("status", cwd=folder / "skills")  # from inside the worktree, the path is from there
    assert "    review: git -C .. diff origin/main..." in out
    git(folder, "push", "-q", "origin", "HEAD")
    assert "unpushed" not in run("status")[1]


def test_status_says_when_sessions_changes_aren_t_committed(run: Run, folder: Path) -> None:
    git(folder, "checkout", "-q", "-b", "elsewhere")
    merging(folder)
    out = run("status")[1].splitlines()
    assert out[0].startswith("team-agent: ") and " on elsewhere " in out[0]
    assert out[1:] == [
        "  in the middle of a merge: sessions' changes aren't committed until it's finished or aborted",
        "  not on its own branch person/app: sessions' changes aren't committed while it isn't",
    ]


def test_status_shows_every_import_and_w_picks_one(
    run: Run, project: Path, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = add_import(project, a_remote(tmp_path / "second", "mine"), monkeypatch, "--name", "mine").folder
    code, out, _ = run("status")
    assert code == 0 and [line.split(":")[0] for line in out.splitlines() if line[0] != " "] == ["mine", "team-agent"]
    assert (
        run("status", "-w", "mine")[1].splitlines()[0]
        == f"mine: {short(other)} on person/app (.ai-workspace/imports/mine/)"
    )
    assert "team-agent" not in run("status", "-w", "mine")[1]
    code, out, err = run("status", "-w", "nope")
    assert (code, out) == (1, "") and "no import 'nope'" in err and "mine, team-agent" in err


def test_status_names_an_import_whose_folder_isn_t_a_worktree(run: Run, project: Path, folder: Path) -> None:
    shutil.rmtree(folder / ".git", ignore_errors=True)
    (folder / ".git").unlink(missing_ok=True)
    assert run("status") == (
        0,
        "team-agent: not a worktree of a workspace repo: run `ai-workspace add <repo>` again to make it\n",
        "",
    )
    code, _, err = run("log")
    assert code == 1 and "isn't a worktree" in err


def test_status_without_an_import_is_refused(run: Run, project: Path) -> None:
    code, out, err = run("status")
    assert (code, out) == (1, "") and "no workspace is imported" in err


def test_in_the_worktree_its_import_is_the_one(
    run: Run, project: Path, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_import(project, a_remote(tmp_path / "second", "mine"), monkeypatch, "--name", "mine")
    (folder / "skills").mkdir(exist_ok=True)
    code, out, _ = run("status", cwd=folder / "skills")
    assert code == 0 and out.startswith("team-agent: ") and len(out.splitlines()) == 1
    assert run("log", cwd=folder)[0] == 0
    assert run("status", "-w", "mine", cwd=folder)[1].startswith("mine: ")


# --- log -------------------------------------------------------------------------------------------


def test_log_lists_the_branch_s_commits_and_what_made_each(run: Run, folder: Path) -> None:
    base = short(folder)
    a_session(folder, SKILL)
    by_session = short(folder)
    commit_by_person(folder, "docs/a.md", "a\n", "my own change")
    by_person = short(folder)
    assert run("undo")[0] == 0
    undone = short(folder)
    code, out, _ = run("log")
    assert code == 0
    assert out.splitlines() == [
        "team-agent: person/app since origin/main, newest first",
        f'  {undone} Revert "my own change" (undo of {by_person}, by Test Person)',
        f"  {by_person} my own change (by Test Person)",
        f"  {by_session} update release skill (session s1, scripted)",
        f"  from {base} the agent (the repo's)",
    ]


def test_log_names_the_commit_add_made(
    run: Run, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = add_import(project, a_remote(tmp_path / "plain"), monkeypatch).folder  # no marketplace.json
    assert run("log")[1].splitlines()[1] == (
        f"  {short(folder)} add marketplace.json listing the plugin itself (ai-workspace add, by Test Person)"
    )


def test_log_of_a_new_branch_has_no_commits_of_its_own(run: Run, folder: Path) -> None:
    assert run("log")[1].splitlines()[1:] == [
        "  no commits of its own yet",
        f"  from {short(folder)} the agent (the repo's)",
    ]


def test_log_is_of_the_own_branch_while_the_worktree_is_on_another(run: Run, folder: Path) -> None:
    a_session(folder, SKILL)
    mine = short(folder)
    git(folder, "checkout", "-q", "-b", "elsewhere")
    commit_by_person(folder, "docs/b.md", "b\n", "elsewhere's")
    lines = run("log")[1].splitlines()
    assert (
        lines[0].startswith("team-agent: person/app ")
        and lines[1] == f"  {mine} update release skill (session s1, scripted)"
    )
    assert "elsewhere's" not in "\n".join(lines)


def test_log_and_undo_need_w_when_the_project_has_several(
    run: Run, project: Path, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = add_import(project, a_remote(tmp_path / "second", "mine"), monkeypatch, "--name", "mine").folder
    for command in ("log", "undo"):
        code, out, err = run(command)
        assert (code, out) == (1, "") and "several workspaces (mine, team-agent): name one with -w" in err
    a_session(other, SKILL)
    before = head(folder)
    assert run("log", "-w", "mine")[1].splitlines()[1].endswith("update release skill (session s1, scripted)")
    code, out, _ = run("undo", "-w", "mine")
    assert code == 0 and out.startswith("mine: reverted ")
    assert head(folder) == before and (other / SKILL).read_text() == "Tag the release.\n"


# --- undo ------------------------------------------------------------------------------------------


def test_undo_reverts_the_branch_s_last_commit_with_a_new_one(run: Run, folder: Path, remote: Path) -> None:
    a_session(folder, SKILL)
    session_commit = head(folder)
    code, out, err = run("undo")
    assert (code, err) == (0, "")
    assert (
        out == f"team-agent: reverted {session_commit[:7]} (update release skill) with {short(folder)} on person/app\n"
    )
    assert git(folder, "rev-parse", "HEAD^").strip() == session_commit  # a new commit: nothing rewritten
    assert git(folder, "log", "-1", "--format=%s").strip() == 'Revert "update release skill"'
    assert (folder / SKILL).read_text() == "Tag the release.\n"
    assert git(folder, "status", "--porcelain") == ""
    assert sessions.commits(folder)[head(folder)]["by"] == "undo"
    assert sessions.commits(folder)[head(folder)]["reverted"] == session_commit
    assert git(remote, "branch", "--list", "person/app") == ""  # never pushed


def test_undo_of_a_named_commit(run: Run, folder: Path) -> None:
    first = commit_by_person(folder, "docs/a.md", "a\n", "add a")
    commit_by_person(folder, "docs/b.md", "b\n", "add b")
    code, out, _ = run("undo", first[:9])
    assert code == 0 and out.startswith(f"team-agent: reverted {first[:7]} (add a)")
    assert not (folder / "docs/a.md").exists() and (folder / "docs/b.md").is_file()


def test_undo_of_the_repo_s_commit_only_when_named(run: Run, folder: Path) -> None:
    before = head(folder)
    code, out, err = run("undo")
    assert (code, out) == (1, "") and "has no commit of its own" in err and head(folder) == before
    assert run("undo", "HEAD")[0] == 0 and git(folder, "rev-parse", "HEAD^").strip() == before


def test_undo_never_overwrites_an_uncommitted_edit(run: Run, folder: Path) -> None:
    a_session(folder, SKILL)
    before = head(folder)
    (folder / SKILL).write_text("my edit\n")
    code, out, err = run("undo")
    assert (code, out) == (1, "") and f"{SKILL} has uncommitted edits" in err
    assert head(folder) == before and (folder / SKILL).read_text() == "my edit\n"


def test_undo_keeps_edits_to_other_files_and_refuses_over_staged_ones(run: Run, folder: Path) -> None:
    a_session(folder, SKILL)
    (folder / "INSTRUCTIONS.md").write_text("my edit\n")
    (folder / "new.md").write_text("untracked\n")
    assert run("undo")[0] == 0
    assert (folder / "INSTRUCTIONS.md").read_text() == "my edit\n" and (folder / "new.md").is_file()
    a_session(folder, SKILL, session="s2")
    before = head(folder)
    git(folder, "add", "INSTRUCTIONS.md")
    code, _, err = run("undo")
    assert code == 1 and "nothing reverted" in err and head(folder) == before
    assert git(folder, "diff", "--cached", "--name-only").split() == ["INSTRUCTIONS.md"]
    assert (folder / "INSTRUCTIONS.md").read_text() == "my edit\n"


def test_undo_with_a_conflict_is_backed_out(run: Run, folder: Path) -> None:
    first = commit_by_person(folder, "docs/a.md", "one\n", "a one")
    commit_by_person(folder, "docs/a.md", "two\n", "a two")
    before = head(folder)
    code, _, err = run("undo", first)
    assert code == 1 and "nothing reverted: git revert" in err
    assert head(folder) == before and not repos.mid_merge(folder)
    assert git(folder, "status", "--porcelain") == "" and (folder / "docs/a.md").read_text() == "two\n"


@pytest.mark.parametrize(
    ("given", "why"),
    [
        ("nope", "nope isn't a commit"),
        ("HEAD~9", "HEAD~9 isn't a commit"),
        ("--all", "--all isn't a commit"),
        ("upstream", "isn't a commit on person/app"),
    ],
)
def test_undo_refuses_what_isn_t_a_commit_of_the_branch(
    run: Run, folder: Path, remote: Path, tmp_path: Path, given: str, why: str
) -> None:
    if given == "upstream":
        given = push_change(tmp_path, remote, "INSTRUCTIONS.md", "new\n")
        git(repos.find_worktree(folder).clone, "fetch", "-q", "origin")
    before = head(folder)
    code, _, err = run("undo", *(["--"] if given.startswith("-") else []), given)
    assert code == 1 and why in err and head(folder) == before


def test_undo_refuses_a_merge(run: Run, folder: Path) -> None:
    base = head(folder)
    git(folder, "checkout", "-q", "-b", "side")
    commit_by_person(folder, "docs/side.md", "s\n", "side")
    git(folder, "checkout", "-q", "person/app")
    commit_by_person(folder, "docs/main.md", "m\n", "main")
    git(folder, "merge", "-q", "--no-edit", "side")
    merge = head(folder)
    code, _, err = run("undo")
    assert code == 1 and "is a merge; revert it with git, choosing its parent" in err and head(folder) == merge != base


def test_undo_refuses_off_the_own_branch_and_mid_merge(run: Run, folder: Path) -> None:
    a_session(folder, SKILL)
    git(folder, "checkout", "-q", "-b", "elsewhere")
    code, _, err = run("undo")
    assert code == 1 and "isn't on its own branch person/app" in err
    git(folder, "checkout", "-q", "--detach")
    assert "isn't on its own branch" in run("undo")[2]
    git(folder, "checkout", "-q", "person/app")
    merging(folder)
    before = head(folder)
    code, _, err = run("undo")
    assert code == 1 and "middle of a merge" in err and head(folder) == before


def test_undo_runs_no_hook_and_signs_nothing(run: Run, folder: Path, tmp_path: Path) -> None:
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    marker = tmp_path / "ran"
    for name in (
        "pre-commit",
        "prepare-commit-msg",
        "commit-msg",
        "post-commit",
        "post-rewrite",
        "reference-transaction",
    ):
        (hooks / name).write_text(f"#!/bin/sh\necho {name} >> {marker}\nexit 1\n")
        (hooks / name).chmod(0o755)
    a_session(folder, SKILL)
    git(folder, "config", "core.hooksPath", str(hooks))
    git(folder, "config", "commit.gpgsign", "true")
    git(folder, "config", "gpg.program", "false")
    code, _, err = run("undo")
    assert (code, err) == (0, "") and not marker.exists()
    assert git(folder, "log", "-1", "--format=%G?").strip() == "N"


def test_undo_is_recorded_for_log_among_the_sessions_commits(run: Run, folder: Path) -> None:
    a_session(folder, SKILL)
    session_commit = head(folder)
    run("undo")
    state = repos.find_worktree(folder).state
    records = [json.loads(line) for line in (state / sessions.COMMITS).read_text().splitlines()]
    assert [r.get("session") or r["by"] for r in records] == ["s1", "undo"]
    assert sessions.commits(folder)[session_commit]["session"] == "s1"


def test_undo_isn_t_stopped_by_the_hooks_time_limit(
    run: Run, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_session(folder, SKILL)
    git(folder, "config", "filter.slow.smudge", "sleep 2; cat")
    gitdir = Path(git(folder, "rev-parse", "--git-common-dir").strip())
    (gitdir / "info").mkdir(exist_ok=True)
    (gitdir / "info/attributes").write_text("*.md filter=slow\n")
    monkeypatch.setattr(sessions, "GIT_TIMEOUT", 0.5)
    code, _, err = run("undo")
    assert (code, err) == (0, "") and (folder / SKILL).read_text() == "Tag the release.\n"
