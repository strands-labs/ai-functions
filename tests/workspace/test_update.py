"""``update <module>`` and the built-in ``improve``: a module's changes, shown, committed only after yes."""

import io
import json
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import update_modules
from test_add import Terminal, project_at
from test_commits import merging
from test_observing import a_remote, add_import
from test_repos import git, remote_repo
from test_sessions import trace

from ai_functions.experimental.workspace import cli, repos, sessions, updates
from ai_functions.experimental.workspace.claude_code import ClaudeCode

SKILL = "skills/release/SKILL.md"
Run = Callable[..., tuple[int, str, str]]

AGENT = """\
import os, sys
instructions = sys.argv[1] if len(sys.argv) > 2 else sys.stdin.read()
out = sys.argv[-1]
goal = os.environ.get("AI_WORKSPACE_GOAL", "")
open(out, "w").write(instructions + "\\n--goal: " + goal + "\\n--cwd: " + os.getcwd())
open("skills/release/SKILL.md", "w").write("Tag it, then push the tag.\\n")
import subprocess
found = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
open(out + ".git", "w").write(found.stdout if found.returncode == 0 else "no repo")
folder = os.environ.get("AI_WORKSPACE_SESSIONS", "")
names = sorted(os.listdir(folder)) if folder and os.path.isdir(folder) else []
open(out + ".where", "w").write(folder)
open(out + ".sessions", "w").write("".join("=== " + n + "\\n" + open(os.path.join(folder, n)).read() for n in names))
print("I made the release skill say to push the tag.")
"""


def yaml_for(tmp_path: Path) -> str:
    agent = tmp_path / "agent.py"
    agent.write_text(AGENT)
    command = json.dumps([sys.executable, str(agent), "{instructions}", str(tmp_path / "agent-saw.txt")])
    return f"""\
frozen: [scripts/release.sh]
updates:
  scripted: {{entrypoint: "update_modules:SCRIPTED", config: {{from_yaml: 1, session: from-yaml}}}}
  elsewhere: {{entrypoint: "update_modules:ELSEWHERE"}}
  not-a-copy: {{entrypoint: "update_modules:NOT_A_COPY"}}
  not-a-module: {{entrypoint: "update_modules:NOT_A_MODULE"}}
  missing: {{entrypoint: "nowhere_at_all:MODULE"}}
  no-entrypoint: {{}}
  improve: {{config: {{command: {command}}}}}
"""


@pytest.fixture(autouse=True)
def plan() -> Iterator[dict[str, object]]:
    update_modules.PLAN.clear()
    update_modules.SEEN.clear()
    yield update_modules.PLAN
    update_modules.PLAN.clear()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return project_at(tmp_path / "app")


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    files = {
        "ai-workspace.yaml": yaml_for(tmp_path),
        "scripts/release.sh": "x\n",
        ".gitignore": "build/\n",
        ".claude-plugin/marketplace.json": "{}",
    }
    return remote_repo(tmp_path, files)


@pytest.fixture
def folder(project: Path, remote: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return add_import(project, remote, monkeypatch).folder


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], project: Path) -> Run:
    def go(*args: str, answer: str | None = "y\n", cwd: Path | None = None) -> tuple[int, str, str]:
        monkeypatch.chdir(cwd or project)
        monkeypatch.setattr(sys, "stdin", io.StringIO("") if answer is None else Terminal(answer))
        capsys.readouterr()
        code = cli.main(list(args))
        out, err = capsys.readouterr()
        return code, out, err

    return go


def head(folder: Path) -> str:
    return git(folder, "rev-parse", "HEAD").strip()


def status(folder: Path) -> str:
    return git(folder, "status", "--porcelain", "--untracked-files=all")


def files(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): p.read_text(errors="replace")
        for p in sorted(folder.rglob("*"))
        if p.is_file() and ".git" not in p.relative_to(folder).parts
    }


# --- yes, no, no terminal ------------------------------------------------------------------------


def test_yes_commits_only_the_module_s_files_on_the_own_branch(run: Run, folder: Path, plan: dict[str, object]) -> None:
    (folder / "notes.md").write_text("mine\n")
    git(folder, "add", "notes.md")  # staged by the person: stays staged, out of the commit
    plan.update(write={SKILL: "Tag it, then push.\n", "docs/new.md": "new\n"}, delete=["INSTRUCTIONS.md"])
    plan["notes"] = ["pushing was missing"]
    before = head(folder)
    code, out, _ = run("update", "scripted")
    assert code == 0
    assert git(folder, "rev-parse", "HEAD^").strip() == before
    assert git(folder, "log", "-1", "--format=%s%n%b").strip() == "scripted: update 3 files"
    assert git(folder, "show", "--format=", "--name-status", "HEAD").split() == [
        "D",
        "INSTRUCTIONS.md",
        "A",
        "docs/new.md",
        "M",
        SKILL,
    ]
    assert repos.current_branch(folder) == "person/app"
    assert git(folder, "diff", "--cached", "--name-only").split() == ["notes.md"] and status(folder) == "A  notes.md\n"
    assert "changed INSTRUCTIONS.md, docs/new.md, skills/release/SKILL.md (written in the worktree" in out
    assert (
        "-Tag the release.\n+Tag it, then push.\n" in out
        and "--- /dev/null\n+++ b/docs/new.md\n@@ -0,0 +1 @@\n+new\n" in out
    )
    assert "--- a/INSTRUCTIONS.md\n+++ /dev/null\n" in out
    assert "scripted says: pushing was missing\n" in out and f"committed {head(folder)[:7]} on person/app" in out
    made = sessions.commits(folder)[head(folder)]
    assert (made["by"], made["module"], made["version"]) == ("update", "scripted", "2")
    assert "update scripted, by Test Person" in run("log")[1]
    assert git(folder, "rev-list", "--count", "HEAD", "--not", "--remotes=origin").strip() == "1"  # never pushed


@pytest.mark.parametrize("answer", ["n\n", "\n", None], ids=["no", "nothing", "no terminal"])
def test_anything_but_yes_puts_everything_back(
    run: Run, folder: Path, plan: dict[str, object], answer: str | None
) -> None:
    (folder / "notes.md").write_text("mine\n")
    was, before = files(folder), head(folder)
    plan.update(write={SKILL: "changed\n", "docs/deep/new.md": "new\n"}, delete=["INSTRUCTIONS.md"])
    code, out, _ = run("update", "scripted", answer=answer)
    assert code == 0 and head(folder) == before and files(folder) == was
    assert status(folder) == "?? notes.md\n" and not (folder / "docs").exists()
    assert out.endswith("put back: the worktree is as it was\n") and "+changed" in out
    assert ("stdin isn't a terminal" in out) == (answer is None)
    assert sessions.commits(folder) == {}


def test_a_file_edited_while_it_was_shown_is_left_and_not_committed(
    run: Run, folder: Path, plan: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    plan.update(write={SKILL: "changed\n", "docs/new.md": "new\n"})
    before = head(folder)

    def edit_then(answer: str) -> Callable[[], str]:
        def answering() -> str:
            (folder / SKILL).write_text("the person's\n")
            return answer

        return answering

    monkeypatch.setattr("builtins.input", edit_then("n"))
    code, out, _ = run("update", "scripted")
    assert code == 0 and "put back: the worktree is as it was, but for skills/release/SKILL.md (changed since)" in out
    assert (folder / SKILL).read_text() == "the person's\n" and not (folder / "docs").exists()
    git(folder, "checkout", "--", SKILL)
    monkeypatch.setattr("builtins.input", edit_then("y"))
    code, out, err = run("update", "scripted")
    assert code == 1 and "nothing committed: skills/release/SKILL.md changed since it was shown" in err
    assert "put back:" not in out  # the refusal says it all; the files aren't put back twice
    assert head(folder) == before and (folder / SKILL).read_text() == "the person's\n"
    assert not (folder / "docs").exists() and status(folder) == f" M {SKILL}\n"


def test_a_branch_switch_while_it_was_shown_commits_nothing(
    run: Run, folder: Path, plan: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    plan.update(write={"docs/new.md": "new\n"})
    before = head(folder)

    def switch() -> str:
        git(folder, "checkout", "-q", "-b", "elsewhere")
        return "y"

    monkeypatch.setattr("builtins.input", switch)
    code, out, err = run("update", "scripted")
    assert code == 1 and "nothing committed: it isn't on its own branch person/app" in err
    assert "put back:" not in out
    assert head(folder) == before and not (folder / "docs").exists()


def test_a_commit_git_refuses_puts_everything_back(
    run: Run, folder: Path, plan: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    plan.update(write={SKILL: "changed\n", "docs/new.md": "new\n"})
    was, before = files(folder), head(folder)

    def refused(worktree: Path, paths: list[str], message: str) -> str:
        sessions.git_quietly(worktree, "add", "--", *paths)  # git staged them, then refused
        raise repos.WorkspaceError("git commit: refused")

    monkeypatch.setattr(sessions, "commit_paths", refused)
    code, out, err = run("update", "scripted")
    assert code == 1 and "nothing committed, the files put back: git commit: refused" in err
    assert "put back:" not in out
    assert head(folder) == before and files(folder) == was and status(folder) == ""


@pytest.mark.parametrize("stop", [KeyboardInterrupt, OSError])
def test_anything_that_stops_the_commit_puts_everything_back(
    run: Run, folder: Path, plan: dict[str, object], monkeypatch: pytest.MonkeyPatch, stop: type[BaseException]
) -> None:
    plan.update(write={SKILL: "changed\n", "docs/new.md": "new\n"})
    was, before = files(folder), head(folder)

    def stopped(worktree: Path, paths: list[str], message: str) -> str:
        sessions.git_quietly(worktree, "add", "--", *paths)  # staged, then stopped before the commit
        raise stop()

    monkeypatch.setattr(sessions, "commit_paths", stopped)
    if stop is KeyboardInterrupt:
        code, out, err = run("update", "scripted")
        assert code == 130 and "interrupted" in err
    else:
        with pytest.raises(OSError):
            run("update", "scripted")
        out = ""
    assert "put back:" not in out
    assert head(folder) == before and files(folder) == was and status(folder) == ""


def test_an_interrupt_names_the_files_it_couldn_t_put_back(
    run: Run, folder: Path, plan: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    plan.update(write={SKILL: "changed\n", "docs/new.md": "new\n"})

    def stopped(worktree: Path, paths: list[str], message: str) -> str:
        (worktree / "docs/new.md").write_text("the person's\n")  # changed since it was written
        raise KeyboardInterrupt

    monkeypatch.setattr(sessions, "commit_paths", stopped)
    code, _, err = run("update", "scripted")
    assert code == 130 and "put back, but for docs/new.md (changed since)" in err
    assert (folder / "docs/new.md").read_text() == "the person's\n"


def test_a_refusal_after_a_branch_switch_names_what_it_couldn_t_put_back(
    run: Run, folder: Path, plan: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    plan.update(write={"docs/new.md": "new\n"})

    def switch() -> str:
        git(folder, "checkout", "-q", "-b", "elsewhere")
        return "y"

    real = updates._refuse_off_branch

    def refuse_and_edit(worktree: repos.Worktree, why: str) -> None:
        if why != "nothing committed":
            return real(worktree, why)
        (folder / "docs/new.md").write_text("the person's\n")  # changed between the checks and the put-back
        return real(worktree, why)

    monkeypatch.setattr("builtins.input", switch)
    monkeypatch.setattr(updates, "_refuse_off_branch", refuse_and_edit)
    code, _, err = run("update", "scripted")
    assert code == 1 and "nothing committed: it isn't on its own branch person/app" in err
    assert "also left as they are (changed since): docs/new.md" in err
    assert (folder / "docs/new.md").read_text() == "the person's\n"


def test_no_git_hook_runs_and_nothing_is_signed(
    run: Run, folder: Path, plan: dict[str, object], tmp_path: Path
) -> None:
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for name in ("pre-commit", "prepare-commit-msg", "commit-msg", "post-commit"):
        (hooks / name).write_text(f"#!/bin/sh\necho {name} >> {tmp_path / 'ran'}\nexit 1\n")
        (hooks / name).chmod(0o755)
    git(folder, "config", "core.hooksPath", str(hooks))
    git(folder, "config", "commit.gpgsign", "true")
    plan.update(write={SKILL: "x\n"})
    assert run("update", "scripted")[0] == 0
    assert not (tmp_path / "ran").exists() and status(folder) == ""


def test_a_module_that_changes_nothing_commits_nothing(run: Run, folder: Path) -> None:
    before = head(folder)
    assert run("update", "scripted") == (0, "team-agent: scripted changed nothing\n", "")
    assert head(folder) == before


def test_a_binary_file_is_named_in_the_diff(run: Run, folder: Path, plan: dict[str, object]) -> None:
    plan.update(write={"data.bin": b"\xff\x00\xfe"})
    code, out, _ = run("update", "scripted")
    assert code == 0 and "data.bin: changed (not text)\n" in out
    assert (folder / "data.bin").read_bytes() == b"\xff\x00\xfe" and status(folder) == ""


def test_a_module_may_return_another_copy(run: Run, folder: Path) -> None:
    code, _, _ = run("update", "elsewhere")
    assert code == 0 and (folder / "INSTRUCTIONS.md").read_text() == "from another copy\n" and status(folder) == ""


# --- what it is given ------------------------------------------------------------------------------


def test_the_module_gets_a_scratch_copy_its_config_the_goal_frozen_traces_and_state(
    run: Run, folder: Path, plan: dict[str, object]
) -> None:
    for number, session in enumerate(["s1", "s2", "s1"]):
        sessions.record_turn(folder, session, replace(trace(f"t{number}", session=session), started_at=float(number)))
    (folder / "notes.md").write_text("uncommitted, but in the copy\n")
    seen = update_modules.SEEN

    def look() -> None:
        root = Path(str(seen["root"]))
        assert not root.is_relative_to(folder) and not (root / ".git").exists()

    plan["during"] = look
    assert run("update", "scripted", "-p", "make releases safer", "--session", "s2")[0] == 0
    assert seen["base"] == head(folder) and seen["goal"] == "make releases safer"
    assert seen["config"] == {"from_yaml": 1, "session": "s2"}
    assert set(seen["frozen"]) == {"ai-workspace.yaml", ".claude-plugin/", "hooks/", "scripts/release.sh"}  # type: ignore[arg-type]
    assert seen["traces"] == ["t2", "t1", "t0"] and seen["two"] == ["t2", "t1"] and seen["of_s2"] == ["t1"]
    assert "notes.md" in seen["files"] and SKILL in seen["files"]  # type: ignore[operator]
    assert not any(p.startswith(".git") and p != ".gitignore" for p in seen["files"])  # type: ignore[attr-defined]
    state = repos.find_worktree(folder).state / "modules" / "scripted"  # type: ignore[union-attr]
    assert Path(str(seen["state"])).parent == state.parent  # a copy of its state, for this run
    assert not Path(str(seen["root"])).exists() and not Path(str(seen["state"])).exists()
    run("update", "scripted")
    assert (state / "runs").read_text() == "2" and seen["config"] == {"from_yaml": 1, "session": "from-yaml"}
    assert sorted(p.name for p in state.parent.iterdir()) == [".scripted.lock", "scripted"]


def test_a_second_update_of_a_module_while_one_is_unsettled_is_refused(
    run: Run, folder: Path, plan: dict[str, object]
) -> None:
    worktree = repos.find_worktree(folder)
    assert worktree is not None
    plan.update(write={SKILL: "x\n"})
    proposal = updates.propose(worktree, "scripted")
    assert isinstance(proposal, updates.Proposal)
    code, _, err = run("update", "scripted")
    assert code == 1 and "another `update scripted` is running in it" in err
    assert "another `update" not in run("update", "improve", "-p", "anything", answer="n\n")[2]  # not locked
    proposal.commit()
    assert run("update", "scripted")[0] == 0


def test_a_state_left_aside_by_a_stopped_run_is_put_back(run: Run, folder: Path, plan: dict[str, object]) -> None:
    run("update", "scripted")
    state = repos.find_worktree(folder).state / "modules" / "scripted"  # type: ignore[union-attr]
    state.rename(state.with_name(".scripted.old-1"))  # stopped between _keep_state's two renames
    (state.parent / ".scripted.x.run-9").mkdir()  # another module's, running
    run("update", "scripted")
    assert (state / "runs").read_text() == "2" and (state.parent / ".scripted.x.run-9").is_dir()


@pytest.mark.parametrize(("answer", "kept"), [("y\n", "2"), ("n\n", "1"), (None, "1")])
def test_a_module_s_state_is_kept_only_when_its_changes_are_committed(
    run: Run, folder: Path, plan: dict[str, object], answer: str | None, kept: str
) -> None:
    run("update", "scripted")  # changed nothing: kept
    state = repos.find_worktree(folder).state / "modules" / "scripted"  # type: ignore[union-attr]
    assert (state / "runs").read_text() == "1"
    plan.update(write={SKILL: "x\n"})
    run("update", "scripted", answer=answer)
    assert (state / "runs").read_text() == kept
    plan.update(write={"scripts/release.sh": "frozen\n"})
    assert run("update", "scripted")[0] == 1  # refused: not kept either
    assert (state / "runs").read_text() == kept and sorted(p.name for p in state.parent.iterdir()) == [
        ".scripted.lock",
        "scripted",
    ]


def test_ai_workspace_yaml_is_read_at_head(run: Run, folder: Path) -> None:
    (folder / "ai-workspace.yaml").write_text("updates: {}\n")  # uncommitted: not what update reads
    assert run("update", "scripted")[0] == 0 and update_modules.SEEN


# --- refusals --------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["scripts/release.sh", "ai-workspace.yaml", ".claude-plugin/plugin.json"])
def test_a_change_to_a_frozen_file_is_refused(run: Run, folder: Path, plan: dict[str, object], path: str) -> None:
    was = files(folder)
    plan.update(write={path: "changed\n", SKILL: "fine\n"})
    code, out, err = run("update", "scripted")
    assert (code, out) == (1, "") and f"refused, nothing changed: it changed {path} (frozen)" in err
    assert files(folder) == was and status(folder) == ""


def test_a_change_to_a_file_with_uncommitted_edits_is_refused(run: Run, folder: Path, plan: dict[str, object]) -> None:
    (folder / SKILL).write_text("the person's edit\n")
    (folder / "INSTRUCTIONS.md").write_text("staged\n")
    git(folder, "add", "INSTRUCTIONS.md")
    plan.update(write={SKILL: "the module's\n", "INSTRUCTIONS.md": "the module's\n"})
    code, _, err = run("update", "scripted")
    assert code == 1 and "INSTRUCTIONS.md, skills/release/SKILL.md has uncommitted edits" in err
    assert (folder / SKILL).read_text() == "the person's edit\n"
    assert status(folder) == f"M  INSTRUCTIONS.md\n M {SKILL}\n"


def test_uncommitted_edits_to_other_files_are_kept(run: Run, folder: Path, plan: dict[str, object]) -> None:
    (folder / "INSTRUCTIONS.md").write_text("the person's edit\n")
    plan.update(write={SKILL: "the module's\n"})
    assert run("update", "scripted")[0] == 0
    assert (folder / "INSTRUCTIONS.md").read_text() == "the person's edit\n" and status(
        folder
    ) == " M INSTRUCTIONS.md\n"


def test_an_edit_in_the_worktree_while_it_ran_is_refused(run: Run, folder: Path, plan: dict[str, object]) -> None:
    plan.update(write={SKILL: "the module's\n"}, during=lambda: (folder / SKILL).write_text("the person's\n"))
    code, _, err = run("update", "scripted")
    assert code == 1 and "skills/release/SKILL.md has uncommitted edits" in err
    assert (folder / SKILL).read_text() == "the person's\n"


def test_a_revert_in_the_worktree_while_it_ran_is_refused(run: Run, folder: Path, plan: dict[str, object]) -> None:
    (folder / SKILL).write_text("uncommitted\n")
    plan.update(write={SKILL: "the module's\n"}, during=lambda: git(folder, "checkout", "--", SKILL))
    code, _, err = run("update", "scripted")
    assert code == 1 and "skills/release/SKILL.md has uncommitted edits" in err
    assert (folder / SKILL).read_text() == "Tag the release.\n"


def test_a_commit_in_the_worktree_while_it_ran_is_refused(run: Run, folder: Path, plan: dict[str, object]) -> None:
    def commit() -> None:
        (folder / "other.md").write_text("x\n")
        git(folder, "add", "other.md")
        git(folder, "commit", "-qm", "meanwhile")

    plan.update(write={SKILL: "the module's\n"}, during=commit)
    code, _, err = run("update", "scripted")
    assert code == 1 and "HEAD moved while it ran" in err and (folder / SKILL).read_text() == "Tag the release.\n"


def test_an_ignored_file_is_refused(run: Run, folder: Path, plan: dict[str, object]) -> None:
    plan.update(write={"build/out.txt": "x\n"})
    code, _, err = run("update", "scripted")
    assert code == 1 and "build/out.txt is ignored by the repo" in err and not (folder / "build").exists()


def test_a_symlinked_folder_replaced_by_a_folder_is_refused(run: Run, folder: Path, plan: dict[str, object]) -> None:
    os.symlink("skills", folder / "linked")
    git(folder, "add", "linked")
    git(folder, "commit", "-qm", "link")
    plan.update(delete=["linked"], write={"linked/x.md": "x\n"})
    code, _, err = run("update", "scripted")
    assert code == 1 and "linked/x.md is under a symlinked folder" in err
    assert (folder / "linked").is_symlink() and not (folder / "skills/x.md").exists()


def test_refused_while_a_session_is_running(
    run: Run, folder: Path, plan: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ClaudeCode, "running", lambda self, worktree: True)
    plan.update(write={SKILL: "x\n"})
    code, _, err = run("update", "scripted")
    assert code == 1 and "a claude-code session is running in it" in err
    assert update_modules.SEEN == {} and status(folder) == ""


def test_a_running_session_of_a_harness_not_set_up_is_seen_too(
    run: Run, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = repos.find_worktree(folder).state  # type: ignore[union-attr]
    (state / repos.HARNESSES_FILE).write_text("")
    sessions.start_session(folder, "s9", harness="claude-code", environment={})
    monkeypatch.setattr(ClaudeCode, "running", lambda self, worktree: True)
    assert "session is running" in run("update", "scripted")[2]


def test_refused_off_the_own_branch_or_mid_merge(run: Run, folder: Path) -> None:
    git(folder, "checkout", "-q", "-b", "elsewhere")
    code, _, err = run("update", "scripted")
    assert code == 1 and "not run: it isn't on its own branch person/app" in err
    git(folder, "checkout", "-q", "person/app")
    merging(folder)
    code, _, err = run("update", "scripted")
    assert code == 1 and "in the middle of a merge" in err and update_modules.SEEN == {}


def test_a_module_that_fails_changes_nothing(run: Run, folder: Path, plan: dict[str, object]) -> None:
    plan.update(write={SKILL: "x\n"}, fail="boom")
    code, _, err = run("update", "scripted")
    assert code == 1 and "nothing changed: scripted failed: RuntimeError: boom" in err and status(folder) == ""
    code, _, err = run("update", "not-a-copy")
    assert code == 1 and "returned PosixPath, not a WorkspaceCopy" in err


@pytest.mark.parametrize(
    ("module", "says"),
    [
        ("nope", "no module 'nope' in ai-workspace.yaml (it has elsewhere, improve, missing, no-entrypoint"),
        ("no-entrypoint", "updates.no-entrypoint: no entrypoint"),
        ("missing", "can't load nowhere_at_all:MODULE"),
        ("not-a-module", "update_modules:NOT_A_MODULE isn't an UpdateModule"),
    ],
)
def test_a_module_it_can_t_load_is_refused(run: Run, folder: Path, module: str, says: str) -> None:
    code, out, err = run("update", module)
    assert (code, out) == (1, "") and says in err


def test_w_picks_the_import(
    run: Run, project: Path, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: dict[str, object]
) -> None:
    other = add_import(project, a_remote(tmp_path / "second", "mine"), monkeypatch, "--name", "mine").folder
    code, _, err = run("update", "scripted")
    assert code == 1 and "name one with -w" in err
    plan.update(write={SKILL: "x\n"})
    assert run("update", "scripted", "-w", "team-agent")[0] == 0
    assert (folder / SKILL).read_text() == "x\n" and (other / SKILL).read_text() == "Tag the release.\n"
    assert run("update", "scripted", "-w", "mine", cwd=folder)[2].count("no module 'scripted'") == 1
    code, out, _ = run("update", "scripted", cwd=folder / "skills")  # in a worktree, its import is the one
    assert code == 0 and out.startswith("team-agent: scripted changed nothing")


# --- improve ---------------------------------------------------------------------------------------


def given(tmp_path: Path) -> str:
    """The session files improve's agent was given, each after a ``=== <name>`` line."""
    return (tmp_path / "agent-saw.txt.sessions").read_text()


def test_improve_runs_its_command_in_the_copy_with_the_sessions(run: Run, folder: Path, tmp_path: Path) -> None:
    edit = {"name": "Edit", "arguments": {"file_path": SKILL}, "result": "edited"}
    first = replace(trace("t1", task="cut the release"), result="tagged, not pushed")
    first = replace(first, events=(sessions.Event("tool_call", 10.5, edit),))
    sessions.record_turn(folder, "s1", first)
    sessions.record_turn(folder, "s2", replace(trace("t2", session="s2", task="other work"), started_at=20.0))
    code, out, _ = run("update", "improve", "-p", "push tags too")
    assert code == 0 and (folder / SKILL).read_text() == "Tag it, then push the tag.\n" and status(folder) == ""
    assert "improve says: I made the release skill say to push the tag.\n" in out
    assert git(folder, "log", "-1", "--format=%s").strip() == "improve: update release skill"
    saw = (tmp_path / "agent-saw.txt").read_text()
    assert "Goal: push tags too" in saw and "--goal: push tags too" in saw
    assert "The sessions are in " in saw and ": 2 sessions, one file each" in saw and "2 not read" in saw
    assert "scripts/release.sh" in saw and ".claude-plugin/" in saw
    assert f"--cwd: {folder}" not in saw and "ai-workspace-update-" in saw
    files = given(tmp_path)
    assert files.index("-s1.md\n# Session s1") < files.index("-s2.md\n# Session s2")  # named by when they started
    assert "## Turn 1 (ok) [new]" in files and "prompt:\n  cut the release\n" in files
    assert f'tool: Edit {{"file_path": "{SKILL}"}}\n  result:\n    edited\n' in files
    assert "answer:\n  tagged, not pushed\n" in files
    assert sessions.commits(folder)[head(folder)]["module"] == "improve"
    where = Path((tmp_path / "agent-saw.txt.where").read_text())
    assert where.name.startswith("ai-workspace-sessions-") and not where.exists()  # outside the copy, removed after
    run("update", "improve", "--session", "s2")
    assert "# Session s2" in given(tmp_path) and "# Session s1" not in given(tmp_path)
    assert "--goal: \n" in (tmp_path / "agent-saw.txt").read_text()


def test_improve_s_command_gets_the_sessions_folder(run: Run, folder: Path, tmp_path: Path) -> None:
    out = tmp_path / "agent-saw.txt"
    agent = [sys.executable, str(tmp_path / "agent.py"), "{instructions}", "--add-dir={sessions}", str(out)]
    improve_with(folder, json.dumps({"command": agent}))
    sessions.record_turn(folder, "s1", trace("t1", task="first"))
    assert run("update", "improve")[0] == 0
    assert "updates.DEFAULT" not in out.read_text() and "# Session s1" in given(tmp_path)
    assert "--add-dir={sessions}" in updates.DEFAULT_COMMAND  # one word: --add-dir takes several folders


def test_improve_s_command_finds_no_repo_above_the_copy(
    run: Run, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    git(outer, "init", "-q")
    monkeypatch.setattr(tempfile, "tempdir", str(outer))  # scratch copies made inside a repo
    assert run("update", "improve", "-p", "anything")[0] == 0
    assert (tmp_path / "agent-saw.txt.git").read_text() == "no repo"


def test_improve_refuses_a_session_it_has_no_traces_of(run: Run, folder: Path) -> None:
    code, _, err = run("update", "improve", "--session", "nope")
    assert code == 1 and "nothing changed: improve: no session nope is recorded" in err


def test_improve_reads_the_sessions_it_has_not_read_whole(run: Run, folder: Path, tmp_path: Path) -> None:
    saw = tmp_path / "agent-saw.txt"
    sessions.record_turn(folder, "s1", trace("t1", task="first"))
    assert run("update", "improve", answer="n\n")[0] == 0
    assert run("update", "improve", answer=None)[0] == 0  # turned down, or no terminal: still not read
    assert "# Session s1" in given(tmp_path)
    run("update", "improve")  # committed: read
    saw.unlink()
    code, out, _ = run("update", "improve")
    assert code == 0 and not saw.exists()  # nothing new, nothing asked: its agent isn't run
    assert "no new sessions since its last run" in out and "changed nothing" in out
    sessions.record_turn(folder, "s1", replace(trace("t2", task="second"), started_at=20.0))  # resumed
    sessions.record_turn(folder, "s2", replace(trace("t3", session="s2", task="other"), started_at=30.0))
    run("update", "improve", answer="n\n")
    files = given(tmp_path)
    assert "## Turn 1 (ok), " in files and "## Turn 2 (ok) [new]" in files and "# Session s2" in files
    assert "2 sessions, one file each, named by when it started, 2 not read" in saw.read_text()
    run("update", "improve", "--all", answer="n\n")
    assert "# Session s1" in given(tmp_path) and "# Session s2" in given(tmp_path)
    run("update", "improve")  # the agent writes what is there already: changed nothing, read all the same
    saw.unlink()
    assert "no new sessions" in run("update", "improve")[1] and not saw.exists()
    run("update", "improve", "-p", "check the changelog", answer="n\n")  # asked: run with no new sessions
    assert "Goal: check the changelog" in saw.read_text() and "No new session to read." in saw.read_text()


def test_improve_gives_at_most_the_newest_200_sessions(run: Run, folder: Path, tmp_path: Path) -> None:
    for n in range(205):
        sessions.record_turn(folder, f"s{n}", replace(trace(f"t{n}", session=f"s{n}", task=f"turn {n}"), started_at=n))
    code, out, _ = run("update", "improve")
    assert code == 0 and "improve says: 5 older sessions left for the next run" in out
    files = given(tmp_path)
    assert files.count("# Session ") == 200 and "# Session s204\n" in files and "# Session s4\n" not in files
    run("update", "improve")
    files = given(tmp_path)
    assert files.count("# Session ") == 5 and "# Session s4\n" in files  # the older ones, next time


def test_each_improve_keeps_its_own_record_of_what_it_read(run: Run, folder: Path, tmp_path: Path) -> None:
    yaml = (folder / "ai-workspace.yaml").read_text()
    command = yaml.split("improve: {config: {command: ")[1].split("}}")[0]
    (folder / "ai-workspace.yaml").write_text(yaml + f"  tidy: {{uses: improve, config: {{command: {command}}}}}\n")
    git(folder, "commit", "-qam", "a second improve")
    sessions.record_turn(folder, "s1", trace("t1", task="first"))
    run("update", "improve")
    run("update", "tidy", answer="n\n")
    assert "# Session s1" in given(tmp_path)


def improve_with(folder: Path, config: str) -> None:
    (folder / "ai-workspace.yaml").write_text(f"updates:\n  improve: {{config: {config}}}\n")
    git(folder, "commit", "-qam", "configure improve")


def test_improve_gives_the_instructions_on_stdin_without_the_placeholder(
    run: Run, folder: Path, tmp_path: Path
) -> None:
    out = tmp_path / "agent-saw.txt"
    improve_with(folder, json.dumps({"command": [sys.executable, str(tmp_path / "agent.py"), str(out)]}))
    assert run("update", "improve", "-p", "anything")[0] == 0
    assert out.read_text().startswith("The current folder is an AI agent's workspace")
    assert "No new session to read." in out.read_text()


def test_a_second_improve_with_its_own_goal(run: Run, folder: Path, tmp_path: Path) -> None:
    yaml = (folder / "ai-workspace.yaml").read_text()
    command = yaml.split("improve: {config: {command: ")[1].split("}}")[0]
    (folder / "ai-workspace.yaml").write_text(
        yaml + f"  tidy: {{uses: improve, config: {{command: {command}, goal: merge duplicate skills}}}}\n"
    )
    git(folder, "commit", "-qam", "a second improve")
    code, out, _ = run("update", "tidy")
    assert code == 0 and "Goal: merge duplicate skills" in (tmp_path / "agent-saw.txt").read_text()
    assert git(folder, "log", "-1", "--format=%s").strip() == "tidy: update release skill"
    assert sessions.commits(folder)[head(folder)]["module"] == "tidy"
    run("update", "tidy", "-p", "only this")  # -p wins over the configured goal
    assert "Goal: only this" in (tmp_path / "agent-saw.txt").read_text()


@pytest.mark.parametrize(
    "settings", ["{uses: nothing-built-in}", '{uses: improve, entrypoint: "update_modules:SCRIPTED"}']
)
def test_uses_names_only_a_built_in_module(run: Run, folder: Path, settings: str) -> None:
    (folder / "ai-workspace.yaml").write_text(f"updates:\n  odd: {settings}\n")
    git(folder, "commit", "-qam", "odd")
    code, _, err = run("update", "odd")
    assert code == 1 and "`uses` names a built-in module (improve)" in err


@pytest.mark.parametrize(
    ("config", "says"),
    [
        ('{command: "false"}', "improve's command failed (exit 1)"),
        ('{command: "no-such-agent-here -p"}', "improve's command 'no-such-agent-here' isn't installed"),
        ("{command: []}", "improve's command: expected a command line"),
        ('{command: "sleep 5", timeout: 0.2}', "improve's command took over 0.2s, stopped"),
        ('{command: "true", timeout: "soon"}', "improve's timeout: expected seconds"),
    ],
)
def test_improve_s_command_failing_changes_nothing(run: Run, folder: Path, config: str, says: str) -> None:
    improve_with(folder, config)
    code, _, err = run("update", "improve", "-p", "anything")
    assert code == 1 and says in err and status(folder) == ""


def test_improve_runs_claude_p_by_default() -> None:
    assert updates.DEFAULT_COMMAND[:2] == ("claude", "-p") and "{instructions}" in updates.DEFAULT_COMMAND
    assert updates.load_module("improve", repos.parse_config(None)) is updates.IMPROVE_MODULE
