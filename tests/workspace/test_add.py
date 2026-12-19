"""``ai-workspace add``: the clone, the worktree, the harness's setup shown then written after yes."""

import io
import json
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from test_repos import git, remote_repo

from ai_functions.experimental import workspace
from ai_functions.experimental.workspace import claude_code, cli, harness, repos
from ai_functions.experimental.workspace.harness import AddLines, CreateFile, ProjectFile

Add = Callable[..., tuple[int, str, str]]


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def project_at(folder: Path) -> Path:
    folder.mkdir(parents=True)
    git(folder, "init", "-q", "-b", "main")
    (folder / "README.md").write_text("my project\n")
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", "start")
    return folder


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return project_at(tmp_path / "my-project")


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    return remote_repo(tmp_path)


@pytest.fixture
def add(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], project: Path) -> Add:
    def run(*args: str, answer: str | None = "y\n", cwd: Path | None = None) -> tuple[int, str, str]:
        monkeypatch.chdir(cwd or project)
        monkeypatch.setattr(sys, "stdin", io.StringIO("") if answer is None else Terminal(answer))
        code = cli.main(["add", *args])
        out, err = capsys.readouterr()
        return code, out, err

    return run


def imported(project: Path, name: str = "team-agent") -> Path:
    return project / ".ai-workspace/imports" / name


def worktree_of(project: Path, name: str = "team-agent") -> repos.Worktree:
    found = repos.find_worktree(imported(project, name))
    assert found is not None
    return found


def project_untouched_in_git(project: Path) -> None:
    assert git(project, "log", "--format=%s") == "start\n"
    assert git(project, "diff", "--cached", "--name-only") == ""


# --- from a terminal ---------------------------------------------------------------------------


def test_add_makes_the_worktree_and_writes_after_yes(add: Add, project: Path, remote: Path) -> None:
    code, out, err = add(str(remote))
    assert code == 0, err
    folder = imported(project)
    assert git(folder, "rev-parse", "--abbrev-ref", "HEAD").strip() == "person/my-project"
    assert f".ai-workspace/imports/team-agent/: a worktree of {remote}, on person/my-project" in out
    assert "committed on person/my-project:" in out and "add marketplace.json listing the plugin itself" in out
    assert "Write these? [y/N]" in err
    assert (project / ".gitignore").read_text() == ".ai-workspace/imports/\n"
    assert (project / "CLAUDE.md").read_text() == "@.ai-workspace/imports/team-agent/INSTRUCTIONS.md\n"
    shared = json.loads((project / ".claude/settings.json").read_text())
    assert shared == {
        "extraKnownMarketplaces": {"team-agent": {"source": {"source": "git", "url": remote.resolve().as_uri()}}},
        "enabledPlugins": {"team-agent@team-agent": True},
    }
    local = json.loads((project / ".claude/settings.local.json").read_text())
    # the project's own marketplace, its imports folder (Claude Code keeps one marketplace per name on a
    # machine: the repo's name would load whichever copy it knew last); the repo's copy turned off here
    own = claude_code.project_marketplace(project)
    imports = (project / ".ai-workspace/imports").resolve()
    assert local["extraKnownMarketplaces"] == {own: {"source": {"source": "directory", "path": str(imports)}}}
    assert local["enabledPlugins"] == {f"team-agent@{own}": True, "team-agent@team-agent": False}
    listing = json.loads((imports / ".claude-plugin/marketplace.json").read_text())
    assert listing["name"] == own and listing["plugins"] == [{"name": "team-agent", "source": "./team-agent"}]
    assert set(local["hooks"]) == {"SessionStart", "Stop", "SessionEnd"}
    assert (
        "written: .gitignore, CLAUDE.md, .claude/settings.json, .ai-workspace/imports/.claude-plugin/marketplace.json,"
        " .claude/settings.local.json" in out
    )
    assert (worktree_of(project).state / "harnesses").read_text() == "claude-code\n"
    project_untouched_in_git(project)


def test_a_second_import_of_a_plugin_is_refused_before_anything_is_made(add: Add, project: Path, remote: Path) -> None:
    assert add(str(remote))[0] == 0
    code, out, err = add(str(remote), "--name", "second", "--branch", "b2")
    assert code == 1 and "already loads a plugin team-agent, from ./team-agent" in err
    assert ".claude-plugin/marketplace.json" in err  # where to look
    assert not (project / ".ai-workspace/imports/second").exists() and "worktree" not in out
    assert sorted(p.name for p in (project / ".ai-workspace/imports").iterdir()) == [".claude-plugin", "team-agent"]


def test_what_is_shown_before_writing(add: Add, project: Path, remote: Path) -> None:
    _, out, _ = add(str(remote), answer="n\n")
    assert "to write in the project (nothing is committed; commit the shared files with your code):" in out
    assert "  .gitignore (new):\n    + .ai-workspace/imports/\n" in out
    assert "    + enabledPlugins.team-agent@team-agent: true\n" in out
    command = json.dumps(claude_code.hook_command())
    assert f'    + hooks.Stop: + {{"hooks": [{{"type": "command", "command": {command}}}]}}\n' in out
    assert claude_code.hook_command().split()[0].endswith("/ai-workspace")  # a full path, whatever the PATH


@pytest.mark.parametrize("answer", ["n\n", "\n", "", "maybe\n"])
def test_anything_but_yes_writes_nothing(add: Add, project: Path, remote: Path, answer: str) -> None:
    code, out, _ = add(str(remote), answer=answer)
    assert code == 0 and "nothing written" in out
    assert sorted(p.name for p in project.iterdir()) == [".ai-workspace", ".git", "README.md"]
    assert not (worktree_of(project).state / "harnesses").exists()


def test_yes_spelt_out_writes(add: Add, project: Path, remote: Path) -> None:
    assert add(str(remote), answer=" YES \n")[0] == 0
    assert (project / ".gitignore").is_file()


def test_with_no_terminal_it_shows_and_writes_nothing(add: Add, project: Path, remote: Path) -> None:
    code, out, err = add(str(remote), answer=None)
    assert code == 0
    assert "+ .ai-workspace/imports/" in out and cli.NO_TERMINAL in out
    assert "Write these?" not in err
    assert not (project / ".gitignore").exists() and not (project / ".claude").exists()
    assert imported(project).is_dir()


def test_keys_set_differently_are_shown_and_kept(add: Add, project: Path, remote: Path) -> None:
    (project / ".claude").mkdir()
    mine = {"model": "x", "enabledPlugins": {"team-agent@team-agent": False}}
    (project / ".claude/settings.json").write_text(json.dumps(mine))
    _, out, _ = add(str(remote))
    assert "    = enabledPlugins.team-agent@team-agent: kept false (it would be true)\n" in out
    shared = json.loads((project / ".claude/settings.json").read_text())
    assert shared["model"] == "x" and shared["enabledPlugins"] == {"team-agent@team-agent": False}
    assert "team-agent" in shared["extraKnownMarketplaces"]


def test_a_settings_file_that_is_not_json_is_refused_writing_nothing(add: Add, project: Path, remote: Path) -> None:
    (project / ".claude").mkdir()
    (project / ".claude/settings.local.json").write_text("{oops")
    code, _, err = add(str(remote))
    assert code == 1 and ".claude/settings.local.json isn't JSON" in err
    assert not (project / ".gitignore").exists()


# --- run again ---------------------------------------------------------------------------------


def test_run_again_it_has_nothing_to_write(add: Add, project: Path, remote: Path) -> None:
    add(str(remote))
    head = git(imported(project), "rev-parse", "HEAD")
    code, out, err = add(str(remote), answer=None)
    assert code == 0 and "the project's files have everything already: nothing to write" in out
    assert "committed on" not in out and "Write these?" not in err
    assert git(imported(project), "rev-parse", "HEAD") == head
    assert (worktree_of(project).state / "harnesses").read_text() == "claude-code\n"


def test_run_again_with_only_kept_keys_shows_them_and_writes_nothing(add: Add, project: Path, remote: Path) -> None:
    add(str(remote))
    path = project / ".claude/settings.json"
    data = json.loads(path.read_text())
    data["enabledPlugins"]["team-agent@team-agent"] = False
    path.write_text(json.dumps(data))
    _, out, _ = add(str(remote), answer=None)
    assert "= enabledPlugins.team-agent@team-agent: kept false" in out and "nothing to write" in out
    assert json.loads(path.read_text()) == data


def test_run_again_repairs_what_is_missing(add: Add, project: Path, remote: Path) -> None:
    add(str(remote))
    (project / ".claude/settings.local.json").unlink()
    (project / ".gitignore").write_text("node_modules/\n")
    _, out, _ = add(str(remote))
    assert "CLAUDE.md" not in out.split("to write")[1] and ".claude/settings.json" not in out.split("written:")[1]
    assert "written: .gitignore, .claude/settings.local.json" in out
    assert (project / ".gitignore").read_text() == "node_modules/\n.ai-workspace/imports/\n"
    assert json.loads((project / ".claude/settings.local.json").read_text())["hooks"]["SessionEnd"]


def test_run_again_fetches_and_recreates_a_deleted_worktree_on_its_branch(
    add: Add, project: Path, remote: Path
) -> None:
    add(str(remote), "--branch", "fix/x")
    folder = imported(project)
    (folder / "skills/release/SKILL.md").write_text("committed fix\n")
    git(folder, "commit", "-qam", "fix release")
    for path in sorted(folder.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    folder.rmdir()
    code, out, err = add(str(remote))
    assert code == 0, err
    assert git(folder, "rev-parse", "--abbrev-ref", "HEAD").strip() == "fix/x"
    assert (folder / "skills/release/SKILL.md").read_text() == "committed fix\n"
    assert "on fix/x" in out


def test_run_again_with_the_branch_record_lost_keeps_the_worktree(add: Add, project: Path, remote: Path) -> None:
    add(str(remote))
    worktree = worktree_of(project)
    (worktree.state / repos.BRANCH_FILE).unlink()
    (worktree.state / cli.HARNESSES_FILE).unlink()
    code, out, err = add(str(remote))
    assert code == 0, err
    assert "nothing to write" in out
    assert worktree.own_branch == "person/my-project"
    assert (worktree.state / cli.HARNESSES_FILE).read_text() == "claude-code\n"


class Interrupted(Terminal):
    def readline(self, size: int | None = -1) -> str:
        raise KeyboardInterrupt


def test_ctrl_c_at_the_question_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], project: Path, remote: Path
) -> None:
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "stdin", Interrupted())
    assert cli.main(["add", str(remote)]) == 0
    assert "nothing written" in capsys.readouterr().out
    assert not (project / ".gitignore").exists()


def test_a_worktree_on_another_branch_is_kept_as_it_is(add: Add, project: Path, remote: Path) -> None:
    add(str(remote))
    git(imported(project), "checkout", "-q", "--detach")
    code, out, _ = add(str(remote))
    assert code == 0
    assert "on a detached HEAD" in out and "kept as it is: it isn't on person/my-project" in out


# --- names and branches ------------------------------------------------------------------------


def test_name_and_branch_given(add: Add, project: Path, remote: Path) -> None:
    code, _, _ = add(str(remote), "--name", "ours", "--branch", "me/work")
    assert code == 0
    assert git(imported(project, "ours"), "rev-parse", "--abbrev-ref", "HEAD").strip() == "me/work"
    assert (project / "CLAUDE.md").read_text() == "@.ai-workspace/imports/ours/INSTRUCTIONS.md\n"


def test_an_existing_branch_given_names_the_import_from_that_branch(
    add: Add, tmp_path: Path, project: Path, remote: Path
) -> None:
    add(str(remote), "--branch", "shared/one")
    folder = imported(project)
    (folder / ".claude-plugin/plugin.json").write_text(json.dumps({"name": "renamed"}))
    git(folder, "commit", "-qam", "rename")
    git(folder, "checkout", "-q", "--detach")  # frees the branch for another project
    other = project_at(tmp_path / "other")
    code, _, err = add(str(remote), "--branch", "shared/one", cwd=other)
    assert code == 0, err
    assert imported(other, "renamed").is_dir()


def test_the_default_branch_of_another_import_is_refused(add: Add, tmp_path: Path, remote: Path) -> None:
    first = project_at(tmp_path / "a/app")
    second = project_at(tmp_path / "b/app")
    assert add(str(remote), cwd=first)[0] == 0
    code, _, err = add(str(remote), cwd=second)
    assert code == 1 and "the branch person/app is another import's already: choose one with --branch" in err
    assert not imported(second).exists()
    assert add(str(remote), "--branch", "person/app-2", cwd=second)[0] == 0


def test_a_relative_path_is_cloned_as_an_absolute_one(add: Add, project: Path, remote: Path) -> None:
    code, out, _ = add("../team-agent.git")
    assert code == 0 and f"a worktree of {remote}," in out
    assert git(worktree_of(project).clone, "remote", "get-url", "origin").strip() == str(remote)


def test_a_url_is_kept_as_given() -> None:
    assert cli._repo_location("https://example.com/team-agent.git") == "https://example.com/team-agent.git"
    assert cli._repo_location("git@example.com:team/agent.git") == "git@example.com:team/agent.git"


def test_a_repo_whose_name_cannot_name_a_folder_gets_a_plain_clone_name(
    add: Add, tmp_path: Path, project: Path
) -> None:
    remote = remote_repo(tmp_path)
    odd = remote.rename(tmp_path / "_odd.git")
    assert add(str(odd))[0] == 0
    assert worktree_of(project).clone.name.startswith("workspace-")


@pytest.mark.parametrize(
    ("args", "message"), [(["--name", "../x"], "can't name a workspace"), (["--branch", "a..b"], "can't name a branch")]
)
def test_bad_names_are_refused_before_cloning(add: Add, remote: Path, args: list[str], message: str) -> None:
    code, _, err = add(str(remote), *args)
    assert code == 1 and message in err
    assert not repos.repos_home().exists()


# --- refusals ----------------------------------------------------------------------------------


def test_refused_outside_a_git_repo(add: Add, tmp_path: Path, remote: Path) -> None:
    (tmp_path / "loose").mkdir()
    code, _, err = add(str(remote), cwd=tmp_path / "loose")
    assert code == 1 and "isn't in a git repository" in err
    assert not repos.repos_home().exists()


def test_refused_while_the_project_is_mid_merge(add: Add, project: Path, remote: Path) -> None:
    (project / ".git/MERGE_HEAD").write_text(git(project, "rev-parse", "HEAD"))
    code, _, err = add(str(remote))
    assert code == 1 and "in the middle of a merge" in err
    assert not repos.repos_home().exists()


def test_refused_in_a_workspace_worktree(add: Add, project: Path, remote: Path) -> None:
    add(str(remote))
    code, _, err = add(str(remote), cwd=imported(project) / "skills")
    assert code == 1 and "is a workspace's worktree: run `ai-workspace add` in the project" in err


def test_refused_for_a_repo_the_harness_cannot_load(add: Add, tmp_path: Path, project: Path) -> None:
    remote = remote_repo(tmp_path, {".claude-plugin/plugin.json": "{}"})
    code, _, err = add(str(remote))
    assert code == 1 and "not a workspace Claude Code can load" in err
    assert not (project / ".ai-workspace").exists()


def test_refused_for_a_repo_git_cannot_reach(add: Add, tmp_path: Path, project: Path) -> None:
    code, _, err = add(str(tmp_path / "nowhere.git"))
    assert code == 1 and "git fetch" in err


def test_refused_for_an_unknown_harness(add: Add, remote: Path) -> None:
    code, _, err = add(str(remote), "--harness", "nope")
    assert code == 1 and "no harness 'nope' is installed" in err


def test_the_workspace_s_harness_is_the_default_and_another_is_refused(
    add: Add, tmp_path: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = remote_repo(
        tmp_path,
        {".claude-plugin/plugin.json": '{"name": "team-agent"}', "ai-workspace.yaml": "harness: plain\n"},
    )
    code, _, err = add(str(remote), "--harness", "claude-code")
    assert code == 1 and "says its files are for plain, not claude-code" in err
    assert not (project / ".ai-workspace").exists()
    plain = Plain()
    real = harness.load_harness
    monkeypatch.setattr(harness, "load_harness", lambda name: plain if name == "plain" else real(name))
    code, _, err = add(str(remote))  # no --harness: the workspace's
    assert code == 0, err
    assert (worktree_of(project).state / "harnesses").read_text() == "plain\n"


# --- other harnesses ---------------------------------------------------------------------------


class Plain:
    """A harness that loads any repo, gives no name, and wants one file created."""

    name = "plain"
    frozen = ()

    def __init__(self) -> None:
        self.calls: list[tuple[Path, Path, str]] = []

    def workspace_name(self, read: Callable[[str], str | None]) -> str | None:
        return None

    def setup(self, project: Path, worktree: Path, name: str) -> Sequence[ProjectFile]:
        self.calls.append((project, worktree, name))
        return [ProjectFile("PLAIN.md", CreateFile(f"see {name}\n")), ProjectFile(".gitignore", AddLines(("x/",)))]

    def running(self, worktree: Path) -> bool:
        return False


def test_another_harness_is_set_up_beside_and_recorded(
    add: Add, monkeypatch: pytest.MonkeyPatch, project: Path, remote: Path
) -> None:
    add(str(remote))
    head = git(imported(project), "rev-parse", "HEAD")
    plain = Plain()
    real = harness.load_harness
    monkeypatch.setattr(harness, "load_harness", lambda name: plain if name == "plain" else real(name))
    code, out, err = add(str(remote), "--harness", "plain", "--name", "team-agent")
    assert code == 0, err
    assert plain.calls == [(project, imported(project), "team-agent")]
    assert (project / "PLAIN.md").read_text() == "see team-agent\n"
    assert (project / ".gitignore").read_text() == ".ai-workspace/imports/\nx/\n"
    assert git(imported(project), "rev-parse", "HEAD") == head
    assert (worktree_of(project).state / "harnesses").read_text() == "claude-code\nplain\n"


def test_a_harness_without_a_name_gives_the_repo_s(
    add: Add, monkeypatch: pytest.MonkeyPatch, project: Path, remote: Path
) -> None:
    monkeypatch.setattr(harness, "load_harness", lambda name: Plain())
    assert add(str(remote), "--harness", "plain")[0] == 0
    assert imported(project, "team-agent").is_dir()
    assert (project / "PLAIN.md").read_text() == "see team-agent\n"
    assert not (project / ".claude").exists()


# --- the command line --------------------------------------------------------------------------


def test_add_needs_a_repo(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["add"]) == 2
    assert "repo" in capsys.readouterr().err


def test_errors_go_to_stderr_with_the_command_name(add: Add, tmp_path: Path) -> None:
    (tmp_path / "loose").mkdir()
    _, out, err = add("x", cwd=tmp_path / "loose")
    assert out == "" and err.startswith("ai-workspace: ")


def test_a_warning_when_no_ai_workspace_can_be_found_for_the_hooks(
    add: Add, remote: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None)
    code, _, err = add(str(remote))
    assert code == 0 and "isn't installed on your PATH, so Claude Code can't run the hooks" in err


class Refusing(Plain):
    """A harness, registered under the harnesses entry point group in the test, that refuses every repo."""

    name = "refusing"

    def workspace_name(self, read: Callable[[str], str | None]) -> str | None:
        raise workspace.WorkspaceError("not a workspace the refusing harness can load")


REFUSING = Refusing()


@pytest.fixture
def refusing(monkeypatch: pytest.MonkeyPatch) -> None:
    point = EntryPoint("refusing", f"{__name__}:REFUSING", harness.ENTRY_POINTS)
    real = harness.entry_points

    def entry_points(*, group: str) -> list[EntryPoint]:
        return [*real(group=group), point] if group == harness.ENTRY_POINTS else list(real(group=group))

    monkeypatch.setattr(harness, "entry_points", entry_points)


@pytest.mark.usefixtures("refusing")
def test_a_harness_refuses_a_repo_with_workspace_error(add: Add, project: Path, remote: Path) -> None:
    code, out, err = add(str(remote), "--harness", "refusing")
    assert code == 1
    assert err == "ai-workspace: not a workspace the refusing harness can load\n"
    assert out == ""
    assert not (project / ".ai-workspace").exists()
    assert not repos.repos_home().exists() or not any(repos.repos_home().iterdir())  # the clone it made is gone
    project_untouched_in_git(project)


@pytest.mark.usefixtures("refusing")
def test_a_refusal_keeps_a_clone_that_was_there_already(add: Add, project: Path, remote: Path) -> None:
    assert add(str(remote))[0] == 0  # Claude Code's import, sharing the clone
    clone = worktree_of(project).clone
    code, _, err = add(str(remote), "--harness", "refusing", "--name", "other")
    assert code == 1 and "the refusing harness can load" in err
    assert worktree_of(project).clone == clone and (clone / "HEAD").is_file()
    assert not imported(project, "other").exists()


def test_a_refusal_removes_a_clone_made_for_a_repo_git_cannot_reach(add: Add, tmp_path: Path) -> None:
    assert add(str(tmp_path / "nowhere.git"))[0] == 1
    assert not any(repos.repos_home().iterdir())
