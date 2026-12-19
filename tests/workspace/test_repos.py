"""Workspace repos on this machine: ai-workspace.yaml, the bare clone, the worktrees."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ai_functions.experimental.workspace import repos
from ai_functions.experimental.workspace.repos import WorkspaceError


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, check=True).stdout


def remote_repo(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    """A workspace repo as a local bare repo with one commit on ``main``."""
    work = tmp_path / "work"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    contents = {
        ".claude-plugin/plugin.json": json.dumps({"name": "team-agent", "version": "0.1.0"}),
        "INSTRUCTIONS.md": "Run the tests before tagging.\n",
        "skills/release/SKILL.md": "Tag the release.\n",
        **(files or {}),
    }
    for path, text in contents.items():
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        (work / path).write_text(text)
    git(work, "add", "-A")
    git(work, "commit", "-qm", "the agent")
    remote = tmp_path / "team-agent.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(remote))
    return remote


def push_change(tmp_path: Path, remote: Path, path: str, text: str) -> str:
    other = tmp_path / "teammate"
    if not other.exists():
        git(tmp_path, "clone", "-q", str(remote), str(other))
    (other / path).write_text(text)
    git(other, "commit", "-qam", f"change {path}")
    git(other, "push", "-q", "origin", "HEAD:main")
    return git(other, "rev-parse", "HEAD").strip()


def worktree_in(tmp_path: Path, remote: Path, project: str, branch: str = "p/project") -> repos.Worktree:
    clone = repos.clone_or_fetch(str(remote), "team-agent")
    return repos.add_worktree(clone, repos.import_folder(tmp_path / project, "team-agent"), branch)


# --- ai-workspace.yaml -------------------------------------------------------------------------


def test_without_the_file_only_it_and_the_harness_files_are_frozen() -> None:
    config = repos.parse_config(None, (".claude-plugin/", "hooks/"))
    assert config.frozen == ("ai-workspace.yaml", ".claude-plugin/", "hooks/")
    assert config.updates == {}
    assert config.is_frozen("ai-workspace.yaml")
    assert config.is_frozen(".claude-plugin/plugin.json") and config.is_frozen("hooks/a/b.sh")
    assert not config.is_frozen("skills/release/SKILL.md") and not config.is_frozen("hooksmith.md")


def test_frozen_adds_to_the_default_and_never_removes_it() -> None:
    config = repos.parse_config("frozen: [scripts/release.sh, 'docs/*.md', bin/]\n", (".claude-plugin/",))
    assert config.frozen == ("ai-workspace.yaml", ".claude-plugin/", "scripts/release.sh", "docs/*.md", "bin/")
    assert config.is_frozen("scripts/release.sh") and not config.is_frozen("scripts/other.sh")
    assert config.is_frozen("docs/a.md") and config.is_frozen("bin/x/y")
    assert config.is_frozen("ai-workspace.yaml") and config.is_frozen(".claude-plugin/marketplace.json")


def test_modules_and_their_settings() -> None:
    text = "updates:\n  improve: {}\n  mine: {entrypoint: 'my_pkg.mod:MODULE', config: {k: 1}}\n  bare:\n"
    config = repos.parse_config(text)
    assert list(config.updates) == ["improve", "mine", "bare"]
    assert config.updates["improve"] == {}
    assert config.updates["mine"] == {"entrypoint": "my_pkg.mod:MODULE", "config": {"k": 1}}
    assert config.updates["bare"] == {}
    assert repos.parse_config("").frozen == ("ai-workspace.yaml",)


def test_empty_keys_and_repeated_patterns() -> None:
    config = repos.parse_config("frozen:\nupdates:\n")
    assert config.frozen == ("ai-workspace.yaml",) and config.updates == {}
    text = "frozen: [a.md, hooks/, a.md, ai-workspace.yaml, b/]\n"
    assert repos.parse_config(text, ("hooks/",)).frozen == ("ai-workspace.yaml", "hooks/", "a.md", "b/")


def test_a_modules_settings_keep_only_what_was_given() -> None:
    text = "updates:\n  a: {config: null}\n  b: {entrypoint: 'p.m:M'}\n  c: {entrypoint: null, config: {x: 1}}\n"
    modules = repos.parse_config(text).updates
    assert modules["a"] == {"config": {}}
    assert modules["b"] == {"entrypoint": "p.m:M"}
    assert modules["c"] == {"config": {"x": 1}}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("paths: [a]\n", r"unknown key\(s\) paths"),
        ("frozen: a.md\n", r"frozen: expected a list"),
        ("frozen: [1]\n", r"frozen: expected a list"),
        ("frozen: ['']\n", r"frozen: expected a list"),
        ("frozen: [../a.md]\n", r"must be a path inside"),
        ("frozen: [/etc/x]\n", r"must be a path inside"),
        ("updates: [improve]\n", r"updates: expected a mapping"),
        ("updates: {improve: 3}\n", r"updates\.improve: expected a mapping"),
        ("updates: {improve: {gates: []}}\n", r"updates\.improve: unknown key\(s\) gates"),
        ("updates: {m: {entrypoint: nocolon}}\n", r"updates\.m\.entrypoint"),
        ("updates: {m: {entrypoint: 3}}\n", r"updates\.m\.entrypoint"),
        ("updates: {'my module': {}}\n", r"updates\.my module: a module's name"),
        ("updates: {1: {}}\n", r"updates\.1: a module's name"),
        ("updates: {m: {config: [1]}}\n", r"updates\.m\.config: expected a mapping"),
        ("[1, 2]\n", r"expected a mapping of keys"),
        ("frozen: [a\n", r"not valid YAML"),
    ],
)
def test_errors_name_the_key(text: str, message: str) -> None:
    with pytest.raises(WorkspaceError, match=message):
        repos.parse_config(text)


def test_load_config_reads_the_worktrees_file(tmp_path: Path) -> None:
    assert repos.load_config(tmp_path).frozen == ("ai-workspace.yaml",)
    (tmp_path / "ai-workspace.yaml").write_text("frozen: [scripts/]\n")
    assert repos.load_config(tmp_path, ("hooks/",)).frozen == ("ai-workspace.yaml", "hooks/", "scripts/")


# --- names -------------------------------------------------------------------------------------


def test_the_repos_name_from_its_url_or_path() -> None:
    assert repos.repo_name("/srv/team-agent.git") == "team-agent"
    assert repos.repo_name("ssh://git.example.com/org/TeamAgent/") == "TeamAgent"
    assert repos.repo_name("git@example.com:org/skills.git") == "skills"
    with pytest.raises(WorkspaceError, match="can't name a workspace"):
        repos.repo_name("/srv/team agent.git")
    assert repos.check_name("a" * 64) == "a" * 64
    for bad in ("a" * 65, ".hidden", "", "a/b"):
        with pytest.raises(WorkspaceError, match="can't name a workspace"):
            repos.check_name(bad)
    with pytest.raises(WorkspaceError, match="can't name a workspace"):
        repos.import_folder(Path("/tmp/project"), "../escape")


def test_the_default_branch_is_user_slash_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "my project"
    project.mkdir()
    git(project, "init", "-q")
    assert repos.default_branch_name(project) == "person/my-project"  # from person@example.com
    monkeypatch.delenv("GIT_AUTHOR_EMAIL")
    monkeypatch.delenv("EMAIL", raising=False)
    monkeypatch.setenv("USER", "someone")
    git(project, "config", "user.email", "")
    assert repos.default_branch_name(project) == "someone/my-project"
    monkeypatch.delenv("USER")
    monkeypatch.delenv("USERNAME", raising=False)
    assert repos.default_branch_name(project) == "me/my-project"
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", ".some one.@example.com")
    odd = tmp_path / "---"
    odd.mkdir()
    git(odd, "init", "-q")
    assert repos.default_branch_name(odd) == "some-one/x"
    assert repos.check_branch("p/x") == "p/x"
    for bad in ("", "-x", "a..b", "a b"):
        with pytest.raises(WorkspaceError, match="can't name a branch"):
            repos.check_branch(bad)


# --- the clone and its worktrees ---------------------------------------------------------------


def test_the_state_home_follows_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert repos.state_home() == Path(os.environ["XDG_STATE_HOME"]).resolve() / "ai-workspace"
    monkeypatch.setenv("XDG_STATE_HOME", "relative")
    assert repos.state_home() == Path.home().resolve() / ".local/state/ai-workspace"


def test_the_clone_is_bare_in_the_state_home_and_shared(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    clone = repos.clone_or_fetch(str(remote), "team-agent")
    assert clone.parent == repos.state_home() / "repos"
    assert clone.name.startswith("team-agent-") and len(clone.name) == len("team-agent-") + 12
    assert git(clone, "rev-parse", "--is-bare-repository").strip() == "true"
    assert repos.default_branch(clone) == "main"
    assert repos.clone_or_fetch(str(remote), "team-agent") == clone
    assert repos.clone_folder(str(tmp_path / "other/team-agent.git"), "team-agent") != clone


def test_a_half_made_clone_is_completed(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    folder = repos.clone_folder(str(remote), "team-agent")
    folder.mkdir(parents=True)
    git(folder, "init", "-q", "--bare")  # interrupted before its remote was added
    assert repos.default_branch(repos.clone_or_fetch(str(remote), "team-agent")) == "main"


def test_an_unreachable_or_empty_repo_is_refused(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError, match="git fetch"):
        repos.clone_or_fetch(str(tmp_path / "nowhere.git"), "nowhere")
    empty = tmp_path / "empty.git"
    git(tmp_path, "init", "-q", "--bare", str(empty))
    clone = repos.clone_or_fetch(str(empty), "empty")
    with pytest.raises(WorkspaceError, match="no commit on a default branch"):
        repos.add_worktree(clone, repos.import_folder(tmp_path / "project", "empty"), "p/project")


def test_a_fetch_never_moves_the_persons_branch(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    wt = worktree_in(tmp_path, remote, "project")
    mine = git(wt.folder, "rev-parse", "HEAD").strip()
    theirs = push_change(tmp_path, remote, "INSTRUCTIONS.md", "Tag, then announce.\n")
    clone = repos.clone_or_fetch(str(remote), "team-agent")
    assert git(clone, "rev-parse", "refs/remotes/origin/main").strip() == theirs
    assert git(wt.folder, "rev-parse", "HEAD").strip() == mine
    assert git(clone, "rev-parse", "refs/heads/p/project").strip() == mine


def test_a_new_branch_starts_at_the_default_branch_and_tracks_nothing(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    wt = worktree_in(tmp_path, remote, "project")
    assert wt.folder == (tmp_path / "project/.ai-workspace/imports/team-agent").resolve()
    assert repos.current_branch(wt.folder) == "p/project" == wt.own_branch
    assert git(wt.folder, "rev-parse", "HEAD").strip() == git(remote, "rev-parse", "main").strip()
    assert (wt.folder / "INSTRUCTIONS.md").read_text() == "Run the tests before tagging.\n"
    found = subprocess.run(["git", "config", "--get", "branch.p/project.merge"], cwd=wt.folder, capture_output=True)
    assert found.returncode != 0


def test_the_worktrees_state_is_its_own_and_outside_any_repo(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    one = worktree_in(tmp_path, remote, "one", "p/one")
    two = worktree_in(tmp_path, remote, "two", "p/two")
    assert one.clone == two.clone
    assert one.id != two.id and one.state != two.state
    assert one.state.parent == repos.state_home() / "worktrees"
    assert one.id == repos.worktree_id(one.folder, one.clone) and len(one.id) == 16
    assert (one.state / "branch").read_text() == "p/one\n"
    assert not one.state.is_relative_to(tmp_path / "one")
    assert repos.find_worktree(one.folder) == one
    assert repos.find_worktree(one.folder / "skills") is None  # below its top
    plain = tmp_path / "plain"
    plain.mkdir()
    git(plain, "init", "-q")
    assert repos.find_worktree(plain) is None


def test_a_deleted_worktree_is_made_again_on_the_same_branch(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    wt = worktree_in(tmp_path, remote, "project")
    (wt.folder / "INSTRUCTIONS.md").write_text("Run the tests, then tag.\n")
    git(wt.folder, "commit", "-qam", "my fix")
    mine = git(wt.folder, "rev-parse", "HEAD").strip()
    shutil.rmtree(wt.folder)
    again = worktree_in(tmp_path, remote, "project")
    assert again == wt
    assert git(again.folder, "rev-parse", "HEAD").strip() == mine
    assert repos.current_branch(again.folder) == "p/project"


def test_an_existing_worktree_is_kept_whatever_it_has_checked_out(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    wt = worktree_in(tmp_path, remote, "project")
    git(wt.folder, "switch", "-q", "-c", "elsewhere")
    (wt.folder / "INSTRUCTIONS.md").write_text("uncommitted\n")
    assert worktree_in(tmp_path, remote, "project") == wt
    assert repos.current_branch(wt.folder) == "elsewhere" and wt.own_branch == "p/project"
    assert (wt.folder / "INSTRUCTIONS.md").read_text() == "uncommitted\n"


def test_a_folder_in_the_way_or_another_repos_worktree_is_refused(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    clone = repos.clone_or_fetch(str(remote), "team-agent")
    folder = repos.import_folder(tmp_path / "project", "team-agent")
    folder.mkdir(parents=True)
    (folder / "mine.txt").write_text("keep me\n")
    with pytest.raises(WorkspaceError, match="in the way"):
        repos.add_worktree(clone, folder, "p/project")
    assert (folder / "mine.txt").read_text() == "keep me\n"
    wt = worktree_in(tmp_path, remote, "other")
    another = repos.clone_or_fetch(str(remote), "renamed")
    with pytest.raises(WorkspaceError, match="another workspace repo"):
        repos.add_worktree(another, wt.folder, "p/project")


def test_a_branch_checked_out_elsewhere_is_refused(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    worktree_in(tmp_path, remote, "one", "p/same")
    with pytest.raises(WorkspaceError, match="git worktree add"):
        worktree_in(tmp_path, remote, "two", "p/same")


def test_mid_merge(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    wt = worktree_in(tmp_path, remote, "project")
    assert not repos.mid_merge(wt.folder)
    push_change(tmp_path, remote, "INSTRUCTIONS.md", "theirs\n")
    (wt.folder / "INSTRUCTIONS.md").write_text("mine\n")
    git(wt.folder, "commit", "-qam", "mine")
    git(wt.folder, "fetch", "-q", "origin")
    subprocess.run(["git", "merge", "origin/main"], cwd=wt.folder, capture_output=True)
    assert repos.mid_merge(wt.folder)


def test_the_default_branch_is_the_repos_whatever_its_name(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    git(work, "init", "-q", "-b", "trunk")
    (work / "a.md").write_text("a\n")
    git(work, "add", "-A")
    git(work, "commit", "-qm", "a")
    remote = tmp_path / "trunk-agent.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(remote))
    clone = repos.clone_or_fetch(str(remote), "trunk-agent")
    assert repos.default_branch(clone) == "trunk"
    wt = repos.add_worktree(clone, repos.import_folder(tmp_path / "project", "trunk-agent"), "p/project")
    assert git(wt.folder, "rev-parse", "HEAD").strip() == git(remote, "rev-parse", "trunk").strip()


def test_a_fetch_prunes_branches_deleted_in_the_repo(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    git(remote, "branch", "feature", "main")
    clone = repos.clone_or_fetch(str(remote), "team-agent")
    assert git(clone, "branch", "-r").split() == ["origin/HEAD", "->", "origin/main", "origin/feature", "origin/main"]
    git(remote, "branch", "-D", "feature")
    repos.clone_or_fetch(str(remote), "team-agent")
    assert "origin/feature" not in git(clone, "branch", "-r")


def test_an_empty_folder_is_used_and_a_file_is_in_the_way(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    clone = repos.clone_or_fetch(str(remote), "team-agent")
    empty = repos.import_folder(tmp_path / "one", "team-agent")
    empty.mkdir(parents=True)
    assert repos.add_worktree(clone, empty, "p/one").own_branch == "p/one"
    file = repos.import_folder(tmp_path / "two", "team-agent")
    file.parent.mkdir(parents=True)
    file.write_text("not a folder\n")
    with pytest.raises(WorkspaceError, match="in the way"):
        repos.add_worktree(clone, file, "p/two")


def test_a_lost_branch_record_is_made_again_only_on_that_branch(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    wt = worktree_in(tmp_path, remote, "project")
    (wt.state / "branch").unlink()
    assert wt.own_branch is None
    assert worktree_in(tmp_path, remote, "project").own_branch == "p/project"
    (wt.state / "branch").unlink()
    git(wt.folder, "switch", "-q", "-c", "elsewhere")
    assert worktree_in(tmp_path, remote, "project").own_branch is None
    assert not (wt.state / "branch").exists()
    (wt.state / "branch").write_text("\n")
    assert wt.own_branch is None


def test_only_worktrees_of_a_clone_here_are_found(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    git(plain, "init", "-q")
    (plain / "a").write_text("a\n")
    git(plain, "add", "-A")
    git(plain, "commit", "-qm", "a")
    git(plain, "worktree", "add", "-q", str(tmp_path / "linked"))
    assert repos.find_worktree(tmp_path / "linked") is None  # a worktree, but not of a clone here
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / ".git").write_text("gitdir: /nowhere\n")
    assert repos.find_worktree(broken) is None


def test_a_detached_head_has_no_branch(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    wt = worktree_in(tmp_path, remote, "project")
    git(wt.folder, "switch", "-q", "--detach")
    assert repos.current_branch(wt.folder) is None


@pytest.mark.parametrize(
    ("text", "harness"),
    [
        ("", ()),
        ("harness: claude-code\n", ("claude-code",)),
        ("harness: [claude-code, other]\n", ("claude-code", "other")),
    ],
)
def test_harness_names_the_files_format(text: str, harness: tuple[str, ...]) -> None:
    assert repos.parse_config(text).harness == harness


@pytest.mark.parametrize("text", ["harness: []\n", "harness: 3\n", "harness: ['']\n"])
def test_harness_must_name_one(text: str) -> None:
    with pytest.raises(repos.WorkspaceError, match="harness: expected a harness's name"):
        repos.parse_config(text)


def test_the_old_modules_key_says_it_is_now_updates() -> None:
    with pytest.raises(repos.WorkspaceError, match="`modules` is now called `updates`"):
        repos.parse_config("modules: {improve: {}}\n")
