"""What a harness sets up in a project: the three kinds of change, planned then written."""

import json
import subprocess
from pathlib import Path

import pytest
from test_repos import git, remote_repo, worktree_in

import ai_functions.experimental.workspace
from ai_functions.experimental.workspace import claude_code, harness, repos
from ai_functions.experimental.workspace.harness import (
    AddLines,
    CreateFile,
    MergeJson,
    ProjectFile,
    load_harness,
    plan,
    write,
)
from ai_functions.experimental.workspace.repos import WorkspaceError


def test_the_public_names() -> None:
    assert ai_functions.experimental.workspace.__all__ == [
        "AddLines",
        "Cost",
        "CreateFile",
        "Event",
        "Harness",
        "MergeJson",
        "Option",
        "ProjectFile",
        "Trace",
        "UpdateContext",
        "UpdateModule",
        "UpdateStrategy",
        "WorkspaceCopy",
        "WorkspaceError",
        "end_session",
        "record_turn",
        "start_session",
    ]
    for name in ai_functions.experimental.workspace.__all__:
        assert getattr(ai_functions.experimental.workspace, name) is not None
    assert ai_functions.experimental.workspace.WorkspaceError is WorkspaceError  # what a harness raises to refuse


# --- add these lines if missing ----------------------------------------------------------------


def test_lines_make_the_file_when_it_is_missing(tmp_path: Path) -> None:
    [entry] = plan(tmp_path, [ProjectFile(".gitignore", AddLines(("a/", "b")))])
    assert (entry.before, entry.after, entry.added) == (None, "a/\nb\n", ("a/", "b"))


def test_lines_already_there_are_left_and_a_last_newline_added(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("  a/  \nother")
    [entry] = plan(tmp_path, [ProjectFile(".gitignore", AddLines(("a/", "b", "b")))])
    assert entry.after == "  a/  \nother\nb\n" and entry.added == ("b",)


def test_lines_added_to_an_empty_file(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("")
    [entry] = plan(tmp_path, [ProjectFile(".gitignore", AddLines(("a/",)))])
    assert (entry.before, entry.after) == ("", "a/\n")


def test_lines_all_there_plan_nothing(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("a/\n")
    assert plan(tmp_path, [ProjectFile(".gitignore", AddLines(("a/",)))]) == []


# --- create this file --------------------------------------------------------------------------


def test_create_only_if_it_does_not_exist(tmp_path: Path) -> None:
    [entry] = plan(tmp_path, [ProjectFile("notes/x.md", CreateFile("hello\n"))])
    assert (entry.before, entry.after, entry.added) == (None, "hello\n", ("(new file)",))
    assert write(tmp_path, [entry]) == ["notes/x.md"]
    assert (tmp_path / "notes/x.md").read_text() == "hello\n"
    (tmp_path / "notes/x.md").write_text("mine\n")
    assert plan(tmp_path, [ProjectFile("notes/x.md", CreateFile("hello\n"))]) == []


# --- merge these keys into a JSON file ---------------------------------------------------------


def test_json_missing_keys_are_added_and_the_rest_kept(tmp_path: Path) -> None:
    (tmp_path / "s.json").write_text(json.dumps({"mine": 1, "a": {"x": 1}, "list": [1]}))
    want = {"a": {"y": 2}, "b": True, "list": [1, 2]}
    [entry] = plan(tmp_path, [ProjectFile("s.json", MergeJson(want))])
    assert json.loads(entry.after) == {"mine": 1, "a": {"x": 1, "y": 2}, "list": [1, 2], "b": True}
    assert entry.added == ("a.y: 2", "b: true", "list: + 2")
    assert entry.kept == ()


def test_json_a_key_set_differently_is_shown_and_kept(tmp_path: Path) -> None:
    (tmp_path / "s.json").write_text(json.dumps({"a": False, "b": [1], "c": 1}))
    [entry] = plan(tmp_path, [ProjectFile("s.json", MergeJson({"a": True, "b": {"x": 1}, "c": 1}))])
    assert entry.added == ()
    assert entry.kept == ("a: kept false (it would be true)", 'b: kept [1] (it would be {"x": 1})')
    assert entry.after == entry.before


def test_json_a_missing_object_or_list_is_shown_key_by_key(tmp_path: Path) -> None:
    want = {"a": {"b": {"c": 1}}, "l": [1, 2], "e": {}, "n": []}
    [entry] = plan(tmp_path, [ProjectFile("s.json", MergeJson(want))])
    assert json.loads(entry.after) == want
    assert entry.added == ("a.b.c: 1", "l: + 1", "l: + 2", "e: {}", "n: []")


def test_json_empty_or_missing_is_an_empty_object(tmp_path: Path) -> None:
    (tmp_path / "e.json").write_text("  \n")
    planned = plan(tmp_path, [ProjectFile("e.json", MergeJson({"a": 1})), ProjectFile("n.json", MergeJson({"b": 2}))])
    assert [(p.path, json.loads(p.after)) for p in planned] == [("e.json", {"a": 1}), ("n.json", {"b": 2})]


def test_json_all_there_plans_nothing_and_never_rewrites(tmp_path: Path) -> None:
    (tmp_path / "s.json").write_text('{"a":   1}')
    assert plan(tmp_path, [ProjectFile("s.json", MergeJson({"a": 1}))]) == []


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_json_that_is_not_an_object_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / "s.json").write_text(text)
    with pytest.raises(WorkspaceError, match="s.json isn't"):
        plan(tmp_path, [ProjectFile("s.json", MergeJson({"a": 1}))])


def test_several_changes_to_one_file_are_one_entry(tmp_path: Path) -> None:
    files = [ProjectFile("f", AddLines(("a",))), ProjectFile("g", AddLines(("x",))), ProjectFile("f", AddLines(("b",)))]
    planned = plan(tmp_path, files)
    assert [(p.path, p.after, p.added) for p in planned] == [("f", "a\nb\n", ("a", "b")), ("g", "x\n", ("x",))]


@pytest.mark.parametrize("path", ["/etc/x", "../x", "a/../../x", ""])
def test_a_path_outside_the_project_is_refused(tmp_path: Path, path: str) -> None:
    with pytest.raises(WorkspaceError, match="isn't a path inside the project"):
        plan(tmp_path, [ProjectFile(path, AddLines(("a",)))])


# --- write -------------------------------------------------------------------------------------


def test_write_refuses_everything_if_a_file_changed_since_it_was_shown(tmp_path: Path) -> None:
    planned = plan(tmp_path, [ProjectFile("a", AddLines(("x",))), ProjectFile("b", AddLines(("y",)))])
    (tmp_path / "b").write_text("someone\n")
    with pytest.raises(WorkspaceError, match="b changed since it was shown"):
        write(tmp_path, planned)
    assert not (tmp_path / "a").exists() and (tmp_path / "b").read_text() == "someone\n"


def test_write_leaves_a_file_with_only_kept_keys_untouched(tmp_path: Path) -> None:
    (tmp_path / "s.json").write_text('{"a":false}')
    planned = plan(tmp_path, [ProjectFile("s.json", MergeJson({"a": True})), ProjectFile("g", AddLines(("x",)))])
    assert write(tmp_path, planned) == ["g"]
    assert (tmp_path / "s.json").read_text() == '{"a":false}'


# --- harnesses ---------------------------------------------------------------------------------


def test_claude_code_is_installed_by_name() -> None:
    assert load_harness("claude-code") is claude_code.HARNESS
    assert claude_code.HARNESS.name == "claude-code"


def test_an_unknown_harness_names_the_installed_ones() -> None:
    with pytest.raises(WorkspaceError, match=r"no harness 'nope' is installed \(installed: .*claude-code"):
        load_harness("nope")


def test_with_no_harness_installed_it_says_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness, "entry_points", lambda group: [])
    with pytest.raises(WorkspaceError, match=r"\(installed: none\)"):
        load_harness("claude-code")


@pytest.mark.parametrize(
    "text", [None, "not json", "[]", json.dumps({"version": "1"}), json.dumps({"name": ""}), json.dumps({"name": 3})]
)
def test_claude_code_needs_a_plugin_with_a_name(text: str | None) -> None:
    with pytest.raises(WorkspaceError, match="needs .claude-plugin/plugin.json with a name"):
        claude_code.HARNESS.workspace_name(lambda path: text)


def test_claude_code_names_the_workspace_after_its_plugin() -> None:
    seen: list[str] = []

    def read(path: str) -> str:
        seen.append(path)
        return json.dumps({"name": "team-agent"})

    assert claude_code.HARNESS.workspace_name(read) == "team-agent"
    assert seen == [".claude-plugin/plugin.json"]


def test_claude_code_setup(tmp_path: Path) -> None:
    """The project's own marketplace, in its imports folder, lists the worktree: each project loads its own copy.

    Claude Code keeps one marketplace per name on a machine, so the repo's name (the committed settings')
    can't also be this worktree's; there the plugin is turned off, so a copy installed from the repo
    doesn't load as well.
    """
    remote = remote_repo(tmp_path)
    worktree = worktree_in(tmp_path, remote, "project")
    project = tmp_path / "project"
    files = claude_code.HARNESS.setup(project, worktree.folder, "team")
    hook = {"hooks": [{"type": "command", "command": claude_code.hook_command()}]}
    own = claude_code.project_marketplace(project)
    assert own.startswith("ai-workspace-") and own == claude_code.project_marketplace(project / ".")
    assert own != claude_code.project_marketplace(tmp_path / "other")
    assert files == [
        ProjectFile("CLAUDE.md", AddLines(("@.ai-workspace/imports/team/INSTRUCTIONS.md",))),
        ProjectFile(
            ".claude/settings.json",
            MergeJson(
                {
                    "extraKnownMarketplaces": {
                        "team-agent": {"source": {"source": "git", "url": remote.resolve().as_uri()}}
                    },
                    "enabledPlugins": {"team-agent@team-agent": True},
                }
            ),
        ),
        ProjectFile(
            ".ai-workspace/imports/.claude-plugin/marketplace.json",
            MergeJson(
                {
                    "name": own,
                    "owner": {"name": "ai-workspace"},
                    "plugins": [{"name": "team-agent", "source": "./team"}],
                }
            ),
        ),
        ProjectFile(
            ".claude/settings.local.json",
            MergeJson(
                {
                    "extraKnownMarketplaces": {
                        own: {
                            "source": {
                                "source": "directory",
                                "path": str((project / ".ai-workspace/imports").resolve()),
                            }
                        }
                    },
                    "enabledPlugins": {f"team-agent@{own}": True, "team-agent@team-agent": False},
                    "hooks": {"SessionStart": [hook], "Stop": [hook], "SessionEnd": [hook]},
                }
            ),
        ),
    ]


def test_add_again_takes_out_what_an_earlier_add_wrote(tmp_path: Path) -> None:
    """The worktree under the repo's marketplace name (as add wrote it before) goes, and nothing the person set."""
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    project = tmp_path / "project"
    earlier = {"source": {"source": "directory", "path": str(worktree.folder.resolve())}}
    old = {
        "extraKnownMarketplaces": {
            "team-agent": earlier,
            "mine": {"source": {"source": "directory", "path": "/elsewhere"}},
        },
        "enabledPlugins": {"team-agent@team-agent": True, "other@mine": True},
        "model": "x",
    }
    (project / ".claude").mkdir(parents=True, exist_ok=True)
    (project / ".claude/settings.local.json").write_text(json.dumps(old))
    planned = plan(project, claude_code.HARNESS.setup(project, worktree.folder, "team"))
    [local] = [entry for entry in planned if entry.path == ".claude/settings.local.json"]
    assert local.removed == (
        f"extraKnownMarketplaces.team-agent: {json.dumps(earlier)}",
        "enabledPlugins.team-agent@team-agent: true",
    )
    after = json.loads(local.after)
    assert set(after["extraKnownMarketplaces"]) == {"mine", claude_code.project_marketplace(project)}
    assert after["enabledPlugins"]["team-agent@team-agent"] is False and after["enabledPlugins"]["other@mine"]
    assert after["model"] == "x"


def test_a_moved_project_s_marketplace_is_renamed(tmp_path: Path) -> None:
    """The name is from the project's path: after a move, add takes out what the old name declared."""
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    project = tmp_path / "project"
    old = "ai-workspace-0123456789ab"  # a hash of another path (hex, so not an account number)
    listing = {"name": old, "owner": {"name": "ai-workspace"}, "plugins": [{"name": "team-agent", "source": "./team"}]}
    (project / ".ai-workspace/imports/.claude-plugin").mkdir(parents=True)
    (project / ".ai-workspace/imports/.claude-plugin/marketplace.json").write_text(json.dumps(listing))
    declared = {"source": {"source": "directory", "path": "/where/it/was/.ai-workspace/imports"}}
    local = {
        "extraKnownMarketplaces": {old: declared},
        "enabledPlugins": {f"team-agent@{old}": True, "team-agent@team-agent": False},
    }
    (project / ".claude").mkdir(exist_ok=True)
    (project / ".claude/settings.local.json").write_text(json.dumps(local))
    write(project, plan(project, claude_code.HARNESS.setup(project, worktree.folder, "team")))
    own = claude_code.project_marketplace(project)
    after = json.loads((project / ".ai-workspace/imports/.claude-plugin/marketplace.json").read_text())
    assert after["name"] == own and after["plugins"] == listing["plugins"]
    settings = json.loads((project / ".claude/settings.local.json").read_text())
    assert list(settings["extraKnownMarketplaces"]) == [own]
    assert settings["enabledPlugins"] == {"team-agent@team-agent": False, f"team-agent@{own}": True}


def test_a_stale_key_set_otherwise_is_kept(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text(json.dumps({"x": {"y": 2}, "z": 1}))
    change = MergeJson({"w": 1}, stale={("x", "y"): 1, ("z",): 1, ("missing", "k"): 3, ("z", "deeper"): 1})
    [entry] = plan(tmp_path, [ProjectFile("a.json", change)])
    assert entry.removed == ("z: 1",) and json.loads(entry.after) == {"x": {"y": 2}, "w": 1}


def test_two_imports_of_one_plugin_in_a_project_are_refused(tmp_path: Path) -> None:
    remote = remote_repo(tmp_path)
    project = tmp_path / "project"
    first = worktree_in(tmp_path, remote, "project")
    write(project, plan(project, claude_code.HARNESS.setup(project, first.folder, "team")))
    claude_code.HARNESS.setup(project, first.folder, "team")  # again, the same import: fine
    with pytest.raises(WorkspaceError, match="already loads a plugin team-agent, from ./team"):
        claude_code.HARNESS.setup(project, first.folder, "second")


def test_claude_code_setup_without_instructions_has_no_import_line(tmp_path: Path) -> None:
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    (worktree.folder / "INSTRUCTIONS.md").unlink()
    paths = [f.path for f in claude_code.HARNESS.setup(tmp_path / "project", worktree.folder, "team")]
    assert paths == [
        ".claude/settings.json",
        ".ai-workspace/imports/.claude-plugin/marketplace.json",
        ".claude/settings.local.json",
    ]


# --- marketplace.json --------------------------------------------------------------------------


def _marketplace_commits(folder: Path) -> list[str]:
    return git(folder, "log", "--format=%s", "--", ".claude-plugin/marketplace.json").splitlines()


def test_a_missing_marketplace_is_committed_alone_on_the_own_branch(tmp_path: Path) -> None:
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    (worktree.folder / "skills/release/SKILL.md").write_text("an edit of mine\n")
    git(worktree.folder, "add", "skills/release/SKILL.md")
    claude_code.HARNESS.setup(tmp_path / "project", worktree.folder, "team")
    assert _marketplace_commits(worktree.folder) == ["add marketplace.json listing the plugin itself"]
    assert git(worktree.folder, "show", "--format=%an", "--name-only", "HEAD").split() == [
        "Test",
        "Person",
        ".claude-plugin/marketplace.json",
    ]
    assert git(worktree.folder, "status", "--porcelain") == "M  skills/release/SKILL.md\n"
    listing = json.loads((worktree.folder / ".claude-plugin/marketplace.json").read_text())
    assert listing["name"] == "team-agent"
    assert listing["plugins"] == [{"name": "team-agent", "source": "./"}]
    assert git(worktree.folder, "rev-parse", "--abbrev-ref", "HEAD").strip() == "p/project"
    claude_code.HARNESS.setup(tmp_path / "project", worktree.folder, "team")  # again: nothing more
    assert len(_marketplace_commits(worktree.folder)) == 1


def test_an_existing_marketplace_gives_its_name(tmp_path: Path) -> None:
    listing = json.dumps({"name": "team-market", "plugins": []})
    worktree = worktree_in(tmp_path, remote_repo(tmp_path, {".claude-plugin/marketplace.json": listing}), "project")
    files = claude_code.HARNESS.setup(tmp_path / "project", worktree.folder, "team")
    shared = files[1].change
    assert isinstance(shared, MergeJson)
    assert shared.keys["enabledPlugins"] == {"team-agent@team-market": True}
    assert _marketplace_commits(worktree.folder) == ["the agent"]


@pytest.mark.parametrize(
    "text", ["not json", json.dumps({"plugins": []}), "[]", json.dumps({"name": 3}), json.dumps({"name": ""})]
)
def test_a_marketplace_without_a_name_is_named_after_the_plugin(tmp_path: Path, text: str) -> None:
    worktree = worktree_in(tmp_path, remote_repo(tmp_path, {".claude-plugin/marketplace.json": text}), "project")
    files = claude_code.HARNESS.setup(tmp_path / "project", worktree.folder, "team")
    shared = files[1].change
    assert isinstance(shared, MergeJson)
    assert shared.keys["enabledPlugins"] == {"team-agent@team-agent": True}
    assert (worktree.folder / ".claude-plugin/marketplace.json").read_text() == text


def _no_marketplace_written(tmp_path: Path, worktree: Path) -> None:
    claude_code.HARNESS.setup(tmp_path / "project", worktree, "team")
    assert not (worktree / ".claude-plugin/marketplace.json").exists()
    assert _marketplace_commits(worktree) == []


def test_no_marketplace_is_committed_on_another_branch(tmp_path: Path) -> None:
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    git(worktree.folder, "checkout", "-q", "-b", "elsewhere")
    _no_marketplace_written(tmp_path, worktree.folder)
    git(worktree.folder, "checkout", "-q", "--detach")
    _no_marketplace_written(tmp_path, worktree.folder)


def test_no_marketplace_is_committed_mid_merge(tmp_path: Path) -> None:
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    head = git(worktree.folder, "rev-parse", "HEAD").strip()
    git_dir = Path(git(worktree.folder, "rev-parse", "--absolute-git-dir").strip())
    (git_dir / "MERGE_HEAD").write_text(head + "\n")
    _no_marketplace_written(tmp_path, worktree.folder)


def test_no_marketplace_is_written_without_a_recorded_branch(tmp_path: Path) -> None:
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    (worktree.state / repos.BRANCH_FILE).unlink()
    _no_marketplace_written(tmp_path, worktree.folder)
    git(worktree.folder, "checkout", "-q", "--detach")  # no branch, none recorded: still none
    _no_marketplace_written(tmp_path, worktree.folder)


def test_no_marketplace_is_written_outside_a_clone_worktree(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    subprocess.run(["git", "clone", "-q", str(remote_repo(tmp_path)), str(plain)], check=True)
    _no_marketplace_written(tmp_path, plain)


def test_a_deleted_committed_marketplace_is_left_deleted(tmp_path: Path) -> None:
    listing = json.dumps({"name": "team-market"})
    worktree = worktree_in(tmp_path, remote_repo(tmp_path, {".claude-plugin/marketplace.json": listing}), "project")
    (worktree.folder / ".claude-plugin/marketplace.json").unlink()
    claude_code.HARNESS.setup(tmp_path / "project", worktree.folder, "team")
    assert not (worktree.folder / ".claude-plugin/marketplace.json").exists()
    assert git(worktree.folder, "status", "--porcelain") == " D .claude-plugin/marketplace.json\n"


def test_a_failed_marketplace_commit_is_an_error(tmp_path: Path) -> None:
    worktree = worktree_in(tmp_path, remote_repo(tmp_path), "project")
    hook = worktree.clone / "hooks/pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\necho refused >&2\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(WorkspaceError, match="git commit .*refused"):
        claude_code.HARNESS.setup(tmp_path / "project", worktree.folder, "team")


@pytest.mark.parametrize(
    ("url", "given"),
    [
        ("/srv/repos/team.git", "file:///srv/repos/team.git"),  # Claude Code refuses a bare path
        ("file:///srv/repos/team.git", "file:///srv/repos/team.git"),
        ("https://example.com/team.git", "https://example.com/team.git"),
        ("ssh://example.com/team", "ssh://example.com/team"),
        ("git@example.com:team/agent.git", "git@example.com:team/agent.git"),
    ],
)
def test_the_committed_marketplace_s_url_is_one_claude_code_accepts(url: str, given: str) -> None:
    assert claude_code._git_url(url) == given
