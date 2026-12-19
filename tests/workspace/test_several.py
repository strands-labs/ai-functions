"""Several imports in one project, end to end: two workspaces added, one session changing both."""

import json
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import update_modules
from test_add import Terminal, project_at
from test_observing import Hook, Transcript, hook, transcript  # noqa: F401 - the fixtures
from test_repos import git, remote_repo

from ai_functions.experimental.workspace import cli, repos, sessions

SKILL = "skills/release/SKILL.md"
NAMES = ("personal", "team-agent")
Run = Callable[..., tuple[int, str, str]]
YAML = 'updates:\n  scripted: {entrypoint: "update_modules:SCRIPTED"}\n'


@pytest.fixture(autouse=True)
def plan() -> Iterator[dict[str, object]]:
    update_modules.PLAN.clear()
    yield update_modules.PLAN
    update_modules.PLAN.clear()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return project_at(tmp_path / "app")


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], project: Path) -> Run:
    def go(*args: str, answer: str = "y\n", cwd: Path | None = None) -> tuple[int, str, str]:
        monkeypatch.chdir(cwd or project)
        monkeypatch.setattr(sys, "stdin", Terminal(answer))
        capsys.readouterr()
        code = cli.main(list(args))
        out, err = capsys.readouterr()
        return code, out, err

    return go


@pytest.fixture
def remotes(tmp_path: Path) -> dict[str, Path]:
    """Two workspace repos; each one's plugin is named for it, so ``add`` names its import so."""
    found = {}
    for name in NAMES:
        (tmp_path / name).mkdir()
        plugin = json.dumps({"name": name, "version": "0.1.0"})
        found[name] = remote_repo(tmp_path / name, {".claude-plugin/plugin.json": plugin, "ai-workspace.yaml": YAML})
    return found


@pytest.fixture
def imports(run: Run, project: Path, remotes: dict[str, Path]) -> dict[str, Path]:
    """Both workspaces added with ``add``, saying yes to writing the project's files; their worktrees."""
    for name, remote in remotes.items():
        code, out, _ = run("add", str(remote))
        assert code == 0 and out.startswith(f"{repos.IMPORTS}/{name}/: a worktree of ") and "\nwritten: " in out
    return {name: project / repos.IMPORTS / name for name in NAMES}


def head(folder: Path, ref: str = "HEAD") -> str:
    return git(folder, "rev-parse", ref).strip()


def short(folder: Path, ref: str = "HEAD") -> str:
    return git(folder, "rev-parse", "--short", ref).strip()


@pytest.fixture
def changes_both(request: pytest.FixtureRequest, imports: dict[str, Path]) -> Callable[[], None]:
    """One Claude Code session: it starts, edits the release skill of both imports in one turn, and ends."""
    run_hook: Hook = request.getfixturevalue("hook")
    script: Transcript = request.getfixturevalue("transcript")

    def go() -> None:
        out = json.loads(run_hook("SessionStart"))
        assert [line.split(" ")[2] for line in out["systemMessage"].splitlines()] == list(NAMES)
        script.prompt("say to push the tag in both release skills")
        for n, (name, folder) in enumerate(imports.items()):
            (folder / SKILL).write_text(f"Tag the release, then push the tag ({name}).\n")
            script.edit(folder / SKILL, ident=f"call{n}", message=f"m{n}")
        script.answer("done")
        assert run_hook("Stop") == ""
        assert run_hook("SessionEnd") == ""

    return go


def test_one_session_changing_both_imports_makes_one_commit_in_each(
    changes_both: Callable[[], None],
    project: Path,
    imports: dict[str, Path],
    remotes: dict[str, Path],
    run: Run,
) -> None:
    before = {name: head(folder) for name, folder in imports.items()}
    project_head = head(project)
    changes_both()
    for name, folder in imports.items():
        assert repos.current_branch(folder) == "person/app"
        assert git(folder, "rev-list", "--count", f"{before[name]}..HEAD").strip() == "1"
        assert git(folder, "show", "--name-only", "--format=%s", "HEAD").split()[-4:] == [
            "update",
            "release",
            "skill",
            SKILL,
        ]
        assert git(folder, "status", "--porcelain") == ""
        made = sessions.commits(folder)[head(folder)]
        assert (made["session"], made["harness"]) == ("s1", "claude-code")
        [trace] = sessions.read_traces(folder)
        assert trace.task == "say to push the tag in both release skills"
        assert head(remotes[name], "main") == git(folder, "rev-parse", "origin/main").strip()  # nothing pushed
    assert head(project) == project_head and git(project, "diff", "--cached", "--name-only") == ""

    code, out, _ = run("status")
    assert code == 0
    tops = [line for line in out.splitlines() if not line.startswith(" ")]
    assert tops == [f"{name}: {short(f)} on person/app ({repos.IMPORTS}/{name}/)" for name, f in imports.items()]
    assert out.count("  unpushed: 2 commits") == 2  # add's marketplace.json and the session's

    for name, folder in imports.items():
        code, out, _ = run("log", "-w", name)
        assert code == 0 and out.splitlines()[1] == f"  {short(folder)} update release skill (session s1, claude-code)"
    code, _, err = run("log")
    assert code == 1 and "several workspaces (personal, team-agent): name one with -w" in err


def test_undo_and_update_with_w_change_only_the_import_named(
    changes_both: Callable[[], None], imports: dict[str, Path], run: Run, plan: dict[str, object]
) -> None:
    changes_both()
    personal, team = imports["personal"], imports["team-agent"]
    team_head = head(team)
    code, out, _ = run("undo", "-w", "personal")
    assert code == 0 and out.startswith("personal: reverted ")
    assert (personal / SKILL).read_text() == "Tag the release.\n" and head(team) == team_head

    personal_head = head(personal)
    plan.update(write={"INSTRUCTIONS.md": "Run the tests, then tag.\n"}, notes=["tests first"])
    code, out, _ = run("update", "scripted", "-w", "team-agent")
    assert code == 0 and out.startswith("team-agent: scripted changed INSTRUCTIONS.md")
    assert git(team, "log", "-1", "--format=%s").strip() == "scripted: update INSTRUCTIONS.md"
    assert git(team, "rev-parse", "HEAD^").strip() == team_head
    assert (
        head(personal) == personal_head and (personal / "INSTRUCTIONS.md").read_text() != "Run the tests, then tag.\n"
    )
    assert run("log", "-w", "team-agent")[1].splitlines()[1].endswith("(update scripted, by Test Person)")
    assert (
        run("log", "-w", "personal")[1]
        .splitlines()[1]
        .endswith(f"(undo of {head(personal, 'HEAD^')[:7]}, by Test Person)")
    )


def test_in_an_import_s_worktree_w_defaults_to_it(imports: dict[str, Path], run: Run) -> None:
    for name, folder in imports.items():
        assert run("log", cwd=folder)[1].startswith(f"{name}: person/app since origin/main")
        assert run("status", cwd=folder)[1].startswith(f"{name}: ")


# --- status goes on past an import it can't read -------------------------------------------------


@pytest.mark.parametrize("pruned", [False, True])
def test_status_names_an_import_whose_folder_was_deleted(
    project: Path, imports: dict[str, Path], run: Run, pruned: bool
) -> None:
    worktree = repos.find_worktree(imports["personal"])
    assert worktree is not None
    shutil.rmtree(imports["personal"])
    if pruned:  # as another project's `add` of the same repo, or git's gc, does: the clone forgets the worktree
        git(worktree.clone, "worktree", "prune")
        assert not (worktree.clone / "worktrees").exists()
    code, out, _ = run("status")
    lines = out.splitlines()
    assert code == 0
    assert lines[0] == "personal: its folder is gone: run `ai-workspace add <repo>` again to make it"
    assert lines[1].startswith("team-agent: ")
    code, _, err = run("log", "-w", "personal")
    assert code == 1 and "personal isn't a worktree" in err


def test_status_shows_the_others_when_one_import_fails(imports: dict[str, Path], run: Run) -> None:
    git(imports["personal"], "checkout", "-q", "--orphan", "nothing-yet")  # no HEAD commit to show
    code, out, err = run("status")
    assert code == 1
    assert [line for line in out.splitlines() if not line.startswith(" ")] == [
        f"team-agent: {short(imports['team-agent'])} on person/app ({repos.IMPORTS}/team-agent/)"
    ]
    assert err.startswith("ai-workspace: personal: git rev-parse --short HEAD: ")
