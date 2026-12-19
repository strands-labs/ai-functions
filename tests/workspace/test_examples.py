"""The guide (``docs/workspace.md``): its walk-through with the example works."""

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_add import Terminal, project_at
from test_observing import Hook, Transcript, hook, transcript  # noqa: F401 - the fixtures
from test_repos import git

from ai_functions.experimental.workspace import cli, repos, sessions

ROOT = Path(__file__).resolve().parent.parent.parent
EXAMPLE = ROOT / "examples/workspace/release-agent"
README = (ROOT / "docs/workspace.md").read_text()
SKILL = "skills/release/SKILL.md"
SCRIPT = "scripts/release.sh"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return project_at(tmp_path / "my-project")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """The example made a repo of its own, as the guide's step 1 does."""
    folder = tmp_path / "release-agent"
    shutil.copytree(EXAMPLE, folder)
    git(folder, "init", "-q", "-b", "main")
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", "the release agent")
    return folder


def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cwd: Path, *args: str) -> str:
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, "stdin", Terminal("y\n"))
    capsys.readouterr()
    code = cli.main(list(args))
    out, err = capsys.readouterr()
    assert code == 0, err
    return out


def test_the_walk_through_with_the_example(
    workspace: Path,
    project: Path,
    hook: Hook,  # noqa: F811
    transcript: Transcript,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 2. add it to a project
    out = run(monkeypatch, capsys, project, "add", str(workspace))
    folder = project / repos.IMPORTS / "release-agent"
    assert out.startswith(f"{repos.IMPORTS}/release-agent/: a worktree of {workspace}, on person/my-project")
    assert "add marketplace.json listing the plugin itself" in out
    written = ".gitignore, CLAUDE.md, .claude/settings.json, .ai-workspace/imports/.claude-plugin/marketplace.json"
    assert f"written: {written}, .claude/settings.local.json" in out
    assert (project / "CLAUDE.md").read_text() == f"@{repos.IMPORTS}/release-agent/INSTRUCTIONS.md\n"
    assert git(project, "log", "--format=%s") == "start\n" and git(project, "diff", "--cached", "--name-only") == ""
    config = repos.parse_config((folder / "ai-workspace.yaml").read_text())
    assert config.is_frozen(SCRIPT) and not config.is_frozen(SKILL) and list(config.updates) == ["improve"]

    # 3. a session fixes the skill, and edits the frozen script too
    assert json.loads(hook("SessionStart"))["systemMessage"].startswith("ai-workspace: observing; release-agent ")
    transcript.prompt("cut release 1.2.0; and push the tag after tagging, remember that")
    (folder / SKILL).write_text((folder / SKILL).read_text() + "4. Push the tag: `git push origin vX.Y.Z`.\n")
    transcript.edit(folder / SKILL, ident="c1", message="m1")
    (folder / SCRIPT).write_text((folder / SCRIPT).read_text() + 'git push origin "v$version"\n')
    transcript.edit(folder / SCRIPT, ident="c2", message="m2")
    transcript.answer("noted in the release skill", message="m3")
    assert hook("Stop") == "" and hook("SessionEnd") == ""
    assert git(folder, "show", "--name-only", "--format=%s", "HEAD").split("\n")[:3] == [
        "update release skill",
        "",
        SKILL,
    ]
    assert git(folder, "status", "--porcelain") == f" M {SCRIPT}\n"

    # 4. see what happened, and undo it
    out = run(monkeypatch, capsys, project, "status")
    assert f"  left uncommitted by a session: {SCRIPT} (frozen)" in out.splitlines()
    session = git(folder, "rev-parse", "--short", "HEAD").strip()
    out = run(monkeypatch, capsys, project, "log")
    assert out.splitlines()[1] == f"  {session} update release skill (session s1, claude-code)"
    assert "(ai-workspace add, by Test Person)" in out.splitlines()[2]
    out = run(monkeypatch, capsys, project, "undo")
    assert out.startswith(f"release-agent: reverted {session} (update release skill) with ")
    assert (folder / SKILL).read_text() == (EXAMPLE / SKILL).read_text()
    assert sessions.commits(folder)[git(folder, "rev-parse", "HEAD").strip()]["by"] == "undo"


def test_the_example_script_is_what_its_skill_says() -> None:
    assert f"`{SCRIPT} X.Y.Z`" in (EXAMPLE / SKILL).read_text()
    assert subprocess.run(["sh", "-n", str(EXAMPLE / SCRIPT)], check=False).returncode == 0
    assert json.loads((EXAMPLE / ".claude-plugin/plugin.json").read_text())["name"] == "release-agent"
    assert not (EXAMPLE / ".claude-plugin/marketplace.json").exists()  # the guide: `add` commits it


def _steps(text: str) -> str:
    """The five numbered steps of a document's "The idea" section."""
    section = text.split("## The idea", 1)[1]
    found = re.search(r"^1\. .*?^5\. .*?(?=\n\n)", section, re.MULTILINE | re.DOTALL)
    assert found is not None
    return found.group(0)


def test_the_guide_has_the_five_steps() -> None:
    assert [line[:2] for line in _steps(README).splitlines() if not line.startswith(" ")] == [
        "1.",
        "2.",
        "3.",
        "4.",
        "5.",
    ]


def test_every_command_in_the_readme_is_one_the_cli_takes() -> None:
    blocks = re.findall(r"^```sh\n(.*?)^```", README, re.MULTILINE | re.DOTALL)
    lines = [line.split("#", 1)[0].strip() for block in blocks for line in block.splitlines()]
    commands = [shlex.split(line)[1:] for line in lines if line.startswith("ai-workspace ")]
    assert {argv[0] for argv in commands} >= {"add", "status", "log", "undo", "update"}
    for argv in commands:
        if argv != ["--help"]:
            cli._parser().parse_args(argv)  # exits (SystemExit) on one it doesn't take
    for path in re.findall(r"`(examples/[^`]+|skills/[^`]+|scripts/[^`]+|INSTRUCTIONS\.md)`", README):
        assert (ROOT / path).exists() or (EXAMPLE / path).exists(), path
