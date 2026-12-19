import json
import subprocess
from pathlib import Path

import pytest
from test_add import Terminal

from ai_functions.experimental.workspace import cli


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, check=True).stdout


def test_new_makes_an_empty_workspace_as_one_commit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "my-skills"
    assert cli.main(["new", str(folder)]) == 0
    tracked = set(git(folder, "ls-files").split())
    assert tracked == {
        ".claude-plugin/plugin.json",
        ".claude-plugin/marketplace.json",
        "INSTRUCTIONS.md",
        "skills/README.md",
        "ai-workspace.yaml",
    }
    assert json.loads((folder / ".claude-plugin/plugin.json").read_text())["name"] == "my-skills"
    listing = json.loads((folder / ".claude-plugin/marketplace.json").read_text())
    assert listing["plugins"] == [{"name": "my-skills", "source": "./"}]
    assert git(folder, "rev-list", "--count", "HEAD").strip() == "1" and git(folder, "status", "--porcelain") == ""
    assert git(folder, "branch", "--show-current").strip() == "main"
    assert "harness: claude-code" in (folder / "ai-workspace.yaml").read_text()
    assert f"ai-workspace add {folder}" in capsys.readouterr().out


def test_new_takes_a_name(tmp_path: Path) -> None:
    assert cli.main(["new", str(tmp_path / "Folder"), "--name", "team-agent"]) == 0
    assert json.loads((tmp_path / "Folder/.claude-plugin/plugin.json").read_text())["name"] == "team-agent"


@pytest.mark.parametrize("name", ["My Skills", "-x", "a_b"])
def test_new_refuses_a_name_a_plugin_can_t_have(tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str) -> None:
    assert cli.main(["new", str(tmp_path / "w"), f"--name={name}"]) == 1
    assert "can't name a workspace" in capsys.readouterr().err and not (tmp_path / "w").exists()


def test_new_refuses_a_folder_with_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "w").mkdir()
    (tmp_path / "w/notes.md").write_text("mine\n")
    assert cli.main(["new", str(tmp_path / "w")]) == 1
    assert "not an empty folder" in capsys.readouterr().err
    assert sorted(p.name for p in (tmp_path / "w").iterdir()) == ["notes.md"]


def test_new_accepts_an_empty_folder(tmp_path: Path) -> None:
    (tmp_path / "w").mkdir()
    assert cli.main(["new", str(tmp_path / "w")]) == 0


def test_new_refuses_a_folder_inside_a_git_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    git(tmp_path, "init", "-q")
    assert cli.main(["new", str(tmp_path / "sub/w")]) == 1
    assert "a workspace is a repo of its own" in capsys.readouterr().err and not (tmp_path / "sub").exists()


def test_a_new_workspace_can_be_added_to_a_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, project = tmp_path / "ws/my-skills", tmp_path / "app"
    assert cli.main(["new", str(workspace)]) == 0
    project.mkdir()
    git(project, "init", "-q", "-b", "main")
    git(project, "commit", "-q", "--allow-empty", "-m", "init")
    monkeypatch.chdir(project)
    monkeypatch.setattr("sys.stdin", Terminal("y\n"))
    assert cli.main(["add", str(workspace)]) == 0
    assert (project / ".ai-workspace/imports/my-skills/INSTRUCTIONS.md").is_file()
    assert "@.ai-workspace/imports/my-skills/INSTRUCTIONS.md" in (project / "CLAUDE.md").read_text()


def test_new_with_an_unknown_harness_makes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["new", str(tmp_path / "w"), "--harness", "nope"]) == 1
    assert "no harness 'nope'" in capsys.readouterr().err and not (tmp_path / "w").exists()
