from ai_functions.experimental.workspace.cli import main


def test_help_exits_zero() -> None:
    assert main(["--help"]) == 0


def test_no_command_is_a_usage_error() -> None:
    assert main([]) == 2


def _hook_argv() -> list[str]:
    """The hook command the Claude Code harness writes, as arguments to ``main``."""
    import shlex
    from pathlib import Path

    from ai_functions.experimental.workspace.claude_code import hook_command

    program, *rest = shlex.split(hook_command())
    assert Path(program).name == "ai-workspace"
    return rest


def test_native_hook_exits_zero_and_prints_nothing(monkeypatch, capsys) -> None:
    import io

    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO('{"hook_event_name": "Stop", "session_id": "s"}'))
    assert main(_hook_argv()) == 0
    assert capsys.readouterr() == ("", "")


def test_native_hook_ignores_unknown_arguments_and_bad_input(monkeypatch, capsys) -> None:
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert main([*_hook_argv(), "--whatever", "x"]) == 0
    assert capsys.readouterr() == ("", "")


def test_native_hook_exits_zero_when_reading_its_input_fails(monkeypatch) -> None:
    class Broken:
        def read(self) -> str:
            raise OSError("closed")

    monkeypatch.setattr("sys.stdin", Broken())
    assert main(_hook_argv()) == 0


def test_installed_hook_command_exits_zero() -> None:
    import shlex
    import subprocess
    import sys
    from pathlib import Path

    from ai_functions.experimental.workspace.claude_code import hook_command

    program, *rest = shlex.split(hook_command())
    script = Path(program) if Path(program).is_absolute() else Path(sys.executable).parent / program
    assert script.exists()
    for stdin in ('{"hook_event_name": "SessionEnd"}', ""):
        done = subprocess.run([str(script), *rest, "--x"], input=stdin, capture_output=True, text=True, check=False)
        assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


def test_the_hook_command_is_the_running_ai_workspace_by_its_full_path(monkeypatch, tmp_path) -> None:
    import shutil

    from ai_functions.experimental.workspace import claude_code

    script = tmp_path / "bin with space/ai-workspace"
    script.parent.mkdir()
    script.write_text("#!/bin/sh\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["bin with space/ai-workspace", "add", "x"])  # as invoked, relative
    assert claude_code.hook_command() == f"'{tmp_path}/bin with space/ai-workspace' native-hook"
    monkeypatch.setattr("sys.argv", ["/usr/bin/python3", "-m", "pytest"])  # not run as the command: the one on PATH
    monkeypatch.setattr(shutil, "which", lambda name: "/opt/tools/ai-workspace" if name == "ai-workspace" else None)
    assert claude_code.hook_command() == "/opt/tools/ai-workspace native-hook"
    monkeypatch.setattr(shutil, "which", lambda name: None)  # nowhere to be found: the bare name
    assert claude_code.hook_command() == "ai-workspace native-hook"
