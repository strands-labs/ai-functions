"""Observing Claude Code: ``native-hook`` turns the transcript into traces, never failing a session."""

import io
import json
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from test_add import Terminal, project_at
from test_repos import git, push_change, remote_repo

from ai_functions.experimental.workspace import claude_code, cli, repos, sessions

SKILL = "skills/release/SKILL.md"
Hook = Callable[..., str]


def a_remote(folder: Path, plugin: str = "team-agent") -> Path:
    """A workspace repo in ``folder``, its plugin called ``plugin`` (a project loads one plugin of a name)."""
    folder.mkdir()
    return remote_repo(folder, {".claude-plugin/plugin.json": json.dumps({"name": plugin, "version": "0.1.0"})})


def add_import(project: Path, remote: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> repos.Worktree:
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "stdin", Terminal("y\n"))
    assert cli.main(["add", str(remote), *args]) == 0
    name = args[args.index("--name") + 1] if "--name" in args else "team-agent"
    found = repos.find_worktree(project / repos.IMPORTS / name)
    assert found is not None
    return found


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return project_at(tmp_path / "app")


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    return remote_repo(tmp_path)


@pytest.fixture
def worktree(project: Path, remote: Path, monkeypatch: pytest.MonkeyPatch) -> repos.Worktree:
    return add_import(project, remote, monkeypatch)


@pytest.fixture
def hook(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], project: Path, tmp_path: Path) -> Hook:
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)

    def run(event: str, session: str = "s1", transcript: Path | None = None, cwd: Path | None = None) -> str:
        payload = {
            "hook_event_name": event,
            "session_id": session,
            "transcript_path": str(transcript or tmp_path / f"{session}.jsonl"),
            "cwd": str(cwd or project),
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        capsys.readouterr()  # what ``add`` printed
        assert cli.main(["native-hook"]) == 0
        out, err = capsys.readouterr()
        assert err == ""
        return out

    return run


class Transcript:
    """A scripted Claude Code transcript: entries appended as JSON lines."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.count = 0

    def add(self, entry_type: str, content: object, **extra: object) -> str:
        self.count += 1
        uuid = f"u{self.count}"
        message: dict[str, object] = {"role": entry_type, "content": content, **extra.pop("message", {})}  # type: ignore[dict-item]
        entry = {
            "type": entry_type,
            "uuid": uuid,
            "timestamp": f"2026-12-16T10:00:{self.count:02d}Z",
            "version": "2.1.0",
            "message": message,
            **extra,
        }
        with self.path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        return uuid

    def prompt(self, text: str) -> str:
        return self.add("user", text)

    def edit(self, file: Path, ident: str = "call1", message: str = "m1") -> None:
        usage = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 7}
        use = {"type": "tool_use", "id": ident, "name": "Edit", "input": {"file_path": str(file)}}
        self.add("assistant", [use], message={"id": message, "model": "claude-x", "usage": usage})
        self.add("user", [{"type": "tool_result", "tool_use_id": ident, "content": "edited"}])

    def answer(self, text: str, message: str = "m2") -> None:
        usage = {"input_tokens": 1, "output_tokens": 2}
        block = {"type": "text", "text": text}
        self.add("assistant", [block], message={"id": message, "model": "claude-x", "usage": usage})


@pytest.fixture
def transcript(tmp_path: Path) -> Transcript:
    return Transcript(tmp_path / "s1.jsonl")


def changed(trace: sessions.Trace) -> dict[str, Mapping[str, object]]:
    return {str(e.data["path"]): e.data for e in trace.events if e.kind == sessions.CHANGED}


# --- SessionStart --------------------------------------------------------------------------------


def test_session_start_prints_the_line_and_the_context(hook: Hook, worktree: repos.Worktree, project: Path) -> None:
    out = json.loads(hook("SessionStart"))
    head = git(worktree.folder, "rev-parse", "--short", "HEAD").strip()
    assert out["systemMessage"] == f"ai-workspace: observing; team-agent {head} on person/app"
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert f"team-agent in {worktree.folder}" in context and str(project) in context
    assert "Edit the workspace's files only when the person asks" in context and "offer" not in context
    assert "ai-workspace update improve" in context and "/reload-plugins" in context
    assert sessions.open_sessions(worktree.folder)["s1"]["harness"] == "claude-code"


def test_the_start_line_names_what_is_uncommitted_and_new_upstream(
    hook: Hook, worktree: repos.Worktree, remote: Path, tmp_path: Path
) -> None:
    (worktree.folder / SKILL).write_text("mine\n")
    push_change(tmp_path, remote, "INSTRUCTIONS.md", "theirs\n")
    repos.clone_or_fetch(str(remote), "team-agent")
    line = json.loads(hook("SessionStart"))["systemMessage"]
    assert line.endswith("on person/app (1 uncommitted file; 1 new upstream commit)")
    hook("SessionEnd")
    (worktree.folder / "x.md").write_text("x\n")
    push_change(tmp_path, remote, "INSTRUCTIONS.md", "theirs again\n")
    repos.clone_or_fetch(str(remote), "team-agent")
    assert json.loads(hook("SessionStart", "s2"))["systemMessage"].endswith(
        "(2 uncommitted files; 2 new upstream commits)"
    )


def test_a_second_session_in_the_workspace_is_told_of_the_first(hook: Hook, worktree: repos.Worktree) -> None:
    assert "another session" not in json.loads(hook("SessionStart", "s1"))["systemMessage"]
    line = json.loads(hook("SessionStart", "s2"))["systemMessage"]
    assert line.endswith("(another session is open in it: what either changes is committed when one of them ends)")
    hook("SessionEnd", "s1")
    hook("SessionEnd", "s2")
    assert "another session" not in json.loads(hook("SessionStart", "s3"))["systemMessage"]


def test_a_project_set_up_by_an_earlier_add_is_told_to_run_it_again(
    hook: Hook, worktree: repos.Worktree, project: Path
) -> None:
    local = project / ".claude/settings.local.json"
    data = json.loads(local.read_text())
    data["extraKnownMarketplaces"]["team-agent"] = {"source": {"source": "directory", "path": str(worktree.folder)}}
    local.write_text(json.dumps(data))
    line = json.loads(hook("SessionStart"))["systemMessage"]
    assert "under the repo's marketplace name, another copy may load: run `ai-workspace add` again" in line


def test_a_detached_worktree_says_so(hook: Hook, worktree: repos.Worktree) -> None:
    git(worktree.folder, "checkout", "-q", "--detach")
    assert " on a detached HEAD" in json.loads(hook("SessionStart"))["systemMessage"]


def test_a_resumed_session_s_earlier_entries_are_not_its_new_turns(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    transcript.prompt("before the hooks")
    transcript.answer("old")
    hook("SessionStart")
    transcript.prompt("now")
    transcript.answer("new")
    hook("Stop")
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["now"]


# --- Stop: the transcript's new turns ------------------------------------------------------------


def test_a_turn_becomes_a_trace(hook: Hook, worktree: repos.Worktree, transcript: Transcript) -> None:
    hook("SessionStart")
    ident = transcript.prompt("fix the release skill")
    (worktree.folder / SKILL).write_text("Tag it, then push the tag.\n")
    transcript.edit(worktree.folder / SKILL)
    transcript.answer("Fixed.")
    assert hook("Stop") == ""
    [trace] = sessions.read_traces(worktree.folder)
    assert (trace.id, trace.session, trace.harness, trace.task) == (ident, "s1", "claude-code", "fix the release skill")
    assert (trace.status, trace.result) == ("ok", "Fixed.")
    assert trace.version == git(worktree.folder, "rev-parse", "HEAD^{tree}").strip()
    kinds = [(e.kind, e.data.get("name")) for e in trace.events]
    assert kinds == [("model_call", None), ("tool_call", "Edit"), ("model_call", None), (sessions.CHANGED, None)]
    call = trace.events[1].data
    assert call["result"] == "edited" and call["arguments"] == {"file_path": str(worktree.folder / SKILL)}
    assert trace.events[0].data["model"] == "claude-x"
    assert (trace.cost.input_tokens, trace.cost.output_tokens, trace.cost.cache_read_tokens) == (11, 7, 7)
    assert trace.cost.seconds == trace.ended_at - trace.started_at == 3.0
    assert dict(trace.environment) == {"claude_code": "2.1.0"}
    assert changed(trace)[SKILL]["text"] == "Tag it, then push the tag.\n"


def test_each_stop_reads_only_the_new_whole_lines(hook: Hook, worktree: repos.Worktree, transcript: Transcript) -> None:
    hook("SessionStart")
    transcript.prompt("one")
    transcript.answer("1")
    hook("Stop")
    transcript.prompt("two")
    transcript.answer("2", message="m3")
    with transcript.path.open("a") as handle:
        handle.write('{"type": "user", "message": {"content": "still being wri')
    hook("Stop")
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["one", "two"]
    with transcript.path.open("a") as handle:
        handle.write('tten"}, "uuid": "u-late"}\nnot json\n[1]\n')
    transcript.answer("3", message="m4")
    hook("Stop")
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["one", "two", "still being written"]


def test_a_failed_hook_is_caught_up_by_the_next(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook("SessionStart")
    transcript.prompt("one")
    (worktree.folder / SKILL).write_text("by turn one\n")
    transcript.edit(worktree.folder / SKILL)
    real = sessions.record_turn

    def broken(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(sessions, "record_turn", broken)
    assert hook("Stop") == ""
    monkeypatch.setattr(sessions, "record_turn", real)
    transcript.prompt("two")
    transcript.answer("done", message="m9")
    hook("Stop")
    first, second = sessions.read_traces(worktree.folder)
    assert (first.task, second.task) == ("one", "two")
    assert changed(first) == {} and list(changed(second)) == [SKILL]


def test_a_missed_session_start_is_caught_up_from_head(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    transcript.prompt("first")
    (worktree.folder / SKILL).write_text("edited\n")
    transcript.edit(worktree.folder / SKILL)
    hook("Stop")
    [trace] = sessions.read_traces(worktree.folder)
    assert trace.task == "first" and SKILL in changed(trace)
    assert sessions.open_sessions(worktree.folder)["s1"]["harness"] == "claude-code"


def test_entries_before_the_first_prompt_are_no_turn(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    hook("SessionStart")
    transcript.add("system", "bookkeeping")
    result = {"type": "tool_result", "tool_use_id": "earlier", "content": [{"type": "text", "text": "ok"}]}
    transcript.add("user", [result])
    transcript.answer("the rest")
    hook("Stop")
    assert sessions.read_traces(worktree.folder) == []


def test_an_answer_written_after_stop_goes_to_its_turn(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    """Claude Code runs ``Stop`` before the turn's last message is in the transcript (seen with 2.1.348)."""
    hook("SessionStart")
    ident = transcript.prompt("fix the release skill")
    (worktree.folder / SKILL).write_text("Tag it, then push the tag.\n")
    transcript.edit(worktree.folder / SKILL)
    hook("Stop")  # the answer isn't written yet
    transcript.answer("Fixed.")
    transcript.prompt("thanks")
    transcript.answer("You're welcome.", message="m3")
    hook("Stop")
    first, second = sessions.read_traces(worktree.folder)
    assert (first.id, first.task, first.result, second.task) == (ident, "fix the release skill", "Fixed.", "thanks")
    kinds = [e.kind for e in first.events]
    assert kinds == ["model_call", "tool_call", "model_call", sessions.CHANGED]
    assert first.version == git(worktree.folder, "rev-parse", "HEAD^{tree}").strip()
    assert (first.cost.input_tokens, first.cost.output_tokens) == (11, 7)
    assert first.cost.seconds == first.ended_at - first.started_at == 3.0
    assert SKILL in changed(first) and changed(second) == {}


def test_a_message_split_by_stop_is_one_model_call(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    """Claude Code writes each block of a message as an entry of its own: Stop can come between them."""
    hook("SessionStart")
    transcript.prompt("think, then answer")
    usage = {"input_tokens": 100, "output_tokens": 50}
    transcript.add("assistant", [{"type": "thinking", "thinking": "hmm"}], message={"id": "mY", "usage": usage})
    hook("Stop")
    transcript.add("assistant", [{"type": "text", "text": "Done."}], message={"id": "mY", "usage": usage})
    transcript.prompt("next")
    transcript.answer("ok", message="mZ")
    hook("Stop")
    first, _ = sessions.read_traces(worktree.folder)
    assert [e.data["message"] for e in first.events] == ["mY"] and first.result == "Done."
    assert (first.cost.input_tokens, first.cost.output_tokens) == (100, 50)


def test_a_hook_that_kept_its_turns_but_not_its_offset_is_caught_up(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook("SessionStart")
    transcript.prompt("A")
    transcript.edit(worktree.folder / SKILL)
    hook("Stop")
    transcript.answer("answer A", message="mA")
    transcript.prompt("B")
    transcript.answer("answer B", message="mB")
    real = claude_code._write_own

    def killed(*args: object) -> None:
        raise OSError("killed")

    monkeypatch.setattr(claude_code, "_write_own", killed)
    assert hook("Stop") == ""
    monkeypatch.setattr(claude_code, "_write_own", real)
    hook("Stop")
    assert [(t.task, t.result) for t in sessions.read_traces(worktree.folder)] == [("A", "answer A"), ("B", "answer B")]
    assert [e.kind for e in sessions.read_traces(worktree.folder)[0].events] == [
        "model_call",
        "tool_call",
        "model_call",
    ]


def test_what_changes_while_a_turn_has_nothing_written_yet_is_that_turn_s(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    hook("SessionStart")
    transcript.prompt("A")
    transcript.edit(worktree.folder / SKILL)
    hook("Stop")
    transcript.answer("answer A", message="mA")
    transcript.prompt("B")
    (worktree.folder / "notes.md").write_text("the person's, during B\n")
    hook("Stop")  # B has nothing written yet
    transcript.answer("answer B", message="mB")
    hook("Stop")
    a, b = sessions.read_traces(worktree.folder)
    assert (a.result, changed(a), b.result) == ("answer A", {}, "answer B") and "notes.md" in changed(b)


def test_a_text_answer_written_after_stop_stays_with_its_prompt(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    hook("SessionStart")
    transcript.prompt("one")
    transcript.answer("1", message="m1")
    hook("Stop")
    transcript.prompt("two")
    hook("Stop")  # only the prompt is written: it waits for the next hook
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["one"]
    transcript.answer("2")
    hook("Stop")
    assert [(t.task, t.result) for t in sessions.read_traces(worktree.folder)] == [("one", "1"), ("two", "2")]


def test_a_turn_with_no_events_is_dropped(hook: Hook, worktree: repos.Worktree, transcript: Transcript) -> None:
    hook("SessionStart")
    transcript.prompt("one")
    transcript.answer("1", message="m1")
    hook("Stop")
    transcript.prompt("<command-name>/reload-plugins</command-name>")
    transcript.add("user", "<local-command-stdout>Reloaded</local-command-stdout>")
    transcript.prompt("two")
    transcript.answer("2")
    hook("Stop")
    transcript.prompt("<command-name>/reload-plugins</command-name>")
    hook("SessionEnd")
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["one", "two"]


def test_statuses_and_what_is_not_a_prompt(hook: Hook, worktree: repos.Worktree, transcript: Transcript) -> None:
    hook("SessionStart")
    transcript.prompt("long job")
    transcript.answer("Starting.", message="m1")
    transcript.add("user", [{"type": "text", "text": "[Request interrupted by user]"}])
    transcript.prompt("again")
    transcript.answer("Starting again.", message="m3")
    transcript.add("user", "[Request interrupted by user for tool use]")
    transcript.prompt("once more")
    transcript.add("assistant", [{"type": "text", "text": "API Error"}], isApiErrorMessage=True, message={"id": "e"})
    transcript.add("user", "expanded command text", isMeta=True)
    transcript.add("user", "a subagent's prompt", isSidechain=True)
    transcript.add("user", [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}])
    use = {"type": "tool_use", "id": "c", "name": "Read", "input": {"file_path": "x"}}
    transcript.add("assistant", [use], message={"id": "r"})
    transcript.add("user", [{"type": "tool_result", "tool_use_id": "c", "content": "nope", "is_error": True}])
    hook("Stop")
    traces = sessions.read_traces(worktree.folder)
    assert [(t.task, t.status) for t in traces] == [
        ("long job", "cancelled"),
        ("again", "cancelled"),
        ("once more", "error"),
        ("part one\npart two", "ok"),
    ]
    assert traces[3].events[1].data["error"] == "nope"


def test_a_long_tool_result_is_cut(hook: Hook, worktree: repos.Worktree, transcript: Transcript) -> None:
    hook("SessionStart")
    transcript.prompt("read it")
    transcript.add("assistant", [{"type": "tool_use", "id": "c", "name": "Read", "input": {}}], message={"id": "r"})
    transcript.add("user", [{"type": "tool_result", "tool_use_id": "c", "content": "x" * 5000}])
    hook("Stop")
    assert sessions.read_traces(worktree.folder)[0].events[1].data["result"] == "x" * claude_code.RESULT_LIMIT


def test_a_rewritten_transcript_is_read_from_its_start(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    hook("SessionStart")
    transcript.prompt("one")
    transcript.answer("a long answer, so that the transcript is longer than what replaces it")
    hook("Stop")
    transcript.path.write_text("")
    transcript.prompt("two")
    transcript.answer("2", message="m3")
    hook("Stop")
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["one", "two"]


def test_session_end_records_the_last_turns_and_the_end(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    hook("SessionStart")
    transcript.prompt("last")
    transcript.answer("done")
    assert hook("SessionEnd") == ""
    assert [t.task for t in sessions.read_traces(worktree.folder)] == ["last"]
    assert sessions.open_sessions(worktree.folder) == {}


# --- which imports, and never failing ------------------------------------------------------------


def test_disabled_it_does_nothing(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AI_WORKSPACE_DISABLE", "1")
    assert hook("SessionStart") == ""
    transcript.prompt("unobserved")
    hook("Stop")
    assert sessions.read_traces(worktree.folder) == [] and sessions.open_sessions(worktree.folder) == {}
    monkeypatch.setenv("AI_WORKSPACE_DISABLE", "0")
    assert hook("SessionStart") != ""


def test_every_import_set_up_for_claude_code_is_observed(
    hook: Hook, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transcript: Transcript
) -> None:
    one = add_import(project, a_remote(tmp_path / "a"), monkeypatch)
    two = add_import(project, a_remote(tmp_path / "b", "personal"), monkeypatch, "--name", "personal")
    other = add_import(project, a_remote(tmp_path / "c", "other"), monkeypatch, "--name", "other")
    (other.state / repos.HARNESSES_FILE).write_text("plain\n")
    out = json.loads(hook("SessionStart"))
    assert out["systemMessage"].count("ai-workspace: observing;") == 2 and " personal " in out["systemMessage"]
    assert f"personal in {two.folder}" in out["hookSpecificOutput"]["additionalContext"]
    transcript.prompt("change both")
    transcript.answer("Changed both.")
    (one.folder / SKILL).write_text("one\n")
    (two.folder / SKILL).write_text("two\n")
    hook("Stop")
    for found in (one, two):
        assert list(changed(sessions.read_traces(found.folder)[0])) == [SKILL]
    assert sessions.read_traces(other.folder) == []


def test_one_import_failing_leaves_the_others_observed(
    hook: Hook, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_import(project, a_remote(tmp_path / "a"), monkeypatch)
    two = add_import(project, a_remote(tmp_path / "b", "personal"), monkeypatch, "--name", "personal")
    real = claude_code.observe

    def observe(worktree: Path, name: str, *args: object) -> str | None:
        if name == "team-agent":
            raise OSError("broken")
        return real(worktree, name, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(claude_code, "observe", observe)
    out = json.loads(hook("SessionStart"))
    assert out["systemMessage"].startswith("ai-workspace: observing; personal ")
    assert "team-agent in" in out["hookSpecificOutput"]["additionalContext"]
    assert "s1" in sessions.open_sessions(two.folder)


def test_from_inside_an_import_the_project_is_found(hook: Hook, worktree: repos.Worktree) -> None:
    assert hook("SessionStart", cwd=worktree.folder / "skills") != ""


def test_the_project_dir_claude_code_gives_is_preferred(
    hook: Hook, worktree: repos.Worktree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, project: Path
) -> None:
    (tmp_path / "elsewhere").mkdir()
    assert hook("SessionStart", cwd=tmp_path / "elsewhere") == ""
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    assert hook("SessionStart", "s2", cwd=tmp_path / "elsewhere") != ""


def test_a_project_without_imports_prints_nothing(hook: Hook, project: Path) -> None:
    assert hook("SessionStart") == ""


def test_input_it_cannot_use_does_nothing(hook: Hook, worktree: repos.Worktree, monkeypatch, capsys) -> None:
    capsys.readouterr()
    for text in ('{"hook_event_name": "Other", "session_id": "s1"}', '{"hook_event_name": "Stop"}', "[1]"):
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        assert cli.main(["native-hook"]) == 0
    assert capsys.readouterr() == ("", "")
    assert hook("Stop", session="../bad") == ""
    assert sessions.open_sessions(worktree.folder) == {}


def test_whatever_goes_wrong_the_hook_exits_zero_silently(
    hook: Hook, worktree: repos.Worktree, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(claude_code, "native_hook", broken)
    assert hook("SessionStart") == ""


def test_the_installed_hook_prints_the_start_json(worktree: repos.Worktree, project: Path, tmp_path: Path) -> None:
    import shlex
    import subprocess

    program, *rest = shlex.split(claude_code.hook_command())
    payload = {"hook_event_name": "SessionStart", "session_id": "s9", "cwd": str(project)}
    env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
    done = subprocess.run(
        [program if Path(program).is_absolute() else str(Path(sys.executable).parent / program), *rest],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert done.returncode == 0 and done.stderr == ""
    assert json.loads(done.stdout)["systemMessage"].startswith("ai-workspace: observing; team-agent ")


# --- running -------------------------------------------------------------------------------------


def test_running_is_a_started_session_with_no_end_whose_claude_is_alive(
    hook: Hook, worktree: repos.Worktree, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = claude_code.HARNESS
    assert not harness.running(worktree.folder)
    monkeypatch.setattr(os, "getppid", os.getpid)
    hook("SessionStart")
    assert harness.running(worktree.folder)
    own = json.loads((sessions.session_folder(worktree.state, "s1") / claude_code.OWN).read_text())
    assert own["pid"] == os.getpid()
    hook("SessionEnd")
    assert not harness.running(worktree.folder)


def test_a_session_whose_claude_is_gone_is_not_running(
    hook: Hook, worktree: repos.Worktree, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    monkeypatch.setattr(os, "getppid", lambda: gone.pid)
    hook("SessionStart")
    assert not claude_code.HARNESS.running(worktree.folder)
    monkeypatch.setattr(os, "getppid", lambda: 0)
    hook("SessionStart", "s2")
    assert not claude_code.HARNESS.running(worktree.folder)


def test_another_harness_s_session_is_not_claude_code_running(worktree: repos.Worktree) -> None:
    sessions.start_session(worktree.folder, "x", harness="other", environment={})
    folder = sessions.session_folder(worktree.state, "x")
    (folder / claude_code.OWN).write_text(json.dumps({"pid": os.getpid()}))
    assert not claude_code.HARNESS.running(worktree.folder)
    (folder / claude_code.OWN).write_text("not json")
    sessions.start_session(worktree.folder, "y", harness="claude-code", environment={})
    assert not claude_code.HARNESS.running(worktree.folder)


def test_the_offset_is_kept_per_transcript_after_the_turns(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    hook("SessionStart")
    transcript.prompt("one")
    transcript.answer("1", message="m1")
    second = transcript.path.stat().st_size
    transcript.prompt("two")
    transcript.answer("2")
    with transcript.path.open("a") as handle:
        handle.write('{"partial')
    hook("Stop")

    def cursors() -> object:
        return json.loads((sessions.session_folder(worktree.state, "s1") / claude_code.OWN).read_text())["cursors"]

    assert cursors() == {str(transcript.path): second}  # the last turn is read again at the next hook
    hook("SessionEnd")
    assert cursors() == {str(transcript.path): transcript.path.stat().st_size - len('{"partial')}


def test_a_message_written_as_several_entries_is_one_model_call(
    hook: Hook, worktree: repos.Worktree, transcript: Transcript
) -> None:
    hook("SessionStart")
    transcript.prompt("go")
    usage = {"input_tokens": 10, "output_tokens": 5}
    transcript.add("assistant", [{"type": "text", "text": "Looking."}], message={"id": "m", "usage": usage})
    use = {"type": "tool_use", "id": "c", "name": "Read", "input": {}}
    transcript.add("assistant", [use], message={"id": "m", "usage": usage})
    hook("Stop")
    [trace] = sessions.read_traces(worktree.folder)
    assert [e.kind for e in trace.events] == ["model_call", "tool_call"]
    assert (trace.cost.input_tokens, trace.cost.output_tokens) == (10, 5) and trace.result == "Looking."
