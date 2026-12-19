"""Sessions and their traces: ``start_session``, ``record_turn``, ``end_session`` and what the core adds."""

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
from test_repos import git, remote_repo, worktree_in

from ai_functions.experimental.workspace import Cost, Event, Trace, end_session, record_turn, sessions, start_session
from ai_functions.experimental.workspace.repos import WorkspaceError

SKILL = "skills/release/SKILL.md"


@pytest.fixture
def worktree(tmp_path: Path) -> Path:
    return worktree_in(tmp_path, remote_repo(tmp_path), "app").folder


def trace(ident: str, *calls: object, session: str = "s1", task: str = "do it") -> Trace:
    """A turn of ``session``, with a tool call for each of ``calls`` (its arguments)."""
    events = tuple(Event("tool_call", 1.0, MappingProxyType({"name": "T", "arguments": c})) for c in calls)
    return Trace(
        id=ident,
        session=session,
        harness="scripted",
        version="",
        task=task,
        status="ok",
        result="done",
        events=events,
        cost=Cost(input_tokens=3, output_tokens=4, seconds=1.5),
        environment=MappingProxyType({"scripted": "1"}),
        started_at=10.0,
        ended_at=11.5,
    )


def changed(found: Trace) -> dict[str, Mapping[str, object]]:
    return {str(e.data["path"]): e.data for e in found.events if e.kind == sessions.CHANGED}


def tree(worktree: Path) -> str:
    return git(worktree, "rev-parse", "HEAD^{tree}").strip()


def test_a_turn_s_changes_are_events_with_hashes_and_text(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    before = sessions.files_now(worktree)[SKILL]
    (worktree / SKILL).write_text("Tag it, then push the tag.\n")
    record_turn(worktree, "s1", trace("t1", [str(worktree / SKILL)]))
    [kept] = sessions.read_traces(worktree)
    assert kept.version == tree(worktree)
    assert changed(kept) == {
        SKILL: {
            "path": SKILL,
            "before": before,
            "after": sessions.files_now(worktree)[SKILL],
            "text": "Tag it, then push the tag.\n",
        }
    }


def test_each_turn_has_only_the_changes_since_the_last(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    (worktree / SKILL).write_text("one\n")
    record_turn(worktree, "s1", trace("t1", True))
    record_turn(worktree, "s1", trace("t2", True))
    (worktree / "INSTRUCTIONS.md").unlink()
    record_turn(worktree, "s1", trace("t3", True))
    first, second, third = sessions.read_traces(worktree)
    assert list(changed(first)) == [SKILL] and changed(second) == {}
    gone = changed(third)["INSTRUCTIONS.md"]
    assert gone["after"] is None and gone["text"] is None and gone["before"] is not None


def test_a_trace_kept_already_is_skipped(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    record_turn(worktree, "s1", trace("t1"))
    (worktree / SKILL).write_text("later\n")
    record_turn(worktree, "s1", trace("t1"))
    assert [t.id for t in sessions.read_traces(worktree)] == ["t1"]
    record_turn(worktree, "s1", trace("t1"), trace("t2", True))
    assert [t.id for t in sessions.read_traces(worktree)] == ["t1", "t2"]
    assert list(changed(sessions.read_traces(worktree)[1])) == [SKILL]


def test_a_kept_trace_given_again_with_more_is_replaced_keeping_what_the_core_added(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    started = tree(worktree)
    (worktree / SKILL).write_text("by the first turn\n")
    record_turn(worktree, "s1", trace("t1", [SKILL]))
    record_turn(worktree, "s2", trace("other", session="s2"))
    (worktree / SKILL).write_text("committed\n")
    git(worktree, "commit", "-qam", "update release skill")
    (worktree / "notes.md").write_text("after the turn's calls\n")
    record_turn(worktree, "s1", replace(trace("t1", [SKILL]), result="the answer"), trace("t2"))
    first, second = sessions.read_traces(worktree, "s1")
    assert (first.id, first.result, first.version, second.id) == ("t1", "the answer", started, "t2")
    assert [t.id for t in sessions.read_traces(worktree, "s2")] == ["other"]
    assert [e.kind for e in first.events] == ["tool_call", sessions.CHANGED]
    assert changed(first)[SKILL]["after"] is not None and list(changed(second)) == ["notes.md", SKILL]
    record_turn(worktree, "s1", replace(trace("t2"), result="more"))  # the last given gets what changed since
    assert [t.result for t in sessions.read_traces(worktree, "s1")] == ["the answer", "more"]


def test_turns_caught_up_together_have_their_changes_on_the_last_judged_by_all_their_calls(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    (worktree / SKILL).write_text("by the first turn\n")
    record_turn(worktree, "s1", trace("t1", [SKILL]), trace("t2"))
    first, second = sessions.read_traces(worktree)
    assert changed(first) == {} and list(changed(second)) == [SKILL]
    assert first.version == second.version == tree(worktree)


def test_the_version_is_the_tree_at_head_when_the_turn_started(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    started = tree(worktree)
    (worktree / SKILL).write_text("committed\n")
    git(worktree, "commit", "-qam", "update release skill")
    record_turn(worktree, "s1", trace("t1", True))
    record_turn(worktree, "s1", trace("t2"))
    first, second = sessions.read_traces(worktree)
    assert first.version == started and second.version == tree(worktree) != started


def test_a_session_whose_start_was_missed_starts_from_head(worktree: Path) -> None:
    (worktree / SKILL).write_text("edited before the first hook ran\n")
    (worktree / "new.md").write_text("made by the agent\n")
    record_turn(worktree, "s1", trace("t1", ["new.md"]))
    found = changed(sessions.read_traces(worktree)[0])
    assert found[SKILL]["after"] is not None and found["new.md"]["before"] is None
    start = sessions.open_sessions(worktree)["s1"]
    assert start["harness"] == "scripted" and start["environment"] == {"scripted": "1"}
    assert start["started_at"] == 10.0


def test_a_large_or_binary_file_has_no_text(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    (worktree / "big.md").write_text("x" * (sessions.TEXT_LIMIT + 1))
    (worktree / "edge.md").write_text("y" * sessions.TEXT_LIMIT)
    (worktree / "blob.bin").write_bytes(b"\xff\xfe\x00")
    record_turn(worktree, "s1", trace("t1", True))
    found = changed(sessions.read_traces(worktree)[0])
    assert found["big.md"]["text"] is None and found["blob.bin"]["text"] is None
    assert found["edge.md"]["text"] == "y" * sessions.TEXT_LIMIT and found["big.md"]["after"] is not None


def test_ignored_files_and_links_are_not_the_worktree_s(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    (worktree / ".gitignore").write_text("cache/\n")
    (worktree / "cache").mkdir()
    (worktree / "cache/x").write_text("ignored\n")
    (worktree / "link.md").symlink_to("INSTRUCTIONS.md")
    record_turn(worktree, "s1", trace("t1", True))
    assert list(changed(sessions.read_traces(worktree)[0])) == [".gitignore"]


def test_starting_again_keeps_a_running_session_s_files(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    (worktree / SKILL).write_text("in the session\n")
    start_session(worktree, "s1", harness="scripted", environment={})  # e.g. after a compaction
    record_turn(worktree, "s1", trace("t1", True))
    assert list(changed(sessions.read_traces(worktree)[0])) == [SKILL]


def test_an_ended_session_resumed_starts_from_the_files_as_they_are(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={"first": True})
    end_session(worktree, "s1")
    assert sessions.open_sessions(worktree) == {}
    (worktree / SKILL).write_text("between the sessions\n")
    start_session(worktree, "s1", harness="scripted", environment={})
    assert sessions.open_sessions(worktree)["s1"]["environment"] == {"first": True}
    record_turn(worktree, "s1", trace("t1", True))
    assert changed(sessions.read_traces(worktree)[0]) == {}


def test_two_sessions_in_one_worktree_each_see_the_other_s_change(worktree: Path) -> None:
    start_session(worktree, "a", harness="scripted", environment={})
    start_session(worktree, "b", harness="scripted", environment={})
    (worktree / SKILL).write_text("by a\n")
    record_turn(worktree, "a", trace("a1", [SKILL], session="a"))
    record_turn(worktree, "b", trace("b1", session="b"))
    assert [t.session for t in sessions.read_traces(worktree, "b")] == ["b"]
    assert list(changed(sessions.read_traces(worktree, "a")[0])) == [SKILL]
    assert list(changed(sessions.read_traces(worktree, "b")[0])) == [SKILL]
    assert sorted(sessions.open_sessions(worktree)) == ["a", "b"]


def test_traces_read_back_as_kept_and_a_cut_line_is_skipped(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    record_turn(worktree, "s1", trace("t1", ["a.md"]))
    folder = sessions.session_folder(worktree_state(worktree), "s1")
    with (folder / sessions.TRACES).open("a") as handle:
        handle.write('{"id": "cut sh')
    [kept] = sessions.read_traces(worktree)
    assert kept.id == "t1" and kept.session == "s1" and kept.version == tree(worktree)
    assert (kept.task, kept.status, kept.result, kept.harness) == ("do it", "ok", "done", "scripted")
    assert kept.cost == Cost(input_tokens=3, output_tokens=4, seconds=1.5)
    assert dict(kept.environment) == {"scripted": "1"} and (kept.started_at, kept.ended_at) == (10.0, 11.5)
    assert [dict(e.data) for e in kept.events] == [{"name": "T", "arguments": ["a.md"]}]
    assert json.loads((folder / sessions.TRACES).read_text().splitlines()[0])["id"] == "t1"


def test_each_session_s_traces_are_in_its_folder(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    record_turn(worktree, "s1", trace("t1"))
    record_turn(worktree, "s2", replace(trace("t2", session="s2"), started_at=5.0))
    assert [t.id for t in sessions.read_traces(worktree)] == ["t2", "t1"]
    assert [t.id for t in sessions.read_traces(worktree, "s1")] == ["t1"]
    folder = sessions.session_folder(worktree_state(worktree), "s2")
    assert [json.loads(line)["id"] for line in (folder / sessions.TRACES).read_text().splitlines()] == ["t2"]


def worktree_state(worktree: Path) -> Path:
    from ai_functions.experimental.workspace import repos

    found = repos.find_worktree(worktree)
    assert found is not None
    return found.state


def test_nothing_is_written_in_the_worktree(worktree: Path) -> None:
    start_session(worktree, "s1", harness="scripted", environment={})
    record_turn(worktree, "s1", trace("t1"))
    end_session(worktree, "s1")
    assert git(worktree, "status", "--porcelain", "--ignored") == ""


def test_costs_add_up() -> None:
    total = Cost(1, 2, 3, 4, None, 1.0) + Cost(1, 1, 1, 1, 0.5, 2.0)
    assert total == Cost(2, 3, 4, 5, 0.5, 3.0)
    assert (Cost() + Cost()).dollars is None


def test_refused_for_a_folder_that_is_no_worktree_or_a_bad_session(tmp_path: Path, worktree: Path) -> None:
    with pytest.raises(WorkspaceError, match="isn't a workspace's worktree"):
        start_session(tmp_path, "s1", harness="scripted", environment={})
    with pytest.raises(WorkspaceError, match="can't name a session"):
        end_session(worktree, "../escape")
    assert sessions.read_traces(worktree) == [] and sessions.open_sessions(worktree) == {}
