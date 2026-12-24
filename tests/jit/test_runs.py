"""Runs: ``jit.run``'s start and end, its settings, evaluation runs, and the record ``JITModel`` writes in it."""

import asyncio
import json
import logging
from pathlib import Path
from typing import Literal

import pytest
import yaml
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult
from strands.tools import tool

from ai_functions import ai_function
from ai_functions.experimental import jit
from ai_functions.experimental.jit.attach import ENDED_RUN_WARNING, NO_RUN_WARNING, JITModel, Reply
from ai_functions.experimental.jit.decision.ask import QUESTION_ID
from ai_functions.experimental.jit.records import read_record
from ai_functions.experimental.jit.runs import RunError
from ai_functions.testing import AwaitBarrier, RuntimeHarness, ScriptedModel, Turn
from ai_functions.types import EventKind

ATTACH_LOGGER = "ai_functions.experimental.jit.attach"


@tool
def lookup_line(line_id: str) -> str:
    """Look up a phone line by its id."""
    return f"line {line_id}: roaming off"


@ai_function[str](structured_output=False, tools=[lookup_line])
def support(message: str) -> str:
    """Help the customer: {message}"""


class Seen:
    """A reply callback that gives its set replies in order, ``None`` to pass a call on, and keeps the messages."""

    def __init__(self, *replies: Reply | None) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, object]]] = []

    async def __call__(self, messages, tool_specs, system_prompt) -> Reply | None:
        self.calls.append(json.loads(json.dumps(messages)))
        return self.replies.pop(0) if self.replies else None


class Happy(DecisionModel):
    """A decision model that always answers ``happy``."""

    async def _ask(self, state, questions, **kwargs) -> DecisionResult:
        return DecisionResult(answers={QUESTION_ID: "happy"}, metadata=DecisionMetadata(latency_ms=1))


def write_config(folder: Path, **live: object) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump({"live": {"audit_rate": 0.0, "explore_rate": 0.0, **live}}))
    return folder


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


async def run_support(model: JITModel, message: str = "my MMS fails") -> str:
    async with RuntimeHarness() as harness:
        handle = await harness.spawn(support.replace(model=model))
        return await handle.run(message)


def test_run_records_its_start_and_end(tmp_path: Path) -> None:
    with jit.run(tmp_path, task="t17", session="chat-1") as current:
        assert current.is_open and jit.current_run() is current
        current.reward(0.5)
        current.reward(1)
    assert not current.is_open and jit.current_run() is None
    started, reward, reward_again, ended = lines(current.path)
    assert current.path == tmp_path / "state" / "runs" / f"{current.id}.jsonl"
    assert {key: started[key] for key in ("kind", "run", "session", "task", "evaluation", "explored")} == {
        "kind": "run_started",
        "run": current.id,
        "session": "chat-1",
        "task": "t17",
        "evaluation": False,
        "explored": False,
    }
    assert (reward["value"], reward_again["value"]) == (0.5, 1.0)
    assert (ended["kind"], ended["status"], ended["reward"]) == ("run_ended", "ok", 1.0)
    assert isinstance(ended["seconds"], float)


def test_run_without_session_gets_one_of_its_own(tmp_path: Path) -> None:
    with jit.run(tmp_path) as first, jit.run(tmp_path) as second:
        assert first.session and second.session and first.session != second.session
        assert jit.current_run() is second, "the innermost run is the current one"


def test_run_that_raises_ends_with_error_and_error_goes_on(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="driver broke"), jit.run(tmp_path) as current:
        raise RuntimeError("driver broke")
    ended = lines(current.path)[-1]
    assert (ended["status"], ended["error"]) == ("error", "RuntimeError: driver broke")


async def test_cancelled_run_ends_as_cancelled_and_keeps_its_calls(tmp_path: Path) -> None:
    inner = ScriptedModel([Turn(text_chunks=("checking...", AwaitBarrier("mid")), input_tokens=40)])
    recorded: list[Path] = []

    async def drive() -> None:
        with jit.run(tmp_path) as current:
            recorded.append(current.path)
            async with RuntimeHarness() as harness:
                handle = await harness.spawn(support.replace(model=JITModel(inner)))
                pending = handle.run("MMS fails")
                await harness.wait_for(handle.id, EventKind.MESSAGE_ASSISTANT_TOKEN)
                task.cancel()
                await pending

    task = asyncio.ensure_future(drive())
    with pytest.raises(asyncio.CancelledError):
        await task
    record = read_record(recorded[0])
    assert record.ended is not None and record.ended["status"] == "cancelled"
    [call] = record.calls
    assert call.error == "cancelled"


def test_reward_that_is_not_number_or_after_run_ended_is_refused(tmp_path: Path) -> None:
    with jit.run(tmp_path) as current:
        for value in ("1", True, None):
            with pytest.raises(TypeError, match="a run's reward must be a number"):
                current.reward(value)  # pyright: ignore[reportArgumentType]
    with pytest.raises(RunError, match="isn't open"):
        current.reward(1.0)


def test_run_settings_come_from_config_live_section(tmp_path: Path) -> None:
    write_config(tmp_path, threshold=0.8, audit_rate=0.2, audit_seed=4, explore_rate=0.3, explore_seed=9)
    with jit.run(tmp_path) as current:
        settings = current.settings
    assert (settings.threshold, settings.audit_rate, settings.audit_seed) == (0.8, 0.2, 4)
    assert (settings.explore_rate, settings.explore_seed) == (0.3, 9)


def test_session_not_run_is_explored(tmp_path: Path) -> None:
    write_config(tmp_path, explore_rate=0.5)
    picks: dict[str, set[bool]] = {}
    for n in range(40):
        for _ in range(3):
            with jit.run(tmp_path, session=f"chat-{n}") as current:
                picks.setdefault(current.session, set()).add(current.explored)
    assert all(len(found) == 1 for found in picks.values()), "every run of a session makes the same pick"
    assert 0 < sum(True in found for found in picks.values()) < 40


def test_evaluation_run_has_no_audits_or_exploration(tmp_path: Path) -> None:
    write_config(tmp_path, threshold=0.7, audit_rate=1.0, explore_rate=1.0)
    with jit.run(tmp_path, evaluation=True) as current:
        settings = current.settings
    assert (settings.threshold, settings.audit_rate, settings.explore_rate) == (0.7, 0.0, 0.0)
    assert not current.explored
    assert lines(current.path)[0]["evaluation"] is True


def test_evaluation_sessions_are_sessions_with_any_evaluation_run(tmp_path: Path) -> None:
    for session, evaluation in (("a", False), ("b", True), ("c", False), ("c", True)):
        with jit.run(tmp_path, session=session, evaluation=evaluation):
            pass
    (tmp_path / "state" / "runs" / "cut.jsonl").write_text('{"kind": "run_star')
    assert jit.evaluation_sessions(tmp_path) == {"b", "c"}
    assert jit.evaluation_sessions(tmp_path / "none") == set()


async def test_model_call_records_only_messages_new_to_its_conversation(tmp_path: Path) -> None:
    inner = ScriptedModel(
        [Turn(tool_calls=(("lookup_line", {"line_id": "L2"}),), input_tokens=30, output_tokens=4), Turn(text="Done.")]
    )
    seen = Seen(Reply(tool_calls=(("lookup_line", {"line_id": "L1"}),)))
    with jit.run(tmp_path) as current:
        assert (await run_support(JITModel(inner, seen))).strip() == "Done."
    written = [line for line in lines(current.path) if line["kind"] == "model_call"]
    assert [(line["conversation"], line["call"], line["answered_by"]) for line in written] == [
        (1, 1, "decision_model"),
        (1, 2, "llm"),
        (1, 3, "llm"),
    ]
    assert [len(line["messages"]) for line in written] == [1, 2, 2], "each call adds the last reply and its result"
    assert sum(len(line["messages"]) for line in written) == len(seen.calls[-1])
    assert ["system_prompt" in line for line in written] == [True, False, False]
    assert [line["cost"]["input_tokens"] for line in written] == [0, 30, 0]
    assert written[0]["reply"]["tool_calls"][0]["name"] == "lookup_line"
    ended = lines(current.path)[-1]
    assert (ended["model_calls"], ended["decision_model_replies"], ended["tokens"]["input_tokens"]) == (3, 1, 30)


async def test_record_rebuilds_messages_each_call_was_sent(tmp_path: Path) -> None:
    inner = ScriptedModel([Turn(tool_calls=(("lookup_line", {"line_id": "L2"}),)), Turn(text="Done.")])
    seen = Seen(Reply(tool_calls=(("lookup_line", {"line_id": "L1"}),)))
    with jit.run(tmp_path) as current:
        await run_support(JITModel(inner, seen))
    record = read_record(current.path)
    assert [list(call.messages) for call in record.calls] == seen.calls
    assert {call.system_prompt for call in record.calls} == {record.calls[0].system_prompt}
    assert record.calls[0].tool_specs is not None and record.calls[2].tool_specs == record.calls[0].tool_specs


async def test_two_agents_of_one_run_record_two_conversations(tmp_path: Path) -> None:
    with jit.run(tmp_path) as current:
        await asyncio.gather(
            run_support(JITModel(ScriptedModel([Turn(text="One.")]))),
            run_support(JITModel(ScriptedModel([Turn(text="Two.")]))),
        )
    calls = read_record(current.path).calls
    assert sorted(call.conversation for call in calls) == [1, 2]


async def test_concurrent_runs_each_record_their_own_calls(tmp_path: Path) -> None:
    async def one(n: int) -> Path:
        with jit.run(tmp_path, task=n) as current:
            await run_support(JITModel(ScriptedModel([Turn(text=f"Reply {n}.")])))
            return current.path

    paths = await asyncio.gather(*(one(n) for n in range(6)))
    for n, path in enumerate(paths):
        [call] = read_record(path).calls
        assert call.reply["text"] == f"Reply {n}."


async def test_model_called_outside_run_passes_on_records_nothing_and_warns_once(tmp_path: Path, caplog) -> None:
    seen = Seen(Reply(text="never sent"))
    model = JITModel(ScriptedModel([Turn(text="First."), Turn(text="Second.")]), seen)
    with caplog.at_level(logging.WARNING, logger=ATTACH_LOGGER):
        assert (await run_support(model)).strip() == "First."
        assert (await run_support(model)).strip() == "Second."
    assert seen.calls == [], "outside a run, no reply is asked for"
    assert caplog.text.count(NO_RUN_WARNING) == 1
    assert not (tmp_path / "state").exists()


async def test_agent_spawned_in_earlier_run_warns_until_attached(tmp_path: Path, caplog) -> None:
    model = JITModel(ScriptedModel([Turn(text="First."), Turn(text="Second."), Turn(text="Third.")]))
    async with RuntimeHarness() as harness:
        with jit.run(tmp_path, session="chat") as first:
            handle = await harness.spawn(support.replace(model=model))
            await handle.run("turn 1")
        with jit.run(tmp_path, session="chat") as second:
            with caplog.at_level(logging.WARNING, logger=ATTACH_LOGGER):
                await handle.run("turn 2")
            assert caplog.text.count(ENDED_RUN_WARNING) == 1
            second.attach(model)
            await handle.run("turn 3")
    assert len(read_record(first.path).calls) == 1
    [call] = read_record(second.path).calls
    assert call.reply["text"] == "Third."


async def test_model_attached_to_run_that_ended_warns_that_run_ended(tmp_path: Path, caplog) -> None:
    model = JITModel(ScriptedModel([Turn(text="First."), Turn(text="Second.")]))
    with jit.run(tmp_path) as current:
        current.attach(model)
        await run_support(model)
    with caplog.at_level(logging.WARNING, logger=ATTACH_LOGGER):
        await run_support(model)
    assert caplog.text.count(ENDED_RUN_WARNING) == 1
    assert len(read_record(current.path).calls) == 1


def test_attaching_other_model_or_attaching_to_ended_run_is_refused(tmp_path: Path) -> None:
    with jit.run(tmp_path) as current:
        with pytest.raises(TypeError, match="only a JITModel can be attached"):
            current.attach(ScriptedModel([]))  # pyright: ignore[reportArgumentType]
    with pytest.raises(RunError, match="isn't open"):
        current.attach(JITModel(ScriptedModel([])))


async def test_failed_model_call_is_recorded_with_its_error(tmp_path: Path) -> None:
    with jit.run(tmp_path) as current:
        with pytest.raises(Exception, match="script has only 0 turns"):
            await run_support(JITModel(ScriptedModel([])))
    [call] = read_record(current.path).calls
    assert call.error is not None and "script has only 0 turns" in call.error


async def test_record_that_cannot_be_written_never_fails_run(tmp_path: Path, caplog) -> None:
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "runs").write_text("")
    with caplog.at_level(logging.WARNING), jit.run(tmp_path):
        assert (await run_support(JITModel(ScriptedModel([Turn(text="Fine.")])))).strip() == "Fine."
    assert caplog.text.count("could not be written, so the run goes on unrecorded") == 1


async def test_function_and_model_calls_share_run_record(tmp_path: Path) -> None:
    write_config(tmp_path)

    @ai_function(model=ScriptedModel([]))
    def classify(review: str) -> Literal["happy", "angry"]:
        """Classify how the customer feels: {review}"""

    with jit.run(tmp_path) as current:
        assert await jit.function(classify, Happy())("Loved it.") == "happy"
        await run_support(JITModel(ScriptedModel([Turn(text="Done.")])))
    record = read_record(current.path)
    assert [line["outcome"] for line in record.decisions] == ["answered"]
    assert len(record.calls) == 1
    assert record.ended is not None and record.ended["function_answers"] == 1


async def test_gate_decision_line_leaves_out_state_and_its_label_cost_is_not_counted_again(tmp_path: Path) -> None:
    from ai_functions.experimental.jit.decision.calls import Deferral, record_label
    from ai_functions.experimental.jit.decision.questions import question_for

    question = question_for(Literal["ask", "lookup"])
    with jit.run(tmp_path) as current:
        record = current.call_record("support", "next_step", gate=True)
        record_label(
            question,
            "the conversation",
            "ask",
            Deferral("collecting"),
            current.settings,
            record,
            {"llm_input_tokens": 50},
        )
    [line] = read_record(current.path).decisions
    assert "state" not in line and line["label"] == "ask"
    ended = lines(current.path)[-1]
    assert (ended["tokens"]["input_tokens"], ended["function_calls"]) == (0, 0)


def test_failed_call_its_retry_and_next_call_share_one_conversation(tmp_path: Path) -> None:
    first = [{"role": "user", "content": [{"text": "my MMS fails"}]}]
    reply = {"role": "assistant", "content": [{"text": "Let me check."}]}
    nxt = [*first, reply, {"role": "user", "content": [{"text": "thanks"}]}]
    events = [{"contentBlockDelta": {"delta": {"text": "Let me check."}}}, {"messageStop": {"stopReason": "end_turn"}}]
    with jit.run(tmp_path) as current:
        current.record_model_call(first, "Be brief.", None, [], "llm", 5, "ModelThrottledException: slow down")
        current.record_model_call(first, "Be brief.", None, events, "llm", 5)  # pyright: ignore[reportArgumentType]
        current.record_model_call(nxt, "Be brief.", None, events, "llm", 5)  # pyright: ignore[reportArgumentType]
    calls = read_record(current.path).calls
    assert [(call.conversation, call.call) for call in calls] == [(1, 1), (1, 2), (1, 3)]
    assert [list(call.messages) for call in calls] == [first, first, nxt]
    assert calls[0].error == "ModelThrottledException: slow down" and calls[1].error is None


def test_call_placed_as_it_starts_that_fails_is_continued_by_its_retry(tmp_path: Path) -> None:
    first = [{"role": "user", "content": [{"text": "my MMS fails"}]}]
    reply = {"role": "assistant", "content": [{"text": "Let me check."}]}
    nxt = [*first, reply, {"role": "user", "content": [{"text": "thanks"}]}]
    events = [{"contentBlockDelta": {"delta": {"text": "Let me check."}}}, {"messageStop": {"stopReason": "end_turn"}}]
    with jit.run(tmp_path) as current:
        for messages, error in ((first, "ModelThrottledException: slow down"), (first, None), (nxt, None)):
            placed = current.place_call(messages, "Be brief.", None)
            found = [] if error else events
            current.record_model_call(messages, "Be brief.", None, found, "llm", 5, error, placed=placed)  # pyright: ignore[reportArgumentType]
    calls = read_record(current.path).calls
    assert [(call.conversation, call.call) for call in calls] == [(1, 1), (1, 2), (1, 3)], "the retry continues it"
    assert [list(call.messages) for call in calls] == [first, first, nxt]
