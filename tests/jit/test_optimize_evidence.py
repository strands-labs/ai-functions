"""The evidence ``jit optimize`` reads: steps and the steps gates decide, coverage, backfill, and ``stats.json``.

Runs are built by hand as run records, or recorded by a scripted agent in a real run, so no test
calls a model. The labeler is a stand-in that answers with a set label, or fails.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult, Uncertain
from strands.types.exceptions import StructuredOutputException
from test_gates_runtime import OPTIONS, REBOOT, STEP, Server, decisions, live, rows, run_agent, write_folder

from ai_functions.experimental.jit.decision.ask import QUESTION_ID
from ai_functions.experimental.jit.decision.jobs import CostSettings
from ai_functions.experimental.jit.gates import load_gates, parse_gates
from ai_functions.experimental.jit.gates.labels import STEP_ID
from ai_functions.experimental.jit.gates.state import gate_state
from ai_functions.experimental.jit.optimize import coverage as coverage_module
from ai_functions.experimental.jit.optimize.backfill import backfill, move_labels
from ai_functions.experimental.jit.optimize.conversations import decided_steps, known_tools, steps
from ai_functions.experimental.jit.optimize.coverage import coverage, label_key
from ai_functions.experimental.jit.optimize.stats import (
    answer_rate,
    blocked,
    expected_rates,
    option_answer_rate,
    option_entry,
    per_run,
    reward,
)
from ai_functions.experimental.jit.records import ModelCall, RunRecord, read_record
from ai_functions.experimental.jit.store import Store
from ai_functions.testing import Turn

USER = "My phone has no signal."
SPECS = [{"name": "send_message_to_user"}, {"name": "lookup"}, {"name": "find_lines"}]


def user(text: str) -> dict[str, object]:
    return {"role": "user", "content": [{"text": text}]}


def asks(name: str, arguments: dict[str, object], use_id: str) -> dict[str, object]:
    return {"role": "assistant", "content": [{"toolUse": {"toolUseId": use_id, "name": name, "input": arguments}}]}


def result(text: str, use_id: str) -> dict[str, object]:
    return {"role": "user", "content": [{"toolResult": {"toolUseId": use_id, "content": [{"text": text}]}}]}


def call(
    number: int,
    messages: list[dict[str, object]],
    tool: tuple[str, dict[str, object]] | None = None,
    text: str | None = None,
    by: str = "llm",
    agent: str = "main",
    error: str | None = None,
    tokens: int = 100,
) -> ModelCall:
    calls = [] if tool is None else [{"id": f"t{number}", "name": tool[0], "input": tool[1]}]
    cost = {"input_tokens": tokens, "output_tokens": 10} if by == "llm" else {}
    reply = {"text": text, "tool_calls": calls}
    return ModelCall(1, number, tuple(messages), "prompt", tuple(SPECS), reply, by, None, cost, "now", error, agent)


def record(*calls: ModelCall, run: str = "r1", session: str = "s1", evaluation: bool = False) -> RunRecord:
    return RunRecord(run, session, None, evaluation, False, "now", tuple(calls), (), None, None)


def reboot_run(first_by: str = "llm", second_by: str = "llm") -> RunRecord:
    """A run whose first step asks for a reboot, and whose second looks up the line."""
    first = [user(USER)]
    second = [*first, asks("send_message_to_user", {"message": REBOOT}, "t1"), result("user: done", "t1")]
    return record(
        call(1, first, ("send_message_to_user", {"message": REBOOT}), by=first_by),
        call(2, second, ("lookup", {"id": "L1"}), by=second_by),
    )


def gates_of(tmp_path: Path, **changes: object) -> Any:
    folder = write_folder(tmp_path, {STEP: {"calls": "every_call", "options": OPTIONS, **changes}})
    loaded = load_gates(folder)
    assert loaded is not None
    return folder, loaded


def test_steps_of_record_have_messages_step_taken_agent_tools_and_call() -> None:
    found = steps(reboot_run())
    assert [step.taken for step in found] == [
        ("send_message_to_user", {"message": REBOOT}),
        ("lookup", {"id": "L1"}),
    ]
    assert [len(step.messages) for step in found] == [1, 3] and found[1].call == (1, 2)
    assert found[0].offered == {"send_message_to_user", "lookup", "find_lines"} and found[0].agent == "main"


def test_failed_model_call_takes_no_step_and_marks_next_one() -> None:
    failed = call(1, [user(USER)], error="throttled")
    found = steps(record(failed, call(2, [user(USER)], text="Hello.")))
    assert [step.taken for step in found] == ["Hello."] and found[0].after_failure


def test_gate_decides_only_its_agent_calls_and_not_call_left_with_one_option(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path)
    gate = loaded.gates[0].gate
    other = record(call(1, [user(USER)], text="Hi.", agent="helper"))
    assert decided_steps([gate], steps(other)) == []
    expands = {"id": "lookup_line", "expand": {"tool": "lookup", "arguments": {"id": {"keys": ["line_ids"]}}}}
    one = gates_of(tmp_path / "one", options=[expands, OPTIONS[3]])[1]
    assert decided_steps([one.gates[0].gate], steps(reboot_run())) == [], "no line ids, so one option is left"


def test_step_a_decision_model_took_or_answered_is_decided_but_never_labeled(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path)
    found = decided_steps([loaded.gates[0].gate], steps(reboot_run(second_by="decision_model")))
    assert [(decided.position, decided.labeled) for decided in found] == [(0, True), (1, False)]
    turns = gates_of(tmp_path / "turns", calls="every_turn")[1].gates[0].gate
    answered = record(call(1, [user(USER)], text="Your line is fine.", by="decision_model"))
    [decided] = decided_steps([turns], steps(answered))
    assert decided.answer == 0 and not decided.labeled, "a turn a reply JIT sent answered gets no label"
    first = [user(USER)]
    later = [*first, asks("lookup", {"id": "L1"}, "t1"), result("active", "t1")]
    for start_by, answer_by in (("llm", "decision_model"), ("decision_model", "llm")):
        turn = record(call(1, first, ("lookup", {"id": "L1"}), by=start_by), call(2, later, text="Fine.", by=answer_by))
        [decided] = decided_steps([turns], steps(turn))
        assert decided.answer == 1 and not decided.labeled, (start_by, answer_by)


async def test_steps_are_labeled_by_rules_and_covered_when_their_option_acts(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path)
    found = await coverage([loaded.gates[0].gate], [reboot_run(), reboot_run(second_by="decision_model")])
    [gate] = found.gates
    assert (gate.steps, gate.covered, gate.by_model, found.undecided) == (4, 3, 1, 0)
    assert dict(gate.labels) == {"ask_reboot": 2, "lookup_line": 1}


async def test_covered_steps_cost_counts_at_recipe_prices_and_a_text_answer_covers_nothing(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path)
    prices = CostSettings(llm_input_per_million=1.0, llm_output_per_million=2.0)
    found = await coverage([loaded.gates[0].gate], [reboot_run()], prices=prices)
    run = found.gates[0].by_run["r1"]
    assert (run.covered, run.tokens) == (2, 220) and run.dollars == pytest.approx(2 * (100 * 1e-6 + 10 * 2e-6))
    turns = gates_of(tmp_path / "turns", calls="every_turn")[1]
    first = [user(USER)]
    turn = record(
        call(1, first, ("lookup", {"id": "L1"})),
        call(2, [*first, asks("lookup", {"id": "L1"}, "t1"), result("active", "t1")], text="Your line is fine."),
    )
    found = await coverage([turns.gates[0].gate], [turn], prices=prices)
    assert (found.gates[0].steps, found.gates[0].covered) == (1, 0), "a turn answered with text hands off"


async def test_gate_stats_of_folder_hold_live_version_option_states_and_flags(tmp_path: Path) -> None:
    from decision_helpers import FIXTURES

    from ai_functions.experimental.jit import review
    from ai_functions.experimental.jit.decision.registry import Registry, Version
    from ai_functions.experimental.jit.optimize.stats import gate_stats, write_stats
    from ai_functions.experimental.jit.quality import ANSWERING, OptionState, OptionStates, write_states

    folder, loaded = gates_of(tmp_path)
    (folder / "recipe.yaml").write_text((FIXTURES / "decision_jobs" / "recipe.yaml").read_text())
    review.check(folder)
    fingerprint = loaded.gates[0].question.fingerprint
    store = Store(folder)
    with Registry.edit(store.models_dir, STEP) as registry:
        registry.versions.append(Version("v1", fingerprint, "base", "adapter", {}, None, 0, 0, "t", True))
        registry.activate("v1", fingerprint)
    options = {"ask_reboot": OptionState(ANSWERING, "2000-01-01T00:00:00+00:00", "its shadow picks agree")}
    write_states(store.models_dir, STEP, OptionStates("v1", "t", fingerprint, options))
    store.log("flagged", point=STEP, version="v1", option="lookup_line", detail="its audits disagree")
    _, path, _ = await run_agent(folder, [Turn(text="Hi.")], live(folder, STEP, Server(("ask_reboot", 0.9))))
    entry = gate_stats(folder)[STEP]
    assert entry["live_version"] == "v1"  # type: ignore[index]
    assert entry["options"] == {  # type: ignore[index]
        "ask_reboot": {
            "state": "answering",
            "reason": "its shadow picks agree",
            "cause": "start",
            "expected_rate": "not recorded",
            "answer_rate": "too little data (1 steps it labels since it started answering, fewer than 20)",
        }
    }
    assert entry["flagged"][0]["option"] == "lookup_line"  # type: ignore[index]
    assert json.loads(write_stats(tmp_path, gate_stats(folder)).read_text())[STEP]["live_version"] == "v1"


class Labeling(DecisionModel):
    """A stand-in labeler that answers with a set label, or fails, and counts its calls."""

    def __init__(self, label: str | None = "other_message", fail: int = 0, malformed: int = 0) -> None:
        self.label, self.fail, self.malformed, self.calls = label, fail, malformed, 0

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        self.calls += 1
        if self.calls <= self.fail:
            raise RuntimeError("the labeler is down")
        if self.calls <= self.fail + self.malformed:
            raise StructuredOutputException("decision model returned an invalid answer set")
        return DecisionResult(answers={STEP_ID: self.label}, metadata=DecisionMetadata(latency_ms=1))


def text_run(text: str = "Let me check that for you.") -> RunRecord:
    return record(call(1, [user(USER)], text=text))


async def test_labeler_labels_what_rules_leave_and_answers_are_kept_by_key(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path, label="llm", labeler={"model": "a-small-model"})
    gate = loaded.gates[0].gate
    labeler = Labeling()
    cache: dict[str, str | None] = {}
    found = await coverage([gate], [text_run()], lambda _: labeler, cache)
    assert found.labeler_calls == 1 and found.gates[0].labels["other_message"] == 1 and len(cache) == 1
    again = await coverage([gate], [text_run()], lambda _: labeler, cache)
    assert again.labeler_calls == 0 and labeler.calls == 1, "a kept answer asks no more"
    worded = gates_of(tmp_path / "worded", label="llm", labeler={"model": "a-small-model"}, options=[
        *OPTIONS[:3], {**OPTIONS[3], "description": "any other message"}
    ])[1].gates[0].gate  # fmt: skip
    options = worded.to_label("Let me check that for you.")
    assert label_key(worded, options, "Let me check that for you.", USER) not in cache, "a new description asks again"


async def test_failed_labeler_call_is_retried_counted_and_not_kept_and_labeler_down_after_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(coverage_module, "RETRY_WAITS", (0.0, 0.0))
    _, loaded = gates_of(tmp_path, label="llm", labeler={"model": "a-small-model"})
    gate = loaded.gates[0].gate
    retried = Labeling(fail=2)
    found = await coverage([gate], [text_run()], lambda _: retried)
    assert found.labeler_calls == 1 and retried.calls == 3, "a brief outage still labels"
    down = Labeling(fail=99)
    cache: dict[str, str | None] = {}
    runs = [text_run(f"Message {number}.") for number in range(5)]
    found = await coverage([gate], runs, lambda _: down, cache)
    assert (found.labeler_failures, found.labeler_skipped, cache) == (3, 2, {}), "after three, the rest go unasked"


async def test_answers_in_another_shape_leave_steps_unlabeled_without_counting_labeler_as_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(coverage_module, "RETRY_WAITS", (0.0, 0.0))
    _, loaded = gates_of(tmp_path, label="llm", labeler={"model": "a-small-model", "provider": "openai"})
    gate = loaded.gates[0].gate
    malformed = Labeling(malformed=4)
    cache: dict[str, str | None] = {}
    runs = [text_run(f"Message {number}.") for number in range(5)]
    found = await coverage([gate], runs, lambda _: malformed, cache)
    assert (found.labeler_malformed, found.labeler_failures, found.labeler_skipped) == (4, 0, 0), "never down"
    assert found.labeler_calls == 1 and malformed.calls == 5, "asked once each, no retry, and the fifth answered"
    assert sorted(cache.values(), key=str) == [False, False, False, False, "other_message"], "marked, not labeled"
    assert any("4 answered in another shape, 0 failed" in line for line in coverage_module.report(found))


async def test_answer_in_another_shape_is_asked_once_an_update_and_again_by_next(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path, label="llm", labeler={"model": "a-small-model", "provider": "openai"})
    gate = loaded.gates[0].gate
    once = Labeling(malformed=1)
    cache: dict[str, str | bool | None] = {}
    for _ in range(2):
        found = await coverage([gate], [text_run()], lambda _: once, cache)
        assert found.gates[0].unlabeled == 1
    assert once.calls == 1, "the update's second try reads the mark and doesn't ask"
    kept = coverage_module.kept_answers(cache)
    assert kept == {}, "the mark isn't kept for the next update"
    found = await coverage([gate], [text_run()], lambda _: once, kept)
    assert once.calls == 2 and found.gates[0].labels["other_message"] == 1, "the next update asks again"


async def test_report_lists_tool_calls_left_to_pass_throughs_and_one_message_of_each_run(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path, label="llm", labeler={"model": "a-small-model"})
    gates = [item.gate for item in loaded.gates]
    asked = ["Are you traveling abroad right now?", "Are you outside the country at the moment?", "x" * 300]
    runs = [record(call(1, [user(USER)], text=text), run=f"r{number}") for number, text in enumerate(asked)]
    runs.append(record(call(1, [user(USER)], text="  Is your phone\nabroad? "), run="r0"))
    runs += [record(call(1, [user(USER)], ("list_threads", {})), run=f"t{number}") for number in range(2)]
    found = await coverage(gates, runs, lambda _: Labeling(), {})
    lines = coverage_module.report(found)
    [head] = [line for line in lines if "left to the pass-throughs" in line]
    assert head.startswith("  left to the pass-throughs: 6 of 6 steps (100.0%)")
    at = lines.index(head)
    assert lines[at + 1 : at + 3] == ["    tool calls, 2, the most common first:", "      2x list_threads({})"]
    assert (
        lines[at + 3].startswith("    messages to the user, 4, worded anew each time,") and "3 of them" in lines[at + 3]
    )
    assert lines[at + 4 : at + 7] == [f"      - {asked[0]}", f"      - {asked[1]}", f"      - {'x' * 197}..."], (
        "one message of each run, its first, cut to the limit"
    )
    reboot = record(call(1, [user(USER)], ("send_message_to_user", {"message": REBOOT})))
    acted = await coverage(gates, [reboot], lambda _: Labeling(), {})
    assert not any("pass-throughs" in line for line in coverage_module.report(acted)), "a step an option takes"


async def test_report_lists_message_agent_writes_through_its_messages_tool_as_message(tmp_path: Path) -> None:
    entry = {"calls": "every_call", "options": OPTIONS, "label": "llm", "labeler": {"model": "a-small-model"}}
    text = yaml.safe_dump({"user_tools": {"messages": ["send_message_to_user"]}, "gates": {STEP: entry}})
    gates = list(parse_gates(text, "gates.yaml"))
    asked = "Are you traveling outside the country right now?"
    run = record(call(1, [user(USER)], ("send_message_to_user", {"message": asked})), run="r0")
    lines = coverage_module.report(await coverage(gates, [run], lambda _: Labeling(), {}))
    assert f"      - {asked}" in lines, "the agent's own words, among the messages"
    assert not any(line.startswith("    tool calls") for line in lines), "not counted as a tool call"


async def test_one_step_asked_through_two_providers_is_two_cache_entries(tmp_path: Path) -> None:
    cache: dict[str, str | None] = {}
    for provider in ("bedrock", "openai"):
        _, loaded = gates_of(tmp_path / provider, label="llm", labeler={"model": "a-small-model", "provider": provider})
        await coverage([loaded.gates[0].gate], [text_run()], lambda _: Labeling(), cache)
    assert len(cache) == 2, "the same step, gate, and model name, on two providers"


async def test_labeler_calls_are_reported_to_usage_file_with_cost_once_answered(tmp_path: Path) -> None:
    _, loaded = gates_of(
        tmp_path, label="llm", labeler={"model": "a-small-model", "price": {"input": 1.0, "output": 1.0}}
    )
    usage = tmp_path / "usage.jsonl"
    await coverage([loaded.gates[0].gate], [text_run()], lambda _: Labeling(), usage=usage)
    lines = [json.loads(line) for line in usage.read_text().splitlines()]
    assert [line["cost_usd"] for line in lines] == [None, 0.0] and lines[0]["id"] == lines[1]["id"]
    await coverage(
        [loaded.gates[0].gate], [text_run("Other.")], lambda _: Labeling(), usage=tmp_path / "missing" / "u.jsonl"
    )


async def test_backfilled_row_is_what_a_run_records_of_same_step(tmp_path: Path) -> None:
    folder, loaded = gates_of(tmp_path)
    _, path, _ = await run_agent(
        folder, [Turn(tool_calls=(("lookup", {"id": "L1"}),)), Turn(text="Your line is active.")]
    )
    recorded = [row for row in rows(folder) if row["source"] == "collecting"]
    labels = tmp_path / "labels"
    done = await backfill(loaded.gates, [STEP], [("read", read_record(path))], labels)
    filled = [json.loads(line) for line in next(labels.rglob("*.jsonl")).read_text().splitlines()]
    assert done.rows == {STEP: len(recorded)} and len(filled) == len(recorded)
    volatile = {
        "recorded_at",
        "source",
        "backfilled_from",
        "cost",
        "gates",
        "version",
        "audit_rate",
        "decision_model_confidence",
    }
    for live_row, filled_row in zip(recorded, filled, strict=True):
        assert {k: v for k, v in filled_row.items() if k not in volatile} == {
            k: v for k, v in live_row.items() if k not in volatile
        }
        assert (filled_row["source"], filled_row["backfilled_from"], filled_row["call"]) == (
            "backfilled",
            "read",
            live_row["call"],
        )


async def test_backfill_labels_only_named_gates_steps_llm_took_and_no_evaluation_run(tmp_path: Path) -> None:
    _, loaded = gates_of(tmp_path)
    labels = tmp_path / "labels"
    runs = [
        ("scored", reboot_run(second_by="decision_model")),
        ("read", record(*reboot_run().calls, run="r2", evaluation=True)),
    ]
    done = await backfill(loaded.gates, [STEP], runs, labels)
    [row] = [json.loads(line) for line in next(labels.rglob("*.jsonl")).read_text().splitlines()]
    assert done.rows == {STEP: 1} and (row["label"], row["backfilled_from"], row["call"]) == (
        "ask_reboot",
        "scored",
        [1, 1],
    )
    assert (await backfill(loaded.gates, ["another_gate"], runs, tmp_path / "none")).rows == {}


def test_moving_labels_in_writes_each_row_once_and_only_for_asked_question(tmp_path: Path) -> None:
    source = tmp_path / "labels" / STEP
    source.mkdir(parents=True)
    rows_ = [{"run": "r1", "call": [1, 1], "label": "a"}, {"run": "r1", "call": [1, 2], "label": "b"}]
    (source / "abc.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows_))
    (source / "abc.question.json").write_text("{}")
    (source / "old.jsonl").write_text(json.dumps(rows_[0]) + "\n")
    data = tmp_path / "data"
    assert move_labels(tmp_path / "labels", data, ["abc"]) == {STEP: 2}
    assert move_labels(tmp_path / "labels", data, ["abc"]) == {}, "approving again moves nothing more"
    assert (data / STEP / "abc.question.json").exists() and not (data / STEP / "old.jsonl").exists()
    assert len((data / STEP / "abc.jsonl").read_text().splitlines()) == 2


async def test_approve_moves_proposal_backfilled_labels_in(tmp_path: Path) -> None:
    from ai_functions.experimental.jit import review

    folder, loaded = gates_of(tmp_path)
    review.check(folder)
    text = (folder / "gates.yaml").read_text().replace(REBOOT, "Please restart it.")
    found = Store(folder).propose({"gates.yaml": text})
    labels = Store(folder).proposal_labels(found.id)
    await backfill(loaded.gates, [STEP], [("read", reboot_run())], labels)
    lines = review.approve(folder, found.id)
    assert lines[-1] == f"{STEP}  2 backfilled labels moved in"
    assert [row["source"] for row in rows(folder)] == ["backfilled", "backfilled"]


def test_answer_rate_counts_each_call_once_an_audit_included(tmp_path: Path) -> None:
    gate = gates_of(tmp_path)[1].gates[0].gate
    found = [
        {"type": "decision_model", "answer": "ask_reboot"},
        {"type": "llm", "source": "audit", "decision_model_answer": "lookup_line", "label": "lookup_line"},
        {"type": "llm", "source": "deferred", "label": "ask_reboot"},
        {"type": "llm", "source": "deferred", "label": "other_message"},
        {"type": "llm", "source": "exploration", "label": "ask_reboot"},
    ]
    assert answer_rate(found, gate) == (2, 3)
    assert per_run([{**row, "run": "r1"} for row in found], gate)["fires_per_run"] == {"ask_reboot": 1.0}


def test_held_picks_are_counted_by_option_and_rule(tmp_path: Path) -> None:
    held = [
        {"type": "llm", "fallback_reason": "blocked", "decision_model_answer": "ask_reboot", "held": "shadow"},
        {"type": "llm", "fallback_reason": "blocked", "decision_model_answer": "ask_reboot", "held": "repeat"},
        {"type": "llm", "fallback_reason": "blocked", "decision_model_answer": "lookup_line"},
    ]
    assert blocked(held) == {"ask_reboot": {"repeat": 1, "shadow": 1}, "lookup_line": {"not recorded": 1}}


def test_reward_compares_unexplored_sessions_with_explored_ones_or_says_why_not(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    found: list[dict[str, object]] = []
    for number in range(30):
        for side, value in (("m", 0.5), ("e", 1.0)):
            name = f"{side}{number}"
            source = "exploration" if side == "e" else "deferred"
            found.append({"run": name, "session": name, "source": source})
            lines = [{"kind": "run_started", "run": name, "session": name}, {"kind": "reward", "value": value}]
            (runs / f"{name}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert reward(found, runs) == {"with_version": {"runs": 30, "mean": 0.5}, "llm_only": {"runs": 30, "mean": 1.0}}
    # A session explored in one of its runs, as after the rate changed, is explored in all of them.
    found.append({"run": "e0-later", "session": "e0", "source": "deferred"})
    lines = [{"kind": "run_started", "run": "e0-later", "session": "e0"}, {"kind": "reward", "value": 1.0}]
    (runs / "e0-later.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert reward(found, runs)["llm_only"] == {"runs": 31, "mean": 1.0}  # type: ignore[index]
    assert str(reward(found[:10], runs)).startswith("too little data")


async def test_gate_rows_name_the_call_whose_messages_they_were_decided_on(tmp_path: Path) -> None:
    folder, _ = gates_of(tmp_path)
    server = Server(("lookup_line", 0.9), ("other_message", 0.9))
    _, path, _ = await run_agent(folder, [Turn(text="Your line is active.")], live(folder, STEP, server))
    recorded = read_record(path)
    gate = load_gates(folder).gates[0].gate  # type: ignore[union-attr]
    found = rows(folder)
    assert [row["type"] for row in found] == ["decision_model", "llm"]
    for row in found:
        [made] = [c for c in recorded.calls if [c.conversation, c.call] == row["call"]]
        assert gate_state(gate, made.messages) == row["state"]
    assert [c.answered_by for c in recorded.calls] == ["decision_model", "llm"] and decisions(path)
    assert {c.agent for c in recorded.calls} == {"main"}


async def test_model_call_lines_record_agent_of_their_model(tmp_path: Path) -> None:
    from test_gates_runtime import TASK, support

    from ai_functions.experimental import jit
    from ai_functions.experimental.jit.attach import JITModel
    from ai_functions.testing import RuntimeHarness, ScriptedModel

    folder = write_folder(tmp_path, {})
    (folder / "gates.yaml").unlink()
    with jit.run(folder) as current:
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(
                support.replace(model=JITModel(ScriptedModel([Turn(text="Hi.")]), agent="helper"))
            )
            await handle.run(TASK)
    assert [c.agent for c in read_record(current.path).calls] == ["helper"]


class HeldModel:
    """A stand-in model that answers with text once released, so that calls overlap as a test needs."""

    def __init__(self, release: asyncio.Event | None, text: str) -> None:
        self.release, self.text = release, text

    async def stream(self, *args: object, **kwargs: object):  # noqa: ANN201 -- a model's async stream
        from ai_functions.experimental.jit.attach import Reply, reply_events

        if self.release is not None:
            await self.release.wait()
        for event in reply_events(Reply(text=self.text)):
            yield event


async def test_calls_that_start_at_once_each_get_their_own_call_in_their_rows(tmp_path: Path) -> None:
    from ai_functions.experimental import jit
    from ai_functions.experimental.jit.attach import JITModel

    gate = {"calls": "every_call", "options": OPTIONS}
    folder = write_folder(tmp_path, {name: {**gate, "agent": name} for name in ("a", "b", "c")})
    first = [user("c begins")]
    with jit.run(folder) as current:

        async def call(agent: str, messages: list[dict[str, object]], release: asyncio.Event | None) -> None:
            model = JITModel(HeldModel(release, f"{agent} answers"), agent=agent)  # type: ignore[arg-type]
            async for _ in model.stream(messages, None, "prompt"):
                pass

        await call("c", first, None)
        release = asyncio.Event()
        later = [*first, {"role": "assistant", "content": [{"text": "c answers"}]}, user("c goes on")]
        # a and b start new conversations at once while c continues its own, and none ends before all start.
        tasks = [asyncio.create_task(call(agent, messages, release)) for agent, messages in (
            ("a", [user("a begins")]), ("b", [user("b begins")]), ("c", later)
        )]  # fmt: skip
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.gather(*tasks)
    recorded = read_record(current.path)
    loaded = load_gates(folder)
    assert loaded is not None
    by_gate = {item.gate.name: item.gate for item in loaded.gates}
    found = rows(folder)
    assert sorted(row["decision_point"] for row in found) == ["a", "b", "c", "c"]
    for row in found:
        [made] = [c for c in recorded.calls if [c.conversation, c.call] == row["call"]]
        assert made.agent == row["decision_point"], row["call"]
        assert gate_state(by_gate[row["decision_point"]], made.messages) == row["state"]
    assert sorted(tuple(row["call"]) for row in found if row["decision_point"] == "c") == [(1, 1), (1, 2)]


class Waiting(DecisionModel):
    """A decision model whose first call waits for good, so that a test can cancel it, and which is unsure after."""

    def __init__(self, started: asyncio.Event) -> None:
        self.started, self.calls = started, 0

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await asyncio.Event().wait()
        return DecisionResult(answers={QUESTION_ID: Uncertain()}, metadata=DecisionMetadata(latency_ms=1))


async def test_call_cancelled_while_its_gate_waits_is_recorded_and_retry_continues_it(tmp_path: Path) -> None:
    from ai_functions.experimental import jit
    from ai_functions.experimental.jit.attach import JITModel

    folder, loaded = gates_of(tmp_path)
    fingerprint = loaded.gates[0].question.fingerprint
    started = asyncio.Event()
    waiting = {STEP: jit.runs.LiveVersion(Waiting(started), "v1", fingerprint)}
    first = [user(USER)]
    later = [*first, {"role": "assistant", "content": [{"text": "first answers"}]}, user("and then?")]
    with jit.run(folder, live=waiting) as current:

        async def call(messages: list[dict[str, object]], text: str) -> None:
            async for _ in JITModel(HeldModel(None, text)).stream(messages, None, "prompt"):  # type: ignore[arg-type]
                pass

        task = asyncio.create_task(call(first, "never"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await call(first, "first answers")
        await call(later, "second answers")
    calls = read_record(current.path).calls
    assert [(c.conversation, c.call, c.error) for c in calls] == [(1, 1, "cancelled"), (1, 2, None), (1, 3, None)]
    assert [list(c.messages) for c in calls] == [first, first, later], "reading back gives what each call was sent"


def audit(picked: str, label: str) -> dict[str, object]:
    return {"type": "llm", "source": "audit", "decision_model_answer": picked, "label": label, "recorded_at": "2"}


def test_option_answer_rate_counts_its_own_labeled_steps_since_it_started_answering() -> None:
    found = [
        {"type": "decision_model", "answer": "lookup_line::L1", "recorded_at": "2"},
        audit("lookup_line", "lookup_line"),
        audit("lookup_line", "ask_reboot"),
        audit("ask_reboot", "lookup_line"),
        {"type": "llm", "source": "deferred", "label": "lookup_line", "recorded_at": "2"},
        {"type": "llm", "source": "exploration", "label": "lookup_line", "recorded_at": "2"},
        {"type": "decision_model", "answer": "lookup_line", "recorded_at": "1"},
    ]
    # Its own answer and the agreeing audit are taken; the audit it picked wrongly isn't its step, the other option's
    # audit and the deferred call are chances it missed, and exploration and rows before it answered don't count.
    assert option_answer_rate(found, "lookup_line", "2") == (2, 4)


def test_expected_rate_is_share_of_held_out_steps_option_labels_that_version_answers_rightly() -> None:
    from ai_functions.experimental.jit.decision.registry import Version

    by_label = {
        "lookup_line::L1": {
            "rows": 6,
            "taken": 6,
            "taken_as": {"lookup_line::L1": 3, "lookup_line::L2": 1, "ask_reboot": 2},
        },
        "lookup_line::L2": {"rows": 4, "taken": 1, "taken_as": {"lookup_line::L2": 1}},
        "ask_reboot": {"rows": 5, "taken": 0, "taken_as": {}},
        "agent_tool": {"rows": 0, "taken": 0, "taken_as": {}},
    }
    version = Version(
        "v1", "f", "base", "adapter", {}, None, 0, 0, "t", True, {"numbers": {"heldout_by_label": by_label}}
    )
    assert expected_rates(version) == {"lookup_line": 0.4, "ask_reboot": 0.0}
    assert expected_rates(Version("v2", "f", "base", "adapter", {}, None, 0, 0, "t", True)) == {}


def test_option_entry_has_state_cause_and_rates_and_measures_only_answering_option() -> None:
    from ai_functions.experimental.jit.quality import ANSWERING, SHADOW, OptionState

    found = [{"type": "decision_model", "answer": "lookup_line", "recorded_at": "2"}] * 20
    answering = option_entry(OptionState(ANSWERING, "1", "agrees", cause="earned"), 0.5, found, "lookup_line")
    assert answering == {
        "state": ANSWERING,
        "reason": "agrees",
        "cause": "earned",
        "expected_rate": 0.5,
        "answer_rate": {"taken": 20, "chances": 20, "rate": 1.0},
    }
    shadow = option_entry(OptionState(SHADOW, "1", "sent back", cause="sent_back"), None, found, "lookup_line")
    assert (shadow["expected_rate"], shadow["answer_rate"]) == ("not recorded", "in shadow")


def test_known_tools_are_those_offered_and_those_called() -> None:
    from dataclasses import replace

    unoffered = replace(call(1, [user(USER)], ("find_lines", {})), tool_specs=None)
    assert known_tools(record(unoffered)) == {"find_lines"}
    assert known_tools(reboot_run()) == {"send_message_to_user", "lookup", "find_lines"}
