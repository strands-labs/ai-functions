"""A gates file's estimated savings and the check of each try, with each number worked out by hand.

Two scored runs, each of two steps: run 1 sends the reboot message (an option's call, $0.30) and
then answers in its own words ($0.10), and run 2 looks up line L1 (an option's call, $0.50) and then
answers ($0.10). So the gate's options cover $0.15 (``ask_reboot``) and $0.25 (``lookup_line``) per
run, and the gate decides 2 steps a run. Each step's cost is its input tokens at $0.01 each. The
recipe needs 100 labels for a first compile and 50 more after each one that isn't accepted, and a
GPU-hour costs $2. The live gate's history has one of three compiles accepted, so a gate that keeps
its question but has no live version is expected to need 3 compiles.
"""

import json
import logging
import os
import subprocess
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from decision_helpers import FIXTURES
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult
from test_gates_runtime import OPTIONS, REBOOT, STEP, write_folder

from ai_functions.experimental.jit.config import OptimizeSettings
from ai_functions.experimental.jit.decision.jobs import CostSettings, Recipe
from ai_functions.experimental.jit.gates import load_gates
from ai_functions.experimental.jit.gates.file import LoadedGate, labeler_entry
from ai_functions.experimental.jit.gates.labels import STEP_ID
from ai_functions.experimental.jit.optimize import coverage as coverage_module
from ai_functions.experimental.jit.optimize import score as score_module
from ai_functions.experimental.jit.optimize.score import (
    ASSUMED,
    DISTRUSTED_BASIS,
    DOLLARS,
    EXPECTED,
    MEASURED,
    STEPS,
    TOKENS,
    CheckResult,
    Score,
    ScoreSettings,
    check,
    margin_reasons,
    paired_gain,
    read_check_config,
    score,
    text_only,
)
from ai_functions.experimental.jit.records import (
    MODEL_CALL,
    RUN_ENDED,
    RUN_STARTED,
    Conversations,
    ModelCall,
    RecordWriter,
    RunRecord,
)
from ai_functions.experimental.jit.store import Store

PRICES = CostSettings(gpu_hour=2.0, llm_input_per_million=10_000.0, llm_output_per_million=0.0)
"""A cent a token, so that a step of 30 input tokens costs $0.30."""

SETTINGS = ScoreSettings(horizon_runs=100)
SPECS = ({"name": "send_message_to_user"}, {"name": "lookup"})
TRAVEL = "Are you traveling abroad right now?"
AIRPLANE = "Is your phone in airplane mode?"
REWORDED = [{**OPTIONS[0], "description": "ask the customer to reboot"}, *OPTIONS[1:]]
WITHOUT_LOOKUP = [OPTIONS[0], *OPTIONS[2:]]
UNUSED = [*OPTIONS, {"id": "billing", "tool_call": {"name": "send_message_to_user", "input": {"message": "Billing."}}}]
"""The options and one more that no run takes, a new question that saves nothing more."""


def recipe() -> Recipe:
    found = Recipe.load(FIXTURES / "decision_jobs" / "recipe.yaml")
    return replace(found, compile=replace(found.compile, growth_before_live=50), cost=PRICES)


def answering(rate: float | None = 0.5, expected: float | str = "not recorded") -> dict[str, object]:
    measured: object = {"rate": rate} if rate is not None else "too little data"
    return {"state": "answering", "cause": "earned", "answer_rate": measured, "expected_rate": expected}


def shadow(cause: str, expected: float | str = "not recorded") -> dict[str, object]:
    return {"state": "shadow", "cause": cause, "answer_rate": "in shadow", "expected_rate": expected}


def stats(**options: dict[str, object]) -> dict[str, object]:
    """Return ``stats.json`` for the live gate's version v3, with each option answering at 0.5 unless given."""
    states = {"ask_reboot": answering(), "lookup_line": answering(), **options}
    return {
        STEP: {
            "live_version": "v3",
            "since_live": {"answer_rate": {"taken": 50, "chances": 100, "rate": 0.5}},
            "compiles": [{"stage": "live"}, {"stage": "rejected"}, {"stage": "failed"}],
            "last_compile_gpu_hours": 1.0,
            "labels": {"collecting": 60},
            "options": states,
        }
    }


LIVE = {STEP: "v3"}


def user(text: str) -> dict[str, object]:
    return {"role": "user", "content": [{"text": text}]}


def asks(name: str, arguments: dict[str, object], use_id: str) -> dict[str, object]:
    return {"role": "assistant", "content": [{"toolUse": {"toolUseId": use_id, "name": name, "input": arguments}}]}


def result(text: str, use_id: str) -> dict[str, object]:
    return {"role": "user", "content": [{"toolResult": {"toolUseId": use_id, "content": [{"text": text}]}}]}


def call(
    messages: list[dict[str, object]],
    tool: tuple[str, dict[str, object]] | None = None,
    text: str | None = None,
    tokens: int | None = 10,
    conversation: int = 1,
    number: int = 1,
    agent: str = "main",
) -> ModelCall:
    calls = [] if tool is None else [{"id": f"t{conversation}{number}", "name": tool[0], "input": tool[1]}]
    cost = {} if tokens is None else {"input_tokens": tokens, "output_tokens": 0}
    reply = {"text": text, "tool_calls": calls}
    return ModelCall(
        conversation, number, tuple(messages), "prompt", SPECS, reply, "llm", None, cost, "now", None, agent
    )


def record(*calls: ModelCall, run: str, session: str | None = None) -> RunRecord:
    return RunRecord(run, session or run, None, False, False, "now", tuple(calls), (), None, None)


def runs(tokens: bool = True) -> list[RunRecord]:
    """Return the two scored runs, their steps with tokens, or without any when ``tokens`` is false."""
    count = (lambda value: value) if tokens else (lambda value: None)
    first = [user("No signal on 555-123-2002.")]
    second = [*first, asks("send_message_to_user", {"message": REBOOT}, "t11"), result("Done, it restarted.", "t11")]
    lookup = [user("No signal.")]
    looked = [*lookup, asks("lookup", {"id": "L1"}, "t11"), result("line L1 is active", "t11")]
    return [
        record(
            call(first, ("send_message_to_user", {"message": REBOOT}), tokens=count(30)),
            call(second, text="All set.", tokens=count(10), number=2),
            run="run-1",
        ),
        record(
            call(lookup, ("lookup", {"id": "L1"}), tokens=count(50)),
            call(looked, text="All set.", tokens=count(10), number=2),
            run="run-2",
        ),
    ]


def gate(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


def load(
    tmp_path: Path, gates: dict[str, object], user_tools: dict[str, object] | None = None
) -> tuple[LoadedGate, ...]:
    loaded = load_gates(write_folder(tmp_path, gates, user_tools, checked=False))
    assert loaded is not None
    return loaded.gates


async def scored(
    tmp_path: Path,
    gates: dict[str, object],
    current: dict[str, object] | None = None,
    live: dict[str, str | None] | None = None,
    found: dict[str, object] | None = None,
    settings: ScoreSettings = SETTINGS,
    records: list[RunRecord] | None = None,
    prices: CostSettings | None = PRICES,
) -> Score:
    """Score ``gates`` against the current file ``current``, the live gate's file by default."""
    revised = load(tmp_path / "revised", gates)
    baseline = load(tmp_path / "current", current or {STEP: gate()})
    recipes = {loaded.gate.name: recipe() for loaded in revised}
    return await score(
        revised,
        baseline,
        LIVE if live is None else live,
        runs() if records is None else records,
        stats() if found is None else found,
        recipes,
        settings,
        prices=prices,
    )


async def test_live_gate_whose_question_stays_saves_each_option_measured_rate_of_its_covered_cost(
    tmp_path: Path,
) -> None:
    result = await scored(tmp_path, {STEP: gate()}, found=stats(ask_reboot=answering(0.6), lookup_line=answering(0.4)))
    [found] = result.gates
    assert [(option.name, option.rate, option.basis) for option in found.options] == [
        ("ask_reboot", 0.6, MEASURED),
        ("lookup_line", 0.4, MEASURED),
    ]
    assert (result.unit, found.wait) == (DOLLARS, 0.0) and found.covered == pytest.approx(0.4)
    assert result.per_run == pytest.approx([0.18, 0.2]) and result.savings == pytest.approx(0.19)


@pytest.mark.parametrize("cause", ["sent_back", "kept", "pinned", "unpinned", "resumed"])
async def test_distrusted_option_saves_nothing(tmp_path: Path, cause: str) -> None:
    result = await scored(tmp_path, {STEP: gate()}, found=stats(lookup_line=shadow(cause, expected=0.9)))
    rates = {option.name: (option.rate, option.basis) for option in result.gates[0].options}
    assert rates["lookup_line"] == (0.0, DISTRUSTED_BASIS)
    assert result.savings == pytest.approx(0.5 * 0.15)


@pytest.mark.parametrize("cause", ["start", "floor"])
async def test_option_not_yet_judged_live_counts_at_its_expected_rate_or_assumed_one(
    tmp_path: Path, cause: str
) -> None:
    found = stats(ask_reboot=shadow(cause, expected=0.7), lookup_line=shadow(cause))
    rates = {
        option.name: (option.rate, option.basis)
        for option in (await scored(tmp_path, {STEP: gate()}, found=found)).gates[0].options
    }
    assert rates == {"ask_reboot": (0.7, EXPECTED), "lookup_line": (0.5, ASSUMED)}


async def test_answering_option_with_too_little_data_falls_back_to_its_expected_rate(tmp_path: Path) -> None:
    found = stats(ask_reboot=answering(None, expected=0.8), lookup_line=answering(None))
    rates = {
        option.name: (option.rate, option.basis)
        for option in (await scored(tmp_path, {STEP: gate()}, found=found)).gates[0].options
    }
    assert rates == {"ask_reboot": (0.8, EXPECTED), "lookup_line": (0.5, ASSUMED)}


async def test_option_with_shadow_always_saves_nothing_whatever_its_state(tmp_path: Path) -> None:
    pinned = [OPTIONS[0], {**OPTIONS[1], "shadow": "always"}, *OPTIONS[2:]]
    result = await scored(tmp_path, {STEP: gate(options=pinned)})
    assert [(option.name, option.basis) for option in result.gates[0].options] == [
        ("ask_reboot", MEASURED),
        ("lookup_line", DISTRUSTED_BASIS),
    ]
    assert result.savings == pytest.approx(0.5 * 0.15)


async def test_changed_gate_saves_nothing_while_it_waits_and_pays_for_its_compiles(tmp_path: Path) -> None:
    result = await scored(tmp_path, {STEP: gate(options=REWORDED)}, settings=ScoreSettings(horizon_runs=200))
    [found] = result.gates
    # A changed question has no history of its own, so 2 compiles are expected, not its old record's 3:
    # 100 + 50 labels at 2 steps a run is 75 runs of the 200.
    assert found.wait == 75.0 and {option.basis for option in found.options} == {ASSUMED}
    # Two compiles of 1 GPU-hour at $2, over 200 runs.
    assert found.compile_cost == pytest.approx(0.02)
    assert result.savings == pytest.approx(0.5 * 0.4 * 125 / 200 - 0.02)
    tokens = await scored(tmp_path / "tokens", {STEP: gate(options=REWORDED)}, prices=None)
    assert tokens.gates[0].compile_cost == 0.0, "a compile's cost counts only in dollars"


async def test_wait_longer_than_horizon_saves_nothing_rather_than_less(tmp_path: Path) -> None:
    result = await scored(tmp_path, {STEP: gate(options=REWORDED)}, settings=ScoreSettings(horizon_runs=50))
    assert result.savings == pytest.approx(-2 * 2.0 / 50), "only the compiles' cost, and no negative savings"


async def test_rename_costs_same_retrain_as_change_in_place(tmp_path: Path) -> None:
    since_live = {"answer_rate": {"rate": 0.5}}
    no_history: dict[str, object] = {STEP: {"live_version": "v3", "since_live": since_live}}
    in_place = await scored(tmp_path / "in_place", {STEP: gate(options=REWORDED)}, found=no_history)
    by_name = await scored(tmp_path / "by_name", {"next_step_2": gate()}, found=no_history)
    assert by_name.savings == pytest.approx(in_place.savings) and by_name.savings < 0.2


async def test_gate_without_live_version_yet_counts_labels_it_has(tmp_path: Path) -> None:
    unchanged = await scored(tmp_path / "unchanged", {STEP: gate()}, live={STEP: None})
    # No live gate measures a rate, so 0.5 is assumed; 100 - 60 labels to go, then 2 * 50, at 2 a run: 70 runs.
    [found] = unchanged.gates
    assert found.wait == 70.0 and {option.rate for option in found.options} == {0.5}
    [restarted] = (await scored(tmp_path / "changed", {STEP: gate(options=REWORDED)}, live={STEP: None})).gates
    assert restarted.wait == 75.0, "a changed question starts its labels over, with no history"


async def test_unit_is_dollars_then_tokens_then_steps(tmp_path: Path) -> None:
    assert (await scored(tmp_path / "dollars", {STEP: gate()})).unit == DOLLARS
    tokens = await scored(tmp_path / "tokens", {STEP: gate()}, prices=None)
    assert (tokens.unit, tokens.savings) == (TOKENS, pytest.approx(0.5 * 40))
    assert tokens.unit_reason.startswith("the recipe has no LLM prices")
    steps = await scored(tmp_path / "steps", {STEP: gate()}, records=runs(tokens=False))
    assert (steps.unit, steps.savings) == (STEPS, pytest.approx(0.5 * 1))
    assert steps.unit_reason == "4 of 4 steps' model calls recorded no tokens"


async def test_revision_that_touches_live_gate_must_beat_current_file_by_margin(tmp_path: Path) -> None:
    baseline = await scored(tmp_path / "baseline", {STEP: gate()})
    changed = await scored(tmp_path / "changed", {STEP: gate(options=REWORDED)})
    [reason] = margin_reasons(changed, baseline, 0.1)
    assert reason.startswith(f"the revision changes live gates ({STEP})")
    assert "at least 0.22 dollars per run" in reason and "but saves 0.01" in reason
    assert margin_reasons(baseline, baseline, 0.1) == [], "a revision that touches no live gate needs no margin"


async def test_version_in_shadow_start_and_try_that_changes_its_question_is_rejected_by_margin(
    tmp_path: Path,
) -> None:
    starting = stats(ask_reboot=shadow("start", expected=0.6), lookup_line=shadow("start", expected=0.6))
    baseline = await scored(tmp_path / "baseline", {STEP: gate()}, found=starting)
    assert baseline.savings == pytest.approx(0.6 * 0.4), "its options count at their expected rate, not at nothing"
    changed = await scored(tmp_path / "changed", {STEP: gate(options=REWORDED)}, found=starting)
    [reason] = margin_reasons(changed, baseline, 0.1)
    assert reason.startswith(f"the revision changes live gates ({STEP})") and "but saves 0.01" in reason


async def test_gate_put_before_live_one_that_takes_its_calls_shadows_it(tmp_path: Path) -> None:
    baseline = await scored(tmp_path / "baseline", {STEP: gate()})
    shadowing = await scored(tmp_path / "before", {"first": gate(), STEP: gate()})
    [reason] = margin_reasons(shadowing, baseline, 0.1)
    assert f"{STEP} (shadowed)" in reason
    after = await scored(tmp_path / "after", {STEP: gate(), "later": gate()})
    assert margin_reasons(after, baseline, 0.1) == []


def per_run_score(per_run: list[float], sessions: list[str]) -> Score:
    return Score(DOLLARS, "", [], [], per_run, None, [f"run-{index}" for index in range(len(per_run))], sessions)


def test_paired_gain_resamples_sessions_with_their_runs_together() -> None:
    kept = per_run_score([0.0] * 4, ["a", "a", "b", "b"])
    # Each session's two runs differ by +5 and -5, so every resample of whole sessions gains exactly 0.
    grouped = per_run_score([5.0, -5.0, 5.0, -5.0], ["a", "a", "b", "b"])
    assert paired_gain(grouped, kept, 200) == (0.0, 0.0)
    apart = per_run_score([5.0, -5.0, 5.0, -5.0], ["a", "b", "c", "d"])
    gain, se = paired_gain(apart, per_run_score([0.0] * 4, ["a", "b", "c", "d"]), 200)
    assert gain == 0.0 and se > 1.0, "resampled run by run, the same differences look noisy"
    assert paired_gain(per_run_score([1.0], ["a"]), per_run_score([0.0], ["a"]), 200) == (1.0, float("inf"))


def test_paired_gain_refuses_scores_of_different_runs() -> None:
    with pytest.raises(ValueError, match="same runs, in the same order"):
        paired_gain(per_run_score([1.0, 2.0], ["a", "b"]), per_run_score([1.0, 2.0], ["b", "a"]), 10)


def gates_text(entries: dict[str, object], user_tools: dict[str, object] | None = None) -> str:
    data: dict[str, object] = {"gates": entries} if user_tools is None else {"user_tools": user_tools, "gates": entries}
    return yaml.safe_dump(data, sort_keys=False)


@pytest.mark.parametrize(
    ("revised", "kept_text_only"),
    [
        (gates_text({STEP: gate()}) + "# a comment\n", True),
        (
            gates_text(
                {
                    STEP: gate(
                        options=[
                            {**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Hi."}}},
                            *OPTIONS[1:],
                        ]
                    )
                }
            ),
            True,
        ),
        (gates_text({STEP: gate(max_fires=3, options=[{**OPTIONS[0], "repeat": True}, *OPTIONS[1:]])}), True),
        (gates_text({STEP: gate(options=[OPTIONS[0], {**OPTIONS[1], "shadow": "always"}, *OPTIONS[2:]])}), True),
        (gates_text({STEP: gate(label="llm", labeler={"model": "m"})}), False),
        (gates_text({STEP: gate(options=UNUSED)}), False),
        (gates_text({STEP: gate(state="messages")}), False),
        (gates_text({STEP: gate(), "later": gate()}), False),
    ],
    ids=["comments", "fixed text", "caps and repeat", "shadow", "label", "option", "spelled-out default", "new gate"],
)
def test_try_is_text_only_when_it_keeps_every_question(revised: str, kept_text_only: bool) -> None:
    assert text_only(revised, gates_text({STEP: gate()})) is kept_text_only


def test_fixed_text_counts_as_text_only_only_for_option_both_files_have() -> None:
    kept = gates_text({STEP: gate()})
    renamed = [{**OPTIONS[0], "id": "ask_reboot_2"}, *OPTIONS[1:]]
    assert not text_only(gates_text({STEP: gate(options=renamed)}), kept)
    assert not text_only(gates_text({"other": gate()}), kept), "the same options under another gate"


def git(root: Path, *args: str) -> None:
    environment = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=environment)


GATES_FILE = "gates.yaml"
POINTS_FILE = "decision_points.yaml"


def points_text(*names: str) -> str:
    return yaml.safe_dump({"points": {name: {"question": "What does the agent do next?"} for name in names}})


def write_record(folder: Path, found: RunRecord) -> None:
    """Write a run's record into a JIT folder's ``state/runs/``, as a run writes it."""
    writer = RecordWriter(Store(folder).runs_dir / f"{found.run}.jsonl")
    writer.write(RUN_STARTED, run=found.run, session=found.session, evaluation=found.evaluation, explored=False)
    conversations = Conversations()
    for item in found.calls:
        placed = conversations.place(item.messages, item.system_prompt, item.tool_specs)
        conversations.replied(int(str(placed["conversation"])), [part["id"] for part in item.reply["tool_calls"]])  # type: ignore[union-attr, index]
        writer.write(
            MODEL_CALL, **placed, reply=item.reply, agent=item.agent, answered_by=item.answered_by, cost=item.cost
        )
    writer.write(RUN_ENDED, status="ok")


def recipe_text() -> str:
    found = yaml.safe_load((FIXTURES / "decision_jobs" / "recipe.yaml").read_text())
    found["compile"]["growth_before_live"] = 50
    found["cost"] = {"gpu_hour": 2.0, "llm_input_per_million": 10_000.0, "llm_output_per_million": 0.0}
    return yaml.safe_dump(found)


def setup_check(
    tmp_path: Path,
    kept: dict[str, object] | str,
    live: bool = False,
    found: dict[str, object] | None = None,
    points: str | None = None,
) -> tuple[Path, Path]:
    """Return a scratch repository whose last kept file is ``kept``, and the check's config file.

    ``kept`` is the live gate's entry, or a whole gates file. The JIT folder has the two scored
    runs' records, and the current file is ``kept`` too, with ``stats.json`` giving the gate the live
    version v3 when ``live``, or ``found``.
    """
    text = kept if isinstance(kept, str) else gates_text({STEP: kept})
    names = list(yaml.safe_load(text)["gates"])
    points = points or points_text(*names)
    folder = tmp_path / "jit"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump({"live": {"threshold": 0.5}}))
    (folder / "recipe.yaml").write_text(recipe_text())
    for found_record in runs():
        write_record(folder, found_record)
    repo, current = tmp_path / "repo", tmp_path / "current"
    for place in (repo, current):
        place.mkdir()
        (place / GATES_FILE).write_text(text)
        (place / POINTS_FILE).write_text(points)
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "kept")
    (tmp_path / "stats.json").write_text(json.dumps(found if found is not None else stats() if live else {}))
    config = {
        "folder": str(folder),
        "current": str(current),
        "read": [],
        "scored": ["run-1", "run-2"],
        "stats": str(tmp_path / "stats.json"),
        "settings": {"horizon_runs": 100},
    }
    (tmp_path / "score.json").write_text(json.dumps(config))
    return repo, tmp_path / "score.json"


def write_try(repo: Path, entry: dict[str, object]) -> None:
    (repo / GATES_FILE).write_text(gates_text({STEP: entry}))


def edit_config(config: Path, **changes: object) -> None:
    config.write_text(json.dumps({**json.loads(config.read_text()), **changes}))


async def judge(repo: Path, config: Path) -> CheckResult:
    return await check(repo, read_check_config(config), labeler=None)


FOLDER_LABELER = labeler_entry(OptimizeSettings().labeler)  # type: ignore[arg-type]
"""The JIT folder's ``optimize.labeler``, the default, as a gate's ``labeler`` holds it."""

OWN_LABELER = {"provider": "openai", "model": "gpt-5-mini", "price": {"input": 0.25, "output": 2.0}}
"""A labeler the folder never chose."""


async def test_try_labeler_must_be_folder_labeler_or_one_current_gates_file_uses(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path / "own", gate())
    write_try(repo, gate(label="llm", labeler=OWN_LABELER))
    assert (await judge(repo, config)).reasons == [
        f"the gates file isn't valid: the labeler of the gate {STEP} (openai, gpt-5-mini) is neither "
        "optimize.labeler nor one the current gates file uses"
    ]
    repriced = {**FOLDER_LABELER, "price": {**FOLDER_LABELER["price"], "input": 0.5}}  # type: ignore[dict-item]
    write_try(repo, gate(label="llm", labeler=repriced))
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("the gates file isn't valid: the labeler of the gate"), "a price nobody chose"
    write_try(repo, gate(label="llm", labeler=FOLDER_LABELER))
    assert not any("labeler of the gate" in reason for reason in (await judge(repo, config)).reasons)
    repo, config = setup_check(tmp_path / "current", gate(label="llm", labeler=OWN_LABELER))
    write_try(repo, gate(label="llm", labeler=OWN_LABELER, options=WITHOUT_LOOKUP))
    assert not any("labeler of the gate" in reason for reason in (await judge(repo, config)).reasons), (
        "the current gates file's own labeler"
    )


async def test_first_placement_without_folder_labeler_allows_no_labeler(tmp_path: Path) -> None:
    repo, config = first_placement(tmp_path)
    (tmp_path / "jit" / "config.yaml").write_text(
        yaml.safe_dump({"live": {"threshold": 0.5}, "optimize": {"labeler": None}})
    )
    write_try(repo, gate(label="llm", labeler=FOLDER_LABELER))
    (repo / POINTS_FILE).write_text(points_text(STEP))
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith(f"the gates file isn't valid: the labeler of the gate {STEP} (bedrock, ")


async def test_baseline_is_judged_without_gain_and_has_its_metrics(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate(), live=True)
    result = await judge(repo, config)
    assert result.reasons == []
    assert result.metrics["savings"] == pytest.approx(0.2) and result.metrics["gain"] == 0.0


async def test_try_that_covers_more_is_kept_when_its_gain_beats_noise(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate(options=WITHOUT_LOOKUP))
    write_try(repo, gate())
    result = await judge(repo, config)
    # No live gate, so every gate waits, expecting 2 compiles: 100 + 50 labels at 2 a run is 75 of 100 runs.
    # The lookup's $0.50 in run 2, at the assumed rate 0.5, saved for 25 of 100 runs, averaged over 2 runs.
    assert result.metrics["gain"] == pytest.approx(0.5 * 0.5 * 25 / 100 / 2)
    assert result.reasons == [], result.reasons


async def test_try_that_changes_its_question_without_gain_is_rejected_as_noise(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    write_try(repo, gate(options=UNUSED))
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("the gain over the last kept file, 0 dollars per run, isn't above 1 standard errors")


async def test_try_that_changes_only_comments_or_live_gate_fixed_text_is_kept_when_it_saves_no_less(
    tmp_path: Path,
) -> None:
    repo, config = setup_check(tmp_path, gate(options=UNUSED), live=True)
    (repo / GATES_FILE).write_text((repo / GATES_FILE).read_text() + "# evidence for the person approving\n")
    assert (await judge(repo, config)).reasons == [], "comments change nothing that pays"
    billing = {**UNUSED[-1], "tool_call": {"name": "send_message_to_user", "input": {"message": "Billing will call."}}}
    write_try(repo, gate(options=[*UNUSED[:-1], billing]))
    result = await judge(repo, config)
    assert result.reasons == [], "a live gate's fixed text, fixed, keeps its model, with no margin and no noise"
    assert result.metrics["gain"] == 0.0


async def test_fixed_text_that_matches_fewer_steps_is_rejected(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate(), live=True)
    reworded = {**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Please reboot."}}}
    write_try(repo, gate(options=[reworded, *OPTIONS[1:]]))
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("the try changes only fixed text, comments, caps, repeat, or shadow, but saves 0.075")


async def test_shadow_always_on_option_sent_back_costs_nothing_and_on_good_one_is_rejected(tmp_path: Path) -> None:
    pinned = [OPTIONS[0], {**OPTIONS[1], "shadow": "always"}, *OPTIONS[2:]]
    repo, config = setup_check(tmp_path / "sent_back", gate(), found=stats(lookup_line=shadow("sent_back")))
    write_try(repo, gate(options=pinned))
    result = await judge(repo, config)
    assert (result.reasons, result.metrics["gain"]) == ([], 0.0), "an option already sent back saved nothing"
    repo, config = setup_check(tmp_path / "good", gate(), live=True)
    write_try(repo, gate(options=pinned))
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("the try changes only fixed text, comments, caps, repeat, or shadow, but saves 0.125")


async def test_removing_shadow_always_saves_nothing_until_option_earns_answering(tmp_path: Path) -> None:
    pinned = [OPTIONS[0], {**OPTIONS[1], "shadow": "always"}, *OPTIONS[2:]]
    repo, config = setup_check(tmp_path, gate(options=pinned), found=stats(lookup_line=shadow("pinned", expected=0.9)))
    write_try(repo, gate())
    result = await judge(repo, config)
    assert (result.reasons, result.metrics["gain"]) == ([], 0.0)


async def test_try_that_breaks_rule_is_rejected_with_its_reason(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate(), live=True)
    write_try(repo, gate(calls="every_turn"))
    reasons = (await judge(repo, config)).reasons
    assert any(reason.startswith(f"the gate {STEP} moved under its own name") for reason in reasons), reasons
    leak = {**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Is 555-123-2002 yours?"}}}
    write_try(repo, gate(options=[leak, *OPTIONS[1:]]))
    reasons = (await judge(repo, config)).reasons
    assert any("555-123-2002" in reason for reason in reasons), reasons


async def test_invalid_try_and_one_that_cannot_be_judged_give_their_reasons(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    (repo / GATES_FILE).write_text("gates: {}\n")
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("the gates file isn't valid")
    write_try(repo, gate())
    edit_config(config, scored=[])
    [reason] = (await judge(repo, config)).reasons
    assert reason == "couldn't judge: score.json names no scored runs"
    edit_config(config, scored=["run-1", "missing"])
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("couldn't judge: the runs or stats can't be read")
    edit_config(config, scored=["run-1", "run-2"])
    (tmp_path / "stats.json").unlink()
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("couldn't judge: the runs or stats can't be read")


async def test_try_that_touches_live_gate_without_margin_is_rejected(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate(), live=True)
    write_try(repo, gate(options=REWORDED))
    reasons = (await judge(repo, config)).reasons
    assert any(reason.startswith(f"the revision changes live gates ({STEP})") for reason in reasons), reasons


class Down(DecisionModel):
    """A stand-in labeler that always fails."""

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        raise RuntimeError("the labeler is down")


class Labeling(DecisionModel):
    """A stand-in labeler that answers with a set label."""

    def __init__(self, label: str) -> None:
        self.label = label

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        return DecisionResult(answers={STEP_ID: self.label}, metadata=DecisionMetadata(latency_ms=1))


async def test_try_scored_while_labeler_is_down_cannot_be_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labeled = gate(label="llm", labeler={"model": "labeler-model"})
    repo, config = setup_check(tmp_path, labeled)
    folder = tmp_path / "jit"
    # Five messages in the agent's own words, which only the labeler can label.
    words = [user("Hi")]
    own = [call(words, ("send_message_to_user", {"message": f"Please try a reboot, {index}."})) for index in range(5)]
    for index, found in enumerate(own):
        write_record(folder, record(found, run=f"own-{index}"))
    edit_config(config, scored=[f"own-{index}" for index in range(5)])
    monkeypatch.setattr(coverage_module, "RETRY_WAITS", (0.0, 0.0))
    result = await check(repo, read_check_config(config), labeler=lambda _: Down())
    assert any(reason.startswith("couldn't judge: the labeler was down") for reason in result.reasons), result.reasons


async def test_check_keeps_labeler_answers_in_its_cache(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    edit_config(config, cache=str(tmp_path / "labels.json"))
    await judge(repo, config)
    assert json.loads((tmp_path / "labels.json").read_text()) == {}, "written back, empty without a labeler"


async def test_try_that_changes_setting_of_decision_points_file_is_rejected(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    points = {"points": {STEP: {"question": "What does the agent do next?", "threshold": 0.9}}}
    (repo / POINTS_FILE).write_text(yaml.safe_dump(points))
    reasons = (await judge(repo, config)).reasons
    expected = f"points.{STEP}.threshold changed; only a gate's question may change"
    assert any(expected in reason for reason in reasons), reasons


async def test_first_placement_scores_its_gates_against_none(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    (tmp_path / "current" / GATES_FILE).unlink()
    git(repo, "rm", "-q", GATES_FILE)
    git(repo, "commit", "-q", "-m", "no gates yet")
    write_try(repo, gate())
    result = await judge(repo, config)
    assert result.reasons == [], result.reasons
    assert result.metrics["gain"] == pytest.approx(result.metrics["savings"]) and result.metrics["gain"] > 0


def first_placement(tmp_path: Path) -> tuple[Path, Path]:
    """Return a scratch repository and check config of a first placement, with no gates or decision points file."""
    repo, config = setup_check(tmp_path, gate())
    for name in (GATES_FILE, POINTS_FILE):
        (tmp_path / "current" / name).unlink()
        git(repo, "rm", "-q", name)
    git(repo, "commit", "-q", "-m", "no gates yet")
    return repo, config


async def test_baseline_of_first_placement_saves_nothing_and_is_not_rejected(tmp_path: Path) -> None:
    repo, config = first_placement(tmp_path)
    result = await judge(repo, config)
    assert result.reasons == [], result.reasons
    assert result.metrics == {"savings": 0.0, "gain": 0.0, "gain_se": 0.0, "coverage": 0.0}


async def test_first_placement_try_with_decision_points_but_no_gates_file_is_rejected(tmp_path: Path) -> None:
    repo, config = first_placement(tmp_path)
    (repo / POINTS_FILE).write_text(points_text(STEP))
    result = await judge(repo, config)
    assert [reason.split(":")[0] for reason in result.reasons] == ["the gates file isn't valid"]


async def test_try_that_deletes_last_kept_gates_file_is_rejected(tmp_path: Path) -> None:
    repo, config = first_placement(tmp_path)
    write_try(repo, gate())
    (repo / POINTS_FILE).write_text(points_text(STEP))
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "a kept try")
    (repo / GATES_FILE).unlink()
    result = await judge(repo, config)
    assert [reason.split(":")[0] for reason in result.reasons] == ["the gates file isn't valid"]


async def test_try_that_deletes_current_gates_file_is_rejected(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    git(repo, "rm", "-q", GATES_FILE)
    git(repo, "commit", "-q", "-m", "the file is gone")
    result = await judge(repo, config)
    assert [reason.split(":")[0] for reason in result.reasons] == ["the gates file isn't valid"]


async def test_run_data_from_read_run_alone_is_found_too(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    write_record(tmp_path / "jit", record(call([user("Call me at 555-777-1234.")], text="Noted."), run="read-1"))
    edit_config(config, read=["read-1"])
    leak = {**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Is 555-777-1234 yours?"}}}
    write_try(repo, gate(options=[leak, *OPTIONS[1:]]))
    reasons = (await judge(repo, config)).reasons
    assert any("555-777-1234" in reason for reason in reasons), reasons


async def test_user_tools_naming_tool_no_run_had_is_refused(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate())
    tools = {"replies": ["ask_customer"], "messages": ["send_message_to_user"]}
    (repo / GATES_FILE).write_text(gates_text({STEP: gate()}, tools))
    reasons = (await judge(repo, config)).reasons
    assert any("user_tools names ask_customer, which no recorded run's agent has" in reason for reason in reasons)


def two_gates(*names: str) -> str:
    return gates_text({name: gate(calls={"user_message": "never"}) if name == "first" else gate() for name in names})


async def test_try_that_only_reorders_gates_or_switches_label_faces_noise_rule(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path / "order", two_gates("first", STEP))
    (repo / GATES_FILE).write_text(two_gates(STEP, "first"))
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("the gain over the last kept file, 0 dollars per run"), (
        "the order decides who takes a call"
    )
    repo, config = setup_check(tmp_path / "label", gate())
    write_try(repo, gate(label="llm", labeler=FOLDER_LABELER))
    [reason] = (await judge(repo, config)).reasons
    assert reason.startswith("the gain over the last kept file"), "the labeling decides which steps count"


async def test_try_that_only_changes_caps_or_repeat_is_kept(tmp_path: Path) -> None:
    repo, config = setup_check(tmp_path, gate(), live=True)
    write_try(repo, gate(max_fires=3, options=[{**OPTIONS[0], "repeat": True}, *OPTIONS[1:]]))
    assert (await judge(repo, config)).reasons == [], "the score doesn't model caps, so the person judges them"


def without_labeler(found: Any) -> Any:
    async def wrapped(root: Path, config: object, labeler: object = None, usage: object = None) -> object:
        return await found(root, config, labeler=None, usage=usage)

    return wrapped


def test_command_prints_its_metrics_first_and_exits_1_with_reason_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, config = setup_check(tmp_path, gate())
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AUTOHELIX_CALL", "gates/1")
    monkeypatch.setattr(score_module, "check", without_labeler(score_module.check))
    assert score_module.main(["--config", str(config)]) == 0
    assert "##autohelix[savings=" in capsys.readouterr().out
    write_try(repo, gate(options=UNUSED))
    assert score_module.main(["--config", str(config)]) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith("the gain over the last kept file") and any(
        line.startswith("##autohelix[") for line in lines
    )
    assert score_module.main(["--config", str(tmp_path / "missing.json")]) == 1
    assert capsys.readouterr().out.startswith("couldn't judge:")


def test_failing_check_shows_agent_no_scored_details_and_writes_them_beside_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    repo, config = setup_check(tmp_path, gate())
    edit_config(config, details=str(tmp_path / "details"))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AUTOHELIX_CALL", "gates/1")
    monkeypatch.setenv("AUTOHELIX_ITERATION", "3")
    inner = without_labeler(score_module.check)

    async def warning_check(*args: object, **kwargs: object) -> object:
        # As a labeler that fails does, quoting a scored step.
        logging.getLogger("ai_functions.experimental.jit.optimize.coverage").warning("the labeler failed on 'L1'")
        # As a library's warning does.
        warnings.warn("a library saw the step 'Is L1 down?'", UserWarning, stacklevel=1)
        return await inner(*args, **kwargs)

    monkeypatch.setattr(score_module, "check", warning_check)
    write_try(repo, gate(options=UNUSED))
    shown = warnings.showwarning
    assert score_module.main(["--config", str(config)]) == 1
    out, err = capfd.readouterr()
    assert STEP not in out and "unit:" not in out, "no gate's numbers, nor the scored steps' counts"
    assert all(line.startswith("##autohelix[") or line.startswith("the gain") for line in out.splitlines())
    assert err == "", "the labeler's warnings go to the file too"
    written = (tmp_path / "details" / "3.txt").read_text()
    assert "unit: dollars" in written and f"{STEP}: saves" in written and "failed on 'L1'" in written
    assert "Is L1 down?" in written, "a library's warning goes to the file too"
    assert warnings.showwarning is shown, "and warnings are back as they were once the check ends"


def test_try_with_user_tools_shows_agent_none_of_user_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    repo, config = setup_check(tmp_path, gate())
    edit_config(config, details=str(tmp_path / "details"))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AUTOHELIX_CALL", "gates/1")
    monkeypatch.setattr(score_module, "check", without_labeler(score_module.check))
    tools = {"replies": ["send_message_to_user"], "messages": ["send_message_to_user"]}
    (repo / GATES_FILE).write_text(gates_text({STEP: gate(calls="every_turn")}, tools))
    score_module.main(["--config", str(config)])
    out, _ = capfd.readouterr()
    # The scored runs' tool result is the user's words that the turns after it read.
    assert "Done, it restarted." not in out and "No signal" not in out
    assert all(line.startswith("##autohelix[") or line.startswith("the ") for line in out.splitlines()), out


def test_check_refuses_to_run_outside_autohelix_unless_person_passes_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, config = setup_check(tmp_path, gate())
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AUTOHELIX_CALL", raising=False)
    monkeypatch.setattr(score_module, "check", without_labeler(score_module.check))
    assert score_module.main(["--config", str(config)]) == 2
    assert "AUTOHELIX_CALL is unset" in capsys.readouterr().err
    assert score_module.main(["--config", str(config), "--outside-autohelix"]) == 0


ASK_TRAVEL = {"id": "ask_travel", "tool_call": {"name": "send_message_to_user", "input": {"message": TRAVEL}}}
ASK_AIRPLANE = {"id": "ask_airplane", "tool_call": {"name": "send_message_to_user", "input": {"message": AIRPLANE}}}


def flagged_setup(
    tmp_path: Path, helper_first: bool = False, one_session: bool = False, reboot: bool = False
) -> tuple[Path, Path]:
    """Return a check whose live gate's ``lookup_line`` was flagged, with 22 agreeing picks and 8 disagreements.

    Each pick is a session of its own, so all 30 count, and 22 of 30 have a high end of 0.81, below the
    0.85 target. In the 8 disagreements, the LLM asked about travel once and about airplane mode 7
    times, each step its own run's. With ``helper_first``, each such run has a helper agent's call
    first, whose conversation is 1, so that the main agent's step is call 1 of conversation 2. With
    ``one_session``, the 22 agreeing picks are all of one session, so that only 4 of them count. Rows
    of another version, and deferred calls, disagree too, but aren't the flagged version's audit or
    shadow picks. With ``reboot``, the LLM sent the reboot message in each disagreement, so that its
    step's label is ``ask_reboot``.
    """
    repo, config = setup_check(tmp_path, gate(), found=stats(lookup_line=shadow("sent_back")))
    folder = tmp_path / "jit"
    loaded = load_gates(write_folder(tmp_path / "question", {STEP: gate()}, checked=False))
    assert loaded is not None
    fingerprint = loaded.gates[0].question.fingerprint
    rows: list[dict[str, object]] = []
    for number in range(30):
        row = {
            "type": "llm",
            "source": "audit",
            "decision_model_answer": "lookup_line",
            "label": "lookup_line",
            "version": "v3",
            "session": "s0" if one_session and number < 22 else f"s{number}",
            "run": f"agree-{number}",
            "call": [1, 1],
            "recorded_at": "2026-12-20T00:00:00+00:00",
        }
        if number >= 22:
            message = REBOOT if reboot else TRAVEL if number == 22 else AIRPLANE
            run = f"disagree-{number}"
            main = call([user("No signal since I landed.")], ("send_message_to_user", {"message": message}))
            if helper_first:
                helper = call([user("Find the customer's plan.")], text="Plan B.", agent="helper")
                main = replace(main, conversation=2)
                write_record(folder, record(helper, main, run=run))
            else:
                write_record(folder, record(main, run=run))
            label = "ask_reboot" if reboot else "agent_tool"
            row = {**row, "label": label, "run": run, "call": [2 if helper_first else 1, 1]}
        rows.append(row)
    last = rows[-1]
    for number in range(10):
        other = {**last, "run": f"other-{number}", "session": f"o{number}"}
        rows += [{**other, "version": "v2"}, {**other, "source": "deferred"}]
    path = Store(folder).data_dir / STEP / f"{fingerprint}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    edit_config(config, flagged=[{"gate": STEP, "version": "v3", "options": ["lookup_line"]}])
    return repo, config


def flagged_reasons_of(result: CheckResult) -> list[str]:
    return [reason for reason in result.reasons if reason.startswith("the try doesn't resolve")]


@pytest.mark.parametrize(
    ("options", "resolves"),
    [
        ([OPTIONS[0], {**OPTIONS[1], "shadow": "always"}, *OPTIONS[2:]], True),
        ([*OPTIONS, ASK_TRAVEL, ASK_AIRPLANE], True),
        ([OPTIONS[0], *OPTIONS[2:]], True),
        (None, True),
        (
            [
                OPTIONS[0],
                {**OPTIONS[1], "tool_call": {"name": "send_message_to_user", "input": {"message": AIRPLANE}}},
                *OPTIONS[2:],
                ASK_TRAVEL,
            ],
            False,
        ),
        ([*OPTIONS, ASK_TRAVEL], False),
        (
            [OPTIONS[0], {**OPTIONS[1], "description": "look up a line, unless the customer is abroad"}, *OPTIONS[2:]],
            False,
        ),
        (REWORDED, False),
    ],
    ids=[
        "pins option",
        "adds options for LLM steps",
        "removes option",
        "decides no step",
        "labels step as flagged option",
        "resolves too few",
        "rewords option",
        "rewords other option",
    ],
)
async def test_try_for_flagged_gate_passes_only_if_guard_would_no_longer_send_option_back(
    tmp_path: Path, options: list[dict[str, object]] | None, resolves: bool
) -> None:
    repo, config = flagged_setup(tmp_path)
    write_try(repo, gate(calls={"user_message": "never"}) if options is None else gate(options=options))
    found = flagged_reasons_of(await judge(repo, config))
    assert (found == []) is resolves, found
    if not resolves:
        [reason] = found
        assert f"flagged option lookup_line of {STEP} (v3)" in reason and "the guard would send it back again" in reason


async def test_flagged_check_reason_gives_resolved_disagreements_and_picks_left(tmp_path: Path) -> None:
    repo, config = flagged_setup(tmp_path)
    write_try(repo, gate(options=[*OPTIONS, ASK_TRAVEL]))
    [reason] = flagged_reasons_of(await judge(repo, config))
    assert "it resolves 1 of 8, so 22 of the 29 counted picks left agree, high end 0.829" in reason


async def test_flagged_check_counts_at_most_cap_picks_of_session(tmp_path: Path) -> None:
    repo, config = flagged_setup(tmp_path, one_session=True)
    write_try(repo, gate(options=REWORDED))
    assert flagged_reasons_of(await judge(repo, config)) == [], "4 agreeing picks and 8 disagreements are fewer than 20"


async def test_disagreement_whose_step_keeps_its_old_label_is_not_resolved(tmp_path: Path) -> None:
    repo, config = flagged_setup(tmp_path, reboot=True)
    write_try(repo, gate(options=REWORDED))
    assert len(flagged_reasons_of(await judge(repo, config))) == 1, "the reboot steps are still ask_reboot's"


async def test_disagreement_is_replayed_at_its_own_agent_call(tmp_path: Path) -> None:
    repo, config = flagged_setup(tmp_path, helper_first=True)
    write_try(repo, gate(options=REWORDED))
    assert len(flagged_reasons_of(await judge(repo, config))) == 1, "the helper's call 1 isn't the main agent's"
    write_try(repo, gate(options=[*OPTIONS, ASK_TRAVEL, ASK_AIRPLANE]))
    assert flagged_reasons_of(await judge(repo, config)) == []


async def test_stop_flag_names_no_option_so_try_is_judged_on_its_savings_alone(tmp_path: Path) -> None:
    repo, config = flagged_setup(tmp_path)
    edit_config(config, flagged=[{"gate": STEP, "version": "v3"}])
    (repo / GATES_FILE).write_text((repo / GATES_FILE).read_text() + "# no fix at all\n")
    result = await judge(repo, config)
    assert result.reasons == [], "a try that saves no less passes, with no disagreement to resolve"
    assert f"flagged {STEP} (v3): the flag names no option, so no disagreements are replayed" in (
        "\n".join(result.lines)
    )


async def test_flagged_check_labels_with_gate_labeler_and_cannot_judge_while_it_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, config = flagged_setup(tmp_path)
    monkeypatch.setattr(coverage_module, "RETRY_WAITS", (0.0, 0.0))
    # A scored run the rules label alone, so that only the flagged check asks the labeler.
    reboot = record(call([user("No signal.")], ("send_message_to_user", {"message": REBOOT})), run="reboot-only")
    write_record(tmp_path / "jit", reboot)
    edit_config(config, scored=["reboot-only"])
    labeled = gate(label="llm", labeler=FOLDER_LABELER, options=[*OPTIONS, ASK_TRAVEL, ASK_AIRPLANE])
    write_try(repo, labeled)
    result = await check(repo, read_check_config(config), labeler=lambda _: Labeling("other_message"))
    assert flagged_reasons_of(result) == [], "the rules label each step before the labeler is asked"
    worded = [{**ASK_TRAVEL, "tool_call": {"name": "send_message_to_user", "input": {"message": "Abroad?"}}}]
    write_try(repo, gate(label="llm", labeler=FOLDER_LABELER, options=[*OPTIONS, *worded]))
    result = await check(repo, read_check_config(config), labeler=lambda _: Labeling("ask_travel"))
    assert flagged_reasons_of(result) == [], "the labeler maps each step to the new option"
    result = await check(repo, read_check_config(config), labeler=lambda _: Down())
    assert any(reason.startswith("couldn't judge: the labeler was down") for reason in result.reasons), result.reasons
