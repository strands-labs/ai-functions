"""``jit report``, what JIT did in each run and for each version, from the runs' records alone."""

import json
from pathlib import Path

import pytest

from ai_functions.experimental.jit import report as report_module
from ai_functions.experimental.jit.__main__ import main
from ai_functions.experimental.jit.report import report
from ai_functions.experimental.jit.store import Store

GATE = "next_step"
FUNCTION = "route"


def llm_step(
    point: str, number: int, tokens: int, version: str | None = "v1", gate: bool = True
) -> list[dict[str, object]]:
    """Return the lines of a step the LLM answered, its label and, at a gate, its model call."""
    label: dict[str, object] = {
        "kind": "decision",
        "event": "decision_label",
        "decision_point": point,
        "answered_by": "llm",
        "label": "billing",
        "cost": {"llm_input_tokens": tokens, "llm_output_tokens": tokens // 10},
    }
    if version is not None:
        label["version"] = version
    if not gate:
        return [label]
    label["call"] = [1, number]
    call = {"kind": "model_call", "conversation": 1, "call": number, "messages": [], "answered_by": "llm"}
    return [label, call]


def model_step(point: str, number: int, version: str = "v1", gate: bool = True) -> list[dict[str, object]]:
    """Return the lines of a step a decision model answered, its answer and, at a gate, its model call."""
    answer: dict[str, object] = {
        "kind": "decision",
        "event": "decision_model",
        "decision_point": point,
        "answered_by": "decision_model",
        "answer": "billing",
        "version": version,
        "cost": {"decision_model_latency_ms": 5},
    }
    if not gate:
        return [answer]
    answer["call"] = [1, number]
    call = {"kind": "model_call", "conversation": 1, "call": number, "messages": [], "answered_by": "decision_model"}
    return [answer, call]


def write_run(
    folder: Path, run: str, lines: list[dict[str, object]], reward: float | None = None, **start: object
) -> None:
    """Write a run's record, its start, its lines, its reward, and its end."""
    head = {"kind": "run_started", "at": f"2026-12-21T00:00:{run[-2:]}+00:00", "run": run, "session": run, **start}
    tail = [] if reward is None else [{"kind": "reward", "value": reward}]
    rows = [
        head,
        *lines,
        *tail,
        {"kind": "run_ended", "status": "ok", "tokens": {"input_tokens": 9, "output_tokens": 2}},
    ]
    path = Store(folder).runs_dir / f"{run}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_run_counts_steps_decision_model_answers_and_llm_calls(tmp_path: Path) -> None:
    # An audited step has the decision model's event, which says nobody answered, beside the LLM's label.
    audited = {"kind": "decision", "event": "decision_model", "decision_point": GATE, "outcome": "audited"}
    write_run(
        tmp_path,
        "r01",
        [
            audited,
            *llm_step(GATE, 1, 100),
            *model_step(GATE, 2),
            *model_step(GATE, 3),
            *llm_step(FUNCTION, 0, 40, gate=False),
        ],
    )
    [found] = report(tmp_path).runs
    assert (found.steps, found.by_model, found.llm_calls) == (4, 2, 2)
    assert found.tokens == {"input_tokens": 9, "output_tokens": 2}, "the run's own tokens, as its end recorded them"
    assert found.share == 0.5
    assert found.versions == (f"{GATE}:v1", f"{FUNCTION}:v1")


def test_saved_tokens_are_estimated_at_mean_of_llm_steps_of_same_decision_point(tmp_path: Path) -> None:
    write_run(tmp_path, "r01", [*llm_step(GATE, 1, 100), *llm_step(GATE, 2, 300), *model_step(GATE, 3)])
    write_run(tmp_path, "r02", [*llm_step(FUNCTION, 0, 40, gate=False), *model_step(FUNCTION, 0, gate=False)])
    first, second = report(tmp_path).runs
    assert first.saved_tokens == {
        "input_tokens": 200,
        "output_tokens": 20,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }
    assert second.saved_tokens["input_tokens"] == 40, "a function's saved step is put at its own LLM steps' mean"


def test_version_totals_leave_out_evaluation_runs_and_split_reward_by_exploration(tmp_path: Path) -> None:
    write_run(tmp_path, "r01", [*model_step(GATE, 1)], reward=1.0, explored=False)
    write_run(tmp_path, "r02", [*model_step(GATE, 1)], reward=0.0, explored=False)
    write_run(tmp_path, "r03", [*llm_step(GATE, 1, 10)], reward=1.0, explored=True)
    write_run(tmp_path, "r04", [*model_step(GATE, 1)], reward=0.0, evaluation=True)
    found = report(tmp_path)
    [version] = found.versions
    assert (version.point, version.version, version.runs, version.explored_runs) == (GATE, "v1", 3, 1)
    assert (version.unexplored_reward, version.unexplored_rewarded) == (0.5, 2)
    assert (version.explored_reward, version.explored_rewarded) == (1.0, 1)
    assert (version.steps, version.by_model) == (3, 2)
    assert (found.evaluation_runs, found.evaluation_reward) == (1, 0.0)


def test_labeler_calls_count_toward_their_run_and_their_gate_version(tmp_path: Path) -> None:
    labeler = {"kind": "labeler", "gate": GATE, "model": "small", "label": "billing", "tokens": {"input_tokens": 7}}
    other = {**labeler, "gate": "triage"}
    write_run(tmp_path, "r01", [*llm_step(GATE, 1, 10), labeler, labeler, other])
    found = report(tmp_path)
    assert (found.runs[0].labeler_calls, found.runs[0].labeler_tokens) == (3, {"input_tokens": 21})
    assert (found.versions[0].labeler_calls, found.versions[0].labeler_tokens) == (2, {"input_tokens": 14})


def test_last_reports_only_newest_runs(tmp_path: Path) -> None:
    for number in range(1, 4):
        write_run(tmp_path, f"r0{number}", [*llm_step(GATE, 1, 10)])
    assert [found.run for found in report(tmp_path, last=2).runs] == ["r02", "r03"]


def test_saved_tokens_of_run_are_same_with_and_without_last(tmp_path: Path) -> None:
    write_run(tmp_path, "r01", [*llm_step(GATE, 1, 1000)])
    write_run(tmp_path, "r02", [*llm_step(GATE, 1, 100), *model_step(GATE, 2)])
    every = {found.run: found.saved_tokens for found in report(tmp_path).runs}
    [newest] = report(tmp_path, last=1).runs
    assert newest.saved_tokens == every["r02"] and newest.saved_tokens["input_tokens"] == 550


def test_json_gives_same_rows_with_their_share(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "r01", [*llm_step(GATE, 1, 10), *model_step(GATE, 2)], reward=1.0)
    assert main(["report", str(tmp_path), "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(json.dumps(report(tmp_path).as_json()))
    assert printed["runs"][0]["run"] == "r01" and printed["runs"][0]["share"] == 0.5
    assert printed["versions"][0]["unexplored_reward"] == 1.0


def test_jit_report_prints_line_per_run_and_per_version(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "r01", [*llm_step(GATE, 1, 10), *model_step(GATE, 2)], reward=1.0)
    assert report_module.main([str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("r01  run  2 steps, 1 by a decision model (50%), 1 LLM calls")
    assert lines[2] == "by version, evaluation runs left out:"
    assert lines[3].startswith(f"  {GATE} v1  1 runs (0 explored), 2 steps, 1 answered (50%)")


def test_run_that_reported_no_reward_counts_toward_no_mean(tmp_path: Path) -> None:
    write_run(tmp_path, "r01", [*model_step(GATE, 1)])
    [version] = report(tmp_path).versions
    assert (version.unexplored_reward, version.unexplored_rewarded) == (None, 0)
