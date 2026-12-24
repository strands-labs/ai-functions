"""Reporting how each decision point of the JIT loop stands and what it cost."""

import dataclasses
import json
import os
from datetime import UTC, datetime, timedelta
from typing import Literal

import pytest
from decision_helpers import plan, recipe_settings

from ai_functions.experimental.jit.decision.data import LLM_ROW, write_row
from ai_functions.experimental.jit.decision.jobs import Recipe, RecipeError, write_job
from ai_functions.experimental.jit.decision.labels import label_payload
from ai_functions.experimental.jit.decision.loop import DecisionPoint
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.registry import Registry
from ai_functions.experimental.jit.decision.report import jit_report, job_gpu_hours
from ai_functions.experimental.jit.decision.states import state_budget

QUESTION = question_for(Literal["billing", "technical", "sales"])
NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
COST = {"input": 700, "output": 200, "cache_read": 100, "cache_write": 0}


def recipe(cost=None, **compile_settings):
    settings = recipe_settings()
    settings["compile"] = {"first_labels": 100, "min_split_labels": 5, **compile_settings}
    if cost is not None:
        settings["cost"] = cost
    return Recipe.from_mapping(settings)


def labeled(data, count, start=0, source="collecting", state="Ticket", extra=None):
    for n in range(start, start + count):
        payload = label_payload(
            "triage",
            "triage",
            QUESTION,
            f"{state} {n}",
            f"s-{n:04d}",
            QUESTION.names[n % 3],
            None,
            source=source,
            cost={f"llm_{kind}_tokens": value for kind, value in COST.items()},
        )
        write_row(data, QUESTION, LLM_ROW, {**payload, **(extra or {})})


def answered(data, count, start):
    with open(data / "triage" / f"{QUESTION.fingerprint}.jsonl", "a") as rows:
        for n in range(start, start + count):
            row = {"type": "decision_model", "session": f"s-{n:04d}", "cost": {"decision_model_latency_ms": 40}}
            rows.write(json.dumps(row) + "\n")


def trained_job(tmp_path, data, version, hours, gpus=2):
    """A job folder whose run took ``hours`` and ended an hour before now."""
    from ai_functions.experimental.jit.decision.jobs import CompileRequest

    devices = ",".join(str(n) for n in range(gpus))
    request = CompileRequest("triage", QUESTION, version, plan(), recipe(), data, gpus=gpus, devices=devices)
    job = write_job(request, tmp_path / "jobs")
    ended = NOW - timedelta(hours=1)
    started = ended - timedelta(hours=hours)
    (job.folder / "run.started").write_text(json.dumps({"started_at": started.isoformat(), "pid": 1}))
    (job.folder / "run.exit").write_text("0\n")
    os.utime(job.folder / "run.exit", (ended.timestamp(), ended.timestamp()))
    return job


@pytest.fixture
def world(tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    labeled(data, 100)
    job = trained_job(tmp_path, data, "v1", hours=1.5)
    with Registry.edit(models, "triage") as registry:
        registry.add_version(QUESTION.fingerprint, "base", job.adapter, {}, plan(), 0, job=str(job.folder))
        from ai_functions.experimental.jit.decision.acceptance import AcceptanceResult

        registry.record_acceptance("v1", AcceptanceResult(True, "accepted, since it is right often enough", None))
        registry.activate("v1", QUESTION.fingerprint)
        registry.record_went_live("v1", 100)
        registry.record_live_utilization("v1", 0.8)
    answered(data, 80, start=100)
    labeled(data, 20, start=180, source="deferred")
    return type("World", (), {"tmp": tmp_path, "data": data, "models": models})


def report_of(world, point_recipe=None):
    point = DecisionPoint("triage", QUESTION, point_recipe or recipe())
    return jit_report(world.models, world.data, [point], now=NOW)


def test_labels_are_counted_by_source_and_by_label_policy(world):
    labeled(world.data, 3, start=500, source="audit")
    [point] = report_of(world).points
    assert point.labels == {"collecting": 100, "deferred": 20, "audit": 3}
    assert point.counted == 123 and point.unreadable == 0 and point.shortened == 0
    [unbiased] = report_of(world, recipe(label_policy="unbiased")).points
    assert unbiased.counted == 103


def test_labels_that_export_cannot_read_or_must_shorten_are_counted(world):
    labeled(world.data, 2, start=600, extra={"label": "refund"})
    labeled(world.data, 1, start=700, extra={"session": ""})
    labeled(world.data, 4, start=800, state="x" * 100_000)
    [point] = report_of(world).points
    assert point.unreadable == 3 and point.shortened == 4


def test_states_shortened_only_for_room_taken_by_descriptions_are_counted(tmp_path):
    question = dataclasses.replace(QUESTION, descriptions=("send the ticket to the billing team " * 40, None, None))
    point_recipe = recipe()
    # A state that fits beside the options' names, but not beside their descriptions too.
    state = "x" * (state_budget(point_recipe.base_model.max_len, [(question.text, list(question.names))]) - 10)
    payload = label_payload("triage", "triage", question, state, "s-0001", "billing", None)
    write_row(tmp_path / "data", question, LLM_ROW, payload)
    point = DecisionPoint("triage", question, point_recipe)
    [reported] = jit_report(tmp_path / "models", tmp_path / "data", [point], now=NOW).points
    assert reported.counted == 1 and reported.shortened == 1


def test_calls_before_and_since_going_live_give_tokens_saved(world):
    [point] = report_of(world).points
    assert (point.before_live.calls, point.before_live.answered) == (100, 0)
    assert point.before_live.tokens_per_call == 1000
    assert (point.since_live.calls, point.since_live.answered) == (100, 80)
    assert point.since_live.tokens_per_call == 200 and point.since_live.answered_share == 0.8
    assert point.tokens_saved == 80_000


def test_job_gpu_hours_are_none_without_job_folder_or_run(tmp_path):
    assert job_gpu_hours(None) is None
    assert job_gpu_hours(str(tmp_path / "missing")) is None


def test_job_gpu_hours_are_run_hours_times_gpus(world):
    report = report_of(world)
    [point] = report.points
    [v1] = point.versions
    assert v1.gpu_hours == pytest.approx(3.0) and point.training_gpu_hours == pytest.approx(3.0)
    assert (v1.stage, v1.trigger, v1.labels, v1.live_utilization) == ("live", "first", 100, 0.8)
    assert v1.reason == "accepted, since it is right often enough"
    assert report.training_gpu_hours == pytest.approx(3.0)


def test_job_without_exit_code_counts_up_to_last_output_and_version_trained_by_hand_is_unknown(world):
    job = trained_job(world.tmp, world.data, "v2", hours=1, gpus=1)
    (job.folder / "run.exit").unlink()
    last_output = (NOW - timedelta(minutes=30)).timestamp()
    (job.folder / "commands.log").write_text("step 120\n")
    os.utime(job.folder / "commands.log", (last_output, last_output))
    with Registry.edit(world.models, "triage") as registry:
        registry.add_version(QUESTION.fingerprint, "base", job.adapter, {}, plan(), 0, job=str(job.folder))
        registry.add_version(QUESTION.fingerprint, "base", "adapters/3", {}, plan(), 0)
    [point] = report_of(world).points
    assert [version.gpu_hours for version in point.versions] == [pytest.approx(3.0), pytest.approx(1.5), None]
    assert point.training_gpu_hours == pytest.approx(4.5)


def test_decision_point_trained_by_hand_has_unknown_training_hours(tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    labeled(data, 10)
    with Registry.edit(models, "triage") as registry:
        registry.add_version(QUESTION.fingerprint, "base", "adapters/1", {}, plan(), 0)
    report = jit_report(models, data, [DecisionPoint("triage", QUESTION, recipe())], now=NOW)
    assert report.points[0].training_gpu_hours is None and report.training_gpu_hours is None
    assert "GPU-hours: training -, serving 0.00" in str(report)


def test_server_gpu_hours_come_from_history_and_running_servers(world):
    servers = world.models / "servers"
    (servers / "triage" / "v1").mkdir(parents=True)
    started = (NOW - timedelta(hours=2)).isoformat()
    history = [
        {
            "decision_point": "triage",
            "version": "v0",
            "started_at": (NOW - timedelta(hours=5)).isoformat(),
            "stopped_at": (NOW - timedelta(hours=4)).isoformat(),
            "gpus": 2,
        },
        {"decision_point": "other", "version": "v1", "started_at": started, "stopped_at": NOW.isoformat(), "gpus": 1},
    ]
    (servers / "history.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in history) + "not json\n")
    record = {"started_at": started, "node": {"devices": ["7"]}}
    (servers / "triage" / "v1" / "server.json").write_text(json.dumps(record))
    [point] = report_of(world).points
    assert point.serving_gpu_hours == pytest.approx(2 * 1 + 1 * 2)


def test_stopped_server_is_added_to_history(tmp_path):
    from ai_functions.experimental.jit.decision.serving import LocalServing, ServerRecord

    models = tmp_path / "models"
    (models / "servers" / "triage" / "v1").mkdir(parents=True)
    manager = LocalServing(tmp_path, devices="0,1")
    record = ServerRecord("triage", "v1", 8100, 999_999, None, "base", "adapter", "2026-12-02T10:00:00+00:00")
    manager._save(models, record)
    manager._stop(models, record)
    [entry] = [json.loads(line) for line in (models / "servers" / "history.jsonl").read_text().splitlines()]
    assert (entry["decision_point"], entry["version"], entry["gpus"], entry["host"]) == ("triage", "v1", 2, None)
    assert entry["started_at"] == "2026-12-02T10:00:00+00:00" and entry["stopped_at"]
    manager._stop(models, record)
    assert len((models / "servers" / "history.jsonl").read_text().splitlines()) == 1


def test_dollars_are_given_only_for_what_recipe_prices(world):
    [unpriced] = report_of(world).points
    assert unpriced.llm_dollars(unpriced.before_live) is None and unpriced.gpu_dollars is None
    assert "cost:" not in str(unpriced)
    prices = {
        "gpu_hour": 8.0,
        "llm_input_per_million": 3.0,
        "llm_output_per_million": 15.0,
        "llm_cache_read_per_million": 0.3,
    }
    [priced] = report_of(world, recipe(cost=prices)).points
    assert priced.llm_dollars(priced.before_live) == pytest.approx(100 * (700 * 3 + 200 * 15 + 100 * 0.3) / 1e6)
    assert priced.gpu_dollars == pytest.approx(3.0 * 8.0)
    assert "cost: LLM $0.51 before live, $0.10 since; GPUs $24.00" in str(priced)
    [partly] = report_of(world, recipe(cost={"gpu_hour": 8.0, "llm_input_per_million": 3.0})).points
    assert partly.llm_dollars(partly.before_live) is None and partly.gpu_dollars == pytest.approx(24.0)


@pytest.mark.parametrize(
    ("cost", "message"),
    [
        ({"gpu_hour": -1}, "cost.gpu_hour must be a number of dollars"),
        ({"llm_input_per_million": "3"}, "cost.llm_input_per_million must be a number of dollars"),
        ({"gpu": 8}, "cost has unknown settings"),
    ],
)
def test_wrong_prices_are_refused(cost, message):
    with pytest.raises(RecipeError, match=message):
        recipe(cost=cost)


def test_summary_shows_where_each_decision_point_stands(world):
    text = str(report_of(world))
    assert text.startswith("triage: live v1\n")
    assert "  labels: 120 (collecting 100, deferred 20); 120 counted; 0 unreadable; 0 shortened to fit" in text
    assert "  recent: answers " in text and "failed;" in text
    assert "  v1 live: first compile on 100 labels, 3.00 GPU-h, answered 80%; accepted" in text
    assert "  calls: 100 before live at 1,000 LLM tokens each; 100 since at 200 (80% fewer), 80% answered" in text
    assert "80,000 tokens saved" in text
    assert text.endswith("total GPU-hours: training 3.00, serving 0.00")


def test_paused_decision_point_and_one_without_versions_are_reported(tmp_path, world):
    with Registry.edit(world.models, "triage") as registry:
        registry.deactivate()
    point = DecisionPoint("urgent", question_for(bool), recipe())
    report = jit_report(world.models, world.data, [DecisionPoint("triage", QUESTION, recipe()), point], now=NOW)
    assert str(report).startswith("triage: no live version (paused)")
    urgent = report.points[1]
    assert (urgent.labels, urgent.versions, urgent.before_live, urgent.since_live) == ({}, [], None, None)


def test_totals_count_versions_of_earlier_questions_too(world):
    other = question_for(Literal["refund", "keep"])
    job = trained_job(world.tmp, world.data, "v9", hours=2, gpus=1)
    with Registry.edit(world.models, "triage") as registry:
        registry.add_version(other.fingerprint, "base", job.adapter, {}, plan(), 0, job=str(job.folder))
    report = report_of(world)
    [point] = report.points
    assert [version.id for version in point.versions] == ["v1"]
    assert point.training_gpu_hours == pytest.approx(3.0 + 2.0) and report.training_gpu_hours == pytest.approx(5.0)


def test_plan_line_gives_loop_reason_when_it_will_not_compile(world):
    labeled(world.data, 900, start=1000)
    job = trained_job(world.tmp, world.data, "v2", hours=1)
    with Registry.edit(world.models, "triage") as registry:
        registry.add_version(QUESTION.fingerprint, "base", job.adapter, {}, plan(), 0, job=str(job.folder))
    [point] = report_of(world).points
    assert point.blocked == "a compile is training"
    assert "; a compile is training" in str(point) and "compiles:" not in str(point)
    with Registry.edit(world.models, "triage") as registry:
        registry.record_failure("v2", "its job failed")
        registry.deactivate()
    [paused] = report_of(world).points
    assert paused.blocked.startswith("it is paused")


def test_running_server_gpus_are_read_from_its_record(world):
    folder = world.models / "servers" / "triage" / "v1"
    folder.mkdir(parents=True)
    record = {"started_at": (NOW - timedelta(hours=1)).isoformat(), "gpus": 2, "node": None}
    (folder / "server.json").write_text(json.dumps(record))
    [point] = report_of(world).points
    assert point.serving_gpu_hours == pytest.approx(2.0)


def test_report_stops_on_failed_jobs_where_loop_does(world):
    with Registry.edit(world.models, "triage") as registry:
        for n in (2, 3):
            job = trained_job(world.tmp, world.data, f"v{n}", hours=1)
            registry.add_version(QUESTION.fingerprint, "base", job.adapter, {}, plan(), 0, job=str(job.folder))
            registry.record_failure(f"v{n}", "its job failed")
    point = DecisionPoint("triage", QUESTION, recipe(cooldown_sessions=0))
    [default] = jit_report(world.models, world.data, [point], now=NOW).points
    assert default.blocked is None
    [strict] = jit_report(world.models, world.data, [point], now=NOW, max_job_failures=2).points
    assert strict.blocked.startswith("the last 2 jobs failed")
