"""Running the JIT loop, whose rounds follow, judge, serve, measure, and plan each decision point's compiles."""

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
from decision_helpers import FIXTURES, recipe_settings

from ai_functions.experimental.jit.config import LiveSettings
from ai_functions.experimental.jit.decision.data import LLM_ROW, write_row
from ai_functions.experimental.jit.decision.jobs import Job, JobStatus, Recipe, write_job
from ai_functions.experimental.jit.decision.labels import AUDIT, DEFERRED, label_payload
from ai_functions.experimental.jit.decision.loop import (
    DecisionPoint,
    Step,
    advance,
    follow_jobs,
    plan_and_submit,
    serve_newest,
)
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.registry import (
    ACCEPTED,
    FAILED,
    LIVE,
    REJECTED,
    RETIRED,
    TRAINING,
    Registry,
)
from ai_functions.experimental.jit.decision.serving import ServerRecord, Serving, ServingError, ServingMachineError
from ai_functions.experimental.jit.decision.trainers import JobRun

QUESTION = question_for(Literal["billing", "technical", "sales"])
LIVE_SETTINGS = LiveSettings(threshold="model", measure_sessions=4)


def recipe(**compile_settings):
    settings = recipe_settings()
    settings["compile"] = {"first_labels": 100, "min_split_labels": 5, "cooldown_sessions": 5, **compile_settings}
    return Recipe.from_mapping(settings)


class FakeTrainer:
    """A trainer that writes job folders, and finishes or fails a job when a test says so."""

    def __init__(self, jobs_dir):
        self.jobs_dir = jobs_dir
        self.outcomes = {}
        self.submitted = []

    def submit(self, request):
        job = write_job(request, self.jobs_dir)
        self.submitted.append(request.version_id)
        return job

    def finish(self, version, rejected=False):
        """Write a job's reports as HMF would, either passing ones or ones whose calibration found no threshold."""
        job = next(Job.from_folder(path) for path in self.jobs_dir.iterdir() if path.name.endswith(f"_{version}"))
        (job.folder / "adapter").mkdir(exist_ok=True)
        (job.folder / "reports").mkdir(exist_ok=True)
        reports = FIXTURES / "decision_reports"
        shutil.copy(reports / "decision_calibration.json", job.folder / "adapter")
        shutil.copy(reports / "adapter_heldout.json", job.folder / "reports")
        shutil.copy(reports / "base_heldout.json", job.folder / "reports")
        if rejected:
            calibration = job.folder / "adapter" / "decision_calibration.json"
            report = json.loads(calibration.read_text())
            report["gate"]["thresholds"]["choice"] = None
            calibration.write_text(json.dumps(report))
        self.outcomes[version] = JobStatus.DONE

    def fail(self, version, reason="its commands exited with status 3"):
        self.outcomes[version] = (JobStatus.FAILED, reason)

    def status(self, job):
        return self.run_of(job).status

    def run_of(self, job):
        outcome = self.outcomes.get(job.version_id, JobStatus.RUNNING)
        if isinstance(outcome, tuple):
            return JobRun(outcome[0], outcome[1], "the end of the log")
        return JobRun(outcome)


class FakeServing:
    """A stand-in serving manager for these tests, which starts no servers and makes a version live at once.

    A test makes it fail the way a real serving manager does. A version in ``failing`` raises the
    ``ServingError`` of a server that did not start, and ``machine_down`` raises the
    ``ServingMachineError`` that ``LocalServing`` and ``SSHServing`` raise when the machine that
    serves cannot be reached or lacks what servers need.
    """

    def __init__(self):
        self.failing = set()
        self.machine_down = False
        self.served = []
        self.stopped = []

    def serve(self, models_dir, decision_point, version_id, fingerprint):
        if self.machine_down:
            raise ServingMachineError("user@node.example cannot be reached")
        if version_id in self.failing:
            raise ServingError(f"{decision_point} {version_id} cannot be served (the server exited)")
        with Registry.edit(models_dir, decision_point) as registry:
            registry.activate(version_id, fingerprint)
        self.served.append(version_id)
        url = f"http://127.0.0.1:{8100 + len(self.served)}"
        return Serving(decision_point, version_id, fingerprint, url, 2048, datetime.now(UTC).isoformat())

    def tidy(self, models_dir):
        stopped, self.stopped = self.stopped, []
        return stopped


@pytest.fixture
def world(tmp_path):
    data = tmp_path / "data"
    return type(
        "World",
        (),
        {
            "models": tmp_path / "models",
            "data": data,
            "trainer": FakeTrainer(tmp_path / "jobs"),
            "serving": FakeServing(),
            "point": DecisionPoint("triage", QUESTION, recipe(), LIVE_SETTINGS),
            "sessions": [0],
        },
    )


def label_sessions(world, count, source="collecting", per_session=2):
    """Record labeled calls for some new sessions."""
    for _ in range(count):
        n = world.sessions[0]
        world.sessions[0] += 1
        for m in range(per_session):
            payload = label_payload(
                "triage",
                "triage",
                QUESTION,
                f"Ticket {m} of session {n}",
                f"s-{n:04d}",
                QUESTION.names[(n + m) % 3],
                QUESTION.names[(n + m) % 3] if source != "collecting" else None,
                source=source,
            )
            write_row(world.data, QUESTION, LLM_ROW, payload)


def answered_sessions(world, count, answered=2, deferred=0):
    """Record sessions in which the live version answered some calls and deferred others to the LLM."""
    rows = world.data / "triage" / f"{QUESTION.fingerprint}.jsonl"
    for _ in range(count):
        n = world.sessions[0]
        world.sessions[0] += 1
        with open(rows, "a") as file:
            for _ in range(answered):
                file.write(json.dumps({"type": "decision_model", "session": f"s-{n:04d}", "answer": "billing"}) + "\n")
        if deferred:
            for m in range(deferred):
                payload = label_payload(
                    "triage", "triage", QUESTION, f"Ticket {m} of {n}", f"s-{n:04d}", "sales", "billing", DEFERRED
                )
                write_row(world.data, QUESTION, LLM_ROW, payload)


def round_of(world, **settings):
    return advance(world.models, world.data, [world.point], world.trainer, world.serving, **settings)


def actions(done):
    return [(step.action, step.version) for step in done.steps]


def registry(world):
    return Registry.load(world.models, "triage")


def test_nothing_happens_before_first_compile_is_due(world):
    label_sessions(world, 10)
    done = round_of(world)
    assert done.steps == [] and done.live == {"triage": None} and done.training == {"triage": []}
    assert done.planned == {"triage": "only 20 of the 100 labels for the first compile are recorded"}


def test_first_compile_is_submitted_once_enough_labels_are_recorded(world):
    label_sessions(world, 50)
    done = round_of(world)
    [(action, version)] = actions(done)
    assert (action, version) == ("submitted", "v1")
    assert "a first compile" in done.steps[0].detail
    v1 = registry(world).version("v1")
    assert v1.stage == TRAINING and v1.job is not None and Path(v1.job).is_dir()
    assert done.training == {"triage": ["v1"]}


def test_job_in_training_is_followed_and_never_submitted_twice(world):
    label_sessions(world, 50)
    round_of(world)
    label_sessions(world, 50)
    assert round_of(world).steps == []
    assert world.trainer.submitted == ["v1"]


def submitted_at(world, moment):
    """Move the registry's time of every version to ``moment``, as if they were submitted then."""
    path = world.models / "triage.json"
    content = json.loads(path.read_text())
    for version in content["versions"]:
        version["created_at"] = moment.isoformat()
    path.write_text(json.dumps(content))


def test_unfinished_jobs_are_reported_only_when_asked(world):
    label_sessions(world, 50)
    round_of(world)
    assert follow_jobs(world.models, world.point, world.trainer) == []
    [step] = follow_jobs(world.models, world.point, world.trainer, unfinished=True)
    assert step == Step("triage", "training", "v1", "its job is running (submitted less than a minute ago)")
    world.trainer.outcomes["v1"] = JobStatus.WAITING
    # The time is in minutes below an hour, in hours up to 48 hours, and in days after.
    for elapsed, ago in [
        (timedelta(minutes=6), "6 minutes ago"),
        (timedelta(hours=47, minutes=59), "47 hours ago"),
        (timedelta(days=3, hours=5), "3 days ago"),
    ]:
        submitted_at(world, datetime.now(UTC) - elapsed - timedelta(seconds=5))
        [step] = follow_jobs(world.models, world.point, world.trainer, unfinished=True)
        assert (step.action, step.detail) == ("waiting", f"its job is waiting to be run (submitted {ago})")
    # A round's steps are only what it did, so a job still training is never one of them.
    assert round_of(world).steps == []


def test_finished_job_is_judged_served_and_goes_live(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    done = round_of(world)
    assert actions(done) == [("accepted", "v1"), ("live", "v1")]
    assert "served at http://127.0.0.1:8101" in done.steps[1].detail
    v1 = registry(world).version("v1")
    assert (v1.stage, v1.accepted, registry(world).active) == (LIVE, True, "v1")
    assert v1.live_from_row == 100 and done.live == {"triage": "v1"}


def test_rejected_version_is_never_served(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1", rejected=True)
    done = round_of(world)
    assert actions(done) == [("rejected", "v1")]
    assert registry(world).version("v1").stage == REJECTED and world.serving.served == []


def test_failed_job_is_recorded_with_its_reason_and_later_compile_is_planned(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.fail("v1")
    done = round_of(world)
    assert actions(done) == [("failed", "v1")]
    v1 = registry(world).version("v1")
    assert (v1.stage, v1.accepted) == (FAILED, False)
    assert v1.acceptance["reason"] == "its job failed (its commands exited with status 3)"
    label_sessions(world, 2)
    waiting = round_of(world)
    assert (
        waiting.steps == []
        and waiting.planned["triage"] == "only 2 of the 5 sessions of the cooldown have passed since a failed job"
    )
    label_sessions(world, 3)
    done = round_of(world)
    assert actions(done) == [("submitted", "v2")] and "a first compile" in done.steps[0].detail


def test_three_consecutive_failed_jobs_stop_further_submissions(world):
    label_sessions(world, 50)
    for version in ("v1", "v2", "v3"):
        assert ("submitted", version) in actions(round_of(world))
        world.trainer.fail(version)
        round_of(world)
        label_sessions(world, 5)
    stalled = round_of(world)
    assert stalled.steps == [] and "the last 3 jobs failed" in stalled.planned["triage"]
    assert world.trainer.submitted == ["v1", "v2", "v3"]


def test_machine_that_cannot_serve_does_not_count_against_version(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    world.serving.machine_down = True
    for _ in range(3):
        steps = round_of(world, max_serve_failures=2).steps
        assert ("error", None) in [(step.action, step.version) for step in steps]
        assert "ServingMachineError: user@node.example cannot be reached" in steps[-1].detail
    v1 = registry(world).version("v1")
    assert (v1.stage, v1.serve_failures, registry(world).active) == (ACCEPTED, 0, None)
    world.serving.machine_down = False
    assert actions(round_of(world, max_serve_failures=2)) == [("live", "v1")]


def test_server_that_fails_is_tried_again_and_then_given_up(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    world.serving.failing.add("v1")
    first = round_of(world, max_serve_failures=2)
    assert actions(first) == [("accepted", "v1"), ("serve_failed", "v1")]
    assert "1 of 2 tries" in first.steps[1].detail
    assert actions(round_of(world, max_serve_failures=2)) == [("serve_failed", "v1")]
    assert round_of(world, max_serve_failures=2).steps == []
    v1 = registry(world).version("v1")
    assert (v1.stage, v1.serve_failures, registry(world).active) == (ACCEPTED, 2, None)
    assert "the server exited" in v1.serve_error


def test_newer_accepted_version_replaces_live_version(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    answered_sessions(world, 10, answered=1, deferred=1)
    label_sessions(world, 120, source=AUDIT, per_session=1)
    assert ("submitted", "v2") in actions(round_of(world))
    world.trainer.finish("v2")
    done = round_of(world)
    assert ("accepted", "v2") in actions(done) and ("live", "v2") in actions(done)
    assert registry(world).active == "v2"
    assert [v.stage for v in registry(world).versions] == [RETIRED, LIVE]


def test_agreement_compile_is_submitted_when_live_version_agrees_less(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    for n in range(30):
        session = f"a-{n:04d}"
        answer = "sales" if n < 10 else "billing"
        payload = label_payload("triage", "triage", QUESTION, f"Ticket of {session}", session, "sales", answer, AUDIT)
        write_row(world.data, QUESTION, LLM_ROW, payload)
    done = round_of(world)
    [step] = [step for step in done.steps if step.action == "submitted"]
    assert step.version == "v2"
    assert step.detail.startswith("an agreement compile in ")
    assert ", since the live version agreed with the LLM on 10 of 30 recent audits (33.3%)" in step.detail


def test_share_of_calls_live_version_answers_is_measured_after_its_first_sessions(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    answered_sessions(world, 3, answered=3, deferred=1)
    assert round_of(world).steps == []
    answered_sessions(world, 1, answered=3, deferred=1)
    done = round_of(world)
    assert actions(done) == [("measured", "v1")]
    assert registry(world).version("v1").live_utilization == pytest.approx(0.75)
    assert "75% of the calls it was asked over its first 4 sessions" in done.steps[0].detail
    answered_sessions(world, 4)
    assert not any(action == "measured" for action, _ in actions(round_of(world)))


def test_version_of_another_question_is_never_served(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    other = question_for(Literal["refund", "keep"])
    point = DecisionPoint("triage", other, recipe(), LIVE_SETTINGS)
    assert serve_newest(world.models, world.data, point, world.serving) == []
    assert follow_jobs(world.models, point, world.trainer)[0].action == "accepted"
    assert serve_newest(world.models, world.data, point, world.serving) == []


def test_retired_servers_that_serving_manager_stopped_are_reported(world):
    world.serving.stopped = [ServerRecord("triage", "v1", 8101, 1, None, "base", "adapter", "now")]
    done = round_of(world)
    assert actions(done) == [("stopped", "v1")]


def test_restarted_loop_picks_up_from_registry(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    fresh = FakeTrainer(world.trainer.jobs_dir)
    fresh.outcomes = dict(world.trainer.outcomes)
    done = advance(world.models, world.data, [world.point], fresh, FakeServing())
    assert actions(done) == [("accepted", "v1"), ("live", "v1")] and fresh.submitted == []


def test_each_decision_point_is_advanced_on_its_own(world):
    label_sessions(world, 50)
    other = DecisionPoint("urgent", question_for(bool), recipe(), LIVE_SETTINGS)
    done = advance(world.models, world.data, [world.point, other], world.trainer, world.serving)
    assert actions(done) == [("submitted", "v1")]
    assert done.live == {"triage": None, "urgent": None} and done.training == {"triage": ["v1"], "urgent": []}


def test_plan_and_submit_alone_submits_only_due_compile(world):
    label_sessions(world, 10)
    assert plan_and_submit(world.models, world.data, world.point, world.trainer) == (
        [],
        "only 20 of the 100 labels for the first compile are recorded",
    )
    label_sessions(world, 40)
    [step], reason = plan_and_submit(world.models, world.data, world.point, world.trainer)
    assert (step.action, step.version) == ("submitted", "v1") and reason.startswith("100 labels reached")
    assert plan_and_submit(world.models, world.data, world.point, world.trainer) == ([], "a compile is training")


def test_stopped_decision_point_stays_on_llm_until_version_is_made_live_again(world):
    from ai_functions.experimental.jit.decision.serving import stop_serving

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    stop_serving(world.models, "triage")
    label_sessions(world, 200)
    for _ in range(2):
        paused = round_of(world)
        assert paused.steps == [] and paused.live == {"triage": None}
        assert paused.planned["triage"].startswith("it is paused")
    assert world.serving.served == ["v1"] and world.trainer.submitted == ["v1"]
    world.serving.serve(world.models, "triage", "v1", QUESTION.fingerprint)
    assert not registry(world).paused
    assert ("submitted", "v2") in actions(round_of(world))


def test_paused_decision_point_still_has_its_running_jobs_judged(world):
    label_sessions(world, 50)
    round_of(world)
    with Registry.edit(world.models, "triage") as edited:
        edited.deactivate()
    world.trainer.finish("v1")
    assert actions(round_of(world)) == [("accepted", "v1")]
    assert registry(world).active is None


def test_error_in_one_decision_point_does_not_stop_others_or_tidying(world):
    label_sessions(world, 50)
    round_of(world)
    shutil.rmtree(Path(registry(world).version("v1").job))
    world.serving.stopped = [ServerRecord("urgent", "v1", 8101, 1, None, "base", "adapter", "now")]
    other = DecisionPoint("urgent", question_for(bool), recipe(), LIVE_SETTINGS)
    done = advance(world.models, world.data, [world.point, other], world.trainer, world.serving)
    [error] = [step for step in done.steps if step.action == "error"]
    assert error.decision_point == "triage" and "FileNotFoundError" in error.detail
    assert ("stopped", "v1") in actions(done) and "urgent" in done.planned


def test_first_measurement_covers_only_first_sessions_however_late_it_runs(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    answered_sessions(world, 4, answered=3, deferred=1)
    answered_sessions(world, 6, answered=0, deferred=4)
    [step] = [step for step in round_of(world).steps if step.action == "measured"]
    assert registry(world).version("v1").live_utilization == pytest.approx(0.75)
    assert "over its first 4 sessions" in step.detail


def test_decision_point_stopped_before_any_version_is_resumed_and_compiles(world):
    from ai_functions.experimental.jit.decision.serving import LocalServing, stop_serving

    stop_serving(world.models, "triage")
    label_sessions(world, 50)
    assert round_of(world).planned["triage"].startswith("it is paused")
    LocalServing(world.models).resume(world.models, "triage")
    assert actions(round_of(world)) == [("submitted", "v1")]


def test_after_resume_stopped_version_is_not_served_again_but_next_accepted_one_is(world):
    from ai_functions.experimental.jit.decision.serving import stop_serving

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    stop_serving(world.models, "triage")
    with Registry.edit(world.models, "triage") as edited:
        edited.resume()
    assert not any(action == "live" for action, _ in actions(round_of(world)))
    assert registry(world).version("v1").stage == "stopped" and registry(world).active is None
    label_sessions(world, 800)
    assert ("submitted", "v2") in actions(round_of(world))
    world.trainer.finish("v2")
    assert ("live", "v2") in actions(round_of(world))
    assert [v.stage for v in registry(world).versions] == ["stopped", "live"]


def failed_sessions(world, count, calls=4):
    """Record sessions in which every call to the live version failed, as when its server is down."""
    for _ in range(count):
        n = world.sessions[0]
        world.sessions[0] += 1
        for m in range(calls):
            payload = label_payload(
                "triage",
                "triage",
                QUESTION,
                f"Ticket {m} of {n}",
                f"s-{n:04d}",
                "sales",
                None,
                "fallback",
                fallback_reason="error",
            )
            write_row(world.data, QUESTION, LLM_ROW, payload)


def test_first_measurement_skips_sessions_in_which_too_many_calls_failed(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    failed_sessions(world, 2)
    answered_sessions(world, 3, answered=3, deferred=1)
    assert round_of(world).steps == []
    answered_sessions(world, 1, answered=3, deferred=1)
    [step] = [step for step in round_of(world).steps if step.action == "measured"]
    assert registry(world).version("v1").live_utilization == pytest.approx(0.75)
    assert (
        "over 4 sessions, starting after its first 2 (in each earlier window, more than 5% of calls failed)"
        in step.detail
    )


def test_rejected_version_judged_again_under_lower_target_is_served(world):
    from ai_functions.experimental.jit.decision.loop import rejudge

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    strict = DecisionPoint("triage", QUESTION, recipe_with_target(0.999), LIVE_SETTINGS)
    advance(world.models, world.data, [strict], world.trainer, world.serving)
    assert registry(world).version("v1").stage == "rejected" and world.serving.served == []
    step = rejudge(world.models, world.point, "v1")
    assert (step.action, step.version) == ("accepted", "v1") and step.detail.startswith("judged again (accepted")
    assert ("live", "v1") in actions(round_of(world))


def test_accepted_version_judged_again_under_higher_target_is_rejected(world):
    from ai_functions.experimental.jit.decision.loop import rejudge

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    world.serving.failing.add("v1")
    round_of(world)
    strict = DecisionPoint("triage", QUESTION, recipe_with_target(0.999), LIVE_SETTINGS)
    assert rejudge(world.models, strict, "v1").action == "rejected"
    assert registry(world).version("v1").stage == "rejected"


def test_live_version_failed_version_and_version_without_job_are_never_judged_again(world):
    from ai_functions.experimental.jit.decision.loop import rejudge

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    with pytest.raises(ValueError, match="is live, so it is not judged again"):
        rejudge(world.models, world.point, "v1")
    label_sessions(world, 800, source=AUDIT, per_session=1)
    round_of(world)
    world.trainer.fail("v2")
    round_of(world)
    with pytest.raises(ValueError, match="left no reports to judge"):
        rejudge(world.models, world.point, "v2")
    with Registry.edit(world.models, "triage") as edited:
        edited.add_version(QUESTION.fingerprint, "base", "adapters/3", {}, _plan(), 0)
    with pytest.raises(ValueError, match="has no job"):
        rejudge(world.models, world.point, "v3")


def recipe_with_target(target):
    settings = recipe_settings()
    settings["compile"] = {"first_labels": 100, "min_split_labels": 5, "cooldown_sessions": 5}
    settings["acceptance"] = {**settings["acceptance"], "target": target}
    return Recipe.from_mapping(settings)


def _plan():
    from ai_functions.experimental.jit.decision.planner import CompilePlan

    return CompilePlan(
        compile=True,
        trigger="growth",
        reason="",
        labels=900,
        split_labels={},
        sessions=500,
        utilization=None,
        agreement=None,
        audits=0,
        continue_from=None,
    )


def test_judging_stopped_version_again_never_makes_it_live(world):
    from ai_functions.experimental.jit.decision.loop import rejudge
    from ai_functions.experimental.jit.decision.serving import stop_serving

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    stop_serving(world.models, "triage")
    with Registry.edit(world.models, "triage") as edited:
        edited.resume()
    assert rejudge(world.models, world.point, "v1").action == "accepted"
    assert registry(world).version("v1").stage == "stopped"
    assert not any(action == "live" for action, _ in actions(round_of(world)))


def test_version_of_another_question_is_not_judged_again(world):
    from ai_functions.experimental.jit.decision.loop import rejudge

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    other = DecisionPoint("triage", question_for(Literal["refund", "keep"]), recipe(), LIVE_SETTINGS)
    with pytest.raises(ValueError, match="was trained on the question"):
        rejudge(world.models, other, "v1")


def test_finished_job_is_judged_with_its_files_to_compare_with_live_version(world, monkeypatch):
    import ai_functions.experimental.jit.decision.loop as loop

    seen = []
    judge = loop.check_acceptance

    def recording(*args):
        seen.append(args[5])
        return judge(*args)

    monkeypatch.setattr(loop, "check_acceptance", recording)
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    assert seen == [None], "a first compile has no live version to compare with"


def test_excluded_sessions_never_count_toward_compile_or_reach_its_training_data(world):
    from dataclasses import replace

    label_sessions(world, 50)
    left_out = frozenset(f"s-{n:04d}" for n in range(10))
    world.point = replace(world.point, exclude_sessions=left_out)
    done = round_of(world)
    assert actions(done) == [], "the sessions left out leave 80 of the 100 labels"
    assert done.planned == {"triage": "only 80 of the 100 labels for the first compile are recorded"}
    label_sessions(world, 10)
    [(action, version)] = actions(round_of(world))
    assert (action, version) == ("submitted", "v1")
    job = Job.from_folder(Path(registry(world).version("v1").job))
    states = [
        json.loads(line)["state"]
        for path in (job.folder / "data").rglob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert len(states) == 100 and not any(state.endswith(("session 0", "session 9")) for state in states)


OTHER = question_for(Literal["refund", "keep", "escalate"])
"""The triage question after an edit, which has a fingerprint of its own."""


def label_other(world, count):
    """Record labeled calls of the edited question for some new sessions."""
    for _ in range(count):
        n = world.sessions[0]
        world.sessions[0] += 1
        for m in range(2):
            payload = label_payload(
                "triage", "triage", OTHER, f"Ticket {m} of session {n}", f"s-{n:04d}", OTHER.names[(n + m) % 3], None
            )
            write_row(world.data, OTHER, LLM_ROW, payload)


def test_serving_follows_fingerprint_and_rollback_serves_retired_version_of_restored_question(world):
    from dataclasses import replace

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    assert registry(world).active == "v1"
    # The question changes, and its own first compile goes live, retiring v1.
    world.point = replace(world.point, question=OTHER)
    label_other(world, 50)
    round_of(world)
    world.trainer.finish("v2")
    round_of(world)
    assert registry(world).active == "v2" and registry(world).version("v1").stage == RETIRED
    # A rollback restores the first question, whose last live version, now retired, is served again.
    world.point = replace(world.point, question=QUESTION)
    assert ("live", "v1") in actions(round_of(world))
    assert registry(world).active == "v1" and registry(world).version("v2").stage == RETIRED


def test_rollback_never_serves_stopped_version_of_restored_question(world):
    from dataclasses import replace

    from ai_functions.experimental.jit.decision.serving import stop_serving

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    stop_serving(world.models, "triage")
    with Registry.edit(world.models, "triage") as edited:
        edited.resume()
    world.point = replace(world.point, question=OTHER)
    label_other(world, 50)
    round_of(world)
    world.trainer.finish("v2")
    round_of(world)
    assert registry(world).active == "v2"
    world.point = replace(world.point, question=QUESTION)
    round_of(world)
    assert registry(world).active == "v2", "the stopped v1 is never served again by the loop"
    assert registry(world).version("v1").stage == "stopped" and world.serving.served == ["v1", "v2"]


def test_finished_job_with_unreadable_reports_is_judged_later_and_failed_after_three_rounds(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    job = Job.from_folder(Path(registry(world).version("v1").job))
    calibration = job.folder / "adapter" / "decision_calibration.json"
    kept = calibration.read_text()
    calibration.write_text("{not json")
    done = round_of(world)
    assert actions(done)[0] == ("unjudged", "v1") and registry(world).version("v1").stage == TRAINING
    calibration.write_text(kept)
    assert ("accepted", "v1") in actions(round_of(world)), "readable reports are judged as usual"


def test_reports_unreadable_for_three_rounds_fail_version_rather_than_reject_it(world):
    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    job = Job.from_folder(Path(registry(world).version("v1").job))
    (job.folder / "adapter" / "decision_calibration.json").write_text("{not json")
    found = [actions(round_of(world))[0] for _ in range(3)]
    assert found == [("unjudged", "v1"), ("unjudged", "v1"), ("failed", "v1")]
    assert registry(world).version("v1").stage == FAILED, "failed, not rejected"


def test_resume_after_stop_never_serves_retired_version_but_next_accepted_one(world):
    from ai_functions.experimental.jit.decision.serving import stop_serving

    label_sessions(world, 50)
    round_of(world)
    world.trainer.finish("v1")
    round_of(world)
    answered_sessions(world, 10, answered=1, deferred=1)
    label_sessions(world, 120, source=AUDIT, per_session=1)
    round_of(world)
    world.trainer.finish("v2")
    round_of(world)
    assert [v.stage for v in registry(world).versions] == [RETIRED, LIVE]
    stop_serving(world.models, "triage")
    with Registry.edit(world.models, "triage") as edited:
        edited.resume()
    for _ in range(2):
        assert not any(action == "live" for action, _ in actions(round_of(world))), (
            "v1, which v2 replaced, stays retired"
        )
    assert registry(world).active is None and [v.stage for v in registry(world).versions] == [RETIRED, "stopped"]
    label_sessions(world, 800)
    assert ("submitted", "v3") in actions(round_of(world))
    world.trainer.finish("v3")
    assert ("live", "v3") in actions(round_of(world))
