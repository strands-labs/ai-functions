"""Recording each decision point's model versions, with activation and rollback."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from ai_functions.experimental.jit.decision.acceptance import AcceptanceResult, ReportNumbers
from ai_functions.experimental.jit.decision.planner import CompilePlan, CompileRules, CompileState, plan_compile
from ai_functions.experimental.jit.decision.registry import Registry, RegistryError

QUESTION = "a" * 16
OTHER_QUESTION = "b" * 16


def plan(trigger="first", labels=1000, sessions=300):
    return CompilePlan(
        compile=True,
        trigger=trigger,
        reason="",
        labels=labels,
        split_labels={},
        sessions=sessions,
        utilization=None,
        agreement=None,
        audits=0,
        continue_from=None,
    )


ACCEPTED = AcceptanceResult(True, "accepted", ReportNumbers("choice", 0.83, 144, 96, 0.979, 0.903, 0.42))
REJECTED = AcceptanceResult(False, "rejected: calibration found no threshold", None)


def trained(registry, fingerprint=QUESTION, result=ACCEPTED, split_seed=0, **plan_settings):
    version = registry.add_version(
        fingerprint, "base-model", f"adapters/{len(registry.versions) + 1}", {"k": 1}, plan(**plan_settings), split_seed
    )
    registry.record_acceptance(version.id, result)
    return version


def test_versions_are_numbered_in_order_they_were_trained(tmp_path):
    registry = Registry.load(tmp_path, "route")
    assert [trained(registry).id for _ in range(3)] == ["v1", "v2", "v3"]


def test_registry_is_saved_and_loaded_again(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    registry.activate("v1", QUESTION)
    registry.record_live_utilization("v1", 0.47)
    registry.save()
    again = Registry.load(tmp_path, "route")
    assert again.active == "v1"
    assert again.versions == registry.versions
    assert again.version("v1").acceptance["numbers"]["threshold"] == 0.83
    assert json.loads((tmp_path / "route.json").read_text())["decision_point"] == "route"


def test_empty_registry_has_no_versions(tmp_path):
    registry = Registry.load(tmp_path, "route")
    assert (registry.versions, registry.active, registry.active_version()) == ([], None, None)


def test_version_that_was_not_accepted_cannot_be_activated(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, result=REJECTED)
    registry.add_version(QUESTION, "base-model", "adapters/2", {}, plan(), 0)
    for version_id in ("v1", "v2"):
        with pytest.raises(RegistryError, match="was not accepted"):
            registry.activate(version_id, QUESTION)


def test_version_of_another_question_is_never_activated(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, fingerprint=OTHER_QUESTION)
    with pytest.raises(RegistryError, match="now asks"):
        registry.activate("v1", QUESTION)


def test_rolling_back_activates_previous_accepted_version_of_question(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    trained(registry, result=REJECTED)
    trained(registry, fingerprint=OTHER_QUESTION)
    trained(registry)
    registry.activate("v4", QUESTION)
    assert registry.rollback(QUESTION).id == "v1"
    with pytest.raises(RegistryError, match="no accepted version before v1"):
        registry.rollback(QUESTION)


def test_rolling_back_without_live_version_is_refused(tmp_path):
    with pytest.raises(RegistryError, match="no live version"):
        Registry.load(tmp_path, "route").rollback(QUESTION)


def test_deactivating_leaves_no_version_live(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    registry.activate("v1", QUESTION)
    registry.deactivate()
    assert registry.active_version() is None


def test_question_without_versions_has_fresh_compile_state(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, fingerprint=OTHER_QUESTION)
    assert registry.compile_state(QUESTION) == CompileState()


def test_rejected_compile_gives_planner_its_session_and_labels(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, result=REJECTED, labels=1000, sessions=300)
    assert registry.compile_state(QUESTION) == CompileState(compiled_at_session=300, labels_at_compile=1000)


def test_live_version_gives_planner_its_labels_utilization_and_adapter(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, labels=1000, sessions=300)
    registry.activate("v1", QUESTION)
    registry.record_live_utilization("v1", 0.47)
    trained(registry, result=REJECTED, trigger="growth", labels=2000, sessions=600)
    state = registry.compile_state(QUESTION)
    assert state == CompileState(
        compiled_at_session=600,
        labels_at_compile=1000,
        live=True,
        live_utilization=0.47,
        adapter="adapters/1",
        rejected_labels=2000,
    )


def test_only_rejected_recompile_after_live_version_gives_labels_to_wait_past(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, labels=1000, sessions=300)
    registry.activate("v1", QUESTION)
    assert registry.compile_state(QUESTION).rejected_labels is None, "the newest version is the live one"
    trained(registry, labels=1500, sessions=400)
    assert registry.compile_state(QUESTION).rejected_labels is None, "the newest version was accepted"
    trained(registry, result=REJECTED, labels=2000, sessions=500)
    assert registry.compile_state(QUESTION).rejected_labels == 2000
    registry.deactivate()
    assert registry.compile_state(QUESTION).rejected_labels is None, "with no version live, growth_before_live waits"


def test_planner_continues_from_live_version(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, labels=100, sessions=0)
    registry.activate("v1", QUESTION)
    rows = [{"type": "llm", "session": f"s{n}", "label": "a", "source": "collecting"} for n in range(300)]
    plan_now = plan_compile(rows, registry.compile_state(QUESTION), CompileRules(cooldown_sessions=1))
    assert (plan_now.compile, plan_now.trigger, plan_now.continue_from) == (True, "growth", "adapters/1")


def test_threads_editing_one_registry_lose_no_version(tmp_path):
    def add(n):
        with Registry.edit(tmp_path, "route") as registry:
            trained(registry, labels=n)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(add, range(40)))
    registry = Registry.load(tmp_path, "route")
    assert sorted(version.labels_at_compile for version in registry.versions) == list(range(40))
    assert [version.id for version in registry.versions] == [f"v{n}" for n in range(1, 41)]


def test_edit_saves_its_changes(tmp_path):
    with Registry.edit(tmp_path, "route") as registry:
        trained(registry)
        registry.activate("v1", QUESTION)
    assert Registry.load(tmp_path, "route").active == "v1"


def test_version_records_seed_its_labels_were_split_with(tmp_path):
    registry = Registry.load(tmp_path, "route")
    assert registry.split_seed(QUESTION) is None
    assert trained(registry, split_seed=7).split_seed == 7
    assert registry.split_seed(QUESTION) == 7
    registry.save()
    again = Registry.load(tmp_path, "route")
    assert (again.version("v1").split_seed, again.split_seed(QUESTION)) == (7, 7)


def test_question_keeps_its_split_seed(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, split_seed=7)
    trained(registry, split_seed=7)
    with pytest.raises(RegistryError, match="splits its labels with the seed 7, not 0"):
        trained(registry, split_seed=0)
    assert [version.id for version in registry.versions] == ["v1", "v2"]


def test_rejected_version_pins_seed_too(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, result=REJECTED, split_seed=3)
    with pytest.raises(RegistryError, match="seed 3"):
        trained(registry, split_seed=4)


def test_new_question_may_use_another_seed(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry, split_seed=7)
    trained(registry, fingerprint=OTHER_QUESTION, split_seed=1)
    assert (registry.split_seed(QUESTION), registry.split_seed(OTHER_QUESTION)) == (7, 1)
    with pytest.raises(RegistryError):
        trained(registry, split_seed=1)


def test_record_without_seed_takes_seed_of_next_version(tmp_path):
    (tmp_path / "route.json").write_text(
        json.dumps(
            {
                "decision_point": "route",
                "active": None,
                "versions": [
                    {
                        "id": "v1",
                        "fingerprint": QUESTION,
                        "base_model": "base-model",
                        "adapter": "adapters/1",
                        "recipe": {},
                        "trigger": "first",
                        "compiled_at_session": 300,
                        "labels_at_compile": 1000,
                        "created_at": "2026-11-28T00:00:00+00:00",
                        "accepted": True,
                    }
                ],
            }
        )
    )
    registry = Registry.load(tmp_path, "route")
    assert (registry.version("v1").split_seed, registry.split_seed(QUESTION)) == (None, None)
    trained(registry, split_seed=5)
    assert registry.split_seed(QUESTION) == 5
    with pytest.raises(RegistryError):
        trained(registry, split_seed=0)


@pytest.mark.parametrize("seed", [True, "0", 1.0, None])
def test_split_seed_must_be_int(tmp_path, seed):
    registry = Registry.load(tmp_path, "route")
    with pytest.raises(TypeError, match="split_seed must be an int"):
        trained(registry, split_seed=seed)
    assert registry.versions == []


def test_seed_can_be_checked_before_anything_is_trained(tmp_path):
    registry = Registry.load(tmp_path, "route")
    registry.check_split_seed(QUESTION, 4)
    trained(registry, split_seed=4)
    registry.check_split_seed(QUESTION, 4)
    registry.check_split_seed(OTHER_QUESTION, 9)
    with pytest.raises(RegistryError, match="seed 4, not 9"):
        registry.check_split_seed(QUESTION, 9)
    with pytest.raises(TypeError):
        registry.check_split_seed(QUESTION, "4")
    assert len(registry.versions) == 1


def test_next_version_id_follows_existing_versions(tmp_path):
    registry = Registry.load(tmp_path, "route")
    assert registry.next_version_id() == "v1"
    trained(registry)
    trained(registry, result=REJECTED)
    assert registry.next_version_id() == "v3"


@pytest.mark.parametrize(
    ("recipe", "policy"),
    [
        ({"compile": {"label_policy": "unbiased"}}, "unbiased"),
        ({"compile": {"first_labels": 500}}, "all"),
        ({"k": 1}, None),
        ({"compile": {"label_policy": 3}}, None),
    ],
)
def test_planner_learns_live_version_label_policy_from_its_recipe(tmp_path, recipe, policy):
    registry = Registry.load(tmp_path, "route")
    version = registry.add_version(QUESTION, "base-model", "adapters/1", recipe, plan(), 0)
    registry.record_acceptance(version.id, ACCEPTED)
    registry.activate(version.id, QUESTION)
    assert registry.compile_state(QUESTION).label_policy == policy


def test_version_that_is_not_live_gives_no_label_policy(tmp_path):
    registry = Registry.load(tmp_path, "route")
    registry.add_version(QUESTION, "base-model", "adapters/1", {"compile": {"label_policy": "all"}}, plan(), 0)
    assert registry.compile_state(QUESTION).label_policy is None


def test_version_records_kind_and_revision_of_its_base_model(tmp_path):
    registry = Registry.load(tmp_path, "route")
    version = registry.add_version(
        QUESTION, f"org/model@{'c' * 40}", "adapters/1", {}, plan(), 0, base_kind="strands_v2", base_revision="main"
    )
    assert (version.base_kind, version.base_revision) == ("strands_v2", "main")
    registry.save()
    again = Registry.load(tmp_path, "route").version("v1")
    assert (again.base_model, again.base_kind, again.base_revision) == (f"org/model@{'c' * 40}", "strands_v2", "main")
    assert trained(registry).base_kind is None


def test_version_records_base_its_v1_checkpoint_was_converted_from(tmp_path):
    registry = Registry.load(tmp_path, "route")
    registry.add_version(
        QUESTION, f"org/v1@{'c' * 40}", "adapters/1", {}, plan(), 0, "strands_v1", "main", f"Qwen/base@{'d' * 40}"
    )
    registry.save()
    assert Registry.load(tmp_path, "route").version("v1").checkpoint_base == f"Qwen/base@{'d' * 40}"


def test_version_base_folder_is_kept_and_records_without_it_have_none(tmp_path):
    registry = Registry.load(tmp_path, "route")
    registry.add_version(QUESTION, "org/model", "adapters/1", {}, plan(), 0, base_folder="/models/org__model@abc")
    registry.save()
    assert Registry.load(tmp_path, "route").version("v1").base_folder == "/models/org__model@abc"
    record = json.loads((tmp_path / "route.json").read_text())
    del record["versions"][0]["base_folder"]
    (tmp_path / "route.json").write_text(json.dumps(record))
    assert Registry.load(tmp_path, "route").version("v1").base_folder is None


def test_version_stage_follows_its_compile_from_training_to_retired(tmp_path):
    registry = Registry.load(tmp_path, "route")
    for n in range(1, 5):
        registry.add_version(QUESTION, "base", f"adapters/{n}", {}, plan(), 0, job=f"jobs/v{n}")
    assert [v.stage for v in registry.versions] == ["training"] * 4
    assert [v.id for v in registry.training()] == ["v1", "v2", "v3", "v4"]
    registry.record_acceptance("v1", ACCEPTED)
    registry.record_acceptance("v2", REJECTED)
    registry.record_failure("v3", "its job failed (out of memory)")
    assert [v.stage for v in registry.versions] == ["accepted", "rejected", "failed", "training"]
    assert registry.version("v3").acceptance == {"reason": "its job failed (out of memory)", "numbers": None}
    assert registry.version("v3").accepted is False
    registry.activate("v1", QUESTION)
    registry.record_acceptance("v4", ACCEPTED)
    registry.activate("v4", QUESTION)
    assert [v.stage for v in registry.versions] == ["retired", "rejected", "failed", "live"]
    registry.rollback(QUESTION)
    assert (registry.version("v1").stage, registry.version("v4").stage) == ("live", "retired")
    registry.deactivate()
    assert registry.version("v1").stage == "stopped" and registry.active is None
    assert registry.training() == []
    registry.activate("v1", QUESTION)
    assert registry.version("v1").stage == "live"


def test_version_records_when_it_went_live_and_its_server_failures(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    registry.record_went_live("v1", 1234)
    registry.record_serve_failure("v1", "the server exited")
    registry.record_serve_failure("v1", "no GPU is free")
    registry.save()
    v1 = Registry.load(tmp_path, "route").version("v1")
    assert (v1.live_from_row, v1.serve_failures, v1.serve_error) == (1234, 2, "no GPU is free")


def test_version_without_job_has_no_stage_until_it_is_judged(tmp_path):
    registry = Registry.load(tmp_path, "route")
    version = registry.add_version(QUESTION, "base", "adapters/1", {}, plan(), 0)
    assert (version.job, version.stage) == (None, None) and registry.training() == []


def test_planner_does_not_count_failed_version_as_compile(tmp_path):
    registry = Registry.load(tmp_path, "route")
    registry.add_version(QUESTION, "base", "adapters/1", {}, plan(labels=1000, sessions=300), 0, job="jobs/v1")
    registry.record_failure("v1", "its job failed")
    assert registry.compile_state(QUESTION) == CompileState()
    trained(registry, labels=1200, sessions=400)
    registry.add_version(QUESTION, "base", "adapters/3", {}, plan(labels=2000, sessions=500), 0, job="jobs/v3")
    registry.record_failure("v3", "its job failed")
    state = registry.compile_state(QUESTION)
    assert (state.compiled_at_session, state.labels_at_compile) == (400, 1200)


def test_records_without_jobs_or_stages_load(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    registry.save()
    record = json.loads((tmp_path / "route.json").read_text())
    for name in ("job", "stage", "live_from_row", "serve_failures", "serve_error"):
        del record["versions"][0][name]
    (tmp_path / "route.json").write_text(json.dumps(record))
    v1 = Registry.load(tmp_path, "route").version("v1")
    assert (v1.job, v1.stage, v1.live_from_row, v1.serve_failures, v1.serve_error) == (None, None, None, 0, None)


@pytest.mark.parametrize(
    ("name", "value", "refused"),
    [
        ("id", "v1/../../x", "isn't v and a number"),
        ("adapter", "/jobs/route_v1/adapter; rm -rf ~", "holds a character that a shell reads"),
        ("base_folder", "/models/it's", "holds a character that a shell reads"),
        ("adapter", "/srv/jit/adapter\n", "holds a character that a shell reads"),
        ("checkpoint_base", "base@$(id)", "holds a character that a shell reads"),
    ],
)
def test_version_read_back_with_unsafe_id_or_script_field_is_refused(tmp_path, name, value, refused):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    registry.save()
    record = json.loads((tmp_path / "route.json").read_text())
    record["versions"][0][name] = value
    (tmp_path / "route.json").write_text(json.dumps(record))
    with pytest.raises(RegistryError, match=refused):
        Registry.load(tmp_path, "route")


def test_version_whose_job_folder_here_has_space_loads(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    registry.save()
    record = json.loads((tmp_path / "route.json").read_text())
    record["versions"][0]["job"] = "/data/My Project/jit/state/jobs/route_v1"
    (tmp_path / "route.json").write_text(json.dumps(record))
    assert Registry.load(tmp_path, "route").version("v1").job == "/data/My Project/jit/state/jobs/route_v1"


def test_taking_live_version_down_pauses_decision_point_until_one_is_made_live(tmp_path):
    registry = Registry.load(tmp_path, "route")
    trained(registry)
    trained(registry)
    assert not registry.paused
    registry.activate("v1", QUESTION)
    registry.deactivate()
    registry.save()
    assert Registry.load(tmp_path, "route").paused
    registry.activate("v2", QUESTION)
    assert not registry.paused
    registry.deactivate()
    registry.activate("v1", QUESTION)
    registry.activate("v2", QUESTION)
    registry.rollback(QUESTION)
    assert not registry.paused and registry.active == "v1"


def test_paused_decision_point_is_resumed_without_making_version_live(tmp_path):
    registry = Registry.load(tmp_path, "route")
    registry.deactivate()
    assert registry.paused and registry.active is None
    registry.resume()
    assert not registry.paused and registry.active is None


def test_judging_retired_or_stopped_version_again_keeps_its_stage_while_it_passes(tmp_path):
    registry = Registry.load(tmp_path, "route")
    for _ in range(3):
        trained(registry)
    registry.activate("v1", QUESTION)
    registry.activate("v2", QUESTION)
    registry.activate("v3", QUESTION)
    registry.deactivate()
    assert [v.stage for v in registry.versions] == ["retired", "retired", "stopped"]
    registry.record_acceptance("v2", ACCEPTED)
    registry.record_acceptance("v3", ACCEPTED)
    assert [v.stage for v in registry.versions] == ["retired", "retired", "stopped"]
    registry.record_acceptance("v1", REJECTED)
    assert registry.version("v1").stage == "rejected"
