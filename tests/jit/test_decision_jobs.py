"""Compiles as jobs: recipes, job folders, and the manual trainer."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

import pytest
import yaml
from decision_helpers import FIXTURES, recipe_settings

from ai_functions.experimental.jit.decision import export
from ai_functions.experimental.jit.decision.acceptance import AcceptanceResult, AcceptanceRules, live_report_paths
from ai_functions.experimental.jit.decision.data import LLM_ROW, write_row
from ai_functions.experimental.jit.decision.jobs import (
    JOB_FILE,
    BaseModelSettings,
    CompileRequest,
    Job,
    JobStatus,
    ManualTrainer,
    Recipe,
    RecipeError,
    RecompileSettings,
    Trainer,
    batch_split,
    submit_compile,
    write_job,
)
from ai_functions.experimental.jit.decision.labels import label_payload
from ai_functions.experimental.jit.decision.planner import (
    CompilePlan,
    CompileRules,
    CompileState,
    plan_compile,
    read_rows,
)
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.registry import Registry, RegistryError

QUESTION = question_for(Literal["billing", "technical", "sales"])
RULES = CompileRules(first_labels=100, min_split_labels=5)


def recorded(data_dir, sources=("collecting",)):
    """The labels that the fixtures were written from, which are 60 sessions of 2 messages each."""
    for n in range(60):
        for m in range(2):
            label = QUESTION.names[(n + m) % 3]
            source = sources[(n + m) % len(sources)]
            write_row(
                data_dir,
                QUESTION,
                LLM_ROW,
                label_payload(
                    "triage",
                    "triage",
                    QUESTION,
                    f"Ticket: message {m} of session {n}",
                    f"session-{n:03d}",
                    label,
                    None,
                    source=source,
                    cost={"llm_input_tokens": 100, "llm_output_tokens": 5, "llm_latency_ms": 900},
                ),
            )
    return data_dir


def first_plan(data_dir):
    return plan_compile(read_rows(data_dir, "triage", QUESTION.fingerprint), CompileState(), RULES)


def recompile_plan(data_dir):
    live = CompileState(
        compiled_at_session=0,
        labels_at_compile=40,
        live=True,
        live_utilization=0.9,
        adapter=f"/jobs/job1/triage_{QUESTION.fingerprint}_v1/adapter",
        label_policy="all",
    )
    rules = CompileRules(first_labels=100, min_split_labels=5, cooldown_sessions=1, growth_factor_live=2.0)
    return plan_compile(read_rows(data_dir, "triage", QUESTION.fingerprint), live, rules)


def request(data_dir, version="v1", plan=None, recipe=None, **settings):
    return CompileRequest(
        decision_point="triage",
        question=QUESTION,
        version_id=version,
        plan=plan or first_plan(data_dir),
        recipe=recipe or Recipe.load(FIXTURES / "decision_jobs" / "recipe.yaml"),
        data_dir=data_dir,
        **settings,
    )


def files_of(folder):
    return {str(path.relative_to(folder)): path.read_text() for path in sorted(folder.rglob("*")) if path.is_file()}


def test_recipe_is_read_with_its_settings():
    recipe = Recipe.load(FIXTURES / "decision_jobs" / "recipe.yaml")
    assert recipe.base_model == BaseModelSettings("/models/base", "read_twice", "numbers", False, 8192)
    assert (recipe.compile.first_labels, recipe.compile.min_split_labels) == (100, 5)
    assert recipe.compile.cooldown_sessions == CompileRules().cooldown_sessions
    assert (recipe.kl_weight, recipe.gate_rule) == (0.3, "accuracy_lower_bound")
    assert recipe.acceptance == AcceptanceRules(target=0.9, min_taken=20, z=1.0, min_threshold=0.5)
    assert recipe.train["global_batch_size"] == 32
    assert recipe.text == (FIXTURES / "decision_jobs" / "recipe.yaml").read_text()
    assert recipe.as_mapping() == recipe_settings()


def test_recipe_from_settings_writes_its_own_text():
    recipe = Recipe.from_mapping(recipe_settings())
    assert yaml.safe_load(recipe.text) == recipe_settings()


def test_settings_left_out_take_their_defaults():
    settings = recipe_settings()
    settings["base_model"] = {"path": "/m", "prompt_format": "strands"}
    settings["acceptance"] = {"rule": "accuracy_lower_bound"}
    recipe = Recipe.from_mapping(settings)
    assert recipe.base_model == BaseModelSettings("/m", "strands")
    assert recipe.acceptance == AcceptanceRules()


@pytest.mark.parametrize("section", ["base_model", "compile", "kl_weight", "acceptance", "train"])
def test_recipe_without_section_is_refused(section):
    settings = recipe_settings()
    del settings[section]
    with pytest.raises(RecipeError, match=f"no {section} section"):
        Recipe.from_mapping(settings)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(extra={}), "unknown sections"),
        (lambda r: r.update(base_model=[1]), "base_model must be a mapping"),
        (lambda r: r["base_model"].update(size=4), "base_model has unknown settings"),
        (lambda r: r["base_model"].pop("path"), "exactly one of path .* and hub"),
        (lambda r: r["base_model"].update(hub="org/model"), "exactly one of path .* and hub"),
        (lambda r: r["base_model"].update(prompt_format="chat"), "prompt_format must be one of"),
        (lambda r: r["base_model"].update(option_labels="roman"), "option_labels must be one of"),
        (lambda r: r["base_model"].update(max_len=0), "max_len must be an integer of at least 1"),
        (lambda r: r["base_model"].update(max_len="8192"), "max_len must be an integer of at least 1"),
        (lambda r: r["base_model"].update(max_len=True), "max_len must be an integer of at least 1"),
        (lambda r: r["compile"].update(first_label=1), "compile has bad settings \\(.*first_label"),
        (lambda r: r["compile"].update(split_seed="0"), "compile.split_seed must be an integer"),
        (lambda r: r["compile"].update(split_seed=True), "compile.split_seed must be an integer"),
        (lambda r: r["compile"].update(split_seed=1.5), "compile.split_seed must be an integer"),
        (lambda r: r["compile"].update(label_policy="most"), "compile.label_policy must be one of"),
        (lambda r: r.update(recompile={"mode": "fast"}), "recompile.mode must be one of"),
        (lambda r: r.update(recompile={"epochs": 0}), "recompile.epochs must be a positive number"),
        (lambda r: r.update(recompile={"epochs": "1"}), "recompile.epochs must be a positive number"),
        (lambda r: r.update(recompile={"replay": -1}), "recompile.replay must be a number of at least 0"),
        (lambda r: r.update(recompile={"replay_seed": 1.5}), "recompile.replay_seed must be an integer"),
        (lambda r: r.update(recompile={"window": 3}), "recompile has unknown settings"),
        (lambda r: r.update(recompile=[1]), "recompile must be a mapping"),
        (lambda r: r["compile"].update(max_failed_share=1.5), "compile.max_failed_share must be a number in"),
        (
            lambda r: r["compile"].update(growth_after_rejected="750"),
            "compile.growth_after_rejected must be an integer",
        ),
        (lambda r: r["compile"].update(growth_after_rejected=-5), "compile.growth_after_rejected must be an integer"),
        (lambda r: r["compile"].update(growth_after_rejected=True), "compile.growth_after_rejected must be an integer"),
        (lambda r: r["compile"].update(growth_after_rejected=2.5), "compile.growth_after_rejected must be an integer"),
        (lambda r: r["compile"].update(first_labels="1000"), "compile.first_labels must be an integer"),
        (lambda r: r["compile"].update(growth_before_live=-1), "compile.growth_before_live must be an integer"),
        (lambda r: r["compile"].update(cooldown_sessions=1.5), "compile.cooldown_sessions must be an integer"),
        (lambda r: r["compile"].update(window_sessions=0), "compile.window_sessions must be an integer of at least 1"),
        (
            lambda r: r["compile"].update(growth_factor_live=0.5),
            "compile.growth_factor_live must be a number of at least 1",
        ),
        (
            lambda r: r["compile"].update(growth_factor_live="2"),
            "compile.growth_factor_live must be a number of at least 1",
        ),
        (lambda r: r["compile"].update(utilization_ratio=1.2), "compile.utilization_ratio must be a number in"),
        (lambda r: r["compile"].update(agreement_target="high"), "compile.agreement_target must be a number in"),
        (lambda r: r["compile"].update(max_failed_share="few"), "compile.max_failed_share must be a number in"),
        (lambda r: r["compile"].update(agreement_z=-1), "compile.agreement_z must be a number of at least 0"),
        (lambda r: r["compile"].update(agreement_z="wide"), "compile.agreement_z must be a number of at least 0"),
        (lambda r: r["compile"].update(agreement_z=True), "compile.agreement_z must be a number of at least 0"),
        (lambda r: r.update(kl_weight=-0.1), "kl_weight must be a number"),
        (lambda r: r.update(kl_weight="0.3"), "kl_weight must be a number"),
        (lambda r: r["acceptance"].pop("rule"), "acceptance.rule must be one of"),
        (lambda r: r["acceptance"].update(compare_to_live="yes"), "acceptance.compare_to_live must be true or false"),
        (lambda r: r["acceptance"].update(margin=-0.01), "acceptance.margin must be a number in \\[0, 1\\)"),
        (lambda r: r["acceptance"].update(margin=1), "acceptance.margin must be a number in \\[0, 1\\)"),
        (lambda r: r["acceptance"].update(rule="coverage"), "acceptance.rule must be one of"),
        (
            lambda r: r["acceptance"].update(rule="accuracy', target: 0}'; rm -rf x; '"),
            "acceptance.rule must be one of",
        ),
        (lambda r: r["train"].update(global_batch_size=True), "train.global_batch_size must be"),
        (lambda r: r["train"].update(per_device_train_batch_size=True), "train.per_device_train_batch_size must be"),
        (lambda r: r["train"].update(num_train_epochs=0), "num_train_epochs must be a positive number"),
        (lambda r: r["train"].update(num_train_epochs="3"), "num_train_epochs must be a positive number"),
        (lambda r: r["base_model"].update(force_bos="yes"), "force_bos must be true or false"),
        (lambda r: r["base_model"].update(path=123), "base_model.path must be an absolute path"),
        (lambda r: r["base_model"].update(path="/models/my model"), "base_model.path must be an absolute path"),
        (lambda r: r["base_model"].update(path="/models/it's"), "base_model.path must be an absolute path"),
        (lambda r: r["base_model"].update(path="/models/base\n"), "base_model.path must be an absolute path"),
        (lambda r: r["base_model"].update(path=""), "base_model.path must be an absolute path"),
        (lambda r: r["base_model"].update(path="~/models/base"), "base_model.path must be an absolute path"),
        (lambda r: r["base_model"].update(path="models/base"), "base_model.path must be an absolute path"),
        (lambda r: r["base_model"].update(path="./models/base"), "base_model.path must be an absolute path"),
        (lambda r: r["acceptance"].update(window=1), "acceptance has bad settings"),
        (lambda r: r["acceptance"].update(target=0), "target must be a number in \\(0, 1\\]"),
        (lambda r: r["acceptance"].update(target=1.5), "target must be a number in \\(0, 1\\]"),
        (lambda r: r["acceptance"].update(target="high"), "target must be a number in \\(0, 1\\]"),
        (lambda r: r["acceptance"].update(min_taken=0), "min_taken must be an integer of at least 1"),
        (lambda r: r["acceptance"].update(min_taken=2.5), "min_taken must be an integer of at least 1"),
        (lambda r: r["acceptance"].update(z=0), "z must be a positive number"),
        (lambda r: r["acceptance"].update(min_threshold=1.5), "min_threshold must be a number in \\[0, 1\\]"),
        (lambda r: r["acceptance"].update(min_threshold=-0.1), "min_threshold must be a number in \\[0, 1\\]"),
        (lambda r: r["acceptance"].update(min_threshold="half"), "min_threshold must be a number in \\[0, 1\\]"),
        (lambda r: r["acceptance"].update(measure="f1"), "acceptance.measure must be one of"),
        (lambda r: r["acceptance"].update(gate_target=0), "acceptance.gate_target must be a number in \\(0, 1\\]"),
        (lambda r: r["acceptance"].update(gate_target=1.2), "acceptance.gate_target must be a number in \\(0, 1\\]"),
        (lambda r: r["acceptance"].update(gate_target="high"), "acceptance.gate_target must be a number in \\(0, 1\\]"),
        (lambda r: r["train"].pop("global_batch_size"), "train.global_batch_size must be"),
        (lambda r: r["train"].update(per_device_train_batch_size=0), "train.per_device_train_batch_size must be"),
    ],
)
def test_recipe_with_wrong_setting_is_refused_and_names_it(change, message):
    settings = recipe_settings()
    change(settings)
    with pytest.raises(RecipeError, match=message):
        Recipe.from_mapping(settings)


@pytest.mark.parametrize("z", [0, 1.96])
def test_agreement_z_of_zero_or_more_is_accepted(z):
    settings = recipe_settings()
    settings["compile"]["agreement_z"] = z
    assert Recipe.from_mapping(settings).compile.agreement_z == z


@pytest.mark.parametrize(
    "setting",
    [
        "model_name_or_path",
        "dataset",
        "stage",
        "output_dir",
        "cutoff_len",
        "decision_teacher_kl_weight",
        "adapter_name_or_path",
        "gradient_accumulation_steps",
        "decision_prompt_format",
    ],
)
def test_train_section_cannot_set_what_each_job_sets(setting):
    settings = recipe_settings()
    settings["train"][setting] = "x"
    with pytest.raises(RecipeError, match=f"train cannot set \\['{setting}'\\]"):
        Recipe.from_mapping(settings)


@pytest.mark.parametrize("prompt_format", ["strands", "strands_chat", "question_first", "read_twice"])
def test_every_prompt_format_of_hmf_is_accepted(prompt_format):
    settings = recipe_settings()
    settings["base_model"]["prompt_format"] = prompt_format
    assert Recipe.from_mapping(settings).base_model.prompt_format == prompt_format


def test_recipe_can_set_min_threshold():
    settings = recipe_settings()
    settings["acceptance"]["min_threshold"] = 0.6
    assert Recipe.from_mapping(settings).acceptance.min_threshold == 0.6


def test_recipe_that_is_not_mapping_is_refused():
    with pytest.raises(RecipeError, match="must be a mapping"):
        Recipe.from_mapping([1, 2])


def test_recipe_file_that_cannot_be_read_is_refused_and_named(tmp_path):
    with pytest.raises(RecipeError, match="missing.yaml cannot be read"):
        Recipe.load(tmp_path / "missing.yaml")
    (tmp_path / "broken.yaml").write_text("base_model: [unclosed\n")
    with pytest.raises(RecipeError, match="broken.yaml cannot be read"):
        Recipe.load(tmp_path / "broken.yaml")
    (tmp_path / "partial.yaml").write_text("kl_weight: 0.3\n")
    with pytest.raises(RecipeError, match="partial.yaml is not a valid recipe \\(the recipe has no base_model"):
        Recipe.load(tmp_path / "partial.yaml")


@pytest.mark.parametrize(
    ("global_batch", "per_device", "gpus", "split"),
    [
        (32, 8, 1, (8, 4)),
        (32, 8, 2, (8, 2)),
        (32, 8, 4, (8, 1)),
        (32, 8, 8, (4, 1)),
        (30, 8, 1, (6, 5)),
        (32, 5, 1, (4, 8)),
        (7, 8, 1, (7, 1)),
        (1, 8, 1, (1, 1)),
    ],
)
def test_optimizer_step_is_same_on_any_number_of_gpus(global_batch, per_device, gpus, split):
    assert batch_split(global_batch, per_device, gpus) == split
    rows, accumulation = split
    assert rows * accumulation * gpus == global_batch
    assert rows <= per_device


@pytest.mark.parametrize(("global_batch", "per_device", "gpus"), [(32, 8, 3), (0, 8, 1), (32, 0, 1), (32, 8, 0)])
def test_batch_that_does_not_divide_is_refused(global_batch, per_device, gpus):
    with pytest.raises(ValueError):
        batch_split(global_batch, per_device, gpus)


FIXTURE_BASE = BaseModelSettings("/models/base", "read_twice", "numbers", False, 8192)
FIXTURE_PROMPT_LINE = "cat /models/base/decision_prompt.json   # must match recipe.yaml's base_model settings"


def settings_line(location):
    return (
        f"python {location}/prompt_settings.py   # fills in the base model's prompt settings, "
        "and checks the ones the recipe lists"
    )


def live_line(location, live_adapter):
    """The line that evaluates the live version on the same held-out rows, which a recompile adds last."""
    heldout = f"{location}/data/triage/{QUESTION.fingerprint}/heldout.jsonl"
    return (
        f"hmf decision-eval evaluate /models/base --adapter_name_or_path {live_adapter} --data {heldout} --split all "
        f"--limit 0 --out {location}/reports/live_heldout.json --rows_out {location}/reports/live_heldout_rows.jsonl "
        "|| echo 'the live version could not be evaluated, so the new one is judged without comparing them'"
    )


def floor_line(location):
    return f"python {location}/gate_floor.py   # raises a threshold below acceptance.min_threshold to that minimum"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_job_folder_matches_fixtures(tmp_path, version):
    """The job folder matches the fixtures, which hold the folders of a first compile and a recompile.

    The fixtures leave out the exported labels, which the export tests cover, so ``data/`` is compared
    with a fresh export of the same labels instead. The fixtures' commands also leave out four parts,
    which the test adds before comparing: the line that runs prompt_settings.py to fill in and check the
    base model's prompt settings, the devices a trainer may set when the job starts, the line after
    calibrating that runs gate_floor.py, and the rows the new adapter's evaluation writes, which a
    recompile follows with an evaluation of the live version. The job description is compared field by
    field.
    """
    data_dir = recorded(tmp_path / "data")
    plan = first_plan(data_dir) if version == "v1" else recompile_plan(data_dir)
    devices = "0,1" if version == "v1" else "2,3"
    job = write_job(request(data_dir, version, plan, gpus=2, devices=devices), tmp_path / "jobs", "/jobs/job1")
    export.export(data_dir, tmp_path / "exported", decision_points=["triage"])
    assert files_of(job.folder / "data") == files_of(tmp_path / "exported")
    written = {name: text for name, text in files_of(job.folder).items() if not name.startswith("data/")}
    assert 'MODEL_SETTINGS = "/models/base/decision_prompt.json"' in written.pop("prompt_settings.py")
    assert f'CALIBRATION = "{job.location}/adapter/decision_calibration.json"' in written.pop("gate_floor.py")
    expected = files_of(FIXTURES / "decision_jobs" / version)
    assert sorted(written) == sorted(expected)
    expected["commands.sh"] = (
        expected["commands.sh"]
        .replace(FIXTURE_PROMPT_LINE, settings_line(job.location))
        .replace(
            f"export CUDA_VISIBLE_DEVICES={devices}\n", f"export CUDA_VISIBLE_DEVICES=${{HMF_JOB_DEVICES:-{devices}}}\n"
        )
        .replace(
            "--gate '{rule: accuracy_lower_bound, target: 0.9}'\n",
            "--gate '{rule: accuracy_lower_bound, target: 0.9}'\n" + floor_line(job.location) + "\n",
        )
        .replace(
            f"--out {job.location}/reports/adapter_heldout.json\n",
            f"--out {job.location}/reports/adapter_heldout.json "
            f"--rows_out {job.location}/reports/adapter_heldout_rows.jsonl\n"
            + (live_line(job.location, plan.continue_from) + "\n" if plan.continue_from else ""),
        )
    )
    for name in expected:
        if name != JOB_FILE:
            assert written[name] == expected[name], name
    description, expected_description = json.loads(written[JOB_FILE]), json.loads(expected[JOB_FILE])
    assert description.pop("decision_point") == expected_description.pop("function")
    assert description.pop("location") == f"/jobs/job1/triage_{QUESTION.fingerprint}_{version}"
    description.pop("created_at")
    assert description.pop("recompile") == {"mode": "full"}
    assert description.pop("shortened_rows") == {}
    assert description.pop("base_model") == {
        "reference": "/models/base",
        "kind": "hmf",
        "hub": None,
        "commit": None,
        "revision": None,
        "pinned_by": "the recipe's path",
        "checkpoint_base": None,
        "folder": "/models/base",
    }
    assert description == expected_description


def test_job_description_is_written_and_read_back(tmp_path):
    data_dir = recorded(tmp_path / "data")
    job = write_job(request(data_dir, details={"sessions_seen": 60}), tmp_path / "jobs", "/jobs/job1")
    description = json.loads((job.folder / JOB_FILE).read_text())
    assert (description["version"], description["trigger"], description["sessions_seen"]) == ("v1", "first", 60)
    assert Job.from_folder(job.folder) == job
    assert job.adapter == f"/jobs/job1/{job.name}/adapter"
    assert job.commands == job.folder / "commands.sh"


def test_job_written_to_run_here_points_into_its_own_folder(tmp_path):
    data_dir = recorded(tmp_path / "data")
    job = write_job(request(data_dir), tmp_path / "jobs")
    assert job.location == str((tmp_path / "jobs" / job.name).resolve())
    commands = job.commands.read_text()
    assert f"hmf train {job.location}/train.yaml" in commands
    assert "export CUDA_VISIBLE_DEVICES=${HMF_JOB_DEVICES:-0}\n" in commands
    assert yaml.safe_load((job.folder / "train.yaml").read_text())["output_dir"] == f"{job.location}/adapter"


def test_version_is_trained_once(tmp_path):
    data_dir = recorded(tmp_path / "data")
    write_job(request(data_dir), tmp_path / "jobs")
    with pytest.raises(FileExistsError, match="a version is trained only once"):
        write_job(request(data_dir), tmp_path / "jobs")


def test_job_gpus_set_its_devices_and_batch(tmp_path):
    data_dir = recorded(tmp_path / "data")
    job = write_job(request(data_dir, gpus=4), tmp_path / "jobs")
    assert "export CUDA_VISIBLE_DEVICES=${HMF_JOB_DEVICES:-0,1,2,3}\n" in job.commands.read_text()
    train = yaml.safe_load((job.folder / "train.yaml").read_text())
    assert (train["per_device_train_batch_size"], train["gradient_accumulation_steps"]) == (8, 1)
    with pytest.raises(ValueError, match="not a multiple"):
        write_job(request(data_dir, "v2", gpus=3), tmp_path / "jobs")


def test_without_kl_term_rows_are_not_labeled_by_starting_model(tmp_path):
    data_dir = recorded(tmp_path / "data")
    settings = recipe_settings()
    settings["kl_weight"] = 0
    job = write_job(request(data_dir, plan=recompile_plan(data_dir), recipe=Recipe.from_mapping(settings)), tmp_path)
    tokenize = yaml.safe_load((job.folder / "tokenize.yaml").read_text())
    train = yaml.safe_load((job.folder / "train.yaml").read_text())
    assert not {key for key in tokenize | train if "teacher" in key or key == "decision_label_folder"}
    assert train["adapter_name_or_path"] == f"/jobs/job1/triage_{QUESTION.fingerprint}_v1/adapter"
    assert "labels each row" not in job.commands.read_text()


def test_first_compile_trains_new_adapter(tmp_path):
    data_dir = recorded(tmp_path / "data")
    job = write_job(request(data_dir), tmp_path / "jobs")
    tokenize = yaml.safe_load((job.folder / "tokenize.yaml").read_text())
    train = yaml.safe_load((job.folder / "train.yaml").read_text())
    assert "adapter_name_or_path" not in train
    assert "decision_teacher_adapter" not in tokenize
    assert tokenize["decision_teacher_model"] == "/models/base"


def test_gate_target_is_its_own_setting_when_given(tmp_path):
    data_dir = recorded(tmp_path / "data")
    settings = recipe_settings()
    settings["acceptance"].update(target=0.9, gate_target=0.97, measure="pipeline_f1")
    recipe = Recipe.from_mapping(settings)
    assert (recipe.acceptance.measure, recipe.acceptance.gate_target) == ("pipeline_f1", 0.97)
    job = write_job(request(data_dir, recipe=recipe), tmp_path / "jobs")
    assert "--gate '{rule: accuracy_lower_bound, target: 0.97}'" in job.commands.read_text()


def test_gate_and_prompt_settings_come_from_recipe(tmp_path):
    data_dir = recorded(tmp_path / "data")
    settings = recipe_settings()
    settings["acceptance"]["target"] = 0.85
    settings["base_model"].update(prompt_format="strands", option_labels="letters", force_bos=True, max_len=4096)
    job = write_job(request(data_dir, recipe=Recipe.from_mapping(settings)), tmp_path / "jobs")
    assert "--gate '{rule: accuracy_lower_bound, target: 0.85}'" in job.commands.read_text()
    for config in ("tokenize.yaml", "train.yaml"):
        values = yaml.safe_load((job.folder / config).read_text())
        assert (values["decision_prompt_format"], values["decision_option_labels"]) == ("strands", "letters")
        assert (values["decision_force_bos"], values["cutoff_len"]) == (True, 4096)


def test_label_policy_chooses_rows_that_job_trains_on(tmp_path):
    data_dir = recorded(tmp_path / "data", sources=("collecting", "deferred"))
    settings = recipe_settings()
    every = write_job(request(data_dir, recipe=Recipe.from_mapping(settings)), tmp_path / "all")
    settings["compile"]["label_policy"] = "unbiased"
    unbiased = write_job(request(data_dir, recipe=Recipe.from_mapping(settings)), tmp_path / "unbiased")

    def rows(job):
        return sum(json.loads((job.folder / JOB_FILE).read_text())["files"].values())

    assert (rows(every), rows(unbiased)) == (120, 60)


def test_split_seed_chooses_job_splits(tmp_path):
    data_dir = recorded(tmp_path / "data")
    settings = recipe_settings()
    settings["compile"]["split_seed"] = 7
    job = write_job(request(data_dir, recipe=Recipe.from_mapping(settings)), tmp_path / "jobs")
    default = write_job(request(data_dir), tmp_path / "default")

    def files(job):
        return json.loads((job.folder / JOB_FILE).read_text())["files"]

    assert sum(files(job).values()) == sum(files(default).values()) == 120
    assert files(job) != files(default)


def reports_back(job, calibration=True, heldout=True):
    (job.folder / "adapter").mkdir(exist_ok=True)
    (job.folder / "reports").mkdir(exist_ok=True)
    reports = FIXTURES / "decision_reports"
    if calibration:
        shutil.copy(reports / "decision_calibration.json", job.folder / "adapter")
    if heldout:
        shutil.copy(reports / "adapter_heldout.json", job.folder / "reports")


def test_manual_trainer_waits_for_reports_to_come_back(tmp_path):
    data_dir = recorded(tmp_path / "data")
    trainer: Trainer = ManualTrainer(tmp_path / "jobs", "/jobs/job1")
    job = trainer.submit(request(data_dir))
    assert job.commands.exists()
    assert trainer.status(job) is JobStatus.WAITING
    reports_back(job, heldout=False)
    assert trainer.status(job) is JobStatus.WAITING
    reports_back(job)
    assert trainer.status(job) is JobStatus.DONE
    assert job.has_reports()
    calibration, heldout, base = job.report_paths()
    assert (calibration.parent.name, heldout.name, base.name) == (
        "adapter",
        "adapter_heldout.json",
        "base_heldout.json",
    )


def test_manual_trainer_gives_command_to_run_job(tmp_path):
    data_dir = recorded(tmp_path / "data")
    trainer = ManualTrainer(tmp_path / "jobs", "/jobs/job1")
    job = trainer.submit(request(data_dir))
    assert trainer.instructions(job) == [f"bash {job.location}/commands.sh > {job.location}/commands.log 2>&1"]


def test_job_written_by_manual_trainer_is_found_again(tmp_path):
    data_dir = recorded(tmp_path / "data")
    trainer = ManualTrainer(tmp_path / "jobs")
    job = trainer.submit(request(data_dir))
    again = Job.from_folder(job.folder)
    reports_back(again)
    assert trainer.status(again) is JobStatus.DONE


def test_folder_without_job_file_is_not_read_as_job(tmp_path):
    with pytest.raises(FileNotFoundError):
        Job.from_folder(tmp_path)


def test_compile_request_names_its_job_after_its_version():
    plan = CompilePlan(
        compile=True,
        trigger="first",
        reason="",
        labels=100,
        split_labels={},
        sessions=50,
        utilization=None,
        agreement=None,
        audits=0,
        continue_from=None,
    )
    recipe = Recipe.load(FIXTURES / "decision_jobs" / "recipe.yaml")
    assert CompileRequest("triage", QUESTION, "v3", plan, recipe, "/data").job_name == (
        f"triage_{QUESTION.fingerprint}_v3"
    )


def test_refused_job_leaves_no_folder_and_can_be_written_again(tmp_path):
    data_dir = recorded(tmp_path / "data")
    with pytest.raises(ValueError, match="not a multiple"):
        write_job(request(data_dir, gpus=3), tmp_path / "jobs")
    assert not (tmp_path / "jobs").exists() or not any((tmp_path / "jobs").iterdir())
    job = write_job(request(data_dir, gpus=2), tmp_path / "jobs")
    assert job.commands.exists()


def test_failure_while_writing_leaves_no_folder_behind(tmp_path, monkeypatch):
    data_dir = recorded(tmp_path / "data")

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(export, "export", broken)
    with pytest.raises(OSError, match="disk full"):
        write_job(request(data_dir), tmp_path / "jobs")
    assert list((tmp_path / "jobs").iterdir()) == []


def test_job_written_at_same_time_elsewhere_wins_and_this_one_leaves_nothing(tmp_path, monkeypatch):
    data_dir = recorded(tmp_path / "data")
    real_export = export.export
    other = tmp_path / "jobs" / request(data_dir).job_name

    def racing(*args, **kwargs):
        other.mkdir(parents=True)
        (other / "commands.sh").write_text("the other writer's job\n")
        return real_export(*args, **kwargs)

    monkeypatch.setattr(export, "export", racing)
    with pytest.raises(FileExistsError, match="a version is trained only once"):
        write_job(request(data_dir), tmp_path / "jobs")
    assert [path.name for path in (tmp_path / "jobs").iterdir()] == [other.name]
    assert (other / "commands.sh").read_text() == "the other writer's job\n"


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"gpus": 0}, "number of GPUs must be an integer of at least 1"),
        ({"gpus": True}, "number of GPUs must be an integer of at least 1"),
        ({"gpus": 2, "devices": "0"}, "devices must list the job's 2 GPUs"),
        ({"gpus": 1, "devices": "0; rm -rf /"}, "devices must list"),
        ({"gpus": 1, "devices": "a"}, "devices must list"),
        ({"gpus": 1, "devices": "0\n"}, "devices must list"),
    ],
)
def test_job_with_wrong_gpus_is_refused_before_anything_is_written(tmp_path, settings, message):
    data_dir = recorded(tmp_path / "data")
    with pytest.raises(ValueError, match=message):
        write_job(request(data_dir, **settings), tmp_path / "jobs")
    assert not (tmp_path / "jobs").exists()


@pytest.mark.parametrize("location_root", ["/jobs/my jobs", "/jobs/it's", "~/jobs", "jobs", "./jobs"])
def test_location_that_is_not_absolute_path_without_quoting_is_refused(tmp_path, location_root):
    data_dir = recorded(tmp_path / "data")
    with pytest.raises(ValueError, match="location must be an absolute path"):
        write_job(request(data_dir), tmp_path / "jobs", location_root)
    assert not (tmp_path / "jobs").exists()


def test_job_written_from_relative_folder_points_to_it_by_its_absolute_path(tmp_path, monkeypatch):
    data_dir = recorded(tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    job = write_job(request(data_dir), "jobs")
    assert job.location == str((tmp_path / "jobs" / job.name).resolve())


@pytest.mark.parametrize(("epochs", "augmentations"), [(1, 1), (3, 3), (2.5, 3), (0.5, 1), (2.0, 2)])
def test_each_pass_has_its_own_augmentation(tmp_path, epochs, augmentations):
    data_dir = recorded(tmp_path / "data")
    settings = recipe_settings()
    settings["train"]["num_train_epochs"] = epochs
    job = write_job(request(data_dir, recipe=Recipe.from_mapping(settings)), tmp_path / "jobs")
    tokenize = yaml.safe_load((job.folder / "tokenize.yaml").read_text())
    assert tokenize["decision_num_augmentations"] == augmentations
    assert yaml.safe_load((job.folder / "train.yaml").read_text())["num_train_epochs"] == epochs


def job_on_model(tmp_path, found, **base):
    """A job whose base model is a folder here, with ``found`` as its decision_prompt.json (or none)."""
    model = tmp_path / "model"
    model.mkdir(parents=True, exist_ok=True)
    if found is not None:
        (model / "decision_prompt.json").write_text(json.dumps(found))
    settings = recipe_settings()
    settings["base_model"] = {"path": str(model), "max_len": 8192, **base}
    return write_job(request(recorded(tmp_path / "data"), recipe=Recipe.from_mapping(settings)), tmp_path / "jobs")


def run_settings(job):
    return subprocess.run([sys.executable, str(job.folder / "prompt_settings.py")], capture_output=True, text=True)


def configs_of(job):
    return [yaml.safe_load((job.folder / name).read_text()) for name in ("tokenize.yaml", "train.yaml")]


LISTED = {"prompt_format": "read_twice", "option_labels": "numbers", "force_bos": False}


@pytest.mark.parametrize(
    ("found", "problem"),
    [
        ({"prompt_format": "read_twice", "force_bos": False, "max_len": 8192}, None),
        ({"prompt_format": "read_twice", "option_labels": "numbers", "force_bos": False, "max_len": 8192}, None),
        ({"prompt_format": "read_twice", "max_len": 32768}, None),
        ({}, None),
        ({"prompt_format": "strands", "force_bos": False, "max_len": 8192}, "differs from the recipe"),
        ({"prompt_format": "read_twice", "force_bos": True, "max_len": 8192}, "differs from the recipe"),
        ({"option_labels": "letters"}, "differs from the recipe"),
    ],
)
def test_job_stops_when_base_model_settings_disagree_with_recipe(tmp_path, found, problem):
    job = job_on_model(tmp_path, found, **LISTED)
    result = run_settings(job)
    if problem is None:
        assert result.returncode == 0, result.stderr
        for config in configs_of(job):
            assert (config["decision_prompt_format"], config["decision_option_labels"]) == ("read_twice", "numbers")
            assert config["decision_force_bos"] is False
    else:
        assert result.returncode == 1 and problem in result.stderr


def test_max_len_above_that_of_base_model_trains_with_warning(tmp_path):
    job = job_on_model(tmp_path, {"prompt_format": "read_twice", "max_len": 4096}, **LISTED)
    result = run_settings(job)
    assert result.returncode == 0, result.stderr
    assert "warning: the recipe's max_len 8192 is larger than the model's 4096" in result.stderr
    assert all(config["cutoff_len"] == 8192 for config in configs_of(job))


def test_settings_that_recipe_leaves_out_come_from_model(tmp_path):
    found = {"prompt_format": "strands_chat", "option_labels": "letters", "force_bos": False, "max_len": 32768}
    job = job_on_model(tmp_path, found)
    for config in configs_of(job):
        assert "decision_prompt_format" not in config and config["cutoff_len"] == 8192
    result = run_settings(job)
    assert result.returncode == 0, result.stderr
    for config in configs_of(job):
        assert (config["decision_prompt_format"], config["decision_option_labels"]) == ("strands_chat", "letters")
        assert (config["decision_force_bos"], config["cutoff_len"]) == (False, 8192)
    assert "decision_prompt_format=strands_chat" in result.stdout


def test_model_without_label_or_bos_settings_takes_hmf_defaults(tmp_path):
    job = job_on_model(tmp_path, {"prompt_format": "read_twice", "max_len": 8192})
    assert run_settings(job).returncode == 0
    for config in configs_of(job):
        assert (config["decision_option_labels"], config["decision_force_bos"]) == ("numbers", False)


def test_prompt_format_that_neither_model_nor_recipe_gives_stops_job(tmp_path):
    result = run_settings(job_on_model(tmp_path, {"max_len": 8192}))
    assert result.returncode == 1 and "has no prompt_format, and the recipe does not list it" in result.stderr


def test_job_stops_when_base_model_has_no_prompt_settings(tmp_path):
    result = run_settings(job_on_model(tmp_path, None, **LISTED))
    assert result.returncode == 1 and "cannot read the base model's prompt settings" in result.stderr


def test_filling_in_settings_again_replaces_them(tmp_path):
    job = job_on_model(tmp_path, {"prompt_format": "strands_chat", "option_labels": "letters", "max_len": 8192})
    assert run_settings(job).returncode == 0
    assert run_settings(job).returncode == 0
    for name in ("tokenize.yaml", "train.yaml"):
        keys = [line.split(":", 1)[0] for line in (job.folder / name).read_text().splitlines()]
        assert len(keys) == len(set(keys))


def test_prompt_settings_are_filled_in_first_in_job(tmp_path):
    data_dir = recorded(tmp_path / "data")
    job = write_job(request(data_dir), tmp_path / "jobs")
    lines = job.commands.read_text().splitlines()
    assert lines[1:4] == ["export CUDA_VISIBLE_DEVICES=${HMF_JOB_DEVICES:-0}", lines[2], settings_line(job.location)]
    assert lines[2].startswith("set -e")
    assert not (job.folder / "prepare.sh").exists()


def seeded(seed):
    settings = recipe_settings()
    settings["compile"]["split_seed"] = seed
    return Recipe.from_mapping(settings)


def test_submitted_compile_is_job_and_version(tmp_path):
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path / "models", "triage")
    version, job = submit_compile(registry, ManualTrainer(tmp_path / "jobs", "/jobs/job1"), request(data_dir))
    assert (version.id, job.version_id) == ("v1", "v1")
    assert version.adapter == job.adapter == f"/jobs/job1/{job.name}/adapter"
    assert (version.fingerprint, version.split_seed, version.trigger) == (QUESTION.fingerprint, 0, "first")
    assert version.base_model == "/models/base"
    assert version.base_folder == job.base_folder() == "/models/base"
    assert (version.job, version.stage) == (str(job.folder), "training")
    assert version.recipe == recipe_settings()
    assert version.accepted is None
    assert job.commands.exists()
    assert registry.next_version_id() == "v2"


def test_compile_with_another_seed_leaves_no_job_and_no_version(tmp_path):
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path / "models", "triage")
    trainer = ManualTrainer(tmp_path / "jobs")
    submit_compile(registry, trainer, request(data_dir, recipe=seeded(7)))
    with pytest.raises(RegistryError, match="seed 7, not 3"):
        submit_compile(registry, trainer, request(data_dir, "v2", recipe=seeded(3)))
    assert [version.id for version in registry.versions] == ["v1"]
    assert [path.name.endswith("_v1") for path in (tmp_path / "jobs").iterdir()] == [True]
    version, _ = submit_compile(registry, trainer, request(data_dir, "v2", recipe=seeded(7)))
    assert version.id == "v2"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"version": "v2"}, "the request is for version v2, but the next version of 'triage' is v1"),
        ({"decision_point": "route"}, "the request is for the decision point 'route', not 'triage'"),
    ],
)
def test_compile_for_another_version_or_decision_point_is_refused_first(tmp_path, change, message):
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path / "models", "triage")
    compile_request = request(data_dir, change.get("version", "v1"))
    if "decision_point" in change:
        compile_request = CompileRequest(
            change["decision_point"], QUESTION, "v1", compile_request.plan, compile_request.recipe, data_dir
        )
    with pytest.raises(ValueError, match=message):
        submit_compile(registry, ManualTrainer(tmp_path / "jobs"), compile_request)
    assert registry.versions == []
    assert not (tmp_path / "jobs").exists()


class RecordingTrainer:
    """A trainer that notes how many versions the registry had when it was asked to run a job."""

    def __init__(self, registry, fail=False):
        self.registry, self.fail, self.versions_when_submitted = registry, fail, []

    def submit(self, request):
        self.versions_when_submitted.append(len(self.registry.versions))
        if self.fail:
            raise RuntimeError("the training machine is down")
        return Job(request.job_name, Path("/nowhere"), f"/remote/{request.job_name}", request.version_id)

    def status(self, job):
        return JobStatus.WAITING


def test_version_is_added_only_after_trainer_takes_job(tmp_path):
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path / "models", "triage")
    trainer = RecordingTrainer(registry)
    version, job = submit_compile(registry, trainer, request(data_dir))
    assert trainer.versions_when_submitted == [0]
    assert version.adapter == f"/remote/{job.name}/adapter"


def test_trainer_that_fails_leaves_no_version(tmp_path):
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path / "models", "triage")
    with pytest.raises(RuntimeError, match="down"):
        submit_compile(registry, RecordingTrainer(registry, fail=True), request(data_dir))
    assert registry.versions == []
    assert registry.next_version_id() == "v1"


def test_submitting_inside_registry_edit_saves_version(tmp_path):
    data_dir = recorded(tmp_path / "data")
    with Registry.edit(tmp_path / "models", "triage") as registry:
        submit_compile(registry, ManualTrainer(tmp_path / "jobs"), request(data_dir))
    again = Registry.load(tmp_path / "models", "triage")
    assert [(version.id, version.split_seed) for version in again.versions] == [("v1", 0)]


def warm(mode="warm", **settings):
    recipe = recipe_settings()
    recipe["recompile"] = {"mode": mode, **settings}
    return Recipe.from_mapping(recipe)


def test_recipe_without_recompile_section_recompiles_in_full():
    assert Recipe.load(FIXTURES / "decision_jobs" / "recipe.yaml").recompile == RecompileSettings("full", 1.0, 1.0, 0)
    assert warm(epochs=0.5, replay=2, replay_seed=3).recompile == RecompileSettings("warm", 0.5, 2, 3)


def training_positions(job):
    rows = [json.loads(line) for line in next(job.folder.glob("data/triage/*/train.jsonl")).read_text().splitlines()]
    return [row["state"] for row in rows]


def test_warm_recompile_trains_on_new_labels_and_replay_for_its_epochs(tmp_path):
    data_dir = recorded(tmp_path / "data")
    plan = recompile_plan(data_dir)
    assert plan.continue_from_labels == 40
    full = write_job(request(data_dir, "v2", plan), tmp_path / "full")
    job = write_job(request(data_dir, "v2", plan, recipe=warm(epochs=1.5)), tmp_path / "warm")
    description = json.loads((job.folder / JOB_FILE).read_text())
    recompile = description["recompile"]
    assert (recompile["mode"], recompile["epochs"]) == ("warm", 1.5)
    earlier = len(training_positions(full)) - recompile["new_training_rows"]
    assert recompile["new_training_rows"] > 0
    assert recompile["replayed_rows"] == min(earlier, recompile["new_training_rows"])
    assert len(training_positions(job)) == recompile["new_training_rows"] + recompile["replayed_rows"]
    assert set(training_positions(job)) <= set(training_positions(full))
    train = yaml.safe_load((job.folder / "train.yaml").read_text())
    tokenize = yaml.safe_load((job.folder / "tokenize.yaml").read_text())
    assert (train["num_train_epochs"], tokenize["decision_num_augmentations"]) == (1.5, 2)
    assert train["adapter_name_or_path"] == plan.continue_from
    for split in ("calibration", "heldout"):
        assert (job.folder / "data" / "triage" / QUESTION.fingerprint / f"{split}.jsonl").read_text() == (
            full.folder / "data" / "triage" / QUESTION.fingerprint / f"{split}.jsonl"
        ).read_text()


def test_warm_recipe_trains_first_compile_in_full(tmp_path):
    data_dir = recorded(tmp_path / "data")
    job = write_job(request(data_dir, recipe=warm()), tmp_path / "jobs")
    assert json.loads((job.folder / JOB_FILE).read_text())["recompile"] == {"mode": "full"}
    assert yaml.safe_load((job.folder / "train.yaml").read_text())["num_train_epochs"] == 3


def test_warm_recompile_after_many_earlier_labels_replays_as_many_as_it_has_new(tmp_path):
    data_dir = recorded(tmp_path / "data")
    plan = CompilePlan(**{**recompile_plan(data_dir).__dict__, "continue_from_labels": 90})
    job = write_job(request(data_dir, "v2", plan, recipe=warm(replay=1.0)), tmp_path / "jobs")
    recompile = json.loads((job.folder / JOB_FILE).read_text())["recompile"]
    assert recompile["replayed_rows"] == recompile["new_training_rows"] > 0


def test_warm_recompile_without_new_training_rows_trains_in_full(tmp_path):
    data_dir = recorded(tmp_path / "data")
    plan = recompile_plan(data_dir)
    caught_up = CompilePlan(**{**plan.__dict__, "continue_from_labels": 120})
    job = write_job(request(data_dir, "v2", caught_up, recipe=warm()), tmp_path / "jobs")
    assert json.loads((job.folder / JOB_FILE).read_text())["recompile"] == {
        "mode": "full",
        "why": "no training row is newer than the live adapter's compile",
    }
    assert yaml.safe_load((job.folder / "train.yaml").read_text())["num_train_epochs"] == 3
    assert len(training_positions(job)) == sum(
        1 for state in training_positions(write_job(request(data_dir, "v2", plan), tmp_path / "full"))
    )


def test_full_recompile_continues_adapter_on_every_label(tmp_path):
    data_dir = recorded(tmp_path / "data")
    plan = recompile_plan(data_dir)
    job = write_job(request(data_dir, "v2", plan, recipe=warm(mode="full")), tmp_path / "jobs")
    assert json.loads((job.folder / JOB_FILE).read_text())["recompile"] == {"mode": "full"}
    assert yaml.safe_load((job.folder / "train.yaml").read_text())["adapter_name_or_path"] == plan.continue_from


@pytest.mark.parametrize(
    ("live_policy", "why"),
    [
        ("unbiased", "counted under the label policy 'unbiased', not 'all'"),
        (None, "the label policy that the live adapter's labels were counted under is not known"),
    ],
)
def test_warm_recompile_after_label_policy_changed_trains_in_full(tmp_path, live_policy, why):
    data_dir = recorded(tmp_path / "data")
    plan = CompilePlan(**{**recompile_plan(data_dir).__dict__, "continue_from_policy": live_policy})
    job = write_job(request(data_dir, "v2", plan, recipe=warm()), tmp_path / "jobs")
    recompile = json.loads((job.folder / JOB_FILE).read_text())["recompile"]
    assert recompile["mode"] == "full" and why in recompile["why"]
    assert yaml.safe_load((job.folder / "train.yaml").read_text())["num_train_epochs"] == 3


def test_warm_recompile_under_same_new_policy_is_warm(tmp_path):
    data_dir = recorded(tmp_path / "data", sources=("collecting", "audit"))
    settings = recipe_settings()
    settings["compile"]["label_policy"] = "unbiased"
    settings["recompile"] = {"mode": "warm"}
    plan = CompilePlan(**{**recompile_plan(data_dir).__dict__, "continue_from_policy": "unbiased"})
    job = write_job(request(data_dir, "v2", plan, recipe=Recipe.from_mapping(settings)), tmp_path / "jobs")
    assert json.loads((job.folder / JOB_FILE).read_text())["recompile"]["mode"] == "warm"


def test_job_shortens_long_states_to_base_model_window(tmp_path):
    data_dir = recorded(tmp_path / "data")
    long_state = "Ticket:\n" + "".join(f"line {n} " + "x" * 60 + "\n" for n in range(400))
    write_row(
        data_dir,
        QUESTION,
        LLM_ROW,
        label_payload("triage", "triage", QUESTION, long_state, "session-999", "billing", None),
    )
    settings = recipe_settings()
    settings["base_model"]["max_len"] = 2048
    job = write_job(request(data_dir, recipe=Recipe.from_mapping(settings)), tmp_path / "jobs")
    shortened = json.loads((job.folder / JOB_FILE).read_text())["shortened_rows"]
    assert sum(shortened.values()) == 1
    rows = [
        json.loads(line) for path in job.folder.glob("data/triage/*/*.jsonl") for line in path.read_text().splitlines()
    ]
    [row] = [row for row in rows if row["state"].startswith("Ticket:\nline 0 ")]
    assert len(row["state"]) < len(long_state) and "characters left out" in row["state"]


MAIN_COMMIT = "1" * 40
NEWER_COMMIT = "2" * 40


def hub_recipe(revision="main", **base):
    settings = recipe_settings()
    settings["base_model"] = {
        "hub": "StrandsAgents/strands-decider-E2B-gemma4-v2-2611",
        "revision": revision,
        "prompt_format": "strands_chat",
        "option_labels": "letters",
        "max_len": 8192,
        **base,
    }
    return Recipe.from_mapping(settings)


@pytest.fixture
def fake_hub(monkeypatch):
    """The Hub as resolve_hub sees it, where main is MAIN_COMMIT and every request is recorded."""
    from ai_functions.experimental.jit.decision import jobs
    from ai_functions.experimental.jit.decision.hub import STRANDS_V2, HubModel

    asked = []
    commits = {"main": MAIN_COMMIT}

    def resolve(repo_id, revision="main"):
        asked.append((repo_id, revision))
        return HubModel(repo_id, revision, commits.get(revision, revision), STRANDS_V2)

    monkeypatch.setattr(jobs, "resolve_hub", resolve)
    return type("FakeHub", (), {"asked": asked, "commits": commits})


def test_recipe_can_name_its_base_model_on_hub():
    recipe = hub_recipe()
    assert (recipe.base_model.hub, recipe.base_model.revision, recipe.base_model.path) == (
        "StrandsAgents/strands-decider-E2B-gemma4-v2-2611",
        "main",
        None,
    )
    settings = recipe_settings()
    settings["base_model"] = {"hub": "org/model", "prompt_format": "strands"}
    assert Recipe.from_mapping(settings).base_model.revision == "main"


@pytest.mark.parametrize(
    ("base", "message"),
    [
        ({"hub": "org/.."}, "base_model.hub must name a model on the Hub as owner/name"),
        ({"hub": "model"}, "base_model.hub must name a model on the Hub as owner/name"),
        ({"revision": "my branch"}, "base_model.revision must be a branch, a tag, or a commit"),
        ({"revision": ""}, "base_model.revision must be a branch, a tag, or a commit"),
        ({"revision": "v1;rm"}, "base_model.revision must be a branch, a tag, or a commit"),
        ({"revision": "main\n"}, "base_model.revision must be a branch, a tag, or a commit"),
    ],
)
def test_wrong_hub_name_or_revision_is_refused(base, message):
    with pytest.raises(RecipeError, match=message):
        hub_recipe(**base)


def test_path_base_is_its_folder(tmp_path):
    from ai_functions.experimental.jit.decision.jobs import base_for

    registry = Registry.load(tmp_path, "triage")
    base = base_for(
        Recipe.load(FIXTURES / "decision_jobs" / "recipe.yaml"), registry, first_plan(recorded(tmp_path / "data"))
    )
    assert (base.reference, base.kind, base.hub, base.commit) == ("/models/base", "hmf", None, None)


def test_first_compile_pins_hub_revision_to_its_commit(tmp_path, fake_hub):
    from ai_functions.experimental.jit.decision.jobs import base_for

    registry = Registry.load(tmp_path, "triage")
    base = base_for(hub_recipe(), registry, first_plan(recorded(tmp_path / "data")))
    assert base.reference == f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{MAIN_COMMIT}"
    assert (base.kind, base.commit) == ("strands_v2", MAIN_COMMIT)
    assert fake_hub.asked == [("StrandsAgents/strands-decider-E2B-gemma4-v2-2611", "main")]


def live_version_on(registry, base_model, plan, base_kind="strands_v2", base_revision="main"):
    version = registry.add_version(
        QUESTION.fingerprint, base_model, "/jobs/job1/v1/adapter", {}, plan, 0, base_kind, base_revision
    )
    registry.record_acceptance(version.id, ACCEPTED)
    registry.activate(version.id, QUESTION.fingerprint)
    return version


ACCEPTED = AcceptanceResult(True, "accepted", None)


def test_recompile_keeps_commit_of_live_version_after_main_moved(tmp_path, fake_hub):
    from ai_functions.experimental.jit.decision.jobs import base_for

    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path, "triage")
    live_version_on(registry, f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{MAIN_COMMIT}", first_plan(data_dir))
    fake_hub.commits["main"] = NEWER_COMMIT
    base = base_for(hub_recipe(), registry, recompile_plan(data_dir))
    assert (base.commit, base.kind, base.revision, base.pinned_by) == (
        MAIN_COMMIT,
        "strands_v2",
        "main",
        "the live version v1",
    )
    assert fake_hub.asked == []


def test_recompile_from_record_without_kind_asks_hub_once_for_it(tmp_path, fake_hub):
    from ai_functions.experimental.jit.decision.jobs import base_for

    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path, "triage")
    pinned = f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{MAIN_COMMIT}"
    live_version_on(registry, pinned, first_plan(data_dir), base_kind=None, base_revision=None)
    base = base_for(hub_recipe(), registry, recompile_plan(data_dir))
    assert (base.commit, base.kind) == (MAIN_COMMIT, "strands_v2")
    assert fake_hub.asked == [("StrandsAgents/strands-decider-E2B-gemma4-v2-2611", MAIN_COMMIT)]


def test_recompile_needs_no_hub_at_all(tmp_path, monkeypatch):
    from ai_functions.experimental.jit.decision import jobs
    from ai_functions.experimental.jit.decision.hub import HubError

    def unreachable(repo_id, revision="main"):
        raise HubError("cannot reach the Hub")

    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path, "triage")
    live_version_on(registry, f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{MAIN_COMMIT}", first_plan(data_dir))
    monkeypatch.setattr(jobs, "resolve_hub", unreachable)
    assert jobs.base_for(hub_recipe(), registry, recompile_plan(data_dir)).commit == MAIN_COMMIT


def test_recompile_warns_when_it_keeps_live_base_over_new_revision(tmp_path, fake_hub, caplog):
    from ai_functions.experimental.jit.decision.jobs import base_for

    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path, "triage")
    live_version_on(registry, f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{MAIN_COMMIT}", first_plan(data_dir))
    with caplog.at_level("WARNING", logger="ai_functions.experimental.jit.decision.jobs"):
        base = base_for(hub_recipe(revision="v3"), registry, recompile_plan(data_dir))
        base_for(hub_recipe(revision="main"), registry, recompile_plan(data_dir))
    assert base.commit == MAIN_COMMIT
    [warning] = [record.getMessage() for record in caplog.records]
    assert "of the live version v1, pinned from the revision" in warning
    assert "pinned from the revision 'main'" in warning and "the recipe's revision 'v3' applies" in warning


def test_compile_with_no_live_version_resolves_main_again(tmp_path, fake_hub):
    from ai_functions.experimental.jit.decision.jobs import base_for

    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path, "triage")
    fake_hub.commits["main"] = NEWER_COMMIT
    rejected_again = CompilePlan(**{**recompile_plan(data_dir).__dict__, "continue_from": None})
    assert base_for(hub_recipe(), registry, rejected_again).commit == NEWER_COMMIT


@pytest.mark.parametrize(
    ("live_base", "recipe"),
    [
        (f"org/another@{MAIN_COMMIT}", "hub"),
        ("StrandsAgents/strands-decider-E2B-gemma4-v2-2611", "hub"),
        ("/models/older", "path"),
        (f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{MAIN_COMMIT}", "path"),
    ],
)
def test_recompile_whose_recipe_names_another_base_is_refused(tmp_path, fake_hub, live_base, recipe):
    from ai_functions.experimental.jit.decision.jobs import base_for

    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path, "triage")
    live_version_on(registry, live_base, first_plan(data_dir))
    chosen = hub_recipe() if recipe == "hub" else Recipe.load(FIXTURES / "decision_jobs" / "recipe.yaml")
    with pytest.raises(
        ValueError, match=f"live version v1 of 'triage' was trained on {live_base}, but the recipe names"
    ):
        base_for(chosen, registry, recompile_plan(data_dir))


def test_job_on_hub_base_points_to_its_folder_in_models_root(tmp_path, fake_hub):
    from ai_functions.experimental.jit.decision.jobs import BaseModel

    data_dir = recorded(tmp_path / "data")
    base = BaseModel(f"org/model@{MAIN_COMMIT}", "strands_v2", "org/model", MAIN_COMMIT)
    job = write_job(request(data_dir, recipe=hub_recipe(), base=base), tmp_path / "jobs", "/jobs/job1")
    folder = f"/jobs/models/org__model@{MAIN_COMMIT}"
    for config in ("tokenize.yaml", "train.yaml"):
        assert yaml.safe_load((job.folder / config).read_text())["model_name_or_path"] == folder
    commands = job.commands.read_text()
    assert f"hmf decision-eval calibrate {folder} " in commands
    assert f"{folder}/decision_prompt.json" in (job.folder / "prompt_settings.py").read_text()
    described = json.loads((job.folder / JOB_FILE).read_text())["base_model"]
    assert described == {
        "reference": f"org/model@{MAIN_COMMIT}",
        "kind": "strands_v2",
        "hub": "org/model",
        "commit": MAIN_COMMIT,
        "revision": None,
        "pinned_by": "the recipe's path",
        "checkpoint_base": None,
        "folder": folder,
    }


def test_models_root_can_be_set(tmp_path):
    from ai_functions.experimental.jit.decision.jobs import BaseModel

    data_dir = recorded(tmp_path / "data")
    base = BaseModel(f"org/model@{MAIN_COMMIT}", "hmf", "org/model", MAIN_COMMIT)
    job = write_job(
        request(data_dir, recipe=hub_recipe(), base=base), tmp_path / "jobs", "/jobs/job1", "/shared/models"
    )
    train = yaml.safe_load((job.folder / "train.yaml").read_text())
    assert train["model_name_or_path"] == f"/shared/models/org__model@{MAIN_COMMIT}"
    with pytest.raises(ValueError, match="base model's folder must be an absolute path"):
        write_job(request(data_dir, "v2", recipe=hub_recipe(), base=base), tmp_path / "jobs", "/jobs/job1", "models")


def test_hub_recipe_needs_its_base_pinned_before_job_is_written(tmp_path):
    with pytest.raises(ValueError, match="must be pinned to a commit first"):
        write_job(request(recorded(tmp_path / "data"), recipe=hub_recipe()), tmp_path / "jobs")
    assert not (tmp_path / "jobs").exists()


def test_submitted_compile_records_its_pinned_base_and_recompile_keeps_it(tmp_path, fake_hub):
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path / "models", "triage")
    trainer = ManualTrainer(tmp_path / "jobs", "/jobs/job1")
    first, _ = submit_compile(registry, trainer, request(data_dir, recipe=hub_recipe()))
    assert first.base_model == f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{MAIN_COMMIT}"
    registry.record_acceptance(first.id, ACCEPTED)
    registry.activate(first.id, QUESTION.fingerprint)
    fake_hub.commits["main"] = NEWER_COMMIT
    second, job = submit_compile(registry, trainer, request(data_dir, "v2", recompile_plan(data_dir), hub_recipe()))
    assert second.base_model == first.base_model
    assert (first.base_kind, first.base_revision) == ("strands_v2", "main")
    assert (second.base_kind, second.base_revision) == ("strands_v2", "main")
    pinned_by = json.loads((job.folder / JOB_FILE).read_text())["base_model"]["pinned_by"]
    assert pinned_by == "the live version v1"
    assert fake_hub.asked == [("StrandsAgents/strands-decider-E2B-gemma4-v2-2611", "main")]
    assert f"@{MAIN_COMMIT}" in yaml.safe_load((job.folder / "train.yaml").read_text())["model_name_or_path"]


def test_compile_whose_hub_model_cannot_be_resolved_leaves_no_job_and_no_version(tmp_path, monkeypatch):
    from ai_functions.experimental.jit.decision import jobs
    from ai_functions.experimental.jit.decision.hub import HubError

    def unreachable(repo_id, revision="main"):
        raise HubError("cannot reach the Hub")

    monkeypatch.setattr(jobs, "resolve_hub", unreachable)
    registry = Registry.load(tmp_path / "models", "triage")
    with pytest.raises(HubError):
        submit_compile(
            registry, ManualTrainer(tmp_path / "jobs"), request(recorded(tmp_path / "data"), recipe=hub_recipe())
        )
    assert registry.versions == [] and not (tmp_path / "jobs").exists()


STAND_IN = """import json, os, sys, time
time.sleep(float(os.environ.get("STAND_IN_SLEEP", "0")))
calls = os.environ["STAND_IN_CALLS"]
with open(calls, "a") as file:
    file.write(json.dumps({"tool": TOOL, "args": ARGS}) + "\\n")
if os.environ.get("STAND_IN_FAILS") == TOOL:
    sys.exit("the conversion failed")
os.makedirs(OUTPUT)
with open(os.path.join(OUTPUT, "decision_prompt.json"), "w") as file:
    json.dump({"prompt_format": "strands_chat", "option_labels": "letters", "force_bos": False, "max_len": 32768}, file)
"""


@pytest.fixture
def training_machine(tmp_path, monkeypatch):
    """HMF's training/ folder, with stand-ins for its converters and for huggingface_hub, and python on PATH."""
    training = tmp_path / "training"
    (training / "scripts").mkdir(parents=True)
    for script, tool in (("strands_to_hmf_decision.py", "v1"), ("strands_v2_to_hmf_decision.py", "v2")):
        (training / "scripts" / script).write_text(
            f"TOOL = {tool!r}\nimport sys\nARGS = sys.argv[1:]\nOUTPUT = ARGS[ARGS.index('--output_dir') + 1]\n"
            + STAND_IN
        )
    hub = tmp_path / "stand_in_hub" / "huggingface_hub"
    hub.mkdir(parents=True)
    (hub / "__init__.py").write_text(
        "def snapshot_download(repo_id, revision=None, local_dir=None):\n"
        "    import json, os\n"
        "    if local_dir is None:  # a download into the cache, whose folder is returned\n"
        "        path = os.path.join(os.environ['STAND_IN_CACHE'], repo_id.replace('/', '--') + '@' + revision)\n"
        "        os.makedirs(path, exist_ok=True)\n"
        "        with open(os.environ['STAND_IN_CALLS'], 'a') as file:\n"
        "            file.write(json.dumps({'tool': 'cache', 'args': [repo_id, revision]}) + '\\n')\n"
        "        return path\n"
        "    TOOL, ARGS, OUTPUT = 'download', [repo_id, revision, local_dir], local_dir\n"
        + "\n".join("    " + line for line in STAND_IN.splitlines())
        + "\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "stand_in_hub"))
    monkeypatch.setenv("STAND_IN_CALLS", str(tmp_path / "calls.jsonl"))
    monkeypatch.setenv("STAND_IN_CACHE", str(tmp_path / "hub_cache"))
    monkeypatch.delenv("STAND_IN_FAILS", raising=False)
    return training


def hub_job(tmp_path, kind, version="v1", checkpoint_base=None):
    from ai_functions.experimental.jit.decision.jobs import BaseModel

    base = BaseModel(
        f"org/model@{MAIN_COMMIT}", kind, "org/model", MAIN_COMMIT, "main", "the revision main", checkpoint_base
    )
    settings = recipe_settings()
    settings["base_model"] = {"hub": "org/model", "max_len": 8192}
    recipe = Recipe.from_mapping(settings)
    return write_job(
        request(recorded(tmp_path / "data"), version, recipe=recipe, base=base),
        tmp_path / "jobs",
        str(tmp_path / "remote" / "job1"),
    )


def prepare(job, training):
    return subprocess.run(["bash", str(job.folder / "prepare.sh")], cwd=training, capture_output=True, text=True)


def leftovers(tmp_path):
    return sorted(path.name for path in (tmp_path / "remote" / "models").glob(".preparing.*"))


def calls(tmp_path):
    path = tmp_path / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize(
    ("kind", "tool", "args"),
    [
        ("strands_v2", "v2", ["--checkpoint", "org/model", "--revision", MAIN_COMMIT, "--output_dir"]),
        ("strands_v1", "v1", ["--checkpoint", "org/model", "--revision", MAIN_COMMIT, "--output_dir"]),
        ("hmf", "download", ["org/model", MAIN_COMMIT]),
    ],
)
def test_hub_base_is_converted_or_downloaded_at_its_commit_once(tmp_path, training_machine, kind, tool, args):
    job = hub_job(tmp_path, kind)
    folder = tmp_path / "remote" / "models" / f"org__model@{MAIN_COMMIT}"
    result = prepare(job, training_machine)
    assert result.returncode == 0, result.stderr
    assert (folder / ".prepared").exists() and (folder / "decision_prompt.json").exists()
    assert leftovers(tmp_path) == []
    [call] = calls(tmp_path)
    assert call["tool"] == tool and call["args"][: len(args)] == args
    work = call["args"][-1 if tool == "download" else len(args)]
    assert ".preparing." in work and work.endswith("/model")
    if kind == "strands_v1":
        assert call["args"][-1] == "--merge"
    assert prepare(job, training_machine).returncode == 0
    assert len(calls(tmp_path)) == 1


def test_failed_conversion_leaves_no_model_and_is_tried_again(tmp_path, training_machine, monkeypatch):
    job = hub_job(tmp_path, "strands_v2")
    folder = tmp_path / "remote" / "models" / f"org__model@{MAIN_COMMIT}"
    monkeypatch.setenv("STAND_IN_FAILS", "v2")
    result = prepare(job, training_machine)
    assert result.returncode != 0 and "the conversion failed" in result.stderr
    assert not folder.exists() and leftovers(tmp_path) == []
    monkeypatch.delenv("STAND_IN_FAILS")
    assert prepare(job, training_machine).returncode == 0
    assert (folder / ".prepared").exists()
    assert len(calls(tmp_path)) == 2


def test_model_folder_left_by_something_else_stops_job_and_is_kept(tmp_path, training_machine):
    job = hub_job(tmp_path, "strands_v2")
    folder = tmp_path / "remote" / "models" / f"org__model@{MAIN_COMMIT}"
    folder.mkdir(parents=True)
    (folder / "half_written.safetensors").write_text("x")
    result = prepare(job, training_machine)
    assert result.returncode != 0 and "exists, but is not a prepared model, so remove it" in result.stderr
    assert (folder / "half_written.safetensors").exists() and not (folder / ".prepared").exists()
    assert not (folder / "model").exists() and leftovers(tmp_path) == []


def test_jobs_that_prepare_one_model_at_once_without_lock_share_it(tmp_path, training_machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_SLEEP", "0.5")
    first, second = hub_job(tmp_path, "strands_v2", "v1"), hub_job(tmp_path, "strands_v2", "v2")
    folder = tmp_path / "remote" / "models" / f"org__model@{MAIN_COMMIT}"
    runs = [
        subprocess.Popen(
            ["bash", str(job.folder / "prepare.sh")], cwd=training_machine, stderr=subprocess.PIPE, text=True
        )
        for job in (first, second)
    ]
    results = [(run.wait(), run.stderr.read()) for run in runs]
    assert all(code == 0 for code, _ in results), results
    assert (folder / ".prepared").exists() and (folder / "decision_prompt.json").exists()
    assert not (folder / "model").exists()
    assert leftovers(tmp_path) == []
    assert len(calls(tmp_path)) == 2


def test_prepared_hub_base_gives_its_settings_to_job(tmp_path, training_machine):
    job = hub_job(tmp_path, "strands_v2")
    shutil.copytree(job.folder, job.location)  # as copying the job to the machine that trains does
    there = Job(job.name, Path(job.location), job.location, job.version_id)
    assert prepare(there, training_machine).returncode == 0
    result = run_settings(there)
    assert result.returncode == 0, result.stderr
    for config in configs_of(there):
        assert (config["decision_prompt_format"], config["decision_option_labels"]) == ("strands_chat", "letters")


def test_hub_job_prepares_its_base_first_under_lock(tmp_path):
    job = hub_job(tmp_path, "strands_v2")
    folder = f"{tmp_path}/remote/models/org__model@{MAIN_COMMIT}"
    lines = job.commands.read_text().splitlines()
    assert lines[3] == f"mkdir -p {tmp_path}/remote/models"
    assert lines[4].startswith(
        f"if command -v flock >/dev/null; then flock {folder}.lock bash {job.location}/prepare.sh; "
    )
    assert lines[5] == settings_line(job.location)


def test_v1_checkpoint_is_converted_from_base_commit_that_was_checked(tmp_path, training_machine):
    job = hub_job(tmp_path, "strands_v1", checkpoint_base=f"Qwen/base@{NEWER_COMMIT}")
    assert prepare(job, training_machine).returncode == 0
    cache, convert = calls(tmp_path)
    assert cache == {"tool": "cache", "args": ["Qwen/base", NEWER_COMMIT]}
    assert convert["tool"] == "v1"
    assert convert["args"][-2:] == ["--base_model", str(tmp_path / "hub_cache" / f"Qwen--base@{NEWER_COMMIT}")]
    assert "--merge" in convert["args"]


def test_job_records_base_that_v1_checkpoint_is_converted_from(tmp_path):
    job = hub_job(tmp_path, "strands_v1", checkpoint_base=f"Qwen/base@{NEWER_COMMIT}")
    assert (
        json.loads((job.folder / JOB_FILE).read_text())["base_model"]["checkpoint_base"] == f"Qwen/base@{NEWER_COMMIT}"
    )


def test_v1_checkpoint_base_is_kept_on_its_version_and_through_recompile(tmp_path, monkeypatch):
    from ai_functions.experimental.jit.decision import jobs
    from ai_functions.experimental.jit.decision.hub import STRANDS_V1, HubModel

    asked = []

    def resolve(repo_id, revision="main"):
        asked.append((repo_id, revision))
        return HubModel(repo_id, revision, MAIN_COMMIT, STRANDS_V1, base=f"Qwen/base@{NEWER_COMMIT}")

    monkeypatch.setattr(jobs, "resolve_hub", resolve)
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path / "models", "triage")
    trainer = ManualTrainer(tmp_path / "jobs", "/jobs/job1")
    settings = recipe_settings()
    settings["base_model"] = {"hub": "org/model", "max_len": 8192}
    recipe = Recipe.from_mapping(settings)
    first, _ = submit_compile(registry, trainer, request(data_dir, recipe=recipe))
    assert first.checkpoint_base == f"Qwen/base@{NEWER_COMMIT}"
    registry.record_acceptance(first.id, ACCEPTED)
    registry.activate(first.id, QUESTION.fingerprint)
    second, job = submit_compile(registry, trainer, request(data_dir, "v2", recompile_plan(data_dir), recipe))
    assert second.checkpoint_base == first.checkpoint_base
    assert asked == [("org/model", "main")]
    assert "--base_model" in (job.folder / "prepare.sh").read_text()


def test_v1_record_without_checkpoint_base_asks_hub_for_it(tmp_path, monkeypatch):
    from ai_functions.experimental.jit.decision import jobs
    from ai_functions.experimental.jit.decision.hub import STRANDS_V1, HubModel

    monkeypatch.setattr(
        jobs,
        "resolve_hub",
        lambda repo_id, revision="main": HubModel(
            repo_id, revision, revision, STRANDS_V1, base="Qwen/base@" + "3" * 40
        ),
    )
    data_dir = recorded(tmp_path / "data")
    registry = Registry.load(tmp_path, "triage")
    live_version_on(registry, f"org/model@{MAIN_COMMIT}", first_plan(data_dir), base_kind="strands_v1")
    settings = recipe_settings()
    settings["base_model"] = {"hub": "org/model", "max_len": 8192}
    base = jobs.base_for(Recipe.from_mapping(settings), registry, recompile_plan(data_dir))
    assert base.checkpoint_base == "Qwen/base@" + "3" * 40


def test_v1_conversion_is_kept_apart_for_each_base_commit():
    from ai_functions.experimental.jit.decision.jobs import BaseModel

    def v1_on(base):
        return BaseModel(f"org/model@{MAIN_COMMIT}", "strands_v1", "org/model", MAIN_COMMIT, checkpoint_base=base)

    older, newer = v1_on(f"Qwen/base@{MAIN_COMMIT}"), v1_on(f"Qwen/base@{NEWER_COMMIT}")
    assert older.folder("/jobs/models") == f"/jobs/models/org__model@{MAIN_COMMIT}+Qwen__base@{MAIN_COMMIT}"
    assert older.folder("/jobs/models") != newer.folder("/jobs/models")
    assert v1_on(None).folder("/jobs/models") == f"/jobs/models/org__model@{MAIN_COMMIT}"


def test_v1_job_prepares_and_trains_on_folder_of_its_base(tmp_path, training_machine):
    job = hub_job(tmp_path, "strands_v1", checkpoint_base=f"Qwen/base@{NEWER_COMMIT}")
    folder = tmp_path / "remote" / "models" / f"org__model@{MAIN_COMMIT}+Qwen__base@{NEWER_COMMIT}"
    assert yaml.safe_load((job.folder / "train.yaml").read_text())["model_name_or_path"] == str(folder)
    assert prepare(job, training_machine).returncode == 0
    assert (folder / ".prepared").exists()


def test_folder_name_of_ids_at_hub_limits_still_fits():
    from ai_functions.experimental.jit.decision.jobs import MAX_FOLDER_NAME, BaseModel

    owner, name = "o" * 96, "n" * 96
    longest = BaseModel(
        f"{owner}/{name}@{MAIN_COMMIT}",
        "strands_v1",
        f"{owner}/{name}",
        MAIN_COMMIT,
        checkpoint_base=f"{owner}/{name}@{NEWER_COMMIT}",
    )
    folder = longest.folder("/jobs/models").rsplit("/", 1)[1]
    assert len(folder) == MAX_FOLDER_NAME
    assert len(folder + ".lock") <= 255 and len(".preparing.XXXXXX") <= 255
    assert folder.startswith(f"{owner}__nnn") and len(folder.rsplit("-", 1)[1]) == 16
    assert longest.folder("/jobs/models") == longest.folder("/jobs/models")


def test_long_folder_names_that_differ_only_at_end_stay_apart():
    from ai_functions.experimental.jit.decision.jobs import BaseModel

    def v1_on(base_commit):
        owner, name = "o" * 96, "n" * 96
        return BaseModel(
            f"{owner}/{name}@{MAIN_COMMIT}",
            "strands_v1",
            f"{owner}/{name}",
            MAIN_COMMIT,
            checkpoint_base=f"Qwen/base@{base_commit}",
        )

    assert v1_on(MAIN_COMMIT).folder("/m") != v1_on(NEWER_COMMIT).folder("/m")


def test_short_folder_names_are_kept_as_they_are():
    from ai_functions.experimental.jit.decision.jobs import BaseModel

    base = BaseModel(
        f"org/model@{MAIN_COMMIT}", "strands_v1", "org/model", MAIN_COMMIT, checkpoint_base=f"Qwen/base@{NEWER_COMMIT}"
    )
    assert base.folder("/m") == f"/m/org__model@{MAIN_COMMIT}+Qwen__base@{NEWER_COMMIT}"


def floor_job(tmp_path, min_threshold=0.5):
    settings = recipe_settings()
    settings["acceptance"] = {**settings["acceptance"], "min_threshold": min_threshold}
    job = write_job(
        request(recorded(tmp_path / "data"), recipe=Recipe.from_mapping(settings)),
        tmp_path / "jobs",
        str(tmp_path / "run"),
    )
    adapter = Path(job.location) / "adapter"
    adapter.mkdir(parents=True)
    return job, adapter / "decision_calibration.json"


def run_floor(job):
    return subprocess.run([sys.executable, str(job.folder / "gate_floor.py")], capture_output=True, text=True)


def calibration_with(thresholds):
    return {"temperature_by_kind": {"choice": 0.6}, "gate": {"rule": "accuracy_lower_bound", "thresholds": thresholds}}


def test_gate_floor_runs_right_after_calibrating(tmp_path):
    job, _ = floor_job(tmp_path)
    lines = job.commands.read_text().splitlines()
    calibrate = next(i for i, line in enumerate(lines) if line.startswith("hmf decision-eval calibrate"))
    assert lines[calibrate + 1] == floor_line(job.location)
    assert "--adapter_name_or_path" in lines[calibrate + 2] and "adapter_heldout.json" in lines[calibrate + 2]


def test_threshold_below_min_threshold_is_raised_to_it_and_fitted_one_kept(tmp_path):
    job, calibration = floor_job(tmp_path)
    calibration.write_text(json.dumps(calibration_with({"choice": 0.443, "noul": 0.81, "score": None})))
    result = run_floor(job)
    assert result.returncode == 0, result.stderr
    assert "the choice threshold 0.443 is raised to 0.500, the lowest accepted" in result.stdout
    written = json.loads(calibration.read_text())
    assert written["gate"]["thresholds"] == {"choice": 0.5, "noul": 0.81, "score": None}
    assert written["gate_floor"] == {"floor": 0.5, "fitted": {"choice": 0.443}}
    assert written["temperature_by_kind"] == {"choice": 0.6}
    assert not calibration.with_name(calibration.name + ".tmp").exists()


def test_raising_thresholds_again_changes_nothing(tmp_path):
    job, calibration = floor_job(tmp_path)
    calibration.write_text(json.dumps(calibration_with({"choice": 0.3})))
    run_floor(job)
    once = calibration.read_text()
    result = run_floor(job)
    assert result.returncode == 0 and "no threshold is below 0.500, so none is raised" in result.stdout
    assert calibration.read_text() == once
    assert json.loads(once)["gate_floor"]["fitted"] == {"choice": 0.3}


@pytest.mark.parametrize("thresholds", [{"choice": 0.5}, {"choice": 0.97, "noul": 1.2}, {"choice": None}, {}])
def test_thresholds_at_or_above_min_threshold_or_none_are_left_as_they_are(tmp_path, thresholds):
    job, calibration = floor_job(tmp_path)
    text = json.dumps(calibration_with(thresholds))
    calibration.write_text(text)
    result = run_floor(job)
    assert result.returncode == 0, result.stderr
    assert calibration.read_text() == text


def test_floor_is_min_threshold_of_recipe(tmp_path):
    job, calibration = floor_job(tmp_path, min_threshold=0.7)
    calibration.write_text(json.dumps(calibration_with({"choice": 0.6})))
    assert run_floor(job).returncode == 0
    assert json.loads(calibration.read_text())["gate"]["thresholds"] == {"choice": 0.7}
    job, calibration = floor_job(tmp_path / "none", min_threshold=0)
    calibration.write_text(json.dumps(calibration_with({"choice": 0.01})))
    assert run_floor(job).returncode == 0
    assert json.loads(calibration.read_text())["gate"]["thresholds"] == {"choice": 0.01}


@pytest.mark.parametrize("text", [None, "not json", json.dumps({"gate": {}}), json.dumps([1])])
def test_job_stops_when_its_calibration_has_no_thresholds(tmp_path, text):
    job, calibration = floor_job(tmp_path)
    if text is not None:
        calibration.write_text(text)
    result = run_floor(job)
    assert result.returncode != 0
    assert "cannot read the gate's thresholds" in result.stderr


@pytest.mark.parametrize("text", [None, "not json", "[]", json.dumps({"base_model": "x"}), json.dumps({})])
def test_job_description_without_base_folder_gives_none(tmp_path, text):
    folder = tmp_path / "job"
    folder.mkdir()
    if text is not None:
        (folder / "job.json").write_text(text)
    assert Job("job", folder, "/jobs/job", "v1").base_folder() is None


def test_recipe_sets_max_failed_share():
    settings = recipe_settings()
    settings["compile"].update(max_failed_share=0.1)
    assert Recipe.from_mapping(settings).compile.max_failed_share == 0.1
    assert Recipe.from_mapping(recipe_settings()).compile.max_failed_share == 0.05


def test_recipe_with_live_section_is_refused():
    with pytest.raises(RecipeError, match=r"unknown sections \['live'\]"):
        Recipe.from_mapping({**recipe_settings(), "live": {"audit_rate": 0.1}})


def test_recompile_evaluates_live_version_on_same_held_out_rows_last(tmp_path):
    data_dir = recorded(tmp_path / "data")
    plan = recompile_plan(data_dir)
    job = write_job(request(data_dir, "v2", plan), tmp_path / "jobs", "/jobs/job1")
    commands = (job.folder / "commands.sh").read_text().splitlines()
    live = commands[-1]
    assert f"--adapter_name_or_path {plan.continue_from} " in live and live.endswith("judged without comparing them'")
    assert "--out /jobs/job1/" in live and "/reports/live_heldout.json --rows_out " in live
    # The live version is evaluated on the same held-out file as the new adapter, whose evaluation also
    # writes its rows.
    adapter = commands[-2]
    heldout = adapter.split("--data ")[1].split(" ")[0]
    assert live.split("--data ")[1].split(" ")[0] == heldout
    assert adapter.endswith("/reports/adapter_heldout_rows.jsonl")


def test_only_recompile_has_files_to_compare_with_live_version(tmp_path):
    data_dir = recorded(tmp_path / "data")
    first = write_job(request(data_dir, "v1", first_plan(data_dir)), tmp_path / "jobs", "/jobs/job1")
    assert first.live_comparison_paths() is None
    again = write_job(request(data_dir, "v2", recompile_plan(data_dir)), tmp_path / "jobs", "/jobs/job1")
    assert again.live_comparison_paths() == live_report_paths(again.folder)


def test_first_compile_evaluates_no_live_version(tmp_path):
    data_dir = recorded(tmp_path / "data")
    job = write_job(request(data_dir, "v1", first_plan(data_dir)), tmp_path / "jobs", "/jobs/job1")
    commands = (job.folder / "commands.sh").read_text()
    assert "live_heldout" not in commands and "--rows_out" in commands
    assert [path.name for path in live_report_paths(job.folder)] == [
        "adapter_heldout_rows.jsonl",
        "live_heldout.json",
        "live_heldout_rows.jsonl",
    ]
