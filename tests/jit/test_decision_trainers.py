"""Trainers that run compile jobs on this machine, and trainers made from a settings file."""

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Literal

import pytest
import yaml
from decision_helpers import FIXTURES, recipe_settings, wait_for

from ai_functions.experimental.jit.decision.data import LLM_ROW, write_row
from ai_functions.experimental.jit.decision.jobs import CompileRequest, Job, JobStatus, ManualTrainer, Recipe
from ai_functions.experimental.jit.decision.labels import label_payload
from ai_functions.experimental.jit.decision.planner import CompileRules, CompileState, plan_compile, read_rows
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.trainers import (
    EXIT_FILE,
    LOG_FILE,
    STARTED_FILE,
    BackendError,
    LocalTrainer,
    TrainerError,
    load_trainer,
)

QUESTION = question_for(Literal["billing", "technical", "sales"])

STAND_IN_HMF = r"""#!/usr/bin/env bash
# A stand-in for hmf, which records each call and writes what the real commands would.
echo "$*|${CUDA_VISIBLE_DEVICES:-}|${STAND_IN_MARK:-}" >> "$STAND_IN_CALLS"
echo "stand-in hmf $1 $2"
config_value() { sed -n "s/^$1: \"\(.*\)\"$/\1/p" "$2"; }
case "$1" in
  preprocess) ;;
  train)
    sleep "${STAND_IN_TRAIN_SLEEP:-0}"
    if [ "${STAND_IN_FAIL:-}" = train ]; then echo "training failed: out of memory" >&2; exit 3; fi
    out=$(config_value output_dir "$2"); mkdir -p "$out"; touch "$out/adapter_model.safetensors" ;;
  decision-eval)
    if [ -n "${STAND_IN_NO_REPORTS:-}" ] && [ "$2" = evaluate ]; then exit 0; fi
    args=("$@")
    for i in "${!args[@]}"; do
      case "${args[$i]}" in
        --adapter_name_or_path) adapter="${args[$((i + 1))]}" ;;
        --out) out="${args[$((i + 1))]}" ;;
      esac
    done
    if [ "$2" = calibrate ]; then cp "$STAND_IN_REPORTS/decision_calibration.json" "$adapter/"; fi
    if [ "$2" = evaluate ]; then
      mkdir -p "$(dirname "$out")"
      if [ -n "${adapter:-}" ]; then report=adapter_heldout.json; else report=base_heldout.json; fi
      cp "$STAND_IN_REPORTS/$report" "$out"
    fi ;;
esac
"""


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """This machine with an HMF environment (a stand-in hmf), HMF's training/ folder, and a base model."""
    env = tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "hmf").write_text(STAND_IN_HMF)
    (env / "bin" / "hmf").chmod(0o755)
    (env / "bin" / "python").symlink_to(sys.executable)
    hmf_dir = tmp_path / "hmf" / "training"
    (hmf_dir / "scripts").mkdir(parents=True)
    (hmf_dir / "src" / "hmf").mkdir(parents=True)
    model = tmp_path / "model"
    model.mkdir()
    (model / "decision_prompt.json").write_text(
        json.dumps({"prompt_format": "read_twice", "option_labels": "numbers", "force_bos": False, "max_len": 8192})
    )
    monkeypatch.setenv("STAND_IN_CALLS", str(tmp_path / "calls.txt"))
    monkeypatch.setenv("STAND_IN_REPORTS", str(FIXTURES / "decision_reports"))
    for name in ("STAND_IN_FAIL", "STAND_IN_TRAIN_SLEEP", "STAND_IN_NO_REPORTS", "STAND_IN_MARK"):
        monkeypatch.delenv(name, raising=False)
    return type("Machine", (), {"env": env, "hmf_dir": hmf_dir, "model": model, "root": tmp_path})


def trainer_on(machine, **settings):
    return LocalTrainer(machine.root / "jobs", machine.hmf_dir, env=machine.env, **settings)


def recorded(data_dir):
    for n in range(60):
        for m in range(2):
            payload = label_payload(
                "triage", "triage", QUESTION, f"Ticket {m} of {n}", f"s-{n:03d}", QUESTION.names[(n + m) % 3], None
            )
            write_row(data_dir, QUESTION, LLM_ROW, payload)
    return data_dir


def request(machine, version="v1", devices=None):
    settings = recipe_settings()
    settings["base_model"]["path"] = str(machine.model)
    data_dir = machine.root / "data"
    if not data_dir.exists():
        recorded(data_dir)
    plan = plan_compile(
        read_rows(data_dir, "triage", QUESTION.fingerprint),
        CompileState(),
        CompileRules(first_labels=100, min_split_labels=5),
    )
    recipe = Recipe.from_mapping(settings)
    return CompileRequest("triage", QUESTION, version, plan, recipe, data_dir, devices=devices)


def calls(machine):
    path = machine.root / "calls.txt"
    return path.read_text().splitlines() if path.exists() else []


def test_job_runs_to_its_end_and_is_done(machine):
    trainer = trainer_on(machine)
    job = trainer.submit(request(machine))
    assert (
        wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
    ), trainer.run_of(job)
    assert job.has_reports()
    assert (job.folder / EXIT_FILE).read_text().strip() == "0"
    commands = [line.split("|")[0].split()[0] for line in calls(machine)]
    assert commands == ["preprocess", "train", "decision-eval", "decision-eval", "decision-eval"]
    log = (job.folder / LOG_FILE).read_text()
    assert "stand-in hmf train" in log and "prompt settings:" in log
    assert trainer.run_of(job).reason is None


def test_job_that_fails_partway_is_failed_with_its_reason_and_log(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_FAIL", "train")
    trainer = trainer_on(machine)
    job = trainer.submit(request(machine))
    assert (
        wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.FAILED
    )
    run = trainer.run_of(job)
    assert run.reason == "its commands exited with status 3"
    assert "training failed: out of memory" in run.log_tail
    assert [line.split()[0] for line in calls(machine)] == ["preprocess", "train"]


def test_job_that_ends_without_its_reports_is_failed(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_NO_REPORTS", "1")
    trainer = trainer_on(machine)
    job = trainer.submit(request(machine))
    assert (
        wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.FAILED
    )
    assert trainer.run_of(job).reason == "it ended without the reports the acceptance check reads"


def test_job_killed_while_it_runs_is_failed_here_and_after_restart(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "30")
    trainer = trainer_on(machine)
    job = trainer.submit(request(machine))
    assert wait_for(trainer, job, JobStatus.RUNNING, timeout=30.0, poll_interval=0.05) is JobStatus.RUNNING
    pid = json.loads((job.folder / STARTED_FILE).read_text())["pid"]
    os.killpg(pid, signal.SIGKILL)
    assert wait_for(trainer, job, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.FAILED
    assert "ended without recording how" in trainer.run_of(job).reason
    restarted = trainer_on(machine)
    assert restarted.status(Job.from_folder(job.folder)) is JobStatus.FAILED


def test_max_jobs_of_one_queues_other_jobs_in_order(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    trainer = trainer_on(machine, max_jobs=1)
    first, second = trainer.submit(request(machine, "v1")), trainer.submit(request(machine, "v2"))
    assert trainer.status(first) is JobStatus.RUNNING
    assert trainer.status(second) is JobStatus.WAITING
    assert wait_for(trainer, first, JobStatus.DONE, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
    assert (
        wait_for(trainer, second, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
    )
    started = [json.loads((job.folder / STARTED_FILE).read_text())["started_at"] for job in (first, second)]
    assert started[0] < started[1]


def test_two_jobs_run_at_once_when_allowed_each_on_its_own_gpus(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    trainer = trainer_on(machine, max_jobs=2)
    first = trainer.submit(request(machine, "v1", devices="0"))
    second = trainer.submit(request(machine, "v2", devices="1"))
    assert trainer.status(first) is JobStatus.RUNNING and trainer.status(second) is JobStatus.RUNNING
    for job in (first, second):
        assert (
            wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
        )
    devices = {line.split("|")[1] for line in calls(machine) if line.startswith("train")}
    assert devices == {"0", "1"}


def test_jobs_run_from_hmf_folder_with_environment_and_under_prefix(machine):
    guard = machine.root / "guard.sh"
    guard.write_text('#!/usr/bin/env bash\necho "guarded: $*" >> "$STAND_IN_CALLS"\nexec "$@"\n')
    guard.chmod(0o755)
    trainer = trainer_on(machine, environment={"STAND_IN_MARK": "set"}, prefix=[str(guard)])
    job = trainer.submit(request(machine))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
    lines = calls(machine)
    assert lines[0] == f"guarded: bash {job.folder}/commands.sh"
    assert all(line.endswith("|set") for line in lines[1:])
    wrapper = (job.folder / "run.sh").read_text()
    assert f"cd {machine.hmf_dir}" in wrapper


def test_restarted_trainer_follows_and_starts_jobs_it_did_not_start(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    trainer = trainer_on(machine, max_jobs=1)
    first, second = trainer.submit(request(machine, "v1")), trainer.submit(request(machine, "v2"))
    restarted = trainer_on(machine, max_jobs=1)
    again = [Job.from_folder(job.folder) for job in (first, second)]
    assert restarted.status(again[0]) is JobStatus.RUNNING and restarted.status(again[1]) is JobStatus.WAITING
    for job in again:
        assert (
            wait_for(restarted, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05)
            is JobStatus.DONE
        )


def test_job_folder_not_submitted_to_trainer_is_waiting_and_gives_reason(machine):
    job = ManualTrainer(machine.root / "jobs").submit(request(machine))
    run = trainer_on(machine).run_of(job)
    assert (run.status, run.reason) == (JobStatus.WAITING, "it was not submitted to this trainer")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: {"hmf_dir": m.root / "elsewhere"}, "is not HMF's training/ folder"),
        (lambda m: {"env": m.root / "not_an_env"}, "is not a Python environment"),
    ],
)
def test_missing_environment_is_refused_with_setup_instructions(machine, change, message):
    settings = {"hmf_dir": machine.hmf_dir, "env": machine.env, **change(machine)}
    trainer = LocalTrainer(machine.root / "jobs", **settings)
    with pytest.raises(TrainerError, match=message) as refused:
        trainer.submit(request(machine))
    assert "git clone https://github.com/awslabs/hybrid-model-factory.git" in str(refused.value)
    assert not (machine.root / "jobs").exists()


def test_environment_without_hmf_is_refused(machine):
    (machine.env / "bin" / "hmf").unlink()
    trainer = LocalTrainer(machine.root / "jobs", machine.hmf_dir, env=machine.env)
    with pytest.raises(TrainerError, match=f"there is no hmf in {machine.env}"):
        trainer.check()


@pytest.mark.parametrize(("system", "branch"), [("Darwin", "git checkout hmf-mac"), ("Linux", "pip install -e .")])
def test_setup_instructions_are_for_this_system(machine, monkeypatch, system, branch):
    monkeypatch.setattr("platform.system", lambda: system)
    with pytest.raises(TrainerError) as refused:
        LocalTrainer(machine.root / "jobs", machine.root / "elsewhere").check()
    assert branch in str(refused.value)
    assert ("hmf-mac" in str(refused.value)) == (system == "Darwin")


def test_windows_is_not_supported(machine, monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    with pytest.raises(TrainerError, match="Linux and macOS only, not on Windows"):
        trainer_on(machine).check()


@pytest.mark.parametrize("max_jobs", [0, -1, True, 1.5])
def test_number_of_jobs_at_once_must_be_positive(machine, max_jobs):
    with pytest.raises(BackendError, match="max_jobs must be an integer of at least 1"):
        trainer_on(machine, max_jobs=max_jobs)


def test_local_trainer_is_made_from_its_settings_file(machine, tmp_path):
    path = tmp_path / "trainer.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "kind": "local",
                "jobs_dir": str(machine.root / "jobs"),
                "hmf_dir": str(machine.hmf_dir),
                "env": str(machine.env),
                "environment": {"RATIO": "0.5"},
                "prefix": ["/wrapper.sh"],
                "max_jobs": 2,
            }
        )
    )
    trainer = load_trainer(path)
    assert isinstance(trainer, LocalTrainer)
    assert (trainer.hmf_dir, trainer.env, trainer.max_jobs) == (machine.hmf_dir.resolve(), machine.env.resolve(), 2)
    assert trainer.environment == {"RATIO": "0.5"} and trainer.prefix == ["/wrapper.sh"]


def test_manual_trainer_is_made_from_its_settings_file(tmp_path):
    path = tmp_path / "trainer.yaml"
    path.write_text("kind: manual\njobs_dir: ~/jobs\nlocation_root: /data/jobs\n")
    trainer = load_trainer(path)
    assert isinstance(trainer, ManualTrainer)
    assert (trainer.jobs_dir, trainer.location_root) == (Path("~/jobs").expanduser(), "/data/jobs")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("kind: cloud\n", "kind in .* must be one of \\['local', 'manual', 'ssh'\\]"),
        ("jobs_dir: /x\n", "kind in .* must be one of"),
        ("kind: local\njobs_dir: /x\n", "hmf_dir"),
        ("kind: manual\njobs_dir: /x\ngpus: 8\n", "gpus"),
        ("- a list\n", "must hold a mapping of a backend's settings"),
        ("kind: [unclosed\n", "cannot be read"),
    ],
)
def test_wrong_trainer_settings_are_refused(tmp_path, text, message):
    path = tmp_path / "trainer.yaml"
    path.write_text(text)
    with pytest.raises(BackendError, match=message):
        load_trainer(path)


def test_missing_settings_file_is_refused(tmp_path):
    with pytest.raises(BackendError, match="cannot be read"):
        load_trainer(tmp_path / "missing.yaml")


def test_prefix_written_as_one_string_is_split_into_its_words(machine):
    assert trainer_on(machine, prefix="env LEVEL=2 '/my wrapper.sh'").prefix == ["env", "LEVEL=2", "/my wrapper.sh"]
    assert trainer_on(machine, prefix=["/wrapper.sh", "--"]).prefix == ["/wrapper.sh", "--"]


@pytest.mark.parametrize("prefix", [[1, 2], ["ok", None], 3])
def test_prefix_that_is_not_text_is_refused(machine, prefix):
    with pytest.raises(BackendError, match="prefix must be a command"):
        trainer_on(machine, prefix=prefix)


def test_numbers_in_environment_are_written_as_they_read(machine):
    trainer = trainer_on(machine, environment={"RATIO": 0.5, "WORKERS": 4, "NAME": "x"})
    assert trainer.environment == {"RATIO": "0.5", "WORKERS": "4", "NAME": "x"}


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"FLAG": True}, "must be text or a number"),
        ({"PATHS": ["a", "b"]}, "must be text or a number"),
        ({"EMPTY": None}, "must be text or a number"),
        ({3: "x"}, "names must be letters, digits, and _"),
        ({"X=1; touch /tmp/pwned #": "v"}, "names must be letters, digits, and _"),
        ({"9LIVES": "v"}, "names must be letters, digits, and _"),
        ({"NAME\n": "v"}, "names must be letters, digits, and _"),
        (["A=1"], "must be a mapping"),
    ],
)
def test_environment_that_is_not_text_is_refused_before_any_job_is_written(machine, environment, message):
    with pytest.raises(BackendError, match=message):
        trainer_on(machine, environment=environment)
    assert not (machine.root / "jobs").exists()


def test_job_whose_process_cannot_start_fails_and_trainer_goes_on(machine, monkeypatch):
    import subprocess

    trainer = trainer_on(machine)
    real_popen = subprocess.Popen

    def broken(*args, **kwargs):
        raise OSError("no such program")

    monkeypatch.setattr(subprocess, "Popen", broken)
    first = trainer.submit(request(machine, "v1"))
    run = trainer.run_of(first)
    assert (run.status, run.reason) == (JobStatus.FAILED, "its process could not be started")
    assert "no such program" in run.log_tail
    monkeypatch.setattr(subprocess, "Popen", real_popen)
    second = trainer.submit(request(machine, "v2"))
    assert (
        wait_for(trainer, second, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
    )


def test_two_trainers_sharing_folder_start_job_once(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    first = trainer_on(machine, max_jobs=1)
    job = first.submit(request(machine))
    second = trainer_on(machine, max_jobs=2)
    second._start(job.folder)
    assert second.status(job) is JobStatus.RUNNING
    assert wait_for(first, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
    assert [line.split()[0] for line in calls(machine)].count("train") == 1


def test_claimed_job_whose_process_never_started_fails_once_claim_is_old(machine):
    from datetime import UTC, datetime, timedelta

    job = trainer_on(machine).submit(request(machine))
    wait_for(trainer_on(machine), job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05)
    (job.folder / "run.exit").unlink()
    recently = {"claimed_at": datetime.now(UTC).isoformat()}
    (job.folder / STARTED_FILE).write_text(json.dumps(recently))
    assert trainer_on(machine).status(job) is JobStatus.RUNNING
    long_ago = {"claimed_at": (datetime.now(UTC) - timedelta(minutes=5)).isoformat()}
    (job.folder / STARTED_FILE).write_text(json.dumps(long_ago))
    run = trainer_on(machine).run_of(job)
    assert (run.status, run.reason) == (JobStatus.FAILED, "it was claimed, but its process never started")


def test_pid_taken_by_another_process_is_not_job_pid(machine):
    job = trainer_on(machine).submit(request(machine))
    wait_for(trainer_on(machine), job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05)
    (job.folder / "run.exit").unlink()
    record = {
        "pid": os.getpid(),
        "process_started": "Mon Jan  1 00:00:00 2001",
        "claimed_at": "2001-01-01T00:00:00+00:00",
    }
    (job.folder / STARTED_FILE).write_text(json.dumps(record))
    run = trainer_on(machine).run_of(job)
    assert (run.status, "ended without recording how" in run.reason) == (JobStatus.FAILED, True)
    from ai_functions.experimental.jit.decision.trainers import _process_started

    record["process_started"] = _process_started(os.getpid())
    (job.folder / STARTED_FILE).write_text(json.dumps(record))
    assert trainer_on(machine).status(job) is JobStatus.RUNNING


def test_environment_without_its_own_hmf_is_refused_even_with_another_on_path(machine, monkeypatch, tmp_path):
    other = tmp_path / "other_bin"
    other.mkdir()
    (other / "hmf").write_text("#!/usr/bin/env bash\n")
    (other / "hmf").chmod(0o755)
    monkeypatch.setenv("PATH", f"{other}:{os.environ['PATH']}")
    (machine.env / "bin" / "hmf").unlink()
    with pytest.raises(TrainerError, match=f"there is no hmf in {machine.env.resolve() / 'bin'}"):
        trainer_on(machine).check()


def test_relative_paths_in_settings_file_are_taken_from_its_folder(machine, tmp_path, monkeypatch):
    settings_dir = machine.root / "settings"
    settings_dir.mkdir()
    (settings_dir / "trainer.yaml").write_text(
        "kind: local\njobs_dir: ../jobs\nhmf_dir: ../hmf/training\nenv: ../env\n"
        "prefix: nice -n 5\nenvironment:\n  RATIO: 0.5\n"
    )
    monkeypatch.chdir(tmp_path.anchor)
    trainer = load_trainer(settings_dir / "trainer.yaml")
    assert (trainer.jobs_dir, trainer.hmf_dir, trainer.env) == (
        (machine.root / "jobs").resolve(),
        machine.hmf_dir.resolve(),
        machine.env.resolve(),
    )
    assert trainer.prefix == ["nice", "-n", "5"]
    assert trainer.environment == {"RATIO": "0.5"}


def test_manual_trainer_remote_root_is_kept_as_written(tmp_path):
    (tmp_path / "trainer.yaml").write_text("kind: manual\njobs_dir: jobs\nlocation_root: /data/jobs\n")
    trainer = load_trainer(tmp_path / "trainer.yaml")
    assert (trainer.jobs_dir, trainer.location_root) == (tmp_path.resolve() / "jobs", "/data/jobs")


def test_claim_that_cannot_be_read_is_timed_from_its_file(machine):
    job = trainer_on(machine).submit(request(machine))
    wait_for(trainer_on(machine), job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05)
    (job.folder / "run.exit").unlink()
    (job.folder / STARTED_FILE).write_text("")
    assert trainer_on(machine).status(job) is JobStatus.RUNNING
    old = time.time() - 300
    os.utime(job.folder / STARTED_FILE, (old, old))
    assert trainer_on(machine).run_of(job).reason == "it was claimed, but its process never started"


def test_claim_is_written_whole_and_leaves_no_draft_behind(machine, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    trainer = trainer_on(machine)
    job = trainer.submit(request(machine))
    record = json.loads((job.folder / STARTED_FILE).read_text())
    assert {"claimed_at", "pid", "started_at"} <= set(record)
    assert not list(job.folder.glob(f"{STARTED_FILE}.*"))
    trainer_on(machine)._start(job.folder)
    assert not list(job.folder.glob(f"{STARTED_FILE}.*"))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE


def test_file_system_without_hard_links_claims_jobs_exclusively_too(machine, monkeypatch):
    import errno

    def no_links(source, target):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    trainer = trainer_on(machine)
    job = trainer.submit(request(machine))
    assert trainer.status(job) is JobStatus.RUNNING
    trainer_on(machine)._start(job.folder)
    assert not list(job.folder.glob(f"{STARTED_FILE}.*"))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED, timeout=30.0, poll_interval=0.05) is JobStatus.DONE
    assert [line.split()[0] for line in calls(machine)].count("train") == 1
