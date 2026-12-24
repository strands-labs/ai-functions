"""A trainer that runs compile jobs on another machine over SSH, tested on a stand-in machine in local folders."""

import json
import logging
import os
import signal
import sys
from typing import Literal

import pytest
from decision_helpers import FIXTURES, executable, recipe_settings, wait_for

from ai_functions.experimental.jit.decision.data import LLM_ROW, write_row
from ai_functions.experimental.jit.decision.jobs import CompileRequest, Job, JobStatus, Recipe
from ai_functions.experimental.jit.decision.labels import label_payload
from ai_functions.experimental.jit.decision.planner import CompileRules, CompileState, plan_compile, read_rows
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.ssh_trainer import SSHTrainer
from ai_functions.experimental.jit.decision.trainers import STARTED_FILE, BackendError, TrainerError, load_trainer

QUESTION = question_for(Literal["billing", "technical", "sales"])

STAND_IN_SSH = r"""#!/usr/bin/env bash
# A stand-in for ssh, which records how it was called and runs the command here, as if on the host.
echo "$*" >> "$STAND_IN_SSH_CALLS"
if [ -n "${STAND_IN_SSH_FAIL:-}" ]; then echo "ssh: connect to host: Connection refused" >&2; exit 255; fi
while [ $# -gt 0 ]; do case "$1" in -o|-p|-i|-l) shift 2 ;; -*) shift ;; *) break ;; esac; done
shift
exec bash -c "$*"
"""

STAND_IN_DOCKER = r"""#!/usr/bin/env python3
# A stand-in for docker, whose info and image inspect answer as the test sets them, and whose run records
# the container's settings and runs its command here, in its working folder, with its environment variables.
import json, os, subprocess, sys
args = sys.argv[1:]
if args[0] == "info":
    sys.exit(1 if os.environ.get("STAND_IN_NO_DOCKER") else 0)
if args[:2] == ["image", "inspect"]:
    sys.exit(0 if args[2] == os.environ["STAND_IN_IMAGE"] else 1)
if args[:2] == ["rm", "-f"]:
    with open(os.environ["STAND_IN_DOCKER_CALLS"], "a") as file:
        file.write(json.dumps({"removed": args[2]}) + "\n")
    sys.exit(0)
assert args[0] == "run", args
settings, i = {"mounts": [], "env": {}}, 1
while not args[i] == os.environ["STAND_IN_IMAGE"]:
    if args[i] in ("--name", "--network", "--gpus", "-w"):
        settings[args[i]] = args[i + 1]; i += 2
    elif args[i] == "-v":
        settings["mounts"].append(args[i + 1]); i += 2
    elif args[i] == "-e":
        name, given, value = args[i + 1].partition("=")
        settings["env"][name] = value if given else os.environ.get(name, ""); i += 2
    else:
        settings[args[i]] = True; i += 1
with open(os.environ["STAND_IN_DOCKER_CALLS"], "a") as file:
    file.write(json.dumps(settings) + "\n")
command = args[i + 1:]
os.chdir(settings["-w"])
environment = {**os.environ, **settings["env"], "STAND_IN_GPUS_SEEN": settings.get("--gpus", "")}
sys.exit(subprocess.call(command, env=environment))
"""

STAND_IN_HMF = r"""#!/usr/bin/env bash
echo "$*|${CUDA_VISIBLE_DEVICES:-}|${STAND_IN_GPUS_SEEN:-}|${CUDA_DEVICE_ORDER:-}|${MARK:-}" >> "$STAND_IN_CALLS"
echo "stand-in hmf $1 $2"
config_value() { sed -n "s/^$1: \"\(.*\)\"$/\1/p" "$2"; }
case "$1" in
  train)
    sleep "${STAND_IN_TRAIN_SLEEP:-0}"
    if [ "${STAND_IN_FAIL:-}" = train ]; then echo "training failed: out of memory" >&2; exit 3; fi
    out=$(config_value output_dir "$2"); mkdir -p "$out"; touch "$out/adapter_model.safetensors" ;;
  decision-eval)
    args=("$@")
    for i in "${!args[@]}"; do
      case "${args[$i]}" in
        --adapter_name_or_path) adapter="${args[$((i + 1))]}" ;;
        --out) out="${args[$((i + 1))]}" ;;
        --rows_out) rows="${args[$((i + 1))]}" ;;
      esac
    done
    if [ "$2" = calibrate ]; then cp "$STAND_IN_REPORTS/decision_calibration.json" "$adapter/"; fi
    if [ "$2" = evaluate ]; then
      mkdir -p "$(dirname "$out")"
      if [ -n "${adapter:-}" ]; then report=adapter_heldout.json; else report=base_heldout.json; fi
      cp "$STAND_IN_REPORTS/$report" "$out"
      if [ -n "${rows:-}" ]; then echo '{"position": 0}' > "$rows"; fi
    fi ;;
esac
"""

STAND_IN_PIP = '#!/usr/bin/env bash\necho "pip $* in $PWD" >> "$STAND_IN_CALLS"\n'
STAND_IN_NVIDIA_SMI = """#!/usr/bin/env bash
# A stand-in for nvidia-smi, which lists STAND_IN_GPU_COUNT GPUs and shows those in STAND_IN_BUSY_GPUS as in use.
case "$1" in
  --query-gpu=index,uuid)
    n=0; while [ "$n" -lt "${STAND_IN_GPU_COUNT:-2}" ]; do echo "$n, GPU-uuid-$n"; n=$((n + 1)); done ;;
  --query-compute-apps=gpu_uuid)
    for n in $(echo "${STAND_IN_BUSY_GPUS:-}" | tr ',' ' '); do echo "GPU-uuid-$n"; done ;;
  *)
    n=0; while [ "$n" -lt "${STAND_IN_GPU_COUNT:-2}" ]; do echo "GPU $n: Stand-in"; n=$((n + 1)); done ;;
esac
"""


@pytest.fixture
def node(tmp_path, monkeypatch):
    """A machine reached over SSH, in local folders: job and models roots, HMF's folder, an image, and GPUs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable(bin_dir / "ssh", STAND_IN_SSH)
    executable(bin_dir / "docker", STAND_IN_DOCKER)
    executable(bin_dir / "hmf", STAND_IN_HMF)
    executable(bin_dir / "pip", STAND_IN_PIP)
    executable(bin_dir / "nvidia-smi", STAND_IN_NVIDIA_SMI)
    (bin_dir / "python3").symlink_to(sys.executable)
    (bin_dir / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    hmf = tmp_path / "node" / "hmf"
    (hmf / "training" / "scripts").mkdir(parents=True)
    (hmf / "training" / "src" / "hmf").mkdir(parents=True)
    model = tmp_path / "node" / "model"
    model.mkdir()
    (model / "decision_prompt.json").write_text(
        json.dumps({"prompt_format": "read_twice", "option_labels": "numbers", "force_bos": False, "max_len": 8192})
    )
    for name, value in {
        "STAND_IN_SSH_CALLS": tmp_path / "ssh_calls.txt",
        "STAND_IN_DOCKER_CALLS": tmp_path / "docker_calls.jsonl",
        "STAND_IN_CALLS": tmp_path / "calls.txt",
        "STAND_IN_REPORTS": FIXTURES / "decision_reports",
        "STAND_IN_IMAGE": "hmf:test",
        "HF_HOME": tmp_path / "node" / "hf_home",
    }.items():
        monkeypatch.setenv(name, str(value))
    for name in (
        "STAND_IN_SSH_FAIL",
        "STAND_IN_NO_DOCKER",
        "STAND_IN_FAIL",
        "STAND_IN_TRAIN_SLEEP",
        "STAND_IN_GPU_COUNT",
    ):
        monkeypatch.delenv(name, raising=False)
    return type("Node", (), {"root": tmp_path, "hmf": hmf, "model": model, "jobs": tmp_path / "node" / "jobs"})


def trainer_on(node, **settings):
    defaults = {
        "jobs_dir": node.root / "here" / "jobs",
        "host": "user@node.example",
        "remote_root": str(node.jobs),
        "hmf_dir": str(node.hmf),
        "image": "hmf:test",
    }
    return SSHTrainer(**{**defaults, **settings})


def request(node, version="v1"):
    settings = recipe_settings()
    settings["base_model"]["path"] = str(node.model)
    data_dir = node.root / "here" / "data"
    if not data_dir.exists():
        for n in range(60):
            for m in range(2):
                payload = label_payload(
                    "triage", "triage", QUESTION, f"Ticket {m} of {n}", f"s-{n:03d}", QUESTION.names[(n + m) % 3], None
                )
                write_row(data_dir, QUESTION, LLM_ROW, payload)
    rows = read_rows(data_dir, "triage", QUESTION.fingerprint)
    plan = plan_compile(rows, CompileState(), CompileRules(first_labels=100, min_split_labels=5))
    return CompileRequest("triage", QUESTION, version, plan, Recipe.from_mapping(settings), data_dir)


def lines(path):
    return path.read_text().splitlines() if path.exists() else []


def containers(node):
    return [call for call in map(json.loads, lines(node.root / "docker_calls.jsonl")) if "removed" not in call]


def removed(node):
    return [call["removed"] for call in map(json.loads, lines(node.root / "docker_calls.jsonl")) if "removed" in call]


def test_job_is_copied_to_remote_machine_runs_in_container_and_its_reports_come_back(node):
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert job.location == f"{node.jobs}/{job.name}"
    assert (node.jobs / job.name / "commands.sh").exists()
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE, trainer.run_of(job)
    assert job.has_reports() and (job.folder / "commands.log").exists()
    # Each row's answer comes back too, for the acceptance check to compare versions on the same rows.
    assert (job.folder / "reports" / "adapter_heldout_rows.jsonl").read_text() == '{"position": 0}\n'
    [container] = containers(node)
    assert container["--gpus"] == '"device=0"' and container["-w"] == f"{node.hmf}/training"
    assert container["--network"] == "host" and container.get("--ipc=host") and container.get("--rm")
    hf_home, models = node.root / "node" / "hf_home", node.root / "node" / "models"
    assert sorted(container["mounts"]) == sorted(
        [
            f"{node.jobs}:{node.jobs}:rw",
            f"{node.hmf}/training:{node.hmf}/training:rw",
            f"{models}:{models}:rw",
            f"{hf_home}:{hf_home}:rw",
            f"{node.model}:{node.model}:ro",
        ]
    )
    assert container["env"]["HF_HOME"] == str(hf_home)
    calls = lines(node.root / "calls.txt")
    assert calls[0] == f"pip install --quiet -e . in {node.hmf}/training"
    assert [line.split()[0] for line in calls[1:]] == [
        "preprocess",
        "train",
        "decision-eval",
        "decision-eval",
        "decision-eval",
    ]
    assert all(line.split("|")[1] == "0" for line in calls[1:])


def test_image_that_has_hmf_already_installs_nothing(node):
    trainer = trainer_on(node, install=None)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE, trainer.run_of(job)
    assert not any(line.startswith("pip") for line in lines(node.root / "calls.txt"))
    assert "flock" not in (node.jobs / job.name / "run.sh").read_text()


def test_hmf_can_be_installed_with_custom_command(node):
    trainer = trainer_on(node, install="pip install --no-deps -e . && pip install omegaconf")
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE, trainer.run_of(job)
    calls = lines(node.root / "calls.txt")
    assert calls[:2] == [
        f"pip install --no-deps -e . in {node.hmf}/training",
        f"pip install omegaconf in {node.hmf}/training",
    ]
    assert calls[2].startswith("preprocess")


def test_job_whose_hmf_cannot_be_installed_fails_before_its_commands(node, monkeypatch):
    executable(node.root / "bin" / "pip", '#!/usr/bin/env bash\necho "pip $*" >> "$STAND_IN_CALLS"\nexit 1\n')
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.FAILED
    assert "exited with status 1" in trainer.run_of(job).reason
    assert all(line.startswith("pip") for line in lines(node.root / "calls.txt"))


def test_each_job_gets_its_own_free_gpu(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    trainer = trainer_on(node, max_jobs=2)
    first, second = trainer.submit(request(node, "v1")), trainer.submit(request(node, "v2"))
    assert trainer.status(first) is JobStatus.RUNNING and trainer.status(second) is JobStatus.RUNNING
    for job in (first, second):
        assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert sorted(container["--gpus"] for container in containers(node)) == ['"device=0"', '"device=1"']


def test_jobs_wait_for_free_gpu(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    monkeypatch.setenv("STAND_IN_GPU_COUNT", "1")
    trainer = trainer_on(node, max_jobs=8)
    first, second = trainer.submit(request(node, "v1")), trainer.submit(request(node, "v2"))
    assert (trainer.status(first), trainer.status(second)) == (JobStatus.RUNNING, JobStatus.WAITING)
    for job in (first, second):
        assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert [container["--gpus"] for container in containers(node)] == ['"device=0"', '"device=0"']


def test_job_on_two_gpus_sees_them_as_its_first_two(node):
    trainer = trainer_on(node, gpus_per_job=2)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert containers(node)[0]["--gpus"] == '"device=0,1"'
    assert all(line.split("|")[1] == "0,1" for line in lines(node.root / "calls.txt")[1:])


def test_job_that_fails_on_remote_machine_is_failed_here_with_its_reason_and_log(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_FAIL", "train")
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.FAILED
    run = trainer.run_of(job)
    assert run.reason == "its commands exited with status 3"
    assert "training failed: out of memory" in run.log_tail
    assert "training failed" in (job.folder / "commands.log").read_text()


def test_job_killed_on_remote_machine_is_failed_here_and_after_restart(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "30")
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.RUNNING) is JobStatus.RUNNING
    os.killpg(json.loads((node.jobs / job.name / STARTED_FILE).read_text())["pid"], signal.SIGKILL)
    assert wait_for(trainer, job, JobStatus.FAILED) is JobStatus.FAILED
    assert "ended without recording how" in trainer.run_of(job).reason
    assert trainer_on(node).status(Job.from_folder(job.folder)) is JobStatus.FAILED


def test_jobs_run_directly_on_remote_machine_without_image(node, monkeypatch):
    env = node.root / "node" / "env"
    (env / "bin").mkdir(parents=True)
    executable(env / "bin" / "hmf", STAND_IN_HMF)
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "1")
    trainer = trainer_on(node, image=None, env=str(env), max_jobs=2, environment={"MARK": "x"})
    first, second = trainer.submit(request(node, "v1")), trainer.submit(request(node, "v2"))
    for job in (first, second):
        assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE, trainer.run_of(job)
    assert containers(node) == []
    trains = [line.split("|") for line in lines(node.root / "calls.txt") if line.startswith("train")]
    assert sorted(fields[1] for fields in trains) == ["0", "1"]
    assert all(fields[3] == "PCI_BUS_ID" for fields in trains)
    assert all(fields[4] == "x" for fields in trains)
    assert not any(line.startswith("pip") for line in lines(node.root / "calls.txt"))
    assert "MARK" not in (node.jobs / first.name / "run.sh").read_text()


def test_remote_machine_is_reached_with_ssh_settings(node):
    key = node.root / "id_node"
    key.write_text("")
    trainer = trainer_on(
        node, host="me@203.0.113.7", port=2222, identity_file=str(key), ssh_options=["-o", "ProxyJump=bastion"]
    )
    assert trainer.ssh_command() == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ClearAllForwardings=yes",
        "-p",
        "2222",
        "-i",
        str(key),
        "-o",
        "ProxyJump=bastion",
    ]
    trainer.check()
    call = lines(node.root / "ssh_calls.txt")[0]
    assert call.startswith(
        f"-o BatchMode=yes -o ClearAllForwardings=yes -p 2222 -i {key} -o ProxyJump=bastion me@203.0.113.7 python3 - "
    )
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert any(
        "rsync --server" in line and line.startswith("-o BatchMode=yes -o ClearAllForwardings=yes -p 2222")
        for line in lines(node.root / "ssh_calls.txt")
    )


def test_job_written_while_machine_cannot_be_reached_is_sent_again_and_runs(node, monkeypatch, caplog):
    trainer = trainer_on(node)
    trainer.check()
    monkeypatch.setenv("STAND_IN_SSH_FAIL", "1")
    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.decision.ssh_trainer"):
        job = trainer.submit(request(node))
    assert job.folder.is_dir() and not (node.jobs / job.name).exists()
    assert any("may not have reached user@node.example" in record.message for record in caplog.records)
    monkeypatch.delenv("STAND_IN_SSH_FAIL")
    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.decision.ssh_trainer"):
        assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert (node.jobs / job.name).is_dir() and job.has_reports()
    resent = [record.message for record in caplog.records if "is queued here but not on" in record.message]
    assert len(resent) == 1 and resent[0].startswith(f"{job.name} is queued here but not on user@node.example")


def test_unreachable_machine_is_named_in_error(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_SSH_FAIL", "1")
    with pytest.raises(TrainerError, match="cannot run jobs on user@node.example over SSH \\(ssh: connect to host"):
        trainer_on(node).check()


@pytest.mark.parametrize(
    ("change", "settings", "message"),
    [
        (lambda n, m: m.setenv("STAND_IN_NO_DOCKER", "1"), {}, "docker does not run for this user"),
        (lambda n, m: None, {"image": "hmf:missing"}, "the image hmf:missing is not there"),
        (lambda n, m: m.setenv("STAND_IN_GPU_COUNT", "0"), {}, "no GPU is found"),
        (lambda n, m: None, {"gpus_per_job": 4}, "it has 2 GPUs, fewer than the 4 a job needs"),
        (lambda n, m: None, {"hmf_dir": "/nowhere/hmf"}, "/nowhere/hmf/training is not HMF's training/ folder"),
        (lambda n, m: None, {"image": None, "env": "/nowhere/env"}, "there is no hmf in /nowhere/env/bin"),
    ],
)
def test_machine_missing_what_jobs_need_is_refused_with_what_is_missing(node, monkeypatch, change, settings, message):
    change(node, monkeypatch)
    with pytest.raises(TrainerError, match=message):
        trainer_on(node, **settings).submit(request(node))
    assert not (node.root / "here" / "jobs").exists()


def test_gpus_can_be_given_instead_of_counted(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_GPU_COUNT", "0")
    trainer = trainer_on(node, gpus_total=1)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"host": "my node"}, "host must be an SSH destination"),
        ({"host": "-oProxyCommand=x"}, "host must be an SSH destination"),
        ({"host": ""}, "host must be an SSH destination"),
        ({"remote_root": "jobs"}, "remote_root must be an absolute path"),
        ({"hmf_dir": "~/hmf"}, "hmf_dir must be an absolute path"),
        ({"gpus_per_job": 0}, "gpus_per_job must be an integer of at least 1"),
        ({"max_jobs": True}, "max_jobs must be an integer of at least 1"),
        ({"gpus_total": 0}, "gpus_total must be an integer of at least 1, or None"),
        ({"port": 70000}, "port must be a port number"),
        ({"ssh_options": "-o X=y"}, "ssh_options must be a list of strings"),
        ({"prefix": [1]}, "prefix must be a command"),
        ({"environment": {"A": None}}, "must be text or a number"),
        ({"install": " "}, "install must be a command, or None"),
        ({"install": ["pip"]}, "install must be a command, or None"),
    ],
)
def test_wrong_settings_are_refused(node, settings, message):
    with pytest.raises(BackendError, match=message):
        trainer_on(node, **settings)


def test_hmf_folder_may_be_repository_or_training_folder(node):
    assert trainer_on(node, hmf_dir="/shared/hmf").hmf_dir == "/shared/hmf/training"
    assert trainer_on(node, hmf_dir="/shared/hmf/training/").hmf_dir == "/shared/hmf/training"


def test_models_are_kept_next_to_jobs(node):
    assert trainer_on(node, remote_root="/data/jobs").models_root == "/data/models"
    assert trainer_on(node, models_root="/shared/models/").models_root == "/shared/models"


def test_more_folders_can_be_mounted_and_nested_ones_are_not_mounted_twice(node):
    extra = node.root / "node" / "extra"
    trainer = trainer_on(node, mounts=[str(extra), str(node.jobs / "inside")])
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    mounts = containers(node)[0]["mounts"]
    assert f"{extra}:{extra}:rw" in mounts
    assert not any(mount.startswith(f"{node.jobs}/inside") for mount in mounts)


def test_base_model_inside_models_folder_is_not_mounted_on_its_own(node, monkeypatch):
    inside = node.root / "node" / "models" / "org__model"
    inside.mkdir(parents=True)
    (inside / "decision_prompt.json").write_text((node.model / "decision_prompt.json").read_text())
    node.model = inside
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert not any(":ro" in mount for mount in containers(node)[0]["mounts"])


def test_gpus_another_process_uses_are_left_out(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_BUSY_GPUS", "0")
    trainer = trainer_on(node, max_jobs=2)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert containers(node)[0]["--gpus"] == '"device=1"'


def test_job_waits_while_every_gpu_is_busy(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_BUSY_GPUS", "0,1")
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert trainer.status(job) is JobStatus.WAITING
    monkeypatch.setenv("STAND_IN_BUSY_GPUS", "1")
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert containers(node)[0]["--gpus"] == '"device=0"'


def test_container_of_job_that_died_is_removed_once(node, monkeypatch):
    monkeypatch.setenv("STAND_IN_TRAIN_SLEEP", "30")
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.RUNNING) is JobStatus.RUNNING
    os.killpg(json.loads((node.jobs / job.name / STARTED_FILE).read_text())["pid"], signal.SIGKILL)
    assert wait_for(trainer, job, JobStatus.FAILED) is JobStatus.FAILED
    trainer.status(job)
    assert removed(node) == [f"jit-{job.name}"]


def test_container_hands_files_it_wrote_back_to_machine_user(node):
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    wrapper = (node.jobs / job.name / "run.sh").read_text()
    owner = f"{os.getuid()}:{os.getgid()}"
    assert f"chown -R {owner} {node.jobs / job.name}" in wrapper and "trap" in wrapper
    assert f"{node.hmf}/training/.hmf-install.lock {node.hmf}/training/*.egg-info" in wrapper
    hf_home = node.root / "node" / "hf_home"
    assert f"find {hf_home} -user 0 -exec chown -h {owner} {{}} +" in wrapper
    assert f"chown -R {owner} {hf_home}" not in wrapper


def test_machine_hub_token_reaches_container(node, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_on_the_node")
    trainer = trainer_on(node)
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE
    assert containers(node)[0]["env"]["HF_TOKEN"] == "hf_on_the_node"


@pytest.mark.parametrize("name", ["X=1; touch /tmp/pwned #", "1ST", "A B", "A-B", ""])
def test_environment_variable_name_that_shell_would_misread_is_refused(node, name):
    with pytest.raises(BackendError, match="environment names must be letters, digits, and _"):
        trainer_on(node, environment={name: "v"})


def test_ssh_trainer_is_made_from_its_settings_file(tmp_path):
    (tmp_path / "trainer.yaml").write_text(
        "kind: ssh\njobs_dir: jobs\nhost: gpu_node\nremote_root: /data/jobs\n"
        "hmf_dir: /data/hybrid-model-factory\n"
        "image: registry.example.com/hmf:latest\n"
        "identity_file: keys/node\nmax_jobs: 4\n"
    )
    trainer = load_trainer(tmp_path / "trainer.yaml")
    assert isinstance(trainer, SSHTrainer)
    assert (trainer.jobs_dir, trainer.host, trainer.hmf_dir) == (
        tmp_path.resolve() / "jobs",
        "gpu_node",
        "/data/hybrid-model-factory/training",
    )
    assert trainer.identity_file == str(tmp_path.resolve() / "keys" / "node")
    assert trainer.remote_root == "/data/jobs" and trainer.max_jobs == 4


def test_settings_never_show_in_wrapper_text_or_process_arguments(node, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_on_the_node")
    trainer = trainer_on(node, environment={"API_KEY": "s3cret-value"})
    job = trainer.submit(request(node))
    assert wait_for(trainer, job, JobStatus.DONE, JobStatus.FAILED) is JobStatus.DONE, trainer.run_of(job)
    wrapper = node.jobs / job.name / "run.sh"
    text = wrapper.read_text()
    assert "s3cret-value" not in text and "hf_secret_on_the_node" not in text
    assert "-e API_KEY" in text and "-e HF_TOKEN" in text
    assert wrapper.stat().st_mode & 0o777 == 0o700
    assert not any("s3cret-value" in call for call in lines(node.root / "ssh_calls.txt"))
    [container] = containers(node)
    assert container["env"]["API_KEY"] == "s3cret-value"
    assert container["env"]["HF_TOKEN"] == "hf_secret_on_the_node"
