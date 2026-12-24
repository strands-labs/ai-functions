"""Serving a decision point's versions on another machine over SSH, tested on a stand-in machine in local folders."""

import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Literal

import pytest
from decision_helpers import FIXTURES, PYTHON_SHEBANG, executable, free_ports, plan, recipe_settings

from ai_functions.experimental.jit.decision.acceptance import AcceptanceResult, ReportNumbers
from ai_functions.experimental.jit.decision.data import LLM_ROW, write_row
from ai_functions.experimental.jit.decision.jobs import CompileRequest, JobStatus, Recipe
from ai_functions.experimental.jit.decision.labels import label_payload
from ai_functions.experimental.jit.decision.planner import CompileRules, CompileState, plan_compile, read_rows
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.registry import Registry
from ai_functions.experimental.jit.decision.serving import (
    ServedDecisionModel,
    ServingError,
    ServingMachineError,
    load_serving,
    read_serving,
)
from ai_functions.experimental.jit.decision.ssh_serving import SSHServing
from ai_functions.experimental.jit.decision.ssh_trainer import SSHTrainer
from ai_functions.experimental.jit.decision.trainers import BackendError

QUESTION = "a" * 16
ROUTE = {"route": {"question": "Which team should handle this?", "choices": ["billing", "technical", "sales"]}}

STAND_IN_SSH = f"""{PYTHON_SHEBANG}
# A stand-in for ssh, which records how it was called and runs the command here, as if on the host.
# With -N and -L, it forwards a port of 127.0.0.1 to another, as an SSH tunnel to the host would.
import os, socket, subprocess, sys, threading
args = sys.argv[1:]
with open(os.environ["STAND_IN_SSH_CALLS"], "a") as file:
    file.write(" ".join(args) + "\\n")
if os.environ.get("STAND_IN_SSH_FAIL"):
    print("ssh: connect to host: Connection refused", file=sys.stderr)
    sys.exit(255)
forward, i = None, 0
while i < len(args) and args[i].startswith("-"):
    if args[i] == "-L":
        forward = args[i + 1]
    i += 2 if args[i] in ("-o", "-p", "-i", "-l", "-L", "-F") else 1
if "-G" in args:
    # The host's settings, as a config with a forward of its own would give them.
    print("host " + args[i])
    print("user stand-in")
    print("hostname 127.0.0.1")
    print("port 22")
    print("localforward 8888 [localhost]:8888")
    print("identityfile ~/.ssh/id_stand_in")
    sys.exit(0)
command = " ".join(args[i + 1:])
if "-N" not in args:
    sys.exit(subprocess.call(["bash", "-c", command]))
if os.environ.get("STAND_IN_TUNNEL_FAIL"):
    print("bind [127.0.0.1]: Address already in use", file=sys.stderr)
    sys.exit(255)
local_host, local_port, remote_host, remote_port = forward.split(":")
listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind((local_host, int(local_port)))
listener.listen()

def pipe(source, target):
    try:
        while True:
            data = source.recv(65536)
            if not data:
                break
            target.sendall(data)
    except OSError:
        pass
    finally:
        for end in (source, target):
            try:
                end.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

while True:
    client, _ = listener.accept()
    try:
        upstream = socket.create_connection((remote_host, int(remote_port)))
    except OSError:
        client.close()
        continue
    threading.Thread(target=pipe, args=(client, upstream), daemon=True).start()
    threading.Thread(target=pipe, args=(upstream, client), daemon=True).start()
"""

STAND_IN_DOCKER = f"""{PYTHON_SHEBANG}
# A stand-in for docker, whose info and image inspect answer as the test sets them, and whose run records
# the container's settings and runs its command here, as the container, which rm -f stops.
import json, os, signal, subprocess, sys
args = sys.argv[1:]
calls = os.environ["STAND_IN_DOCKER_CALLS"]
if args[0] == "info":
    sys.exit(1 if os.environ.get("STAND_IN_NO_DOCKER") else 0)
if args[:2] == ["image", "inspect"]:
    sys.exit(0 if args[2] == os.environ["STAND_IN_IMAGE"] else 1)
if args[:2] == ["rm", "-f"]:
    with open(calls, "a") as file:
        file.write(json.dumps({{"removed": args[2]}}) + "\\n")
    try:
        group = int(open(calls + "." + args[2]).read())
        os.killpg(group, signal.SIGTERM)
    except (OSError, ValueError):
        pass
    sys.exit(0)
assert args[0] == "run", args
settings, i = {{"mounts": [], "env": {{}}, "flags": []}}, 1
while args[i] != os.environ["STAND_IN_IMAGE"]:
    if args[i] in ("--name", "--network", "--gpus", "-w", "-p", "--publish"):
        settings[args[i]] = args[i + 1]; i += 2
    elif args[i] == "-v":
        settings["mounts"].append(args[i + 1]); i += 2
    elif args[i] == "-e":
        name, given, value = args[i + 1].partition("=")
        settings["env"][name] = value if given else os.environ.get(name, ""); i += 2
    else:
        settings["flags"].append(args[i]); i += 1
with open(calls, "a") as file:
    file.write(json.dumps(settings) + "\\n")
os.setpgid(0, 0)
with open(calls + "." + settings["--name"], "w") as file:
    file.write(str(os.getpgid(0)))
os.chdir(settings["-w"])
environment = {{**os.environ, **settings["env"], "STAND_IN_GPUS_SEEN": settings.get("--gpus", "")}}
os.execvpe(args[i + 1], args[i + 1:], environment)
"""

STAND_IN_HMF = f"""{PYTHON_SHEBANG}
# A stand-in for hmf decision-serve, which serves /health and /v1/systemone on the address it is
# given, answering with the option its adapter's name ends with.
import http.server, json, os, sys, time
args = sys.argv[1:]
seen = {{"devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpus": os.environ.get("STAND_IN_GPUS_SEEN")}}
with open(os.environ["STAND_IN_CALLS"], "a") as file:
    file.write(json.dumps({{"args": args, **seen}}) + "\\n")
base, options, i = args[1], {{}}, 2
while i < len(args):
    if args[i] in ("--cuda_graphs", "--strict_window"):
        options[args[i]] = True; i += 1
    else:
        options[args[i]] = args[i + 1]; i += 2
print("loading", base, flush=True)
if os.environ.get("STAND_IN_SERVE") == "exit":
    print("loading the model failed: out of memory", flush=True)
    sys.exit(3)
adapter = options["--adapter_name_or_path"]
health = {{"status": "ok", "model_name_or_path": base, "adapter_name_or_path": adapter, "max_length": 4096,
          "calibrated": True, "gate": {{"rule": "accuracy_lower_bound", "thresholds": {{"choice": 0.5}}}}}}
choice = adapter.rstrip("/").rsplit("/", 2)[-2].rsplit("_", 1)[-1]

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *arguments):
        pass

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(health) if self.path == "/health" else self.send_error(404)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        answers = {{}}
        if os.environ.get("STAND_IN_SERVE") == "no_answer":
            self.send_error(500)
            return
        if "warm_up" in request["questions"]:
            self.reply({{"model": adapter, "answers": {{"warm_up": {{"type": "noul", "noul": 0.9}}}}}})
            return
        for name, question in request["questions"].items():
            names = list(question["criteria"])
            probabilities = {{n: 0.9 if n == choice else 0.1 / (len(names) - 1) for n in names}}
            answers[name] = {{"type": "choice", "choice": choice, "probabilities": probabilities,
                             "confidence": 0.9, "take": True}}
        self.reply({{"model": adapter, "answers": answers, "usage": {{"input_tokens": 10, "output_tokens": 1}},
                    "latency_ms": 1.0}})

print("serving on", options["--host"], options["--port"], flush=True)
http.server.HTTPServer((options["--host"], int(options["--port"])), Handler).serve_forever()
"""

STAND_IN_TRAINING_HMF = r"""#!/usr/bin/env bash
# A stand-in for hmf's training commands, which records each call with the GPUs it sees.
echo "$*|${CUDA_VISIBLE_DEVICES:-}|${STAND_IN_GPUS_SEEN:-}" >> "$STAND_IN_CALLS.training"
config_value() { sed -n "s/^$1: \"\(.*\)\"$/\1/p" "$2"; }
case "$1" in
  decision-serve) exec "$STAND_IN_SERVER" "$@" ;;
  train)
    sleep "${STAND_IN_TRAIN_SLEEP:-0}"
    out=$(config_value output_dir "$2"); mkdir -p "$out"; touch "$out/adapter_model.safetensors" ;;
  decision-eval)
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

STAND_IN_PIP = '#!/usr/bin/env bash\necho "pip $*" >> "$STAND_IN_CALLS.pip"\n'
STAND_IN_NVIDIA_SMI = """#!/usr/bin/env bash
case "$1" in
  --query-gpu=index,uuid)
    n=0; while [ "$n" -lt "${STAND_IN_GPU_COUNT:-2}" ]; do echo "$n, GPU-uuid-$n"; n=$((n + 1)); done ;;
  --query-compute-apps=gpu_uuid)
    sleep "${STAND_IN_BUSY_GPUS_SECONDS:-0}"
    for n in $(echo "${STAND_IN_BUSY_GPUS:-}" | tr ',' ' '); do echo "GPU-uuid-$n"; done ;;
  *)
    n=0; while [ "$n" -lt "${STAND_IN_GPU_COUNT:-2}" ]; do echo "GPU $n: Stand-in"; n=$((n + 1)); done ;;
esac
"""

ACCEPTED = AcceptanceResult(True, "accepted", ReportNumbers("choice", 0.83, 144, 96, 0.979, 0.903, 0.42))


class Node:
    def __init__(self, root):
        self.root = root
        self.jobs = root / "node" / "jobs"
        self.hmf = root / "node" / "hmf"
        self.base = root / "node" / "base"
        self.env = root / "node" / "env"
        self.models = root / "here" / "models"

    def adapter(self, name):
        return str(self.jobs / f"route_{name}" / "adapter")

    def lines(self, name):
        path = self.root / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def containers(self):
        return [call for call in self.lines("docker_calls.jsonl") if "removed" not in call]

    def removed(self):
        return [call["removed"] for call in self.lines("docker_calls.jsonl") if "removed" in call]

    def served(self):
        return self.lines("calls.txt")

    def ssh_calls(self):
        path = self.root / "ssh_calls.txt"
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def node(tmp_path, monkeypatch):
    """A machine reached over SSH, in local folders, with GPUs, an image, HMF's folder, and a registry here."""
    found = Node(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable(bin_dir / "ssh", STAND_IN_SSH)
    executable(bin_dir / "docker", STAND_IN_DOCKER)
    executable(bin_dir / "hmf", STAND_IN_TRAINING_HMF)
    executable(tmp_path / "stand_in_server", STAND_IN_HMF)
    executable(bin_dir / "pip", STAND_IN_PIP)
    executable(bin_dir / "nvidia-smi", STAND_IN_NVIDIA_SMI)
    (bin_dir / "python3").symlink_to(sys.executable)
    (bin_dir / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    (found.hmf / "training" / "scripts").mkdir(parents=True)
    (found.hmf / "training" / "src" / "hmf").mkdir(parents=True)
    found.base.mkdir(parents=True)
    (found.base / "decision_prompt.json").write_text(
        json.dumps({"prompt_format": "read_twice", "option_labels": "numbers", "force_bos": False, "max_len": 8192})
    )
    for name, value in {
        "STAND_IN_SSH_CALLS": tmp_path / "ssh_calls.txt",
        "STAND_IN_DOCKER_CALLS": tmp_path / "docker_calls.jsonl",
        "STAND_IN_CALLS": tmp_path / "calls.txt",
        "STAND_IN_SERVER": tmp_path / "stand_in_server",
        "STAND_IN_REPORTS": FIXTURES / "decision_reports",
        "STAND_IN_IMAGE": "hmf:test",
        "HF_HOME": tmp_path / "node" / "hf_home",
    }.items():
        monkeypatch.setenv(name, str(value))
    for name in (
        "STAND_IN_SSH_FAIL",
        "STAND_IN_TUNNEL_FAIL",
        "STAND_IN_SERVE",
        "STAND_IN_BUSY_GPUS",
        "STAND_IN_BUSY_GPUS_SECONDS",
        "STAND_IN_GPU_COUNT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(SSHServing, "POLL_SECONDS", 0.05)
    monkeypatch.setattr("ai_functions.experimental.jit.decision.ssh_serving.NODE_STATUS_CHECK_SECONDS", 0.2)
    with Registry.edit(found.models, "route") as registry:
        for name in ("v1_billing", "v2_sales", "v3_technical"):
            Path(found.adapter(name)).mkdir(parents=True)
            version = registry.add_version(
                QUESTION,
                str(found.base),
                found.adapter(name),
                {"base_model": {"path": str(found.base), "max_len": 2048}, "live": {"threshold": "model"}},
                plan(labels=500, sessions=100),
                0,
                base_folder=str(found.base),
            )
            registry.record_acceptance(version.id, ACCEPTED)
    return found


@pytest.fixture
def serving(node):
    managers = []

    def make(**settings):
        defaults = {
            "host": "user@node.example",
            "remote_root": str(node.jobs),
            "hmf_dir": str(node.hmf),
            "image": "hmf:test",
            "ports": free_ports(probes=8),
        }
        manager = SSHServing(**{**defaults, **settings})
        managers.append(manager)
        return manager

    yield make
    for manager in managers:
        for record in manager.servers(node.models):
            try:
                manager._stop(node.models.resolve(), record)
            except ServingError:
                pass


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


def listening(port):
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


async def test_version_is_served_on_remote_machine_and_reached_through_tunnel(node, serving):
    manager = serving()
    live = manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    assert live.url == record.url == f"http://127.0.0.1:{record.port}"
    assert record.node["port"] != record.port and record.node["devices"] == ["1"]
    assert record.node["name"] == manager.server_name(node.models, "route", "v1")
    assert Registry.load(node.models, "route").active == "v1"
    [container] = node.containers()
    assert container["--name"] == "jit-serve-" + record.node["name"]
    assert container["--network"] == "host" and "-p" not in container and "--publish" not in container
    assert container["--gpus"] == '"device=1"'
    assert f"{node.jobs}:{node.jobs}:rw" in container["mounts"]
    assert f"{node.hmf}/training:{node.hmf}/training:rw" in container["mounts"]
    [server] = node.served()
    assert server["args"][server["args"].index("--host") + 1] == "127.0.0.1"
    assert server["args"][server["args"].index("--port") + 1] == str(record.node["port"])
    assert "--strict_window" in server["args"]
    model = ServedDecisionModel(node.models, "route")
    assert (await model.ask("I was charged twice.", ROUTE)).answers["route"] == "billing"


def test_tunnel_listens_on_loopback_here_and_reaches_loopback_there(node, serving):
    manager = serving(port=2222, identity_file="~/.ssh/node_key", ssh_options=["-o", "ProxyJump=bastion"])
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    [resolve] = [call for call in node.ssh_calls() if " -G " in f" {call} "]
    assert "-p 2222" in resolve and f"-i {Path('~/.ssh/node_key').expanduser()}" in resolve
    assert "ProxyJump=bastion" in resolve and resolve.endswith("-G user@node.example")
    [tunnel] = [call for call in node.ssh_calls() if " -N " in f" {call} "]
    assert tunnel.startswith("-F none ")
    assert "-o user=stand-in -o hostname=127.0.0.1 -o port=22 -o identityfile=~/.ssh/id_stand_in" in tunnel
    assert "8888" not in tunnel and "host=" not in tunnel
    assert f"-L 127.0.0.1:{record.port}:127.0.0.1:{record.node['port']}" in tunnel
    assert tunnel.count("-L ") == 1 and tunnel.endswith("user@node.example")
    assert "-o ExitOnForwardFailure=yes" in tunnel and "-o BatchMode=yes" in tunnel
    assert "-o ControlMaster=no -o ControlPath=none" in tunnel
    commands = [call for call in node.ssh_calls() if " -N " not in f" {call} " and " -G " not in f" {call} "]
    assert commands and all("-o ClearAllForwardings=yes" in call for call in commands)


def test_servers_take_highest_free_gpus(node, serving, monkeypatch):
    monkeypatch.setenv("STAND_IN_GPU_COUNT", "4")
    monkeypatch.setenv("STAND_IN_BUSY_GPUS", "3")
    with Registry.edit(node.models, "urgent") as registry:
        Path(node.adapter("u1_sales")).mkdir(parents=True)
        version = registry.add_version(
            QUESTION,
            str(node.base),
            node.adapter("u1_sales"),
            {},
            plan(labels=500, sessions=100),
            0,
            base_folder=str(node.base),
        )
        registry.record_acceptance(version.id, ACCEPTED)
    manager = serving()
    manager.serve(node.models, "route", "v1", QUESTION)
    manager.serve(node.models, "urgent", "v1", QUESTION)
    assert [record.node["devices"] for record in manager.servers(node.models)] == [["2"], ["1"]]


def test_no_free_gpu_is_refused_and_nothing_goes_live(node, serving, monkeypatch):
    monkeypatch.setenv("STAND_IN_BUSY_GPUS", "0,1")
    with pytest.raises(ServingError, match="no GPU is free"):
        serving().serve(node.models, "route", "v1", QUESTION)
    assert node.containers() == [] and read_serving(node.models, "route") is None


def test_training_jobs_are_never_started_on_server_gpu(node, serving, monkeypatch):
    serving(gpus_total=2).serve(node.models, "route", "v1", QUESTION)
    trainer = SSHTrainer(
        node.root / "here" / "jobs", "user@node.example", str(node.jobs), str(node.hmf), image="hmf:test", gpus_total=2
    )
    first, second = trainer.submit(training_request(node, "v1")), trainer.submit(training_request(node, "v2"))
    assert wait_until(lambda: trainer.status(first) is JobStatus.DONE, timeout=40)
    assert trainer.status(second) in (JobStatus.WAITING, JobStatus.RUNNING, JobStatus.DONE)
    trained = [call for call in node.containers() if call["--name"].startswith("jit-triage")]
    assert trained and all(call["--gpus"] == '"device=0"' for call in trained)


def test_server_that_exits_on_remote_machine_leaves_live_version_in_place(node, serving, monkeypatch):
    manager = serving()
    before = manager.serve(node.models, "route", "v1", QUESTION)
    monkeypatch.setenv("STAND_IN_SERVE", "exit")
    with pytest.raises(ServingError, match="exited with status") as raised:
        manager.serve(node.models, "route", "v2", QUESTION)
    assert "out of memory" in str(raised.value) and "the end of its output on user@node.example" in str(raised.value)
    assert read_serving(node.models, "route") == before
    assert [record.version for record in manager.servers(node.models)] == ["v1"]
    assert manager.server_name(node.models, "route", "v2") in [
        name.removeprefix("jit-serve-") for name in node.removed()
    ]


def test_tunnel_that_does_not_open_stops_server_on_remote_machine(node, serving, monkeypatch):
    manager = serving()
    monkeypatch.setenv("STAND_IN_TUNNEL_FAIL", "1")
    with pytest.raises(ServingError, match="did not open"):
        manager.serve(node.models, "route", "v1", QUESTION)
    assert node.removed() == ["jit-serve-" + manager.server_name(node.models, "route", "v1")]
    assert manager.servers(node.models) == [] and read_serving(node.models, "route") is None


async def test_swap_stops_old_server_on_remote_machine_after_its_grace_period(node, serving):
    manager = serving(grace_seconds=0.5)
    manager.serve(node.models, "route", "v1", QUESTION)
    [old] = manager.servers(node.models)
    manager.serve(node.models, "route", "v2", QUESTION)
    model = ServedDecisionModel(node.models, "route")
    assert (await model.ask("I want more seats.", ROUTE)).answers["route"] == "sales"
    time.sleep(0.6)
    [stopped] = manager.tidy(node.models)
    assert stopped.version == "v1" and "jit-serve-" + old.node["name"] in node.removed()
    assert not wait_until(lambda: listening(old.port), timeout=0.5)
    assert [record.version for record in manager.servers(node.models)] == ["v2"]


async def test_tunnel_that_ended_is_opened_again_on_its_port(node, serving):
    manager = serving()
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    os.killpg(record.pid, signal.SIGKILL)
    assert wait_until(lambda: not listening(record.port))
    assert manager.tidy(node.models) == []
    [again] = manager.servers(node.models)
    assert again.port == record.port and again.pid != record.pid
    model = ServedDecisionModel(node.models, "route")
    assert (await model.ask("I was charged twice.", ROUTE)).answers["route"] == "billing"
    assert len(node.served()) == 1


async def test_tunnel_whose_port_was_taken_moves_and_serving_file_follows(node, serving):
    manager = serving()
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    os.killpg(record.pid, signal.SIGKILL)
    assert wait_until(lambda: not listening(record.port))
    with socket.socket() as taken:
        taken.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        taken.bind(("127.0.0.1", record.port))
        taken.listen()
        manager.tidy(node.models)
        [moved] = manager.servers(node.models)
        assert moved.port != record.port
        assert read_serving(node.models, "route").url == moved.url
        model = ServedDecisionModel(node.models, "route")
        assert (await model.ask("I was charged twice.", ROUTE)).answers["route"] == "billing"


def test_server_that_ended_on_remote_machine_is_forgotten(node, serving):
    manager = serving()
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    group = int((node.root / f"docker_calls.jsonl.jit-serve-{record.node['name']}").read_text())
    os.killpg(group, signal.SIGKILL)
    assert wait_until(lambda: (node.jobs / "servers" / record.node["name"] / "run.exit").exists())
    [ended] = manager.tidy(node.models)
    assert ended.version == "v1" and manager.servers(node.models) == []
    assert read_serving(node.models, "route").version == "v1"
    manager.serve(node.models, "route", "v1", QUESTION)
    assert len(node.served()) == 2


def test_stopping_removes_container_and_closes_tunnel(node, serving):
    manager = serving()
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    manager.stop(node.models, "route")
    assert node.removed() == ["jit-serve-" + record.node["name"]]
    assert manager.servers(node.models) == [] and not wait_until(lambda: listening(record.port), timeout=0.5)
    assert read_serving(node.models, "route").version is None


def test_running_server_is_used_again_by_another_manager(node, serving):
    serving().serve(node.models, "route", "v1", QUESTION)
    serving().serve(node.models, "route", "v1", QUESTION)
    assert len(node.containers()) == 1


def test_registries_in_two_folders_never_share_server(node, serving, tmp_path):
    manager = serving()
    assert manager.server_name(node.models, "route", "v1") != manager.server_name(tmp_path / "other", "route", "v1")
    assert manager.server_name(node.models, "a point/with spaces", "v1").startswith("a_point_with_spaces-v1-")


async def test_without_image_server_runs_in_machine_environment_on_its_gpu(node, serving):
    (node.env / "bin").mkdir(parents=True)
    executable(node.env / "bin" / "hmf", STAND_IN_HMF)
    manager = serving(image=None, env=str(node.env))
    manager.serve(node.models, "route", "v1", QUESTION)
    assert node.containers() == []
    [server] = node.served()
    assert server["devices"] == "1"
    model = ServedDecisionModel(node.models, "route")
    assert (await model.ask("I was charged twice.", ROUTE)).answers["route"] == "billing"
    [record] = manager.servers(node.models)
    manager.stop(node.models, "route")
    assert not wait_until(lambda: listening(record.node["port"]), timeout=1.0)


def test_unreachable_machine_is_named_in_error(node, serving, monkeypatch):
    monkeypatch.setenv("STAND_IN_SSH_FAIL", "1")
    with pytest.raises(ServingMachineError, match="cannot run jobs on user@node.example") as raised:
        serving().serve(node.models, "route", "v1", QUESTION)
    assert not isinstance(raised.value, ServingError)


def test_ssh_failure_while_starting_server_is_machine_error(node, serving, monkeypatch):
    manager = serving()
    manager.check()
    monkeypatch.setenv("STAND_IN_SSH_FAIL", "1")
    with pytest.raises(ServingMachineError, match="cannot run jobs on user@node.example") as raised:
        manager.serve(node.models, "route", "v1", QUESTION)
    assert not isinstance(raised.value, ServingError)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"image": "hmf:missing"}, "the image hmf:missing is not there"),
        ({"hmf_dir": "/nowhere/hmf"}, "is not HMF's training/ folder"),
    ],
)
def test_machine_missing_what_servers_need_is_refused(node, serving, change, message):
    with pytest.raises(ServingMachineError, match=message):
        serving(**change).check()


def test_ssh_serving_manager_is_made_from_backend_file(tmp_path):
    path = tmp_path / "backend.yaml"
    path.write_text(
        "kind: ssh\njobs_dir: jobs\nhost: gpu_node\nremote_root: /data/jobs\n"
        "hmf_dir: /data/hybrid-model-factory\nimage: registry.example.com/hmf:latest\n"
        "gpus_per_job: 2\nmax_jobs: 3\nidentity_file: keys/node\n"
        "serving:\n  ports: 8300-8310\n  grace_seconds: 30\n  cuda_graphs: true\n"
    )
    manager = load_serving(path)
    assert isinstance(manager, SSHServing)
    assert (manager.host, manager.connection.remote_root) == ("gpu_node", "/data/jobs")
    assert manager.connection.hmf_dir == "/data/hybrid-model-factory/training"
    assert manager.connection.identity_file == str(tmp_path.resolve() / "keys" / "node")
    assert (manager.ports, manager.grace_seconds, manager.cuda_graphs) == ((8300, 8310), 30.0, True)
    path.write_text(path.read_text() + "  devices: '1'\n")
    with pytest.raises(BackendError, match="devices"):
        load_serving(path)


def training_request(node, version):
    settings = recipe_settings()
    settings["base_model"]["path"] = str(node.base)
    data_dir = node.root / "here" / "data"
    question = question_for(Literal["billing", "technical", "sales"])
    if not data_dir.exists():
        for n in range(60):
            for m in range(2):
                payload = label_payload(
                    "triage", "triage", question, f"Ticket {m} of {n}", f"s-{n:03d}", question.names[(n + m) % 3], None
                )
                write_row(data_dir, question, LLM_ROW, payload)
    rows = read_rows(data_dir, "triage", question.fingerprint)
    plan_ = plan_compile(rows, CompileState(), CompileRules(first_labels=100, min_split_labels=5))
    return CompileRequest("triage", question, version, plan_, Recipe.from_mapping(settings), data_dir)


def test_server_settings_never_show_in_wrapper_text_or_process_arguments(node, serving, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_on_the_node")
    manager = serving(environment={"API_KEY": "s3cret-value"})
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    wrapper = node.jobs / "servers" / record.node["name"] / "serve.sh"
    text = wrapper.read_text()
    assert "s3cret-value" not in text and "hf_secret_on_the_node" not in text
    assert "-e API_KEY" in text and "-e HF_TOKEN" in text
    assert wrapper.stat().st_mode & 0o777 == 0o700
    assert not any("s3cret-value" in call for call in node.ssh_calls())
    [container] = node.containers()
    assert container["env"]["API_KEY"] == "s3cret-value"
    assert container["env"]["HF_TOKEN"] == "hf_secret_on_the_node"


def test_servers_started_at_once_on_machine_never_choose_same_gpu_or_port(node, serving, monkeypatch):
    monkeypatch.setenv("STAND_IN_GPU_COUNT", "4")
    # Looking for busy GPUs takes a while, so that two starts without the machine's lock would both
    # choose before either claims.
    monkeypatch.setenv("STAND_IN_BUSY_GPUS_SECONDS", "0.5")
    manager = serving()
    servers = [
        {
            "name": manager.server_name(node.models, point, "v1"),
            "base": str(node.base),
            "adapter": node.adapter("v1_billing"),
            "ports": list(manager.ports),
            "cuda_graphs": False,
        }
        for point in ("route", "urgent")
    ]
    started = {}

    def start(server):
        started[server["name"]] = manager._call("serve_start", server)

    threads = [threading.Thread(target=start, args=(server,)) for server in servers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    try:
        assert [found.get("error") for found in started.values()] == [None, None]
        assert len({found["devices"][0] for found in started.values()}) == 2
        assert len({found["port"] for found in started.values()}) == 2
    finally:
        manager._call("serve_stop", {"names": [server["name"] for server in servers]})


@pytest.mark.parametrize(("age", "device"), [(0, "0"), (3600, "1")])
def test_server_being_started_holds_its_gpu(node, serving, age, device):
    from datetime import UTC, datetime, timedelta

    claimed = node.jobs / "servers" / "other-v1-00000000"
    claimed.mkdir(parents=True)
    moment = (datetime.now(UTC) - timedelta(seconds=age)).isoformat()
    (claimed / "server.json").write_text(json.dumps({"claimed_at": moment, "port": 1, "devices": ["1"]}))
    manager = serving()
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    assert record.node["devices"] == [device]


def test_server_that_does_not_answer_first_question_never_goes_live(node, serving, monkeypatch):
    manager = serving()
    monkeypatch.setenv("STAND_IN_SERVE", "no_answer")
    with pytest.raises(ServingError, match="answered a first question with status 500"):
        manager.serve(node.models, "route", "v1", QUESTION)
    assert read_serving(node.models, "route") is None and manager.servers(node.models) == []
    assert node.removed() == ["jit-serve-" + manager.server_name(node.models, "route", "v1")]


def test_server_that_died_on_remote_machine_ends_in_history_at_its_last_sign_of_life(node, serving):
    from datetime import UTC, datetime

    manager = serving()
    manager.serve(node.models, "route", "v1", QUESTION)
    [record] = manager.servers(node.models)
    assert record.gpus == 1
    group = int((node.root / f"docker_calls.jsonl.jit-serve-{record.node['name']}").read_text())
    os.killpg(group, signal.SIGKILL)
    exit_file = node.jobs / "servers" / record.node["name"] / "run.exit"
    assert wait_until(exit_file.exists)
    os.utime(exit_file, (time.time() - 7200, time.time() - 7200))
    manager.tidy(node.models)
    [entry] = [json.loads(line) for line in (node.models / "servers" / "history.jsonl").read_text().splitlines()]
    assert (datetime.now(UTC) - datetime.fromisoformat(entry["stopped_at"])).total_seconds() > 7000
    assert (entry["gpus"], entry["host"]) == (1, "user@node.example")
