"""Serving a decision point's versions on this machine, and following the live one from an app."""

import json
import os
import socket
import sys
import threading
import time
from datetime import UTC, datetime

import pytest
from decision_helpers import PYTHON_SHEBANG, free_ports, plan

from ai_functions.experimental.jit.decision import serving as serving_module
from ai_functions.experimental.jit.decision.acceptance import AcceptanceResult, ReportNumbers
from ai_functions.experimental.jit.decision.registry import Registry
from ai_functions.experimental.jit.decision.serving import (
    LocalServing,
    ServedDecisionModel,
    ServingError,
    load_serving,
    read_serving,
    serving_path,
    stop_serving,
    use_server,
)
from ai_functions.experimental.jit.decision.trainers import BackendError, load_trainer

QUESTION = "a" * 16
OTHER_QUESTION = "b" * 16
CHOICES = ["billing", "technical", "sales"]
ROUTE = {"route": {"question": "Which team should handle this?", "choices": CHOICES}}

STAND_IN_HMF = f"""{PYTHON_SHEBANG}
# A stand-in for hmf decision-serve, which records its arguments and serves /health and /v1/systemone
# on the address it is given, answering every choice question with the option its adapter's name
# ends with, so that a test can tell which version answered.
import http.server, json, os, sys, time
args = sys.argv[1:]
with open(os.environ["STAND_IN_CALLS"], "a") as file:
    seen = {{"devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "prefixed": os.environ.get("STAND_IN_PREFIXED")}}
    file.write(json.dumps({{"args": args, **seen}}) + "\\n")
assert args[:1] == ["decision-serve"], args
base, options, i = args[1], {{}}, 2
while i < len(args):
    if args[i] in ("--cuda_graphs", "--strict_window"):
        options[args[i]] = True; i += 1
    else:
        options[args[i]] = args[i + 1]; i += 2
mode = os.environ.get("STAND_IN_SERVE", "")
print("loading", base, flush=True)
if mode == "exit":
    print("loading the model failed: out of memory", flush=True)
    sys.exit(3)
if mode == "hang":
    time.sleep(3600)
adapter = os.environ.get("STAND_IN_SERVED_ADAPTER") or options["--adapter_name_or_path"]
health = {{
    "status": "ok",
    "model_name_or_path": base,
    "adapter_name_or_path": adapter,
    "max_length": 4096,
    "calibrated": mode != "uncalibrated",
    "gate": None if mode == "no_gate" else {{"rule": "accuracy_lower_bound", "thresholds": {{"choice": 0.5}}}},
}}
choice = adapter.rstrip("/").rsplit("_", 1)[-1]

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
        if self.path == "/health":
            self.reply(health)
        else:
            self.send_error(404)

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
        with open(os.environ["STAND_IN_CALLS"] + ".asked", "a") as file:
            file.write(json.dumps({{"adapter": adapter, "state": request["state"]}}) + "\\n")
        self.reply({{"model": adapter, "answers": answers, "usage": {{"input_tokens": 10, "output_tokens": 1}},
                    "latency_ms": 1.0}})

print("serving on", options["--host"], options["--port"], flush=True)
http.server.HTTPServer((options["--host"], int(options["--port"])), Handler).serve_forever()
"""

ACCEPTED = AcceptanceResult(True, "accepted", ReportNumbers("choice", 0.83, 144, 96, 0.979, 0.903, 0.42))
REJECTED = AcceptanceResult(False, "rejected", None)


class Machine:
    def __init__(self, root):
        self.root = root
        self.models = root / "models"
        self.base = root / "base"
        self.env = root / "env"
        self.hmf = root / "hmf" / "training"
        self.calls = root / "calls.txt"

    def adapter(self, name):
        return str(self.root / "adapters" / name)

    def calls_made(self):
        return [call["args"] for call in self.calls_seen()]

    def calls_seen(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def asked(self):
        path = self.calls.with_name(self.calls.name + ".asked")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """This machine, with an HMF folder, an environment whose hmf is the stand-in, and a registry."""
    found = Machine(tmp_path)
    (found.hmf / "scripts").mkdir(parents=True)
    (found.hmf / "src" / "hmf").mkdir(parents=True)
    (found.env / "bin").mkdir(parents=True)
    (found.env / "bin" / "python").symlink_to(sys.executable)
    hmf = found.env / "bin" / "hmf"
    hmf.write_text(STAND_IN_HMF)
    hmf.chmod(0o755)
    found.base.mkdir()
    monkeypatch.setenv("STAND_IN_CALLS", str(found.calls))
    monkeypatch.setattr(LocalServing, "POLL_SECONDS", 0.05)
    with Registry.edit(found.models, "route") as registry:
        for name, result in (("v1_billing", ACCEPTED), ("v2_sales", ACCEPTED), ("v3_technical", REJECTED)):
            version = registry.add_version(
                QUESTION,
                str(found.base),
                found.adapter(name),
                {"base_model": {"path": str(found.base), "max_len": 2048}, "live": {"threshold": "model"}},
                plan(labels=500, sessions=100),
                0,
                base_folder=str(found.base),
            )
            registry.record_acceptance(version.id, result)
    return found


@pytest.fixture
def serving(machine):
    managers = []

    def make(**settings):
        manager = LocalServing(machine.hmf, env=machine.env, ports=free_ports(), **settings)
        managers.append(manager)
        return manager

    yield make
    for manager in managers:
        for record in manager.servers(machine.models):
            manager._stop(machine.models.resolve(), record)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def registry_of(machine):
    return Registry.load(machine.models, "route")


def test_version_goes_live_once_its_server_serves_it(machine, serving):
    manager = serving()
    live = manager.serve(machine.models, "route", "v1", QUESTION)
    assert (live.version, live.fingerprint, live.max_len) == ("v1", QUESTION, 2048)
    assert live.url.startswith("http://127.0.0.1:")
    assert read_serving(machine.models, "route") == live
    assert registry_of(machine).active == "v1"
    [record] = manager.servers(machine.models, "route")
    assert (record.version, record.url, record.adapter) == ("v1", live.url, machine.adapter("v1_billing"))
    assert alive(record.pid)
    [call] = machine.calls_made()
    assert call[:2] == ["decision-serve", str(machine.base)]
    assert call[call.index("--host") + 1] == "127.0.0.1"
    assert call[call.index("--adapter_name_or_path") + 1] == machine.adapter("v1_billing")
    assert "--cuda_graphs" not in call and "--strict_window" in call
    assert (machine.models / "servers" / "route" / "v1" / "serve.log").read_text().startswith("loading")


def test_cuda_graphs_gpus_and_prefix_reach_server(machine, serving):
    manager = serving(cuda_graphs=True, devices="3", prefix=["env", "STAND_IN_PREFIXED=1"])
    manager.serve(machine.models, "route", "v1", QUESTION)
    [call] = machine.calls_seen()
    assert "--cuda_graphs" in call["args"]
    assert (call["devices"], call["prefixed"]) == ("3", "1")


def test_without_gpus_set_server_sees_every_gpu_of_machine(machine, serving, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    serving().serve(machine.models, "route", "v1", QUESTION)
    [call] = machine.calls_seen()
    assert (call["devices"], call["prefixed"]) == (None, None)


def test_swap_keeps_old_server_for_its_grace_period_then_stops_it(machine, serving):
    manager = serving(grace_seconds=0.6)
    manager.serve(machine.models, "route", "v1", QUESTION)
    [first] = manager.servers(machine.models)
    live = manager.serve(machine.models, "route", "v2", QUESTION)
    assert live.version == "v2" and registry_of(machine).active == "v2"
    old, new = manager.servers(machine.models, "route")
    assert (old.version, new.version) == ("v1", "v2")
    assert old.retire_at is not None and new.retire_at is None and alive(old.pid)
    assert manager.tidy(machine.models) == []
    time.sleep(0.7)
    [stopped] = manager.tidy(machine.models)
    assert stopped.version == "v1" and not alive(first.pid)
    assert [record.version for record in manager.servers(machine.models)] == ["v2"]


def test_with_no_grace_period_old_server_stops_at_once(machine, serving):
    manager = serving(grace_seconds=0)
    manager.serve(machine.models, "route", "v1", QUESTION)
    [first] = manager.servers(machine.models)
    manager.serve(machine.models, "route", "v2", QUESTION)
    assert not alive(first.pid)
    assert [record.version for record in manager.servers(machine.models)] == ["v2"]


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("exit", "the server exited with status 3"),
        ("uncalibrated", "without its calibration"),
        ("no_gate", "without the gate that its recipe's live.threshold uses"),
        ("no_answer", "answered a first question with status 500"),
    ],
)
def test_server_that_does_not_serve_version_leaves_live_version_in_place(machine, serving, monkeypatch, mode, message):
    manager = serving()
    before = manager.serve(machine.models, "route", "v1", QUESTION)
    [first] = manager.servers(machine.models)
    monkeypatch.setenv("STAND_IN_SERVE", mode)
    with pytest.raises(ServingError, match=message) as raised:
        manager.serve(machine.models, "route", "v2", QUESTION)
    assert "--- the end of" in str(raised.value) and "loading" in str(raised.value)
    assert read_serving(machine.models, "route") == before
    assert registry_of(machine).active == "v1"
    [still] = manager.servers(machine.models)
    assert still == first and still.retire_at is None and alive(first.pid)


def test_server_serving_another_adapter_is_stopped(machine, serving, monkeypatch):
    manager = serving()
    monkeypatch.setenv("STAND_IN_SERVED_ADAPTER", machine.adapter("v9_sales"))
    with pytest.raises(ServingError, match="serves the adapter"):
        manager.serve(machine.models, "route", "v1", QUESTION)
    assert manager.servers(machine.models) == []
    assert read_serving(machine.models, "route") is None
    assert registry_of(machine).active is None


def test_server_that_never_answers_is_stopped_after_its_start_timeout(machine, serving, monkeypatch):
    manager = serving(start_timeout=0.5)
    monkeypatch.setenv("STAND_IN_SERVE", "hang")
    with pytest.raises(ServingError, match="did not answer within"):
        manager.serve(machine.models, "route", "v1", QUESTION)
    assert manager.servers(machine.models) == []


@pytest.mark.parametrize(
    ("version", "fingerprint", "message"),
    [
        ("v3", QUESTION, "was not accepted"),
        ("v1", OTHER_QUESTION, "trained on the question"),
        ("v7", QUESTION, "v7"),
    ],
)
def test_version_that_cannot_go_live_starts_no_server(machine, serving, version, fingerprint, message):
    with pytest.raises(ServingError, match=message):
        serving().serve(machine.models, "route", version, fingerprint)
    assert machine.calls_made() == []


def test_running_server_of_version_is_used_again(machine, serving):
    manager = serving()
    manager.serve(machine.models, "route", "v1", QUESTION)
    manager.serve(machine.models, "route", "v1", QUESTION)
    assert len(machine.calls_made()) == 1
    again = serving()
    again.serve(machine.models, "route", "v1", QUESTION)
    assert len(machine.calls_made()) == 1


def test_rollback_makes_previous_version_live_on_its_server_if_it_still_runs(machine, serving):
    manager = serving(grace_seconds=60)
    manager.serve(machine.models, "route", "v1", QUESTION)
    [first] = manager.servers(machine.models)
    manager.serve(machine.models, "route", "v2", QUESTION)
    live = manager.rollback(machine.models, "route", QUESTION)
    assert live.version == "v1" and registry_of(machine).active == "v1"
    assert len(machine.calls_made()) == 2
    v1, v2 = manager.servers(machine.models)
    assert v1.pid == first.pid and v1.retire_at is None and v2.retire_at is not None


def test_rollback_restarts_previous_version_server_when_it_was_stopped(machine, serving):
    manager = serving(grace_seconds=0)
    manager.serve(machine.models, "route", "v1", QUESTION)
    manager.serve(machine.models, "route", "v2", QUESTION)
    assert manager.rollback(machine.models, "route", QUESTION).version == "v1"
    assert len(machine.calls_made()) == 3
    assert [record.version for record in manager.servers(machine.models)] == ["v1"]


def test_rollback_needs_earlier_accepted_version(machine, serving):
    manager = serving()
    with pytest.raises(ServingError, match="has no live version to roll back from"):
        manager.rollback(machine.models, "route", QUESTION)
    manager.serve(machine.models, "route", "v1", QUESTION)
    with pytest.raises(ServingError, match="no accepted version before v1"):
        manager.rollback(machine.models, "route", QUESTION)


def test_stopping_takes_live_version_down_and_stops_its_servers(machine, serving):
    manager = serving()
    manager.serve(machine.models, "route", "v1", QUESTION)
    [record] = manager.servers(machine.models)
    down = manager.stop(machine.models, "route")
    assert down.version is None and read_serving(machine.models, "route").version is None
    assert registry_of(machine).active is None
    assert manager.servers(machine.models) == [] and not alive(record.pid)


def test_servers_started_at_once_never_choose_same_port(machine, serving, monkeypatch):
    with Registry.edit(machine.models, "urgent") as registry:
        version = registry.add_version(
            QUESTION,
            str(machine.base),
            machine.adapter("v1_sales"),
            {},
            plan(labels=500, sessions=100),
            0,
            base_folder=str(machine.base),
        )
        registry.record_acceptance(version.id, ACCEPTED)
    probe = serving_module.port_is_free
    # The two starts meet at their first probe, so that without the lock both would choose the same
    # port. With the lock, the second start cannot probe until the first has saved its record, so the
    # first one's wait times out, and it goes on alone.
    meeting = threading.Barrier(2, timeout=1.0)

    def slow_probe(port):
        try:
            meeting.wait()
        except threading.BrokenBarrierError:
            pass
        return probe(port)

    monkeypatch.setattr(serving_module, "port_is_free", slow_probe)
    manager = serving()
    errors = []

    def serve(point):
        try:
            manager.serve(machine.models, point, "v1", QUESTION)
        except Exception as error:  # noqa: BLE001 -- the test reports it
            errors.append(error)

    threads = [threading.Thread(target=serve, args=(point,)) for point in ("route", "urgent")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert errors == []
    assert len({record.port for record in manager.servers(machine.models)}) == 2


def test_stopping_servers_keeps_live_version_named_and_served_again_on_its_next_serve(machine, serving):
    manager = serving(grace_seconds=60)
    manager.serve(machine.models, "route", "v1", QUESTION)
    manager.serve(machine.models, "route", "v2", QUESTION)
    records = manager.servers(machine.models)
    stopped = manager.stop_servers(machine.models)
    assert sorted(record.version for record in stopped) == ["v1", "v2"]
    assert manager.servers(machine.models) == [] and not any(alive(record.pid) for record in records)
    assert read_serving(machine.models, "route").version == "v2" and registry_of(machine).active == "v2"
    assert not registry_of(machine).paused
    manager.serve(machine.models, "route", "v2", QUESTION)
    assert len(machine.calls_made()) == 3 and [record.version for record in manager.servers(machine.models)] == ["v2"]


def test_stopping_servers_of_one_decision_point_leaves_others_running(machine, serving):
    with Registry.edit(machine.models, "urgent") as registry:
        version = registry.add_version(
            QUESTION,
            str(machine.base),
            machine.adapter("v1_sales"),
            {},
            plan(labels=500, sessions=100),
            0,
            base_folder=str(machine.base),
        )
        registry.record_acceptance(version.id, ACCEPTED)
    manager = serving()
    manager.serve(machine.models, "route", "v1", QUESTION)
    manager.serve(machine.models, "urgent", "v1", QUESTION)
    [stopped] = manager.stop_servers(machine.models, "route")
    assert stopped.decision_point == "route" and not alive(stopped.pid)
    [left] = manager.servers(machine.models)
    assert left.decision_point == "urgent" and alive(left.pid)
    assert manager.stop_servers(machine.models, "route") == []


def test_stopping_one_version_server_leaves_live_version_server_running(machine, serving):
    manager = serving(grace_seconds=60)
    manager.serve(machine.models, "route", "v1", QUESTION)
    manager.serve(machine.models, "route", "v2", QUESTION)
    [stopped] = manager.stop_servers(machine.models, "route", "v1")
    assert stopped.version == "v1" and not alive(stopped.pid)
    [left] = manager.servers(machine.models)
    assert left.version == "v2" and alive(left.pid)


def test_server_that_ended_is_forgotten_and_started_again_when_served(machine, serving):
    manager = serving()
    manager.serve(machine.models, "route", "v1", QUESTION)
    [record] = manager.servers(machine.models)
    os.killpg(record.pid, 9)
    deadline = time.monotonic() + 5
    while manager._alive(record) and time.monotonic() < deadline:
        time.sleep(0.05)
    [ended] = manager.tidy(machine.models)
    assert ended.version == "v1" and manager.servers(machine.models) == []
    assert read_serving(machine.models, "route").version == "v1"
    manager.serve(machine.models, "route", "v1", QUESTION)
    assert len(machine.calls_made()) == 2


def test_servers_take_first_free_ports(machine, serving):
    with Registry.edit(machine.models, "urgent") as registry:
        version = registry.add_version(
            QUESTION,
            str(machine.base),
            machine.adapter("v1_sales"),
            {},
            plan(labels=500, sessions=100),
            0,
            base_folder=str(machine.base),
        )
        registry.record_acceptance(version.id, ACCEPTED)
    manager = serving()
    first, _ = manager.ports
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", first))
        taken.listen()
        route = manager.serve(machine.models, "route", "v1", QUESTION)
        urgent = manager.serve(machine.models, "urgent", "v1", QUESTION)
    assert (route.url, urgent.url) == (f"http://127.0.0.1:{first + 1}", f"http://127.0.0.1:{first + 2}")


def test_no_free_port_is_refused(machine, serving):
    manager = serving()
    manager.ports = (manager.ports[0], manager.ports[0])
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", manager.ports[0]))
        taken.listen()
        with pytest.raises(ServingError, match="no port from"):
            manager.serve(machine.models, "route", "v1", QUESTION)


def test_server_started_by_hand_goes_live_with_use_server(machine, serving):
    started = serving()
    started.serve(machine.models, "route", "v1", QUESTION)
    url = read_serving(machine.models, "route").url
    stop_serving(machine.models, "route")
    assert registry_of(machine).active is None
    live = use_server(machine.models, "route", "v1", QUESTION, url)
    assert live.version == "v1" and registry_of(machine).active == "v1"
    with pytest.raises(ServingError, match="serves the adapter"):
        use_server(machine.models, "route", "v2", QUESTION, url)
    assert registry_of(machine).active == "v1"
    with pytest.raises(ServingError, match="cannot be reached"):
        use_server(machine.models, "route", "v2", QUESTION, "http://127.0.0.1:9")


async def test_served_decision_model_follows_serving_file(machine, serving):
    model = ServedDecisionModel(machine.models, "route")
    assert model.serving is None and not model.serves(QUESTION)
    with pytest.raises(ServingError, match="no version of 'route' is live"):
        await model.ask("My card was charged twice.", ROUTE)
    manager = serving(grace_seconds=60)
    manager.serve(machine.models, "route", "v1", QUESTION)
    assert model.serves(QUESTION) and not model.serves(OTHER_QUESTION)
    first = await model.ask("My card was charged twice.", ROUTE)
    assert first.answers["route"] == "billing"
    manager.serve(machine.models, "route", "v2", QUESTION)
    second = await model.ask("I want to buy more seats.", ROUTE)
    assert second.answers["route"] == "sales"
    assert [asked["adapter"] for asked in machine.asked()] == [
        machine.adapter("v1_billing"),
        machine.adapter("v2_sales"),
    ]
    manager.stop(machine.models, "route")
    assert not model.serves(QUESTION)
    with pytest.raises(ServingError):
        await model.ask("Hello?", ROUTE)


async def test_pinned_served_decision_model_answers_only_while_its_version_is_live(machine, serving):
    model = ServedDecisionModel(machine.models, "route", version="v1")
    assert repr(model).endswith("'route', version='v1')")
    manager = serving(grace_seconds=60)
    manager.serve(machine.models, "route", "v1", QUESTION)
    assert model.serves(QUESTION) and not model.serves(OTHER_QUESTION)
    assert (await model.ask("My card was charged twice.", ROUTE)).answers["route"] == "billing"
    manager.serve(machine.models, "route", "v2", QUESTION)
    assert not model.serves(QUESTION)
    with pytest.raises(ServingError, match="version v1 of 'route' is not live \\(v2 is\\)"):
        await model.ask("I want to buy more seats.", ROUTE)
    assert [asked["adapter"] for asked in machine.asked()] == [machine.adapter("v1_billing")]
    assert ServedDecisionModel(machine.models, "route", version="v2").serves(QUESTION)


async def test_pin_with_training_time_tells_version_from_another_with_same_id(machine, serving):
    serving(grace_seconds=60).serve(machine.models, "route", "v1", QUESTION)
    trained_at = registry_of(machine).version("v1").created_at
    assert read_serving(machine.models, "route").trained_at == trained_at
    assert ServedDecisionModel(machine.models, "route", version="v1", trained_at=trained_at).serves(QUESTION)
    rebuilt = ServedDecisionModel(machine.models, "route", version="v1", trained_at="2020-01-01T00:00:00+00:00")
    assert not rebuilt.serves(QUESTION)
    with pytest.raises(ServingError, match="version v1 of 'route' trained at 2020-01-01T00:00:00\\+00:00 is not live"):
        await rebuilt.ask("My card was charged twice.", ROUTE)
    assert machine.asked() == []


def test_pin_by_training_time_alone_is_refused(machine):
    with pytest.raises(ValueError, match="needs version too"):
        ServedDecisionModel(machine.models, "route", trained_at="2026-12-02T00:00:00+00:00")


def test_pinned_served_decision_model_serves_nothing_while_its_version_is_not_live(machine):
    assert not ServedDecisionModel(machine.models, "route", version="v1").serves(QUESTION)
    serving_path(machine.models, "route").write_text(
        json.dumps({"decision_point": "route", "version": "v3", "fingerprint": QUESTION, "url": "u"})
    )
    assert not ServedDecisionModel(machine.models, "route", version="v1").serves(QUESTION)
    assert ServedDecisionModel(machine.models, "route", version="v3").serves(QUESTION)


async def test_served_decision_model_shortens_states_to_live_version_window(machine, serving):
    serving().serve(machine.models, "route", "v1", QUESTION)
    model = ServedDecisionModel(machine.models, "route")
    model._refresh()
    assert model._model.max_len == 2048
    await model.ask("x" * 20_000, ROUTE)
    [asked] = machine.asked()
    assert "characters left out" in asked["state"] and len(asked["state"]) < 20_000


def test_served_decision_model_reads_serving_file_again_only_when_it_changes(machine, monkeypatch):
    path = serving_path(machine.models, "route")
    path.write_text(json.dumps({"decision_point": "route", "version": "v1", "fingerprint": QUESTION, "url": "u"}))
    model = ServedDecisionModel(machine.models, "route")
    assert model.serves(QUESTION)
    reads = []
    import ai_functions.experimental.jit.decision.serving as serving_module

    original = serving_module.read_serving
    monkeypatch.setattr(serving_module, "read_serving", lambda *a: reads.append(a) or original(*a))
    for _ in range(5):
        model.serves(QUESTION)
    assert reads == []
    path.write_text(json.dumps({"decision_point": "route", "version": "v2", "fingerprint": OTHER_QUESTION, "url": "u"}))
    assert model.serves(OTHER_QUESTION) and len(reads) == 1


@pytest.mark.parametrize("text", ["not json", "[]", json.dumps({"decision_point": "other", "version": "v1"})])
def test_serving_file_that_cannot_be_read_serves_nothing(machine, text):
    serving_path(machine.models, "route").write_text(text)
    assert read_serving(machine.models, "route") is None
    assert not ServedDecisionModel(machine.models, "route").serves(QUESTION)


def backend_file(tmp_path, machine, extra=""):
    path = tmp_path / "backend.yaml"
    path.write_text(
        f"kind: local\njobs_dir: jobs\nhmf_dir: {machine.hmf}\nenv: {machine.env}\n"
        f"environment: {{MARK: x}}\nprefix: nice -n 5\n{extra}"
    )
    return path


def test_serving_manager_is_made_from_serving_section_of_backend_file(tmp_path, machine):
    path = backend_file(
        tmp_path, machine, "serving:\n  ports: 8200-8210\n  grace_seconds: 5\n  cuda_graphs: true\n  devices: '1'\n"
    )
    manager = load_serving(path)
    assert (manager.hmf_dir, manager.env) == (machine.hmf.resolve(), machine.env.resolve())
    assert manager.environment == {"MARK": "x"} and manager.prefix == ["nice", "-n", "5"]
    assert (manager.ports, manager.grace_seconds, manager.cuda_graphs, manager.devices) == (
        (8200, 8210),
        5.0,
        True,
        "1",
    )
    assert load_trainer(path).max_jobs == 1


def test_without_serving_section_manager_has_defaults(tmp_path, machine):
    manager = load_serving(backend_file(tmp_path, machine))
    assert (manager.ports, manager.grace_seconds, manager.cuda_graphs, manager.devices) == (
        (8100, 8199),
        60.0,
        False,
        None,
    )


@pytest.mark.parametrize(
    ("serving_section", "message"),
    [
        ("serving:\n  ports: 80-90\n", "ports must be a range"),
        ("serving:\n  ports: [8200]\n", "ports must be a range"),
        ("serving:\n  ports: 8300-8200\n", "ports must be a range"),
        ("serving:\n  grace_seconds: -1\n", "grace_seconds must be"),
        ("serving:\n  start_timeout: 0\n", "start_timeout must be"),
        ("serving:\n  cuda_graphs: maybe\n", "cuda_graphs must be"),
        ("serving:\n  replicas: 2\n", "has a bad serving section .*replicas"),
        ("serving: [1]\n", "serving in .* must be a mapping"),
    ],
)
def test_wrong_serving_settings_are_refused(tmp_path, machine, serving_section, message):
    with pytest.raises(BackendError, match=message):
        load_serving(backend_file(tmp_path, machine, serving_section))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("kind: manual\njobs_dir: jobs\n", "use_server"),
        ("kind: cloud\n", "kind in .* must be one of"),
    ],
)
def test_backends_without_serving_manager_are_refused(tmp_path, text, message):
    path = tmp_path / "backend.yaml"
    path.write_text(text)
    with pytest.raises(BackendError, match=message):
        load_serving(path)


def test_serving_file_is_written_under_registry_lock(machine, serving, monkeypatch):
    import filelock

    import ai_functions.experimental.jit.decision.serving as serving_module

    held = []
    original = serving_module._write_serving

    def try_lock():
        lock = filelock.FileLock(str(machine.models / "route.json") + ".lock")
        try:
            lock.acquire(timeout=0)
        except filelock.Timeout:
            held.append(True)
        else:
            lock.release()
            held.append(False)

    def write(models_dir, live):
        probe = threading.Thread(target=try_lock)
        probe.start()
        probe.join()
        assert Registry.load(machine.models, "route").active == live.version
        original(models_dir, live)

    monkeypatch.setattr(serving_module, "_write_serving", write)
    manager = serving()
    manager.serve(machine.models, "route", "v1", QUESTION)
    manager.stop(machine.models, "route")
    assert held == [True, True]


@pytest.mark.parametrize("recorded", [None, "Mon Jan  1 00:00:00 2001"])
def test_server_whose_process_cannot_be_confirmed_is_forgotten_and_not_signaled(machine, serving, recorded):
    import subprocess

    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        manager = serving()
        folder = machine.models / "servers" / "route" / "v1"
        folder.mkdir(parents=True)
        record = {
            "decision_point": "route",
            "version": "v1",
            "port": manager.ports[0],
            "pid": other.pid,
            "process_started": recorded,
            "base": str(machine.base),
            "adapter": machine.adapter("v1_billing"),
            "started_at": "2026-12-01T00:00:00+00:00",
        }
        (folder / "server.json").write_text(json.dumps(record))
        [forgotten] = manager.tidy(machine.models)
        assert forgotten.pid == other.pid and manager.servers(machine.models) == []
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_server_that_died_ends_in_history_at_its_last_output(machine, serving):
    manager = serving(devices="0,1")
    manager.serve(machine.models, "route", "v1", QUESTION)
    [record] = manager.servers(machine.models)
    assert record.gpus == 2
    os.killpg(record.pid, 9)
    deadline = time.monotonic() + 5
    while manager._alive(record) and time.monotonic() < deadline:
        time.sleep(0.05)
    log = machine.models / "servers" / "route" / "v1" / "serve.log"
    os.utime(log, (time.time() - 3600, time.time() - 3600))
    manager.tidy(machine.models)
    [entry] = [json.loads(line) for line in (machine.models / "servers" / "history.jsonl").read_text().splitlines()]
    stopped = datetime.fromisoformat(entry["stopped_at"])
    assert (datetime.now(UTC) - stopped).total_seconds() > 3500 and entry["gpus"] == 2


def test_server_stopped_on_purpose_ends_in_history_when_it_was_stopped(machine, serving):
    manager = serving()
    manager.serve(machine.models, "route", "v1", QUESTION)
    manager.stop(machine.models, "route")
    [entry] = [json.loads(line) for line in (machine.models / "servers" / "history.jsonl").read_text().splitlines()]
    assert (datetime.now(UTC) - datetime.fromisoformat(entry["stopped_at"])).total_seconds() < 60
    assert entry["gpus"] == 1


def test_port_held_by_listener_is_not_free_and_one_that_closed_is():
    from ai_functions.experimental.jit.decision.serving import port_is_free

    first, _ = free_ports()
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", first))
        listener.listen()
        assert not port_is_free(first)
    assert port_is_free(first)
