"""When ``jit optimize`` is due, and the runner starting, following, and stopping it.

The folders, runs, and stand-in AutoHelix are those of ``test_optimize_driver``. The runner starts
the real ``jit optimize`` as its child, which finds the stand-in AutoHelix on the ``PATH``.
"""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import filelock
import pytest
from test_optimize_driver import OPTIONS, REWORDED, fake_autohelix, gate, jit_folder, kept, plan, reboot_run
from test_optimize_score import write_record
from test_runner import runner

from ai_functions.experimental.jit.config import load_config
from ai_functions.experimental.jit.decision.data import LLM_ROW
from ai_functions.experimental.jit.optimize.driver import ENDED, STARTED, STOPPED_BY_RUNNER
from ai_functions.experimental.jit.optimize.trigger import due
from ai_functions.experimental.jit.runner import STOPPED_UPDATE, Runner
from ai_functions.experimental.jit.store import Store

STEP = "next_step"
# No folder labeler, so that the update's preflight asks no model: these tests run the real jit optimize.
TRIGGER = {"trigger": {"new_runs": 3, "every": "1h"}, "labeler": None}


def folder_with(tmp_path: Path, runs: int = 3) -> Path:
    return jit_folder(tmp_path, runs=runs, **TRIGGER)


def started(folder: Path, update: str, trigger: str = "3 new runs") -> None:
    Store(folder).log(STARTED, update=update, trigger=trigger, runs={}, limits={})


def ended(folder: Path, update: str, end: str) -> None:
    Store(folder).log(ENDED, update=update, end=end, outcome=end, proposal=None, dollars={})


def later(hours: float = 2) -> datetime:
    return datetime.now(UTC) + timedelta(hours=hours)


def test_new_runs_make_update_due_once_every_has_passed_since_last_update(tmp_path: Path) -> None:
    folder = folder_with(tmp_path, runs=2)
    assert due(folder, load_config(folder)) is None, "2 runs are fewer than new_runs"
    write_record(folder, reboot_run("r2"))
    assert due(folder, load_config(folder)) == "3 new runs"
    time.sleep(0.01)
    started(folder, "u1")
    ended(folder, "u1", "no_update")
    assert due(folder, load_config(folder), later()) is None, "no run ended since the update started"
    for number in range(3, 6):
        write_record(folder, reboot_run(f"r{number}"))
    assert due(folder, load_config(folder)) is None, "every hasn't passed"
    assert due(folder, load_config(folder), later()) == "3 new runs"


def test_evaluation_runs_and_runs_not_ended_never_count_toward_trigger(tmp_path: Path) -> None:
    from dataclasses import replace

    folder = folder_with(tmp_path, runs=2)
    write_record(folder, replace(reboot_run("r7"), evaluation=True))
    assert due(folder, load_config(folder)) is None
    write_record(folder, reboot_run("r8"))
    path = Store(folder).runs_dir / "r8.jsonl"
    path.write_text("".join(line + "\n" for line in path.read_text().splitlines()[:-1]))
    assert due(folder, load_config(folder)) is None, "a run that hasn't ended doesn't count"


@pytest.mark.parametrize(("end", "restarts"), [(STOPPED_BY_RUNNER, True), ("no_update", False), ("failed", False)])
def test_only_update_runner_stopped_leaves_its_trigger_due(tmp_path: Path, end: str, restarts: bool) -> None:
    folder = folder_with(tmp_path)
    time.sleep(0.01)
    started(folder, "u1")
    ended(folder, "u1", end)
    assert (due(folder, load_config(folder), later()) is not None) is restarts


def test_flag_makes_update_due_before_every_and_again_only_after_newer_audits(tmp_path: Path) -> None:
    folder = folder_with(tmp_path, runs=0)
    store = Store(folder)
    store.log("flagged", point=STEP, version="v1", option="lookup_line", detail="an older flag")
    started(folder, "u1")
    ended(folder, "u1", "no_update")
    assert due(folder, load_config(folder)) is None, "a flag from before the last update was that update's"
    store.log("flagged", point=STEP, version="v1", option="lookup_line", detail="its audits disagree")
    assert due(folder, load_config(folder)) == f"flagged {STEP}", "a flag needs no wait"
    started(folder, "u2", f"flagged {STEP}")
    ended(folder, "u2", "no_update")
    store.log("flagged", point=STEP, version="v1", option="ask_reboot", detail="its audits disagree")
    assert due(folder, load_config(folder)) is None, "no audit of the gate arrived since its own flag's update"
    path = store.data_dir / STEP / "f.jsonl"
    path.parent.mkdir(parents=True)
    deferred = {"type": LLM_ROW, "source": "deferred", "recorded_at": datetime.now(UTC).isoformat()}
    path.write_text(json.dumps(deferred) + "\n")
    assert due(folder, load_config(folder)) is None, "only audits say how the gate does now"
    row = {"type": LLM_ROW, "source": "audit", "recorded_at": datetime.now(UTC).isoformat()}
    path.write_text(json.dumps(row) + "\n")
    assert due(folder, load_config(folder)) == f"flagged {STEP}"


def wait_for(found: Runner, seconds: float = 60) -> None:
    deadline = time.time() + seconds
    while found._update is not None and found._update.poll() is None:  # pyright: ignore[reportPrivateUsage]
        assert time.time() < deadline, "the update didn't end"
        time.sleep(0.1)


def test_runner_starts_due_update_follows_it_and_prints_its_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    plan(plan_file, kept(gate(options=[REWORDED, *OPTIONS[1:]])))
    folder = folder_with(tmp_path)
    found, _, _, _ = runner(folder)
    [line] = [line for line in found.tick().lines if line.startswith("optimize:")]
    assert line.startswith("optimize: started (3 new runs); its output goes to")
    assert "and this follows its tries: autohelix view --terminal -p " in line, "how to watch the tries live"
    assert found.optimize(load_config(folder)) == [], "one update at a time"
    wait_for(found)
    lines = found.optimize(load_config(folder))
    assert lines[0].startswith("optimize: proposed ") and any(
        line.startswith("  To use the new gates:") for line in lines
    )
    assert lines[0].endswith("), having spent $1.50"), "the known cost, after the proposal and its output"
    assert found.optimize(load_config(folder)) == [], "its trigger is used up"
    entries = Store(folder).entries()
    assert [entry["trigger"] for entry in entries if entry["kind"] == STARTED] == ["3 new runs"]


def test_update_whose_cost_is_incomplete_says_so_in_its_last_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch), kept(gate(options=[REWORDED, *OPTIONS[1:]])), incomplete=True)
    folder = folder_with(tmp_path)
    found, _, _, _ = runner(folder)
    found.tick()
    wait_for(found)
    [line, *_] = found.optimize(load_config(folder))
    assert line.startswith("optimize: proposed ")
    assert line.endswith("), having spent $1.50+, with some calls it could not price")


def test_new_update_renames_last_one_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    plan(plan_file)
    folder = folder_with(tmp_path)
    found, _, _, _ = runner(folder)
    found.optimize(load_config(folder))
    wait_for(found)
    found.optimize(load_config(folder))
    for number in range(3, 6):
        write_record(folder, reboot_run(f"r{number}"))
    output = folder / "state" / "optimize"
    first = (output / "runner.log").read_text()
    monkeypatch.setattr("ai_functions.experimental.jit.runner.due", lambda *args: "3 new runs")
    found.optimize(load_config(folder))
    wait_for(found)
    assert (output / "runner.previous.log").read_text() == first


def test_stopping_runner_stops_its_update_which_restarts_with_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    plan(plan_file, hang=True)
    folder = folder_with(tmp_path)
    found, _, _, out = runner(folder)
    found.optimize(load_config(folder))
    pids = tmp_path / "pids.json"
    deadline = time.time() + 60
    while not pids.exists():
        assert time.time() < deadline
        time.sleep(0.1)
    found.stop()
    assert STOPPED_UPDATE in out.getvalue()
    for pid in json.loads(pids.read_text()):
        with pytest.raises(ProcessLookupError):
            for _ in range(100):
                os.kill(pid, 0)
                time.sleep(0.05)
    ends = [entry for entry in Store(folder).entries() if entry["kind"] == ENDED]
    assert [entry["end"] for entry in ends] == [STOPPED_BY_RUNNER]
    pids.unlink()
    again, _, _, _ = runner(folder)
    [line] = again.optimize(load_config(folder))
    assert line.startswith("optimize: started (3 new runs)"), "the stopped update used up no trigger"
    while not pids.exists():
        time.sleep(0.1)
    again.stop()


def test_update_that_kept_no_try_is_not_started_again_at_next_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    plan(plan_file, {"reason": "the gain over the last kept file, 0 dollars"})
    folder = folder_with(tmp_path)
    found, _, _, _ = runner(folder)
    found.optimize(load_config(folder))
    wait_for(found)
    [line] = found.optimize(load_config(folder))
    assert line.startswith("optimize: no update: AutoHelix kept no try"), "and no new update starts"
    for number in range(3, 6):
        write_record(folder, reboot_run(f"r{number}"))
    assert found.optimize(load_config(folder)) == [], "it used up its trigger, and every hasn't passed"
    assert found._update is None  # pyright: ignore[reportPrivateUsage]


def test_update_another_holds_starts_nothing_and_says_so_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    plan(plan_file)
    folder = folder_with(tmp_path)
    found, _, _, _ = runner(folder)
    with filelock.FileLock(str(folder / "state" / "optimize.lock")):
        [line] = found.optimize(load_config(folder))
        assert "another update of this folder is running" in line
        assert found.optimize(load_config(folder)) == [] and found._update is None  # pyright: ignore[reportPrivateUsage]
    [line] = found.optimize(load_config(folder))
    assert line.startswith("optimize: started"), "once the hand run ends, the due update starts"
    wait_for(found)


def test_without_autohelix_no_update_starts_at_any_tick_until_it_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = folder_with(tmp_path)
    found, _, _, _ = runner(folder)
    path = os.environ["PATH"]
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    [line, agents] = found.optimize(load_config(folder))
    assert "needs AutoHelix, which isn't installed (pip install 'strands-ai-functions[jit]' installs it)" in line
    assert "can't start its agents: claude-code runs as 'claude', which isn't found" in agents
    assert found.optimize(load_config(folder)) == [] and found._update is None  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setenv("PATH", path)
    plan(fake_autohelix(tmp_path, monkeypatch))
    [line] = found.optimize(load_config(folder))
    assert line.startswith("optimize: started")
    wait_for(found)
    found.optimize(load_config(folder))
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    monkeypatch.setattr("ai_functions.experimental.jit.runner.due", lambda *args: "3 new runs")
    lines = found.optimize(load_config(folder))
    assert any("needs AutoHelix" in line for line in lines), "a reason that cleared and came back is said again"


def test_unapplied_gates_file_starts_nothing_until_check_applies_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch))
    folder = folder_with(tmp_path)
    (folder / "gates.yaml").write_text((folder / "gates.yaml").read_text() + "# a hand edit\n")
    found, _, _, _ = runner(folder)
    [line] = found.optimize(load_config(folder))
    assert "gates.yaml isn't the applied gates file" in line
    Store(folder).apply_gates((folder / "gates.yaml").read_text())
    [line] = found.optimize(load_config(folder))
    assert line.startswith("optimize: started")
    wait_for(found)


def test_child_that_fails_to_start_is_tried_again_only_after_every(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch))
    folder = folder_with(tmp_path)
    found, _, _, _ = runner(folder)
    found.optimize_command = [sys.executable, "-c", "import sys; print('broken'); sys.exit(3)"]
    found.optimize(load_config(folder))
    wait_for(found)
    [line] = found.optimize(load_config(folder))
    assert line == "optimize: the update failed to start (exit 3): broken; the next waits optimize.trigger.every"
    assert found.optimize(load_config(folder)) == [] and found._update is None  # pyright: ignore[reportPrivateUsage]


IGNORES_SIGTERM = (
    "import signal, sys, time; from ai_functions.experimental.jit.store import Store; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "Store(__import__('pathlib').Path(sys.argv[1])).log('optimize_started', update='u9', trigger='t'); time.sleep(60)"
)
"""A stand-in update that logs its start and then ignores SIGTERM, so that only SIGKILL stops it."""


def test_runner_kills_only_update_processes_of_group_whose_leader_exited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_functions.experimental.jit.optimize.driver import group_members, process_command

    plan(fake_autohelix(tmp_path, monkeypatch))
    folder = folder_with(tmp_path)
    # The update's folder is a symbolic link, as one under macOS's /tmp is, while a process's working
    # directory comes back resolved.
    real = tmp_path / "elsewhere"
    real.mkdir()
    scratch = folder / "state" / "optimize" / "update" / "repo"
    scratch.parent.mkdir(parents=True)
    scratch.symlink_to(real, target_is_directory=True)
    # A stand-in AutoHelix that exits at once, leaving one process in the update's folder and one outside it.
    leader = subprocess.Popen(
        ["sh", "-c", "sleep 60 & (cd / && exec sleep 61) & exit 0"], cwd=scratch, start_new_session=True
    )
    leader.wait()
    try:
        deadline = time.time() + 10
        while len(group_members(leader.pid)) < 2:
            assert time.time() < deadline, "the stand-in's processes didn't start"
            time.sleep(0.05)
        members = group_members(leader.pid)
        inside = [pid for pid in members if "sleep 60" in (process_command(pid) or "")]
        outside = [pid for pid in members if pid not in inside]
        files = folder / "state" / "optimize" / "update" / "files"
        files.mkdir(parents=True)
        record = {"pgid": leader.pid, "started": "the leader's start", "cwd": str(scratch)}
        (files / "autohelix.pid").write_text(json.dumps(record))
        found, _, _, _ = runner(folder)
        found.optimize_command = [sys.executable, "-c", IGNORES_SIGTERM]
        found.stop_wait = 0.5
        found.optimize(load_config(folder))
        deadline = time.time() + 60
        while not any(entry["kind"] == STARTED for entry in Store(folder).entries()):
            assert time.time() < deadline, "the stand-in update didn't start"
            time.sleep(0.1)
        lines = found.stop_update()
        assert lines[0] == (
            f"AutoHelix's group {leader.pid} had lost its leader, so the runner killed its update's processes "
            f"{inside[0]}, and left {outside[0]}, which aren't the update's"
        )
        deadline = time.time() + 10
        while group_members(leader.pid) != outside:
            assert time.time() < deadline, "the update's process wasn't killed"
            time.sleep(0.05)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(leader.pid, signal.SIGKILL)


@pytest.mark.parametrize("same", [False, True], ids=["stale pid file", "still autohelix"])
def test_runner_kills_autohelix_group_only_while_pid_file_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same: bool
) -> None:
    from ai_functions.experimental.jit.optimize.driver import process_start

    plan(fake_autohelix(tmp_path, monkeypatch))
    folder = folder_with(tmp_path)
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        files = folder / "state" / "optimize" / "update" / "files"
        files.mkdir(parents=True)
        when = process_start(other.pid) if same else "Mon Jan  1 00:00:00 2001"
        (files / "autohelix.pid").write_text(json.dumps({"pgid": other.pid, "started": when, "cwd": "/nowhere"}))
        found, _, _, _ = runner(folder)
        found.optimize_command = [sys.executable, "-c", IGNORES_SIGTERM]
        found.stop_wait = 0.5
        found.optimize(load_config(folder))
        deadline = time.time() + 60
        while not any(entry["kind"] == STARTED for entry in Store(folder).entries()):
            assert time.time() < deadline, "the stand-in update didn't start"
            time.sleep(0.1)
        lines = found.stop_update()
        assert lines[-1] == STOPPED_UPDATE
        [end] = [entry for entry in Store(folder).entries() if entry["kind"] == ENDED]
        assert (end["update"], end["end"]) == ("u9", STOPPED_BY_RUNNER), "the runner logs the end it never got"
        if same:
            assert lines[0] == f"killed AutoHelix's process group {other.pid}, which its update didn't stop"
            assert other.wait(timeout=10) == -signal.SIGKILL
        else:
            assert lines[0] == f"left process group {other.pid} alone, since it isn't the update's AutoHelix any more"
            assert other.poll() is None, "a process that only took over the id is never killed"
    finally:
        other.kill()
        other.wait()


def test_automatic_updates_off_start_nothing_at_any_tick_and_say_why_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch))
    folder = jit_folder(tmp_path, runs=3, auto=False, **TRIGGER)
    found, _, _, _ = runner(folder)
    [line] = found.optimize(load_config(folder))
    assert "automatic updates are off (optimize.auto: false)" in line and "`jit optimize` runs one by hand" in line
    for _ in range(2):
        assert not [line for line in found.tick().lines if line.startswith(("optimize:", "an update is due"))]
    assert found._update is None and not (folder / "state" / "optimize").exists()  # pyright: ignore[reportPrivateUsage]


def test_jit_optimize_by_hand_still_runs_with_automatic_updates_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_optimize_driver import run_optimize

    plan(fake_autohelix(tmp_path, monkeypatch))
    folder = jit_folder(tmp_path, runs=3, auto=False, **TRIGGER)
    assert run_optimize(folder).lines[-1] == "no update: AutoHelix kept no try"
