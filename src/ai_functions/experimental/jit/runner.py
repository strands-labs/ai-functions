"""The runner, ``jit run``, which takes a JIT folder's decision points from their labels to live decision models.

One runner works on a JIT folder at a time, holding its ``runner.lock``, beside the process that runs
the agent or the program. Every ``runner.interval`` (a minute by default), it ticks, and a tick:

1. reads ``config.yaml``, the recipe, ``decision_points.yaml``, whose entries' recipe changes it
   checks, and the gates file, which it checks and applies when it isn't the applied one, such as
   after a hand edit (see ``review.check``), compiling every gate but the held ones;
2. adds the decision points of the functions, one per folder of ``state/data/`` that no gate has,
   each with the question of its newest rows (see ``current_fingerprint``), rebuilt from the
   question file beside them, so that the runner never imports the program;
3. runs one round of the loop (``decision.loop.advance``), which follows the training jobs and
   judges the finished ones, serves the newest accepted version of each decision point's current
   question, or, after a rollback restored a question, its newest accepted or retired one, measures
   the live versions, and plans and submits the compiles that are due;
4. writes the caps that each submitted gate learned (see ``gates.caps``);
5. keeps each live version's server running, starting a server again that stopped, as long as it
   hasn't failed ``MAX_SERVE_FAILURES`` times. At its first tick, it reuses a server left running from
   before that serves its decision point's live version, and stops one that serves another;
6. follows a running update of the gates, ``jit optimize``, and starts one when it is due (see
   ``optimize.trigger``), as a child process in a process group of its own, whose output goes to
   ``state/optimize/runner.log``, unless ``optimize.auto`` is false, which leaves updates to ``jit
   optimize`` by hand. Before it starts one, it checks what would refuse it, that AutoHelix
   is installed, that the gates file is the applied one, and that no other update holds the folder,
   and says once why it starts none, checking again at each tick.

A manual backend has no serving manager, so a tick there writes and judges the jobs but serves
nothing, which it says once, and it writes a ``README.md`` in each job's folder with the commands
that train the version and serve it (see ``job_readme``), the last of which is ``jit serve``.

Each action is written to the log, with the GPU-hours of each finished job and their dollars when
the recipe prices a GPU-hour, and printed as one line. A decision point whose step fails is reported,
and the others go on. Sessions with any evaluation run are left out of every compile, measurement,
and caps. Stopping the runner stops the servers of its models folder, unless it keeps them
(``keep_serving``), and it stops a running update first, which then makes no proposal. It sends the
update's group SIGTERM, which the update turns into a cancellation that kills AutoHelix's group, and,
after ``STOP_WAIT`` seconds, SIGKILL to the update's group and to AutoHelix's, the latter only once its
start time or command line shows that the group is still the update's AutoHelix. Starting the runner
again picks up from the registries and the job folders, and starts a stopped update again, since an
update the runner stopped uses up no trigger.

A server's start runs within the tick, which waits for it, up to the backend's ``start_timeout``.
So the quality guard (see ``quality``) runs in a thread of its own, every ``runner.interval``, beside
the ticks, and gives each new live version its options' starting states, moves options between
shadow and answering, and stops a version whose runs' reward falls. A server's start holds no
registry's lock, so the guard never waits on it, and a version whose decision point was stopped
while its server started doesn't go live.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any, cast

import filelock
from rich.console import Console

from ._style import OUTCOMES, Styled, outcome, render
from .config import STATE, Config, ConfigError, RunnerSettings, load_config
from .decision.acceptance import CALIBRATION_FILE
from .decision.jobs import Job, ManualTrainer, Recipe, RecipeError, Trainer
from .decision.loop import MAX_JOB_FAILURES, MAX_SERVE_FAILURES, DecisionPoint, Step, advance, failed_in_a_row
from .decision.planner import read_rows
from .decision.questions import DecisionQuestion, question_for
from .decision.registry import Registry
from .decision.report import job_gpu_hours
from .decision.serving import (
    DEFAULT_PORTS,
    ServingError,
    ServingManager,
    load_serving,
    read_serving,
    serve_command,
    serving_path,
)
from .decision.trainers import load_trainer
from .decision_points import DecisionPoints, load_decision_points
from .gates.caps import CAPS_FILE, FireCaps, caps_path, learned_caps, shown, write_caps
from .gates.file import LEARNED, Gate, gates_file, load_gates, parse_gates
from .init import template
from .optimize.driver import (
    ENDED,
    INSTALL,
    LOCK_FILE,
    OPTIMIZE_DIR,
    PID_FILE,
    REPO_DIR,
    STARTED,
    STOP_FILE,
    STOPPED_BY_RUNNER,
    UPDATE_DIR,
    follow_command,
    group_members,
    missing_agents,
    process_command,
    process_cwd,
    process_start,
)
from .optimize.trigger import due
from .quality import GuardPoint, guard, option_names
from .review import check
from .runs import evaluation_sessions
from .store import Store, StoreError

_log = logging.getLogger(__name__)

MANUAL_SERVES_NOTHING = (
    "the manual backend serves nothing; serve an accepted version with `jit serve`, or switch to local or ssh"
)
"""What the runner says once of a manual backend, whose jobs it writes and judges, while a person serves."""

JOB_README = "README.md"
"""The README in each manual job's folder, with the commands that train its version and serve it."""

JOB_README_TEMPLATE = "job_readme.md"
"""The template of a manual job's README, in the package's templates."""

OPTIMIZE_LOG = "runner.log"
"""The output of the update the runner started, in ``state/optimize/``."""

OPTIMIZE_PREVIOUS_LOG = "runner.previous.log"
"""What a new update renames the last one's output to, keeping only one."""

STOP_WAIT = 30.0
"""The seconds the runner waits for an update to end after SIGTERM, before it sends SIGKILL."""

STOPPED_UPDATE = "stopped the optimize update; it makes no proposal"
"""What the runner says when it stops a running update."""

NEWEST_ROWS = 50
"""How many of a function's newest rows decide its current question, by the fingerprint most of them have."""

SUBMITTED = "submitted"
"""The action of a round's step that submitted a compile."""

FINISHED = ("accepted", "rejected", "failed")
"""The actions of a round's steps that a job ended with, whose GPU-hours count."""


@dataclass
class Tick:
    """What one tick of the runner did.

    Args:
        lines: One line for each thing it did, as the terminal shows it.
        training: The versions still in training, by decision point.
        points: The names of the decision points it worked on.
    """

    lines: list[str] = field(default_factory=list[str])
    training: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    points: list[str] = field(default_factory=list[str])


def step_line(step: Step, extra: str = "") -> str:
    """Return a round's step as the runner prints it, its decision point, version, and action marked by meaning.

    Args:
        step: The step.
        extra: What to add after its detail, such as the caps it learned.

    Returns:
        The line, ``Styled``, or plain when its parts don't make up the line's text.
    """
    text = f"{step.decision_point}  {step.version or ''} {step.action}: {step.detail}".replace("  : ", ": ") + extra
    found = Styled(
        (step.decision_point, "point"),
        "  ",
        (step.version or "", "version"),
        " ",
        outcome(step.action),
        ": ",
        step.detail + extra,
    )
    return found if found == text else text


def _spent(ended: dict[str, object]) -> str:
    """Return what an update spent, from its ``optimize_ended`` entry, saying when some calls had no price."""
    dollars = cast("dict[str, float]", ended.get("dollars") or {})
    total = sum(float(value) for value in dollars.values())
    if ended.get("cost_incomplete"):
        return f"having spent ${total:.2f}+, with some calls it could not price"
    return f"having spent ${total:.2f}"


class Runner:
    """The runner of one JIT folder, whose ticks follow, judge, serve, and compile its decision points.

    Args:
        folder: The JIT folder.
        trainer: The trainer, in place of the one ``backend.yaml`` gives, for tests, or ``None``.
        serving: The serving manager, in place of the one ``backend.yaml`` gives, for tests, or ``None``.
        keep_serving: Whether stopping the runner leaves its servers running.
        console: Where the lines go, or ``None`` for the terminal.
    """

    def __init__(
        self,
        folder: str | Path,
        *,
        trainer: Trainer | None = None,
        serving: ServingManager | None = None,
        keep_serving: bool = False,
        console: Console | None = None,
    ) -> None:
        self.folder: Path = Path(folder)
        self.store: Store = Store(self.folder)
        self.keep_serving: bool = keep_serving
        self.console: Console = console or Console(highlight=False)
        self._trainer = trainer
        self._serving = serving
        self._first: bool = True
        self._reported: set[str] = set()
        self._gave_up: set[tuple[str, str]] = set()
        self._update: subprocess.Popen[bytes] | None = None
        self._update_started: str | None = None
        self._failed_at: float | None = None
        self.stop_wait: float = STOP_WAIT
        self.optimize_command: list[str] = [sys.executable, "-m", "ai_functions.experimental.jit", "optimize"]

    def tick(self) -> Tick:
        """Do one tick, as the module's docstring says, and return what it did.

        Returns:
            What the tick did. A tick that can't read the folder's files does nothing, and says why
            in its one line.
        """
        done = Tick()
        try:
            config = load_config(self.folder)
            recipe = Recipe.load(self.folder / config.recipe)
            points_file = load_decision_points(self.folder, config)
            points_file.check(recipe)
        except (ConfigError, RecipeError, OSError) as error:
            done.lines.append(
                self._once("files", f"the JIT folder's files can't be read, so nothing compiles ({error})")
            )
            return _without_empty(done)
        backend = self.folder / config.backend
        try:
            trainer = self._trainer or load_trainer(backend)
            serving = self._serving or (None if isinstance(trainer, ManualTrainer) else load_serving(backend))
        except Exception as error:  # noqa: BLE001 -- a backend that can't be read waits for the next tick
            done.lines.append(self._once("backend", f"{config.backend} can't be read, so nothing compiles ({error})"))
            return _without_empty(done)
        excluded = frozenset(evaluation_sessions(self.folder))
        gates, gate_points = self._gate_points(config, recipe, points_file, excluded, done)
        points = gate_points + self._function_points(config, recipe, points_file, excluded, set(gates), done)
        done.points = [point.name for point in points]
        models_dir, data_dir = self.store.models_dir, self.store.data_dir
        if serving is None:
            done.lines.append(self._once("manual", MANUAL_SERVES_NOTHING))
        elif self._first:
            done.lines += self._reuse_or_stop(serving)
        round_done = advance(models_dir, data_dir, points, trainer, serving)
        by_name = {point.name: point for point in points}
        for step in round_done.steps:
            done.lines.append(
                self._record(step, by_name.get(step.decision_point), gates.get(step.decision_point), excluded)
            )
            if step.action == SUBMITTED and step.version is not None and isinstance(trainer, ManualTrainer):
                done.lines.append(self._readme(step.decision_point, step.version))
        done.lines += self._blocked(points)
        if serving is not None:
            done.lines += self._keep_serving(serving)
        done.lines += self.optimize(config)
        done.training = {name: versions for name, versions in round_done.training.items() if versions}
        self._first = False
        return _without_empty(done)

    def run_forever(self, interval: float | None = None, ticks: int | None = None) -> None:
        """Tick every ``interval`` while holding the folder's runner lock, and stop the servers when stopped.

        Ctrl-C or SIGTERM stops the runner, which then stops the servers of its models folder, unless
        it keeps them.

        Args:
            interval: The seconds between ticks, or ``None`` for ``config.yaml``'s ``runner.interval``.
            ticks: How many ticks to run, or ``None`` to run until stopped.

        Raises:
            StoreError: Another runner holds the folder's lock.
        """
        with self.store.runner_lock(), _stopped_by_sigterm():
            count = 0
            stopping = threading.Event()
            guarding = threading.Thread(
                target=self._guard_forever, args=(stopping, interval), name="jit-quality-guard", daemon=True
            )
            guarding.start()
            try:
                while ticks is None or count < ticks:
                    done = self._safe_tick()
                    count += 1
                    if ticks is not None and count >= ticks:
                        break
                    self._wait(interval if interval is not None else load_config(self.folder).runner.interval, done)
            except KeyboardInterrupt:
                self._print("stopping")
            finally:
                stopping.set()
                guarding.join(timeout=60)
                self.stop()

    def guard(self) -> list[str]:
        """Run the quality guard once on the folder's live versions (see ``quality.guard``), and return its lines.

        The runner runs it in a thread of its own, every ``runner.interval``, so that a tick that waits
        on a server's start never holds it up.

        Returns:
            One line for each thing it did. A guard that can't read the folder's files does nothing,
            and says why once.
        """
        try:
            config = load_config(self.folder)
            recipe = Recipe.load(self.folder / config.recipe)
            points_file = load_decision_points(self.folder, config)
            serving = self._serving_manager(config)
        except Exception as error:  # noqa: BLE001 -- a folder that can't be read waits for the next pass
            return [
                line for line in [self._once("guard", f"the quality guard can't read the folder ({error})")] if line
            ]
        return guard(self.store, self._guard_points(config, recipe, points_file), serving)

    def _guard_forever(self, stopping: threading.Event, interval: float | None) -> None:
        """Run the guard every ``interval`` until ``stopping`` is set, and print its lines."""
        while True:
            try:
                lines = self.guard()
            except Exception as error:  # noqa: BLE001 -- a failed pass is reported, and the next one tries again
                _log.exception("the quality guard of %s failed", self.folder)
                lines = [f"the quality guard failed ({type(error).__name__}: {error}), so the next pass tries again"]
            for line in lines:
                self._print(line)
            seconds = interval if interval is not None else _interval(self.folder)
            if stopping.wait(seconds):
                return

    def _serving_manager(self, config: Config) -> ServingManager | None:
        """Return the serving manager the guard stops versions with, or ``None`` for a manual backend."""
        if self._serving is not None:
            return self._serving
        backend = self.folder / config.backend
        trainer = self._trainer or load_trainer(backend)
        return None if isinstance(trainer, ManualTrainer) else load_serving(backend)

    def _guard_points(self, config: Config, recipe: Recipe, points_file: DecisionPoints) -> list[GuardPoint]:
        """Return the decision points the guard judges, the applied gates file's but the held ones, and functions'."""
        excluded = frozenset(evaluation_sessions(self.folder))
        found: list[GuardPoint] = []
        names: set[str] = set()
        try:
            applied = self.store.applied()
            gates = (
                () if applied is None else gates_file(self.folder, self.store.gates_text(applied.hash), config).gates
            )
        except (StoreError, ConfigError):
            applied, gates = None, ()
        for loaded in gates:
            names.add(loaded.gate.name)
            if applied is not None and loaded.gate.name in applied.held:
                continue
            try:
                point_recipe = points_file.point(loaded.gate.name).recipe(recipe)
            except (ConfigError, ValueError):
                continue
            found.append(
                GuardPoint(
                    loaded.gate.name,
                    loaded.question.fingerprint,
                    option_names(loaded.gate.options),
                    point_recipe,
                    loaded.live,
                    gate=True,
                    pinned=frozenset(option.id for option in loaded.gate.options if option.shadow),
                    exclude_sessions=excluded,
                )
            )
        data_dir = self.store.data_dir
        folders = sorted(path for path in data_dir.iterdir() if path.is_dir()) if data_dir.is_dir() else []
        for folder in folders:
            if folder.name in names:
                continue
            fingerprint = current_fingerprint(folder)
            question = None if fingerprint is None else stored_question(folder / f"{fingerprint}.question.json")
            if question is None:
                continue
            entry = points_file.points.get(folder.name)
            try:
                point_recipe = recipe if entry is None else entry.recipe(recipe)
            except (ConfigError, ValueError):
                continue
            live = config.live if entry is None else entry.live
            found.append(
                GuardPoint(
                    folder.name,
                    question.fingerprint,
                    tuple(question.names),
                    point_recipe,
                    live,
                    gate=False,
                    exclude_sessions=excluded,
                )
            )
        return found

    def optimize(self, config: Config) -> list[str]:
        """Follow the running update, and start one when it is due and nothing would refuse it.

        Args:
            config: The folder's settings.

        Returns:
            One line for each thing it did, or a reason it starts none, given once until it clears.
        """
        lines: list[str] = []
        if self._update is not None:
            code = self._update.poll()
            if code is None:
                return lines
            lines += self._update_ended(code)
        every = config.optimize.trigger.every
        if self._failed_at is not None and time.time() - self._failed_at < every:
            return lines
        why = due(self.folder, config)
        if why is None:
            return lines
        if not config.optimize.auto:
            text = (
                f"an update is due ({why}), but automatic updates are off (optimize.auto: false), so the runner "
                "starts none; `jit optimize` runs one by hand"
            )
            return [*lines, *(line for line in [self._once("optimize-auto", text)] if line)]
        self._reported.discard("optimize-auto")
        refusals = self._refusals(config)
        for key in ("optimize-autohelix", "optimize-applied", "optimize-lock"):
            if key not in refusals:
                self._reported.discard(key)
        if refusals:
            return [*lines, *(line for key, text in refusals.items() if (line := self._once(key, text)))]
        lines.append(self._start_update(why))
        return lines

    def _refusals(self, config: Config) -> dict[str, str]:
        """Return why an update would be refused now, by kind, none when it would start."""
        found: dict[str, str] = {}
        if shutil.which("autohelix") is None:
            found["optimize-autohelix"] = (
                f"an update is due, but jit optimize needs AutoHelix, which isn't installed ({INSTALL} installs it); "
                "the runner checks again at each tick"
            )
        if missing := missing_agents(config.optimize):
            found["optimize-agent"] = (
                f"an update is due, but jit optimize can't start its agents: {'; '.join(missing)}; "
                "the runner checks again at each tick"
            )
        gates = self.folder / config.gates
        if gates.is_file() and not self.store.is_applied(gates.read_text(encoding="utf-8")):
            found["optimize-applied"] = (
                f"an update is due, but {config.gates} isn't the applied gates file, so none starts until a check "
                "applies it"
            )
        lock = filelock.FileLock(str(self.store.folder / STATE / LOCK_FILE))
        try:
            lock.acquire(timeout=0)
            lock.release()
        except filelock.Timeout:
            found["optimize-lock"] = "an update is due, but another update of this folder is running, so none starts"
        return found

    def _start_update(self, why: str) -> str:
        """Start ``jit optimize`` as a child process, in a process group of its own, and return its line."""
        folder = self.store.folder / STATE / OPTIMIZE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / OPTIMIZE_LOG
        if output.exists():
            output.replace(folder / OPTIMIZE_PREVIOUS_LOG)
        self._update_started = datetime.now(UTC).isoformat()
        with output.open("wb") as file:
            self._update = subprocess.Popen(  # noqa: S603 -- this Python's own jit optimize, with fixed arguments
                [*self.optimize_command, str(self.folder), "--trigger", why],
                stdout=file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        follow = follow_command(folder / UPDATE_DIR / REPO_DIR)
        return Styled(
            ("optimize:", "optimize"),
            f" started ({why}); its output goes to ",
            (str(output), "path"),
            ", and this follows its tries: ",
            (follow, "path"),
        )

    def _update_ended(self, code: int) -> list[str]:
        """Return the lines of an update that ended, from its ``optimize_ended`` entry and its output."""
        self._update = None
        output = self.store.folder / STATE / OPTIMIZE_DIR / OPTIMIZE_LOG
        since = self._update_started or ""
        entries = [entry for entry in self.store.entries() if str(entry.get("at", "")) >= since]
        ended = [entry for entry in entries if entry.get("kind") == ENDED]
        text = output.read_text(encoding="utf-8", errors="replace") if output.is_file() else ""
        if ended:
            commands = [line for line in text.splitlines() if line.startswith("  To ")]
            end = str(ended[-1].get("end"))
            line = Styled(
                ("optimize:", "optimize"),
                " ",
                (str(ended[-1].get("outcome")), OUTCOMES.get(end)),
                " (its output is in ",
                (str(output), "path"),
                f"), {_spent(ended[-1])}",
            )
            return [line, *commands]
        if any(entry.get("kind") == STARTED for entry in entries):
            return [f"optimize: the update ended (exit {code}) with no record of how; its output is in {output}"]
        self._failed_at = time.time()
        last = next((line for line in reversed(text.splitlines()) if line.strip()), "")
        return [f"optimize: the update failed to start (exit {code}): {last}; the next waits optimize.trigger.every"]

    def stop_update(self) -> list[str]:
        """Stop the running update, which then makes no proposal, and return the runner's line, or none.

        Returns:
            The lines, ``STOPPED_UPDATE`` among them, or none when no update runs.
        """
        found = self._update
        if found is None or found.poll() is not None:
            self._update = None
            return []
        folder = self.store.folder / STATE / OPTIMIZE_DIR
        (folder / STOP_FILE).write_text("the runner stopped\n", encoding="utf-8")
        lines: list[str] = []
        try:
            os.killpg(found.pid, signal.SIGTERM)
            found.wait(timeout=self.stop_wait)
        except subprocess.TimeoutExpired:
            os.killpg(found.pid, signal.SIGKILL)
            found.wait()
            lines += self._kill_autohelix(folder / UPDATE_DIR / "files" / PID_FILE)
        except ProcessLookupError:
            found.wait()
        self._update = None
        (folder / STOP_FILE).unlink(missing_ok=True)
        since = self._update_started or ""
        entries = [entry for entry in self.store.entries() if str(entry.get("at", "")) >= since]
        started = [entry for entry in entries if entry.get("kind") == STARTED]
        if started and not any(entry.get("kind") == ENDED for entry in entries):
            self.store.log(
                ENDED,
                update=started[-1].get("update"),
                end=STOPPED_BY_RUNNER,
                outcome="stopped by the runner, with no proposal",
                proposal=None,
                dollars={},
            )
        return [*lines, STOPPED_UPDATE]

    def _kill_autohelix(self, pid_file: Path) -> list[str]:
        """Kill AutoHelix's group, which its update didn't, only once its start time or command shows it is still it."""
        try:
            record = json.loads(pid_file.read_text(encoding="utf-8"))
            group = int(record["pgid"])
        except (OSError, ValueError, KeyError, TypeError):
            return []
        started, command = process_start(group), process_command(group)
        if started is None:
            return self._kill_orphans(group, str(record.get("cwd") or ""))
        same = started == record.get("started") or (
            command is not None and "autohelix" in command and str(record.get("cwd")) in command
        )
        if not same:
            return [f"left process group {group} alone, since it isn't the update's AutoHelix any more"]
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            return []
        return [f"killed AutoHelix's process group {group}, which its update didn't stop"]

    def _kill_orphans(self, group: int, folder: str) -> list[str]:
        """Kill the processes of AutoHelix's group that belong to its update, once its leader has exited.

        A group's id isn't reused while any process is in the group, so its processes are those the
        update started, such as its coding agent. Still, only a process whose command line names the
        update's folder, or whose working directory is inside it, is killed, and the line says which
        processes were killed and which were left.
        """
        killed: list[int] = []
        left: list[int] = []
        # A working directory comes back with its symbolic links resolved, such as macOS's /tmp, so the
        # update's folder is resolved too.
        real = Path(folder).resolve() if folder else None
        for pid in group_members(group):
            command, cwd = process_command(pid) or "", process_cwd(pid)
            inside = real is not None and (
                folder in command or (cwd is not None and Path(cwd).resolve().is_relative_to(real))
            )
            if not inside:
                left.append(pid)
                continue
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except ProcessLookupError:
                pass
        if not killed and not left:
            return []
        line = f"AutoHelix's group {group} had lost its leader, so the runner killed its update's processes"
        line += f" {', '.join(map(str, killed)) or 'none'}"
        if left:
            line += f", and left {', '.join(map(str, left))}, which aren't the update's"
        return [line]

    def stop(self) -> None:
        """Stop the running update, and then the servers of the folder's models folder, unless the runner keeps them."""
        for line in self.stop_update():
            self._print(line)
        if self.keep_serving:
            return
        try:
            config = load_config(self.folder)
            backend = self.folder / config.backend
            if self._serving is None and isinstance(self._trainer or load_trainer(backend), ManualTrainer):
                return
            serving = self._serving or load_serving(backend)
            for record in serving.stop_servers(self.store.models_dir):
                self._print(
                    f"{record.decision_point}  stopped the server of {record.version}, since the runner stopped"
                )
        except Exception as error:  # noqa: BLE001 -- stopping reports what it couldn't do
            self._print(f"the servers couldn't be stopped ({type(error).__name__}: {error})")

    def _safe_tick(self) -> Tick:
        """Tick, and print its lines, reporting a tick that fails rather than stopping the runner."""
        try:
            done = self.tick()
        except Exception as error:  # noqa: BLE001 -- a failed tick is reported, and the next one tries again
            _log.exception("a tick of %s failed", self.folder)
            done = Tick(lines=[f"the tick failed ({type(error).__name__}: {error}), so the next one tries again"])
        for line in done.lines:
            self._print(line)
        return done

    def _wait(self, seconds: float, done: Tick) -> None:
        """Wait until the next tick, with a spinner on a terminal while jobs train or an update runs."""
        training = sum(len(versions) for versions in done.training.values())
        if training and self.console.is_terminal:
            names = ", ".join(f"{name} {' '.join(versions)}" for name, versions in sorted(done.training.items()))
            with self.console.status(f"training {names}"):
                time.sleep(seconds)
        elif self._update is not None and self.console.is_terminal:
            with self.console.status("optimize: an update is running"):
                time.sleep(seconds)
        else:
            time.sleep(seconds)

    def _blocked(self, points: Sequence[DecisionPoint]) -> list[str]:
        """Return a line for each decision point whose failed jobs block its compiles, once for each block."""
        lines: list[str] = []
        for point in points:
            registry = Registry.load(self.store.models_dir, point.name)
            failed = failed_in_a_row(registry, point.question.fingerprint)
            if failed < MAX_JOB_FAILURES:
                continue
            newest = next(
                version for version in reversed(registry.versions) if version.fingerprint == point.question.fingerprint
            )
            text = (
                f"{point.name}  its last {failed} jobs failed, so no more are submitted until the machine that trains "
                f"is checked and `python -m ai_functions.experimental.jit resume {shlex.quote(str(self.folder))} "
                f"{point.name}` lifts the block"
            )
            lines.append(self._once(f"jobs failed {point.name} {newest.id}", text))
        return lines

    def _print(self, line: str) -> None:
        """Print a line with the time, as the terminal shows each action, its parts styled on a terminal."""
        self.console.print(render(line, f"{datetime.now():%H:%M:%S}"), highlight=False, soft_wrap=True)

    def _once(self, key: str, line: str) -> str:
        """Return a line, logging it as a warning the first time, or an empty line after."""
        if key in self._reported:
            return ""
        self._reported.add(key)
        _log.warning(line)
        return line

    def _gate_points(
        self,
        config: Config,
        recipe: Recipe,
        points_file: DecisionPoints,
        excluded: frozenset[str],
        done: Tick,
    ) -> tuple[dict[str, Gate], list[DecisionPoint]]:
        """Return the gates file's gates, by name, and the decision points it compiles, checking a new file first."""
        try:
            gates_file = load_gates(self.folder, config)
        except ConfigError as error:
            done.lines.append(self._once("gates", f"the gates file can't be read, so no gate compiles ({error})"))
            return self._applied_gates(config), []
        if gates_file is None:
            return {}, []
        gates = {loaded.gate.name: loaded.gate for loaded in gates_file.gates}
        try:
            applied = self.store.applied()
            if applied is None or applied.hash != gates_file.hash:
                found = check(self.folder, config)
                if found.gates is None:
                    done.lines += [self._once(f"check {found.hash}", line) for line in found.lines()]
                    return gates, []
                done.lines += found.lines()
                gates_file, applied = found.gates, self.store.applied()
        except StoreError as error:
            done.lines.append(self._once("applied", f"the gates file can't be checked, so no gate compiles ({error})"))
            return gates, []
        gates = {loaded.gate.name: loaded.gate for loaded in gates_file.gates}
        held = {} if applied is None else applied.held
        points: list[DecisionPoint] = []
        for loaded in gates_file.gates:
            if loaded.gate.name in held:
                continue
            try:
                points.append(
                    DecisionPoint(
                        loaded.gate.name,
                        loaded.question,
                        points_file.point(loaded.gate.name).recipe(recipe),
                        loaded.live,
                        excluded,
                    )
                )
            except (ConfigError, ValueError) as error:
                done.lines.append(
                    self._once(f"gate {loaded.gate.name}", f"{loaded.gate.name}  doesn't compile ({error})")
                )
        return gates, points

    def _applied_gates(self, config: Config) -> dict[str, Gate]:
        """Return the applied gates file's gates, by name, so that their labels never compile as a function's."""
        try:
            applied = self.store.applied()
            return (
                {}
                if applied is None
                else {gate.name: gate for gate in parse_gates(self.store.gates_text(applied.hash), config.gates)}
            )
        except (StoreError, ConfigError):
            return {}

    def _function_points(
        self,
        config: Config,
        recipe: Recipe,
        points_file: DecisionPoints,
        excluded: frozenset[str],
        gates: set[str],
        done: Tick,
    ) -> list[DecisionPoint]:
        """Return the decision points of the functions, one per folder of ``state/data/`` that no gate has."""
        data_dir = self.store.data_dir
        if not data_dir.is_dir():
            return []
        points: list[DecisionPoint] = []
        for folder in sorted(path for path in data_dir.iterdir() if path.is_dir() and path.name not in gates):
            fingerprint = current_fingerprint(folder)
            question = None if fingerprint is None else stored_question(folder / f"{fingerprint}.question.json")
            if question is None:
                continue
            entry = points_file.points.get(folder.name)
            if entry is None:
                line = f"{folder.name}  has no entry in {points_file.where}, so it compiles with the defaults"
                done.lines.append(self._once(f"entry {folder.name}", line))
            live = config.live if entry is None else entry.live
            try:
                point_recipe = recipe if entry is None else entry.recipe(recipe)
                points.append(DecisionPoint(folder.name, question, point_recipe, live, excluded))
            except (ConfigError, ValueError) as error:
                done.lines.append(self._once(f"function {folder.name}", f"{folder.name}  doesn't compile ({error})"))
        return points

    def _record(self, step: Step, point: DecisionPoint | None, gate: Gate | None, excluded: frozenset[str]) -> str:
        """Log a round's step, with its job's GPU cost, write a submitted gate's caps, and return its line."""
        fields: dict[str, object] = {"point": step.decision_point, "version": step.version, "detail": step.detail}
        extra = ""
        if step.action in FINISHED and step.version is not None:
            found = Registry.load(self.store.models_dir, step.decision_point).version(step.version)
            hours = job_gpu_hours(found.job)
            if hours:
                fields["gpu_hours"] = round(hours, 4)
                price = None if point is None else point.recipe.cost.gpu_hour
                if price is not None:
                    fields["dollars"] = round(hours * price, 4)
        if step.action == SUBMITTED and step.version is not None and gate is not None and point is not None:
            try:
                caps = save_caps(self.store.models_dir, self.store.data_dir, point, gate, step.version, excluded)
                if gate.learns_caps:
                    extra += f" (learned max_fires {shown(caps, gate.learned, gate.max_fires == LEARNED)})"
            except Exception as error:  # noqa: BLE001 -- a version without caps fires each learned option once
                extra += f" (its caps couldn't be learned: {error})"
        try:
            self.store.log(step.action, **fields)
        except OSError as error:
            _log.warning("the log of %s could not be written (%s)", self.folder, error)
        return step_line(step, extra)

    def _readme(self, point: str, version_id: str) -> str:
        """Write the README of a manual job's folder, with the commands that train and serve it, and return its line."""
        found = Registry.load(self.store.models_dir, point).version(version_id)
        if found.job is None:
            return ""
        job = Job.from_folder(found.job)
        try:
            (job.folder / JOB_README).write_text(job_readme(self.folder, point, job), encoding="utf-8")
        except OSError as error:
            return f"{point}  {version_id}'s README couldn't be written ({error})"
        return f"{point}  {version_id} waits to be trained by hand, as {job.folder / JOB_README} says"

    def _reuse_or_stop(self, serving: ServingManager) -> list[str]:
        """At the first tick, stop each server left running from before that serves a version that isn't live."""
        lines: list[str] = []
        for point in self._served_points():
            live = read_serving(self.store.models_dir, point)
            version = None if live is None else live.version
            for record in serving.servers(self.store.models_dir, point):
                if record.version == version:
                    lines.append(f"{point}  reuses the server of {version} left running from before")
                elif record.retire_at is None:
                    serving.stop_servers(self.store.models_dir, point, record.version)
                    lines.append(
                        f"{point}  stopped a server of {record.version} left running from before, since "
                        f"{version or 'no version'} is live"
                    )
        return lines

    def _keep_serving(self, serving: ServingManager) -> list[str]:
        """Start the server of each live version that isn't running, up to ``MAX_SERVE_FAILURES`` times."""
        lines: list[str] = []
        for point in self._served_points():
            live = read_serving(self.store.models_dir, point)
            if live is None or live.version is None or live.fingerprint is None:
                continue
            if any(record.version == live.version for record in serving.servers(self.store.models_dir, point)):
                continue
            version = Registry.load(self.store.models_dir, point).version(live.version)
            if version.serve_failures >= MAX_SERVE_FAILURES:
                if (point, live.version) not in self._gave_up:
                    self._gave_up.add((point, live.version))
                    lines.append(
                        f"{point}  doesn't start the server of {live.version} again, since it failed "
                        f"{version.serve_failures} times (roll it back, or fix the machine that serves)"
                    )
                continue
            try:
                started = serving.serve(self.store.models_dir, point, live.version, live.fingerprint)
                lines.append(f"{point}  the server of {live.version} is up again at {started.url}")
            except ServingError as error:
                with Registry.edit(self.store.models_dir, point) as registry:
                    failed = registry.record_serve_failure(live.version, str(error))
                lines.append(
                    f"{point}  the server of {live.version} didn't start again (try {failed.serve_failures}, {error})"
                )
        return lines

    def _served_points(self) -> list[str]:
        """Return the decision points that have a serving file, whatever the gates file says now."""
        models_dir = self.store.models_dir
        if not models_dir.is_dir():
            return []
        suffix = serving_path(models_dir, "x").name.removeprefix("x")
        return sorted(path.name.removesuffix(suffix) for path in models_dir.glob(f"*{suffix}"))


def job_readme(folder: Path, point: str, job: Job) -> str:
    """Return the README of a manual job's folder, with the commands that train its version and serve it.

    Only the machine that trains and HMF's folder there are left as placeholders, since JIT can't
    know them. The ``jit serve`` line names the job's decision point and version, and leaves only
    the server's address to change, when its port isn't the first of ``DEFAULT_PORTS``.

    Args:
        folder: The JIT folder.
        point: The job's decision point.
        job: The job.

    Returns:
        The README's text.
    """
    port = DEFAULT_PORTS[0]
    base = job.base_folder()
    serve = shlex.join(serve_command(base or "BASE", job.adapter, port, cuda_graphs=False))
    if base is None:
        serve = serve.replace("BASE", "<the base model's folder>", 1)
    values = {
        "point": point,
        "version": job.version_id,
        "folder": shlex.quote(str(folder)),
        "location": job.location,
        "job": str(job.folder),
        "calibration": CALIBRATION_FILE,
        "serve": serve,
        "port": str(port),
    }
    return Template(template(JOB_README_TEMPLATE)).substitute(values)


def save_caps(
    models_dir: Path, data_dir: Path, point: DecisionPoint, gate: Gate, version: str, excluded: frozenset[str]
) -> FireCaps:
    """Learn a submitted version's caps from the rows it trains on, and write them beside it and in its job's folder.

    Args:
        models_dir: The models folder.
        data_dir: The data folder.
        point: The gate's decision point, with its current question.
        gate: The gate, as its gates file gives it.
        version: The submitted version's id.
        excluded: The sessions whose rows are left out.

    Returns:
        The caps (see ``gates.caps.learned_caps``).
    """
    rows = read_rows(data_dir, point.name, point.question.fingerprint, excluded)
    found = Registry.load(models_dir, point.name).version(version)
    caps = replace(learned_caps(gate, rows), trained_at=found.created_at)
    write_caps(caps_path(models_dir, point.name, version), caps)
    if found.job is not None and Path(found.job).is_dir():
        write_caps(Path(found.job) / CAPS_FILE, caps)
    return caps


def current_fingerprint(folder: Path, newest: int = NEWEST_ROWS) -> str | None:
    """Return the fingerprint of a function's current question, the one most of its newest rows have.

    A function's rows go to one file per fingerprint, and an edit of its question starts a new file.
    The newest ``newest`` rows across its files, by when they were recorded, decide, so that one
    stray writer, such as an old copy of the program, can't flip the question back, and an edit takes
    over once about half of them are the new question's. A tie goes to the fingerprint of the newest
    row.

    Args:
        folder: The decision point's data folder, ``state/data/<point>/``.
        newest: How many of the newest rows decide.

    Returns:
        The fingerprint, or ``None`` for a folder with no rows.
    """
    rows: list[tuple[str, str]] = []
    for path in folder.glob("*.jsonl"):
        for line in _last_lines(path, newest):
            try:
                found = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(found, dict) and isinstance(cast("dict[str, Any]", found).get("recorded_at"), str):
                rows.append((cast("dict[str, Any]", found)["recorded_at"], path.stem))
    if not rows:
        return None
    rows.sort(reverse=True)
    counts = Counter(fingerprint for _, fingerprint in rows[:newest])
    most = max(counts.values())
    return next(fingerprint for _, fingerprint in rows if counts[fingerprint] == most)


def stored_question(path: Path) -> DecisionQuestion | None:
    """Rebuild a question from the question file beside its rows, or return ``None`` when it can't be.

    The rebuilt question must have the file's fingerprint, which covers everything the decision
    model is asked, so that a compile trains on the very question the function asks.

    Args:
        path: The question file, ``<fingerprint>.question.json``.

    Returns:
        The question, or ``None`` when the file can't be read, isn't a question of fixed options, or
        doesn't rebuild to its fingerprint.
    """
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict) or "options" not in stored:
        return None
    found = cast("dict[str, Any]", stored)
    try:
        names = tuple(str(name) for name in found["options"])
        kind = found.get("kind")
        if kind == "noul":
            base = question_for(bool)
        else:
            base = DecisionQuestion(kind, names, names, str(found.get("text", "")))  # pyright: ignore[reportArgumentType]
        question = replace(
            base,
            text=str(found.get("text", base.text)),
            template=str(found.get("template", "")),
            descriptions=tuple(found.get("descriptions") or ()),
        )
    except (KeyError, TypeError, ValueError):
        return None
    return question if question.fingerprint == path.name.removesuffix(".question.json") else None


def _last_lines(path: Path, count: int) -> list[str]:
    """Return the last ``count`` whole lines of a file, read from its end, without reading all of it."""
    lines: list[bytes] = []
    try:
        with path.open("rb") as file:
            file.seek(0, 2)
            end = file.tell()
            position, rest = end, b""
            while position > 0 and len(lines) <= count:
                size = min(65536, position)
                position -= size
                file.seek(position)
                chunk = file.read(size) + rest
                parts = chunk.split(b"\n")
                rest = parts[0]
                lines = parts[1:] + lines
            if position == 0 and rest:
                lines = [rest, *lines]
    except OSError:
        return []
    return [line.decode("utf-8", "replace") for line in lines if line.strip()][-count:]


def _interval(folder: Path) -> float:
    """Return the folder's ``runner.interval``, or the default when ``config.yaml`` can't be read."""
    try:
        return load_config(folder).runner.interval
    except ConfigError:
        return RunnerSettings().interval


def _without_empty(done: Tick) -> Tick:
    """Return a tick without the empty lines of reports given before."""
    done.lines = [line for line in done.lines if line]
    return done


@contextmanager
def _stopped_by_sigterm() -> Iterator[None]:
    """Turn SIGTERM into a KeyboardInterrupt while the runner runs, in the main thread only."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _interrupt(signum: int, frame: object) -> None:
    """Raise a KeyboardInterrupt, so that SIGTERM stops the runner as Ctrl-C does."""
    raise KeyboardInterrupt


def main(argv: Sequence[str] | None = None, runner: Callable[..., Runner] = Runner) -> int:
    """Run ``jit run``, which starts the runner of a JIT folder.

    Args:
        argv: The command's arguments, or ``None`` for the process's.
        runner: Makes the runner, for tests.

    Returns:
        The exit status, which is 1 when another runner holds the folder, with why on stderr.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="jit run", description="Run the runner of a JIT folder.")
    parser.add_argument("folder", type=Path, help="the JIT folder, such as my_project/jit")
    parser.add_argument("--once", action="store_true", help="run one tick and stop")
    parser.add_argument("--keep-serving", action="store_true", help="leave the servers running when stopped")
    arguments = parser.parse_args(argv)
    found = runner(arguments.folder, keep_serving=arguments.keep_serving)
    try:
        found.run_forever(ticks=1 if arguments.once else None)
    except StoreError as error:
        print(f"jit run: {error}", file=sys.stderr)
        return 1
    return 0
