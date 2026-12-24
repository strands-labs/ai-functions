"""Trainers that run compile jobs on the machine the AI functions run on, or that a backend file chooses.

A trainer says where a compile trains, apart from the recipe, which says how. ``LocalTrainer`` runs
each job on the machine the AI functions run on, whatever it is (a Mac with Apple silicon, or a
Linux machine with GPUs), in an HMF environment that is already set up there. ``submit`` writes the
job folder and starts it in the background, detached from the program that uses the AI functions,
so that it keeps training if that program stops. ``status`` follows the job to its end, through the
files its wrapper writes in the folder, and starts waiting jobs when a slot frees, since a machine
may train only so many at once. ``load_trainer`` makes a trainer from a backend file, which says
where a program's decision models train and are served (see
``ai_functions.experimental.jit.decision.serving.load_serving``), so that where they train is a setting rather than
code.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .jobs import CompileRequest, Job, JobStatus, ManualTrainer, Trainer, write_job

QUEUED_FILE = "run.queued"
"""The file that marks a job as waiting for a slot, in its folder."""

STARTED_FILE = "run.started"
"""The file that says when a job started and which process runs it."""

EXIT_FILE = "run.exit"
"""The file that holds a job's exit code once it has ended."""

LOG_FILE = "commands.log"
"""The file that holds the output of a job's commands."""

WRAPPER_FILE = "run.sh"
"""The script that runs a job's commands and records how they ended."""

LOG_TAIL = 20
"""The lines at the end of a failed job's log that its explanation shows."""

LINUX_SETUP = """HMF is set up on Linux, with CUDA GPUs, as its README describes:

    git clone https://github.com/awslabs/hybrid-model-factory.git
    cd hybrid-model-factory/training
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e .

Then give the trainer env: <that folder>/training/.venv and hmf_dir: <that folder>/training."""
"""How to set up HMF on Linux, which a trainer that finds no HMF environment shows."""

MAC_SETUP = """HMF trains decision models on a Mac with Apple silicon from its hmf-mac branch, as Part 3 of
its decision model guide describes:

    git clone https://github.com/awslabs/hybrid-model-factory.git
    cd hybrid-model-factory
    git checkout hmf-mac
    cd training
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[mac]"

Then give the trainer env: <that folder>/training/.venv and hmf_dir: <that folder>/training. On a
Mac, decision models train with MLX (decision_backend: mlx in the recipe's train section) unless
their attention is bidirectional, which needs decision_backend: torch."""
"""How to set up HMF on a Mac with Apple silicon, which a trainer that finds no HMF environment shows."""


class BackendError(ValueError):
    """A backend file, or a trainer's or serving manager's settings, cannot be used."""


class TrainerError(RuntimeError):
    """A trainer cannot run jobs, because its environment is missing or a command it runs fails."""


@dataclass(frozen=True)
class JobRun:
    """How a job's run went, as the files in its folder tell.

    Args:
        status: Where the job is.
        reason: Why it failed, or ``None``.
        log_tail: The last lines of its log, for a failed job.
    """

    status: JobStatus
    reason: str | None = None
    log_tail: str | None = None


class LocalTrainer:
    """A trainer that runs jobs on the machine the AI functions run on, in an HMF environment set up there.

    Args:
        jobs_dir: The folder to write and run job folders in.
        hmf_dir: HMF's ``training/`` folder, which jobs run from.
        env: The HMF environment's folder (a virtual environment, or a conda environment), whose
            ``bin`` comes first on the jobs' ``PATH``, or ``None`` to use the ``hmf`` already there.
        environment: More environment variables for the jobs, such as ``PYTHONPATH`` or ``HF_HOME``.
            Numbers are written as they read (``0.5``), and other values must be text.
        prefix: A command that each job runs under, such as ``nice`` or ``taskset``, as a list of
            its words or as one string, which is split as a shell splits it.
        max_jobs: The most jobs that run at once, while the others wait and start in the order they
            were submitted.
        models_root: Where base models from the Hub are kept, by default ``models`` next to
            ``jobs_dir``.

    Raises:
        BackendError: ``max_jobs`` is not an integer of at least 1, or ``environment`` or ``prefix``
            is not valid.
    """

    def __init__(
        self,
        jobs_dir: str | Path,
        hmf_dir: str | Path,
        env: str | Path | None = None,
        environment: Mapping[str, str | int | float] | None = None,
        prefix: Sequence[str] | str = (),
        max_jobs: int = 1,
        models_root: str | Path | None = None,
    ) -> None:
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs < 1:
            raise BackendError(f"max_jobs must be an integer of at least 1, got {max_jobs!r}")
        self.jobs_dir = Path(jobs_dir).expanduser().resolve()
        self.hmf_dir = Path(hmf_dir).expanduser().resolve()
        self.env = None if env is None else Path(env).expanduser().resolve()
        self.environment = _environment_settings(environment)
        self.prefix = _prefix_words(prefix)
        self.max_jobs = max_jobs
        self.models_root = None if models_root is None else str(Path(models_root).expanduser().resolve())
        self._checked = False
        self._processes: dict[Path, subprocess.Popen[bytes]] = {}

    def check(self) -> None:
        """Check that jobs can run here, which needs a supported system, HMF's folder, and ``hmf`` in the environment.

        Raises:
            TrainerError: Something is missing, with the instructions to set it up on this system.
        """
        _check_local(self.hmf_dir, self.env, self.environment)
        self._checked = True

    def submit(self, request: CompileRequest) -> Job:
        """Write the compile's job folder, and start it if a slot is free, or queue it.

        Args:
            request: The compile to train, as the compile planner asked for it.

        Returns:
            The job.

        Raises:
            TrainerError: This machine has not been checked yet, and the check fails (see ``check``).
            FileExistsError: The job folder exists already, since a version is trained only once.
            ValueError: The request does not make a valid job (see
                ``ai_functions.experimental.jit.decision.jobs.write_job``).
        """
        if not self._checked:
            self.check()
        job = write_job(request, self.jobs_dir, models_root=self.models_root)
        (job.folder / QUEUED_FILE).write_text(datetime.now(UTC).isoformat() + "\n", encoding="utf-8")
        self._start_waiting()
        return job

    def status(self, job: Job) -> JobStatus:
        """Return where a job is, after starting waiting jobs here in any slots that have freed.

        Args:
            job: The job, as ``submit`` returned it.

        Returns:
            The job's status.
        """
        return self.run_of(job).status

    def run_of(self, job: Job) -> JobRun:
        """Return where a job is, and for a failed job, why it failed, with the end of its log.

        Args:
            job: The job, as ``submit`` returned it.

        Returns:
            The job's status, with the reason a failed job failed and the end of its log.
        """
        self._start_waiting()
        return self._run_of(job.folder)

    def _run_of(self, folder: Path) -> JobRun:
        exit_file = folder / EXIT_FILE
        if exit_file.exists():
            text = exit_file.read_text(encoding="utf-8").strip()
            code = int(text) if text.lstrip("-").isdigit() else None
            if code == 0:
                if Job.from_folder(folder).has_reports():
                    return JobRun(JobStatus.DONE)
                return self._failed(folder, "it ended without the reports the acceptance check reads")
            if code is None:
                return self._failed(folder, "its process could not be started")
            return self._failed(folder, f"its commands exited with status {text}")
        started = folder / STARTED_FILE
        if started.exists():
            record = _read_json(started)
            if "pid" not in record:
                # The job was claimed, but its process is not recorded yet, so the wait is timed from
                # the claim, or from the file itself when the claim cannot be read.
                claimed_at = record.get("claimed_at")
                if isinstance(claimed_at, str):
                    waited = _seconds_since(claimed_at)
                else:
                    waited = datetime.now(UTC).timestamp() - started.stat().st_mtime
                if waited < START_GRACE_SECONDS:
                    return JobRun(JobStatus.RUNNING)
                return self._failed(folder, "it was claimed, but its process never started")
            if self._alive(folder, record["pid"], record.get("process_started")):
                return JobRun(JobStatus.RUNNING)
            return self._failed(
                folder, "its process ended without recording how (it was killed, or the machine restarted)"
            )
        if (folder / QUEUED_FILE).exists():
            return JobRun(JobStatus.WAITING)
        return JobRun(JobStatus.WAITING, "it was not submitted to this trainer")

    def _failed(self, folder: Path, reason: str) -> JobRun:
        log = folder / LOG_FILE
        tail = (
            "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_TAIL:])
            if log.exists()
            else None
        )
        return JobRun(JobStatus.FAILED, reason, tail)

    def _alive(self, folder: Path, pid: int, process_started: str | None) -> bool:
        """Return whether a job's process runs, as this trainer's child, or as a process with its pid and start time.

        A job's start time, recorded when the job started, tells its process from another one that
        took the same pid after a restart of the machine.
        """
        process = self._processes.get(folder)
        if process is not None:
            return process.poll() is None
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        now = _process_started(pid)
        return process_started is None or now is None or now == process_started

    def _start_waiting(self) -> None:
        """Start queued jobs, oldest first, while fewer than ``max_jobs`` run."""
        if not self.jobs_dir.is_dir():
            return
        folders = [path for path in self.jobs_dir.iterdir() if (path / QUEUED_FILE).exists()]
        running = sum(1 for folder in folders if self._run_of(folder).status is JobStatus.RUNNING)
        waiting = sorted(
            (folder for folder in folders if not (folder / STARTED_FILE).exists()),
            key=lambda folder: (folder / QUEUED_FILE).read_text(encoding="utf-8"),
        )
        for folder in waiting[: max(0, self.max_jobs - running)]:
            self._start(folder)

    def _start(self, folder: Path) -> None:
        """Start a job's commands in the background, detached, through a wrapper that records how they end.

        Each job is claimed first, by creating its ``run.started`` file only if it does not exist,
        so that two trainers sharing a folder, or a trainer that stopped between claiming and
        starting, never start one job twice. A job whose process cannot be started fails, with the
        reason in its log, instead of stopping the trainer.
        """
        claimed = {"claimed_at": datetime.now(UTC).isoformat()}
        if not _claim(folder / STARTED_FILE, json.dumps(claimed)):
            return
        command = " ".join(shlex.quote(word) for word in [*self.prefix, "bash", str(folder / "commands.sh")])
        exit_file = folder / EXIT_FILE
        wrapper = "\n".join(
            [
                "#!/usr/bin/env bash",
                "# Runs this job's commands, and records their exit code, atomically, when they end.",
                f"cd {shlex.quote(str(self.hmf_dir))}",
                f"{command} > {shlex.quote(str(folder / LOG_FILE))} 2>&1",
                "code=$?",
                f'echo "$code" > {shlex.quote(str(exit_file))}.tmp && mv {shlex.quote(str(exit_file))}.tmp '
                f"{shlex.quote(str(exit_file))}",
                "",
            ]
        )
        (folder / WRAPPER_FILE).write_text(wrapper, encoding="utf-8")
        try:
            process = subprocess.Popen(
                ["bash", str(folder / WRAPPER_FILE)],
                cwd=self.hmf_dir,
                env=self._environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except (OSError, ValueError, TypeError) as error:
            (folder / LOG_FILE).write_text(f"the job's process could not be started ({error})\n", encoding="utf-8")
            _write_atomically(folder / EXIT_FILE, "start failed\n")
            return
        self._processes[folder] = process
        started = {
            **claimed,
            "pid": process.pid,
            "process_started": _process_started(process.pid),
            "started_at": datetime.now(UTC).isoformat(),
            "command": command,
        }
        _write_atomically(folder / STARTED_FILE, json.dumps(started, indent=2) + "\n")

    def _environment(self) -> dict[str, str]:
        return _local_environment(self.env, self.environment)


def load_trainer(path: str | Path) -> Trainer:
    """Make a trainer from a backend file, whose ``kind`` (``manual``, ``local``, or ``ssh``) says which.

    A ``manual`` trainer takes ``jobs_dir`` and ``location_root``, and a ``local`` one takes
    ``jobs_dir``, ``hmf_dir``, ``env``, ``environment``, ``prefix``, ``max_jobs``, and ``models_root``
    (see ``LocalTrainer``). An ``ssh`` trainer takes the settings of
    ``ai_functions.experimental.jit.decision.ssh_trainer.SSHTrainer``, whose paths on the other machine are kept as
    written, apart from ``jobs_dir`` and ``identity_file``, which are on this one. Paths on this
    machine may start with ``~``, and a relative one is taken from the backend file's own folder, so
    that the file can be moved with the folders it names. ``location_root``, a path on another
    machine, is kept as it is. The file's ``serving`` section, which says how versions are served,
    is read by ``ai_functions.experimental.jit.decision.serving.load_serving`` instead.

    Args:
        path: The backend file, in YAML.

    Returns:
        The trainer.

    Raises:
        BackendError: The file cannot be read, or its kind or settings are not valid.
    """
    from .ssh_trainer import SSHTrainer

    kind, settings, _ = _read_backend(path)
    kinds: dict[str, Any] = {"manual": ManualTrainer, "local": LocalTrainer, "ssh": SSHTrainer}
    try:
        return kinds[kind](**settings)
    except TypeError as error:
        raise BackendError(f"{path} has bad settings ({error})") from error


BACKEND_KINDS = ("local", "manual", "ssh")
"""The kinds of backend a backend file may name."""


def _read_backend(path: str | Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Read a backend file's kind, its settings with paths on this machine resolved, and its ``serving`` section."""
    try:
        settings = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise BackendError(f"{path} cannot be read ({error})") from error
    if not isinstance(settings, dict):
        raise BackendError(f"{path} must hold a mapping of a backend's settings")
    settings = dict(settings)
    kind = settings.pop("kind", None)
    if kind not in BACKEND_KINDS:
        raise BackendError(f"kind in {path} must be one of {list(BACKEND_KINDS)}, got {kind!r}")
    serving = settings.pop("serving", None) or {}
    if not isinstance(serving, dict):
        raise BackendError(f"serving in {path} must be a mapping of serving settings, got {serving!r}")
    here = Path(path).expanduser().resolve().parent
    local_paths = ("jobs_dir", "identity_file") if kind == "ssh" else ("jobs_dir", "hmf_dir", "env", "models_root")
    for name in local_paths:
        if isinstance(settings.get(name), str):
            settings[name] = here / Path(settings[name]).expanduser()
    return kind, settings, dict(serving)


def _check_local(hmf_dir: Path, env: Path | None, environment: Mapping[str, str]) -> None:
    """Check that HMF can run here, which needs a supported system, HMF's folder, and ``hmf`` in the environment."""
    system = platform.system()
    if system not in ("Linux", "Darwin"):
        raise TrainerError(f"HMF trains decision models on Linux and macOS only, not on {system}")
    setup = MAC_SETUP if system == "Darwin" else LINUX_SETUP
    if not (hmf_dir / "scripts").is_dir() or not (hmf_dir / "src" / "hmf").is_dir():
        raise TrainerError(f"{hmf_dir} is not HMF's training/ folder (it has no scripts/ and src/hmf/)\n\n{setup}")
    if env is not None and not (env / "bin" / "python").exists():
        raise TrainerError(f"{env} is not a Python environment (it has no bin/python)\n\n{setup}")
    if env is not None:
        found = shutil.which("hmf", path=str(env / "bin"))
    else:
        found = shutil.which("hmf", path=_local_environment(env, environment)["PATH"])
    if found is None:
        where = f"in {env / 'bin'}" if env is not None else "on PATH"
        raise TrainerError(f"there is no hmf {where}, so HMF is not installed there\n\n{setup}")


def _local_environment(env: Path | None, environment: Mapping[str, str]) -> dict[str, str]:
    """Return the environment of a command run in an HMF environment on this machine, with its extra variables."""
    variables = {**os.environ, **environment}
    if env is not None:
        variables["PATH"] = f"{env / 'bin'}{os.pathsep}{variables.get('PATH', '')}"
        variables["VIRTUAL_ENV"] = str(env)
    return variables


_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

START_GRACE_SECONDS = 30.0
"""How long a claimed job may take to record its process before it counts as never started."""


def _environment_settings(environment: Mapping[str, Any] | None) -> dict[str, str]:
    """Return the jobs' extra environment variables as text, refusing values that are not text or numbers."""
    if environment is None:
        return {}
    if not isinstance(environment, Mapping):
        raise BackendError(f"environment must be a mapping of names to values, got {environment!r}")
    settings = {}
    for name, value in environment.items():
        if not isinstance(name, str) or not _VARIABLE_NAME.fullmatch(name):
            raise BackendError(
                f"environment names must be letters, digits, and _, not starting with a digit, got {name!r}"
            )
        if isinstance(value, bool) or not isinstance(value, str | int | float):
            raise BackendError(f"environment[{name!r}] must be text or a number, got {value!r}")
        settings[name] = str(value)
    return settings


def _listed(items: Sequence[str]) -> str:
    """Join items as a list in a sentence, separated by commas, with "and" before the last one."""
    if len(items) < 3:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _prefix_words(prefix: Sequence[str] | str) -> list[str]:
    """Return a prefix's words, from a string split as a shell splits it, or from a list of strings."""
    if isinstance(prefix, str):
        return shlex.split(prefix)
    if not isinstance(prefix, Sequence) or not all(isinstance(word, str) for word in prefix):
        raise BackendError(f"prefix must be a command as one string or a list of strings, got {prefix!r}")
    return list(prefix)


def _process_started(pid: int) -> str | None:
    """Return when a process started, as ``ps`` tells it, or ``None`` when it cannot tell."""
    try:
        result = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    started = result.stdout.strip()
    return started or None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _seconds_since(moment: str) -> float:
    try:
        return (datetime.now(UTC) - datetime.fromisoformat(moment)).total_seconds()
    except ValueError:
        return float("inf")


def _write_atomically(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _claim(path: Path, text: str) -> bool:
    """Create ``path`` holding ``text`` only if it does not exist, and say whether this call created it.

    ``text`` is written whole to a draft file and linked into place, which fails when ``path``
    exists, so that the claim is exclusive and never seen half-written. On a file system without
    hard links (exFAT, some network mounts), it is created exclusively instead, and is empty for a
    moment, which a reader takes for a claim being made (see ``START_GRACE_SECONDS``).
    """
    draft = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    draft.write_text(text, encoding="utf-8")
    try:
        os.link(draft, path)
        return True
    except FileExistsError:
        return False
    except OSError:
        pass
    finally:
        draft.unlink()
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(text)
    return True
