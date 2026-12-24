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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .jobs import CompileRequest, Job, JobStatus, Trainer

QUEUED_FILE: str
"""The file that marks a job as waiting for a slot, in its folder."""
STARTED_FILE: str
"""The file that says when a job started and which process runs it."""
EXIT_FILE: str
"""The file that holds a job's exit code once it has ended."""
LOG_FILE: str
"""The file that holds the output of a job's commands."""
WRAPPER_FILE: str
"""The script that runs a job's commands and records how they ended."""
LOG_TAIL: int
"""The lines at the end of a failed job's log that its explanation shows."""
LINUX_SETUP: str
"""How to set up HMF on Linux, which a trainer that finds no HMF environment shows."""
MAC_SETUP: str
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

    jobs_dir: Path
    hmf_dir: Path
    env: Path | None
    environment: dict[str, str]
    prefix: list[str]
    max_jobs: int
    models_root: str | None

    def __init__(
        self,
        jobs_dir: str | Path,
        hmf_dir: str | Path,
        env: str | Path | None = None,
        environment: Mapping[str, str | int | float] | None = None,
        prefix: Sequence[str] | str = (),
        max_jobs: int = 1,
        models_root: str | Path | None = None,
    ) -> None: ...
    def check(self) -> None:
        """Check that jobs can run here, which needs a supported system, HMF's folder, and ``hmf`` in the environment.

        Raises:
            TrainerError: Something is missing, with the instructions to set it up on this system.
        """
        ...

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
        ...

    def status(self, job: Job) -> JobStatus:
        """Return where a job is, after starting waiting jobs here in any slots that have freed.

        Args:
            job: The job, as ``submit`` returned it.

        Returns:
            The job's status.
        """
        ...

    def run_of(self, job: Job) -> JobRun:
        """Return where a job is, and for a failed job, why it failed, with the end of its log.

        Args:
            job: The job, as ``submit`` returned it.

        Returns:
            The job's status, with the reason a failed job failed and the end of its log.
        """
        ...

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
    ...

BACKEND_KINDS: tuple[str, ...]
"""The kinds of backend a backend file may name."""
START_GRACE_SECONDS: float
"""How long a claimed job may take to record its process before it counts as never started."""
