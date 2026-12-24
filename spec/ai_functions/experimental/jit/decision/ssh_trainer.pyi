"""A trainer that runs compile jobs on another machine over SSH, such as a GPU machine, while the AI functions run here.

``SSHTrainer`` writes each job folder here, copies it to the machine with ``rsync``, and starts it
there, detached, so that it keeps training if the program that uses the AI functions or the
connection stops. Each job either runs in a container of its own from an HMF image (``image``),
which installs HMF from the machine's HMF folder first, or directly on the machine, in an HMF
environment set up there. The machine is reached the way ``ssh`` reaches it, by an alias of
``~/.ssh/config`` or ``user@host``, with an optional port, key, and options, which ``rsync`` uses
too.

Scheduling runs on the machine, in one small Python program (``NODE_PROGRAM``) that each status
check sends over SSH. The program reads every job's files there (its claim, its process and that
process's start time, and its exit code), starts waiting jobs on free GPUs, oldest first, and
replies with where each job is, so that a status check is one round trip. A job is claimed there
exactly as on this machine (see ``ai_functions.experimental.jit.decision.trainers``), and is given its GPUs when it
starts. When a job has ended, its reports and log are copied back here, where the acceptance check
reads them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from .jobs import CompileRequest, Job, JobStatus
from .trainers import JobRun

SSH_TIMEOUT: float
"""The longest wait for one SSH call, in seconds."""
CLEANED_FILE: str
"""The file that marks a dead job's container as removed, so that it is removed once."""
DEFAULT_INSTALL: str
"""The command a job's container runs in HMF's training/ folder to install HMF by default, as HMF's README does."""
INSTALL_LOCK: str
"""The lock, in HMF's training/ folder on the machine, under which a job's container installs HMF."""
NODE_PROGRAM: str
"""The program each status check sends over SSH (see ``_ssh_node.py``), read from its file next to this one."""

class SSHTrainer:
    """A trainer that runs jobs on another machine, reached over SSH.

    Args:
        jobs_dir: The folder here to write job folders in, and to copy their reports back to.
        host: The machine, as ``ssh`` takes it, which is an alias of ``~/.ssh/config``,
            ``user@host``, or a host name.
        remote_root: The folder on the machine to run job folders in, with Hub base models kept in
            ``models`` next to it, unless ``models_root`` says otherwise.
        hmf_dir: HMF's ``training/`` folder on the machine (or the repository folder that holds it).
        image: An HMF image on the machine to run each job in, in a container of its own, which
            installs HMF from ``hmf_dir`` first (``install``), runs as root, and hands the files it
            writes back to the machine's user when it ends, or ``None`` to run jobs directly on the
            machine, in an HMF environment set up there (``env``).
        install: With an ``image``, the command run in ``hmf_dir`` that installs HMF and its
            dependencies in each container, by default HMF's own ``pip install --quiet -e .``, or
            ``None`` for an image that has HMF already.
        env: With no ``image``, the HMF environment's folder on the machine, or ``None`` for the
            ``hmf`` on its ``PATH``.
        environment: More environment variables for the jobs, with numbers written as they read.
        prefix: A command each job's commands run under, as one string or a list of words.
        gpus_per_job: The GPUs each job trains on.
        gpus_total: The machine's GPUs, or ``None`` to count them with ``nvidia-smi``.
        max_jobs: The most jobs that run at once, at most as many as the GPUs allow.
        mounts: More folders of the machine to mount in each job's container, besides the ones it
            needs, which are ``remote_root``, ``hmf_dir``, ``models_root``, the job's base model
            (read-only), and the machine's Hugging Face folder, with its login and download cache.
        models_root: Where base models from the Hub are kept on the machine.
        port: The machine's SSH port, or ``None`` for ``ssh``'s.
        identity_file: The SSH key to use, or ``None`` for ``ssh``'s.
        ssh_options: More options for ``ssh`` (and ``rsync``'s ``ssh``), such as ``["-o",
            "ProxyCommand=..."]``.

    Raises:
        BackendError: A setting is not valid, such as a ``host`` that is not an SSH destination, a
            ``remote_root`` or ``hmf_dir`` that is not an absolute path, or a count of GPUs or jobs
            below 1.
    """

    jobs_dir: Path
    host: str
    remote_root: str
    hmf_dir: str
    image: str | None
    install: str | None
    env: str | None
    environment: dict[str, str]
    prefix: list[str]
    gpus_per_job: int
    gpus_total: int | None
    max_jobs: int
    mounts: list[str]
    models_root: str
    port: int | None
    identity_file: str | None
    ssh_options: list[str]

    def __init__(
        self,
        jobs_dir: str | Path,
        host: str,
        remote_root: str,
        hmf_dir: str,
        image: str | None = None,
        install: str | None = DEFAULT_INSTALL,
        env: str | None = None,
        environment: Mapping[str, str | int | float] | None = None,
        prefix: Sequence[str] | str = (),
        gpus_per_job: int = 1,
        gpus_total: int | None = None,
        max_jobs: int = 8,
        mounts: Sequence[str] = (),
        models_root: str | None = None,
        port: int | None = None,
        identity_file: str | Path | None = None,
        ssh_options: Sequence[str] = (),
    ) -> None: ...
    def ssh_command(self) -> list[str]:
        """Return the ``ssh`` command that reaches the machine, without the command to run there.

        With ``ClearAllForwardings``, the command opens none of the port forwards that
        ``~/.ssh/config`` may set for the host, which a command never needs, and which would
        otherwise take their ports here for as long as each command runs.

        Returns:
            The command's words, to which the caller adds the host and the command to run there.
        """
        ...

    def check(self) -> None:
        """Check that the machine can be reached and has what jobs need.

        Raises:
            TrainerError: The machine cannot be reached over SSH, or something is missing, which the
                error names.
        """
        ...

    def submit(self, request: CompileRequest) -> Job:
        """Write the compile's job folder, copy it to the machine, and start it if a slot is free, or queue it.

        Once the folder is written here, the job counts as submitted, since a job written here but
        unknown to its registry would block that version id. If the machine cannot be reached to
        copy or start the job, a warning says so, and the job is copied again when it is next
        checked (``run_of``). The job may also have reached the machine before the connection
        failed, in which case a later status check starts it there, and ``run_of`` follows it.

        Args:
            request: The compile to train, as the compile planner asked for it.

        Returns:
            The job, written here, and sent to the machine unless a warning says otherwise.

        Raises:
            TrainerError: The machine has not been checked yet, and the check fails (see ``check``).
            FileExistsError: The job folder exists already, since a version is trained only once.
            ValueError: The request does not make a valid job (see
                ``ai_functions.experimental.jit.decision.jobs.write_job``).
        """
        ...

    def status(self, job: Job) -> JobStatus:
        """Return where a job is, after starting waiting jobs on the machine in any slots that have freed.

        Args:
            job: The job, as ``submit`` returned it.

        Returns:
            The job's status.

        Raises:
            TrainerError: The machine cannot be reached over SSH, its reply cannot be read, or the
                reports of a job that ended cannot be copied back.
        """
        ...

    def run_of(self, job: Job) -> JobRun:
        """Return how a job's run went, with its reports and log copied back here once it has ended.

        A job that is queued here, has no exit code here, and is unknown to the machine is sent
        again with a warning. Either it never reached the machine (``submit``), or its folder there
        was removed before its reports came back (after the machine is rebuilt, say), in which case
        the job trains again.

        Args:
            job: The job, as ``submit`` returned it.

        Returns:
            The job's status, with the reason a failed job failed and the end of its log.

        Raises:
            TrainerError: The machine cannot be reached over SSH, its reply cannot be read, or the
                reports of a job that ended cannot be copied back.
        """
        ...
