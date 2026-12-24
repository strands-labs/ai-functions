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

import json
import logging
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .jobs import JOB_DEVICES_VARIABLE, CompileRequest, Job, JobStatus, write_job
from .trainers import (
    EXIT_FILE,
    LOG_FILE,
    LOG_TAIL,
    QUEUED_FILE,
    START_GRACE_SECONDS,
    STARTED_FILE,
    WRAPPER_FILE,
    BackendError,
    JobRun,
    TrainerError,
    _environment_settings,
    _listed,
    _prefix_words,
)

logger = logging.getLogger(__name__)

SSH_TIMEOUT = 120.0
"""The longest wait for one SSH call, in seconds."""

CLEANED_FILE = "run.cleaned"
"""The file that marks a dead job's container as removed, so that it is removed once."""

DEFAULT_INSTALL = "pip install --quiet -e ."
"""The command a job's container runs in HMF's training/ folder to install HMF by default, as HMF's README does."""

INSTALL_LOCK = ".hmf-install.lock"
"""The lock, in HMF's training/ folder on the machine, under which a job's container installs HMF."""

NODE_PROGRAM = (Path(__file__).parent / "_ssh_node.py").read_text(encoding="utf-8")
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
    ) -> None:
        if not isinstance(host, str) or not host or host.startswith("-") or any(c.isspace() for c in host):
            raise BackendError(f"host must be an SSH destination, such as my_node or user@203.0.113.7, got {host!r}")
        for name, value in (("remote_root", remote_root), ("hmf_dir", hmf_dir)):
            if not isinstance(value, str) or not value.startswith("/"):
                raise BackendError(f"{name} must be an absolute path on the machine, got {value!r}")
        for name, value in (("gpus_per_job", gpus_per_job), ("max_jobs", max_jobs)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise BackendError(f"{name} must be an integer of at least 1, got {value!r}")
        if gpus_total is not None and (
            isinstance(gpus_total, bool) or not isinstance(gpus_total, int) or gpus_total < 1
        ):
            raise BackendError(f"gpus_total must be an integer of at least 1, or None, got {gpus_total!r}")
        if port is not None and (isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536):
            raise BackendError(f"port must be a port number, got {port!r}")
        if install is not None and (not isinstance(install, str) or not install.strip()):
            raise BackendError(f"install must be a command, or None for an image that has HMF, got {install!r}")
        if isinstance(ssh_options, str) or not all(isinstance(option, str) for option in ssh_options):
            raise BackendError(f"ssh_options must be a list of strings, got {ssh_options!r}")
        self.jobs_dir = Path(jobs_dir).expanduser().resolve()
        self.host = host
        self.remote_root = remote_root.rstrip("/")
        training = hmf_dir.rstrip("/")
        self.hmf_dir = training if training.endswith("/training") else f"{training}/training"
        self.image = image
        self.install = install
        self.env = env
        self.environment = _environment_settings(environment)
        self.prefix = _prefix_words(prefix)
        self.gpus_per_job = gpus_per_job
        self.gpus_total = gpus_total
        self.max_jobs = max_jobs
        self.mounts = list(mounts)
        self.models_root = (models_root or f"{self.remote_root.rsplit('/', 1)[0]}/models").rstrip("/")
        self.port = port
        self.identity_file = None if identity_file is None else str(Path(identity_file).expanduser())
        self.ssh_options = list(ssh_options)
        self._checked = False

    def ssh_command(self) -> list[str]:
        """Return the ``ssh`` command that reaches the machine, without the command to run there.

        With ``ClearAllForwardings``, the command opens none of the port forwards that
        ``~/.ssh/config`` may set for the host, which a command never needs, and which would
        otherwise take their ports here for as long as each command runs.

        Returns:
            The command's words, to which the caller adds the host and the command to run there.
        """
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes"]
        if self.port is not None:
            command += ["-p", str(self.port)]
        if self.identity_file is not None:
            command += ["-i", self.identity_file]
        return [*command, *self.ssh_options]

    def check(self) -> None:
        """Check that the machine can be reached and has what jobs need.

        Raises:
            TrainerError: The machine cannot be reached over SSH, or something is missing, which the
                error names.
        """
        found = self._node("check")
        problems = []
        if not found.get("hmf_dir"):
            problems.append(f"{self.hmf_dir} is not HMF's training/ folder (it has no scripts/ and src/hmf/)")
        if not found.get("remote_root"):
            problems.append(f"{self.remote_root} cannot be written")
        if not found.get("rsync"):
            problems.append("rsync is not installed")
        if not found.get("gpus"):
            problems.append("no GPU is found (nvidia-smi -L lists none), and gpus_total is not set")
        elif found["gpus"] < self.gpus_per_job:
            problems.append(f"it has {found['gpus']} GPUs, fewer than the {self.gpus_per_job} a job needs")
        if self.image is not None:
            if not found.get("docker"):
                problems.append("docker does not run for this user (docker info fails)")
            elif not found.get("image"):
                problems.append(f"the image {self.image} is not there (docker image inspect fails)")
        elif not found.get("hmf"):
            problems.append(f"there is no hmf {'in ' + self.env + '/bin' if self.env else 'on PATH'}")
        if problems:
            raise TrainerError(f"{self.host} cannot run jobs: {_listed(problems)}")
        self._checked = True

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
        if not self._checked:
            self.check()
        devices = ",".join(str(n) for n in range(self.gpus_per_job))
        job = write_job(
            CompileRequest(**{**request.__dict__, "gpus": self.gpus_per_job, "devices": devices}),
            self.jobs_dir,
            self.remote_root,
            self.models_root,
        )
        (job.folder / QUEUED_FILE).write_text(datetime.now(UTC).isoformat() + "\n", encoding="utf-8")
        try:
            self._send(job)
        except TrainerError as error:
            logger.warning(
                "%s is written here, but may not have reached %s (%s), so it is sent again later",
                job.name,
                self.host,
                error,
            )
        return job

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
        return self.run_of(job).status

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
        state = self._job_states().get(job.name)
        if state is None and (job.folder / QUEUED_FILE).exists() and not (job.folder / EXIT_FILE).exists():
            # The job was written here, but the machine does not know it, so it is sent again.
            logger.warning(
                "%s is queued here but not on %s, so it is sent again (it trains again if it ran there and its folder "
                "was removed before its reports came back)",
                job.name,
                self.host,
            )
            state = self._send(job).get(job.name)
        if state is None:
            return JobRun(JobStatus.WAITING, "it was not submitted to this trainer")
        status = JobStatus(state["status"])
        if status in (JobStatus.DONE, JobStatus.FAILED):
            self._fetch(job)
        if status is JobStatus.DONE and not job.has_reports():
            return JobRun(JobStatus.FAILED, "its reports could not be copied back", None)
        return JobRun(status, state.get("reason"), state.get("log_tail"))

    def _job_states(self) -> dict[str, dict[str, Any]]:
        return self._node("status")

    def _send(self, job: Job) -> dict[str, dict[str, Any]]:
        """Copy a job's folder to the machine, and check the jobs' status, which starts it if a slot is free."""
        self._rsync([f"{job.folder}/", f"{self._remote(job.location)}/"])
        return self._job_states()

    def _node(self, action: str, server: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run ``NODE_PROGRAM`` for an action and read its reply, with ``server`` naming the action's server."""
        config = {
            "server": server,
            "remote_root": self.remote_root,
            "hmf_dir": self.hmf_dir,
            "image": self.image,
            "install": self.install,
            "env": self.env,
            "environment": self.environment,
            "prefix": self.prefix,
            "gpus_per_job": self.gpus_per_job,
            "gpus_total": self.gpus_total,
            "max_jobs": self.max_jobs,
            "mounts": self.mounts,
            "models_root": self.models_root,
            "cleaned_file": CLEANED_FILE,
            "install_lock": INSTALL_LOCK,
            "devices_variable": JOB_DEVICES_VARIABLE,
            "queued_file": QUEUED_FILE,
            "started_file": STARTED_FILE,
            "exit_file": EXIT_FILE,
            "log_file": LOG_FILE,
            "wrapper_file": WRAPPER_FILE,
            "log_tail": LOG_TAIL,
            "start_grace": START_GRACE_SECONDS,
        }
        # The settings go before the program, on its standard input, so that none of them, such as
        # an environment variable's value, shows in the arguments of ssh here or of python3 there.
        remote = f"python3 - {shlex.quote(action)}"
        program = f"SETTINGS = {json.dumps(json.dumps(config))}\n{NODE_PROGRAM}"
        try:
            result = subprocess.run(
                [*self.ssh_command(), self.host, remote],
                input=program,
                capture_output=True,
                text=True,
                timeout=SSH_TIMEOUT,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise TrainerError(f"cannot reach {self.host} over SSH ({error})") from error
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()[-3:]
            raise TrainerError(f"cannot run jobs on {self.host} over SSH ({' '.join(detail) or 'ssh failed'})")
        try:
            return json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as error:
            raise TrainerError(
                f"{self.host} gave an answer that cannot be read, got {result.stdout[-200:]!r}"
            ) from error

    def _fetch(self, job: Job) -> None:
        """Copy a finished job's reports, log, and run files back here."""
        self._rsync(
            [
                "--include=*/",
                "--include=adapter/decision_calibration.json",
                "--include=reports/*.json",
                "--include=reports/*.jsonl",
                f"--include={LOG_FILE}",
                "--include=run.*",
                "--exclude=*",
                f"{self._remote(job.location)}/",
                f"{job.folder}/",
            ]
        )

    def _rsync(self, arguments: list[str]) -> None:
        ssh = " ".join(shlex.quote(word) for word in self.ssh_command())
        try:
            result = subprocess.run(
                ["rsync", "-a", "-e", ssh, *arguments], capture_output=True, text=True, timeout=SSH_TIMEOUT * 5
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise TrainerError(f"cannot copy to or from {self.host} ({error})") from error
        if result.returncode != 0:
            raise TrainerError(f"cannot copy to or from {self.host} ({result.stderr.strip()[-300:]})")

    def _remote(self, path: str) -> str:
        return f"{self.host}:{path}"
