"""A serving manager that runs decision servers on another machine over SSH, such as a GPU machine.

``SSHServing`` starts each server there detached, through the same small program that ``SSHTrainer``
sends (see ``_ssh_node.py``), either in a container of its own from an HMF image, which installs HMF
from the machine's HMF folder first, or directly in an HMF environment set up there. Each server
takes the highest GPU that no process, training job, or other server uses, so that training keeps
the first ones, and the trainer never starts a job on a server's GPU.

A server listens on 127.0.0.1 of that machine only, and its container publishes no port, since
HMF's server has no authentication. The manager reaches it through an SSH tunnel that it opens and
keeps, from a port of 127.0.0.1 here (``ssh -N -L 127.0.0.1:<here>:127.0.0.1:<there>``), and the
serving file names the tunnel's end here. A tunnel that ended, after this machine slept or lost
its network, is opened again by the manager's next call (``tidy``), while the server keeps running.
Everyone logged into the machine shares its loopback, so on a shared machine another user can ask a
served model questions, though not change the model.

A server's settings (its ``environment`` and the machine's Hub token) reach it through the
environment of the process that starts it, and never through a script's text or a process's
arguments. Each server's wrapper script can be read by the machine's user only.
"""

from __future__ import annotations

import hashlib
import re
import socket
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .registry import Version
from .serving import (
    _LOCAL_PORTS_LOCK,
    DEFAULT_PORTS,
    LOOPBACK,
    SERVERS_FOLDER,
    ServerRecord,
    ServingError,
    ServingMachineError,
    ServingManager,
    _base_folder,
    _tail,
    port_is_free,
    read_serving,
    use_server,
)
from .ssh_trainer import DEFAULT_INSTALL, SSHTrainer
from .trainers import TrainerError, _listed, _process_started

TUNNEL_LOG = "tunnel.log"
"""The file in a server's folder here that holds its SSH tunnel's output."""

TUNNEL_TIMEOUT = 30.0
"""How long an SSH tunnel may take to open, in seconds."""

TUNNEL_LEAVES_OUT = frozenset(
    {
        "batchmode",
        "clearallforwardings",
        "controlmaster",
        "controlpath",
        "controlpersist",
        "dynamicforward",
        "exitonforwardfailure",
        "forkafterauthentication",
        "gatewayports",
        "host",
        "localcommand",
        "localforward",
        "match",
        "permitlocalcommand",
        "remotecommand",
        "remoteforward",
        "requesttty",
        "serveraliveinterval",
        "serveralivecountmax",
        "sessiontype",
        "stdinnull",
        "tunnel",
        "tunneldevice",
    }
)
"""The ``ssh -G`` options that a tunnel leaves out, namely forwards, connection sharing, the host's name, and the
options that the tunnel sets itself."""

NODE_STATUS_CHECK_SECONDS = 5.0
"""How often a starting server's status is checked on the machine, in seconds, between its health checks."""


class SSHServing(ServingManager):
    """A serving manager that runs decision servers on another machine, reached over SSH.

    Args:
        host: The machine, as ``ssh`` takes it (see ``ai_functions.experimental.jit.decision.ssh_trainer.SSHTrainer``).
        remote_root: The job folders' root on the machine, where the adapters are, and where each
            server's folder is ``<remote_root>/servers/<name>``.
        hmf_dir: HMF's ``training/`` folder on the machine (or the repository folder that holds it).
        image: An HMF image on the machine to run each server in, or ``None`` to run servers in an
            HMF environment set up there (``env``).
        install: With an ``image``, the command that installs HMF in each container, or ``None``.
        env: With no ``image``, the HMF environment's folder on the machine, or ``None``.
        environment: More environment variables for the servers.
        prefix: A command each server runs under.
        mounts: More folders of the machine to mount in each server's container.
        models_root: Where base models from the Hub are kept on the machine.
        port: The machine's SSH port, or ``None`` for ``ssh``'s.
        identity_file: The SSH key to use, or ``None`` for ``ssh``'s.
        ssh_options: More options for ``ssh``.
        gpus_total: The machine's GPUs, or ``None`` to count them with ``nvidia-smi``.
        ports: The first and last port servers may listen on, on the machine, and their tunnels
            here.
        grace_seconds: How long a version's server keeps running after another version took its
            place.
        cuda_graphs: Whether servers answer through CUDA graphs.
        start_timeout: How long a server may take to install HMF, load its model, and answer, in
            seconds.

    Raises:
        BackendError: A setting is not valid, such as a ``host`` that is not an SSH destination (see
            ``ai_functions.experimental.jit.decision.ssh_trainer.SSHTrainer``), or ``ports`` that are not a range of
            ports.
    """

    POLL_SECONDS = 2.0
    """How often a starting server is asked whether it is up, through its tunnel, in seconds."""

    def __init__(
        self,
        host: str,
        remote_root: str,
        hmf_dir: str,
        image: str | None = None,
        install: str | None = DEFAULT_INSTALL,
        env: str | None = None,
        environment: Mapping[str, str | int | float] | None = None,
        prefix: Sequence[str] | str = (),
        mounts: Sequence[str] = (),
        models_root: str | None = None,
        port: int | None = None,
        identity_file: str | Path | None = None,
        ssh_options: Sequence[str] = (),
        gpus_total: int | None = None,
        ports: Sequence[int] | str = DEFAULT_PORTS,
        grace_seconds: float = 60.0,
        cuda_graphs: bool = False,
        start_timeout: float = 1800.0,
    ) -> None:
        super().__init__(ports, grace_seconds, cuda_graphs, start_timeout)
        # An SSHTrainer serves as the connection to the machine, since the program that it sends
        # there also runs servers, but its jobs folder is never used here.
        self.connection = SSHTrainer(
            Path.cwd(),
            host,
            remote_root,
            hmf_dir,
            image=image,
            install=install,
            env=env,
            environment=environment,
            prefix=prefix,
            gpus_total=gpus_total,
            mounts=mounts,
            models_root=models_root,
            port=port,
            identity_file=identity_file,
            ssh_options=ssh_options,
        )
        self._states: dict[str, dict[str, Any]] = {}

    @property
    def host(self) -> str:
        """The machine the servers run on."""
        return self.connection.host

    def check(self) -> None:
        """Check that the machine can be reached and has what servers need.

        Raises:
            ServingMachineError: The machine cannot be reached, or something is missing, which the
                error names.
        """
        try:
            found = self.connection._node("check")
        except TrainerError as error:
            raise ServingMachineError(str(error)) from error
        problems = []
        if not found.get("hmf_dir"):
            problems.append(
                f"{self.connection.hmf_dir} is not HMF's training/ folder (it has no scripts/ and src/hmf/)"
            )
        if not found.get("remote_root"):
            problems.append(f"{self.connection.remote_root} cannot be written")
        if not found.get("gpus"):
            problems.append("no GPU is found (nvidia-smi -L lists none), and gpus_total is not set")
        if self.connection.image is not None:
            if not found.get("docker"):
                problems.append("docker does not run for this user (docker info fails)")
            elif not found.get("image"):
                problems.append(f"the image {self.connection.image} is not there (docker image inspect fails)")
        elif not found.get("hmf"):
            env = self.connection.env
            problems.append(f"there is no hmf {'in ' + env + '/bin' if env else 'on PATH'}")
        if problems:
            raise ServingMachineError(f"{self.host} cannot serve decision models: {_listed(problems)}")
        self._checked = True

    def server_name(self, models_dir: str | Path, decision_point: str, version_id: str) -> str:
        """Return a server's name on the machine, which tells apart the same version of two registries' folders.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point's name.
            version_id: The version's id.

        Returns:
            The name, made of the decision point's name, the version's id, and a hash of
            ``models_dir``.
        """
        models = str(Path(models_dir).expanduser().resolve())
        digest = hashlib.sha256(models.encode()).hexdigest()[:8]
        return f"{re.sub(r'[^A-Za-z0-9_.-]', '_', decision_point)}-{version_id}-{digest}"

    def _start(self, models: Path, decision_point: str, version: Version) -> ServerRecord:
        name = self.server_name(models, decision_point, version.id)
        folder = models / SERVERS_FOLDER / decision_point / version.id
        folder.mkdir(parents=True, exist_ok=True)
        base = _base_folder(version) or version.base_model
        server = {
            "name": name,
            "base": base,
            "adapter": version.adapter,
            "ports": list(self.ports),
            "cuda_graphs": self.cuda_graphs,
        }
        started = self._call("serve_start", server)
        if "error" in started:
            raise ServingError(
                f"version {version.id} of {decision_point!r} cannot be served on {self.host} ({started['error']})"
            )
        node = {"host": self.host, "name": name, "port": started["port"], "devices": started.get("devices", [])}
        # The tunnel's port is chosen and its record saved under one lock, so that starts at once in
        # this process never choose the same port. The machine's port is left out here too, in case
        # the machine is this one.
        with _LOCAL_PORTS_LOCK:
            held = {record.port for record in self.servers(models) if self._tunnel_alive(record)} | {started["port"]}
            local_port = self._free_local_port(held)
            try:
                tunnel = self._open_tunnel(folder, local_port, started["port"])
            except ServingError:
                self._call("serve_stop", {"names": [name]})
                raise
            record = self._save(
                models,
                ServerRecord(
                    decision_point=decision_point,
                    version=version.id,
                    port=local_port,
                    pid=tunnel.pid,
                    process_started=_process_started(tunnel.pid),
                    base=base,
                    adapter=version.adapter,
                    started_at=datetime.now(UTC).isoformat(),
                    node=node,
                    gpus=len(node["devices"]) or 1,
                ),
            )
        last_checked = [time.monotonic()]
        last: dict[str, Any] = {"log_tail": started.get("log_tail")}

        def ended() -> str | None:
            if tunnel.poll() is not None:
                return f"its SSH tunnel ended ({_tail(folder / TUNNEL_LOG, 3) or 'no output'})"
            if time.monotonic() - last_checked[0] < NODE_STATUS_CHECK_SECONDS:
                return None
            last_checked[0] = time.monotonic()
            found = self._call("serve_status", {"names": [name]}).get(name, {})
            last.update(found)
            return None if found.get("running") else found.get("reason", "it is not running")

        def log() -> str:
            found = self._call("serve_status", {"names": [name]}).get(name, {})
            tail = found.get("log_tail") or last.get("log_tail") or ""
            return f"--- the end of its output on {self.host} ---\n{tail}"

        return self._await_server(models, record, version, ended, log)

    def _alive(self, record: ServerRecord) -> bool:
        return self._tunnel_alive(record) and self._node_running(record)

    def _stop(self, models: Path, record: ServerRecord) -> None:
        """Stop a server on the machine, and its tunnel here, then forget it.

        A server that had died on the machine is recorded as ending at its last sign of life there.
        """
        ended = None
        if record.node is not None:
            found = self._node_state(record)
            ended = None if found.get("running") else found.get("ended_at")
            self._call("serve_stop", {"names": [record.node["name"]]})
        self._stop_process(record.pid, record.process_started)
        self._forget(models, record, ended)

    def _fetch_states(self, records: list[ServerRecord]) -> None:
        names = [record.node["name"] for record in records if record.node is not None]
        self._states = self._call("serve_status", {"names": names}) if names else {}

    def _repair(self, models: Path, record: ServerRecord) -> ServerRecord | None:
        """Open a server's tunnel again when the server still runs on the machine.

        When the server's version is live, the decision point's serving file is pointed at the new
        tunnel too, so that the live version's calls reach it.
        """
        if record.node is None or not self._node_running(record):
            return None
        self._stop_process(record.pid, record.process_started)
        held = {other.port for other in self.servers(models) if other != record and self._tunnel_alive(other)}
        held.add(record.node["port"])
        local_port = (
            record.port if record.port not in held and port_is_free(record.port) else self._free_local_port(held)
        )
        folder = self._folder(models, record)
        try:
            tunnel = self._open_tunnel(folder, local_port, record.node["port"])
        except ServingError:
            return None
        repaired = self._save(
            models, replace(record, port=local_port, pid=tunnel.pid, process_started=_process_started(tunnel.pid))
        )
        live = read_serving(models, record.decision_point)
        if live is not None and live.version == record.version and live.url != repaired.url and live.fingerprint:
            use_server(models, record.decision_point, record.version, live.fingerprint, repaired.url)
        return repaired

    def tidy(self, models_dir: str | Path) -> list[ServerRecord]:
        """Stop retired servers, forget ended ones, open ended tunnels again, and return the ones stopped or forgotten.

        Args:
            models_dir: The folder of the registries.

        Returns:
            The records of the servers stopped and of the ones forgotten.

        Raises:
            ServingMachineError: The machine cannot be reached over SSH.
        """
        try:
            return super().tidy(models_dir)
        finally:
            self._states = {}

    def _node_running(self, record: ServerRecord) -> bool:
        return bool(self._node_state(record).get("running"))

    def _node_state(self, record: ServerRecord) -> dict[str, Any]:
        """Return how a server is on the machine, from the round's status check, when there was one."""
        if record.node is None:
            return {}
        name = record.node["name"]
        found = self._states.get(name)
        if found is None:
            found = self._call("serve_status", {"names": [name]}).get(name, {})
        return found

    def _tunnel_alive(self, record: ServerRecord) -> bool:
        return self._process_alive(record.pid, record.process_started)

    def _open_tunnel(self, folder: Path, local_port: int, remote_port: int) -> subprocess.Popen[bytes]:
        """Open an SSH tunnel from 127.0.0.1 here to 127.0.0.1 on the machine, and wait until it listens."""
        command = self._tunnel_command(local_port, remote_port)
        with open(folder / TUNNEL_LOG, "wb") as log:
            try:
                tunnel = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            except OSError as error:
                raise ServingError(f"the SSH tunnel to {self.host} could not be opened ({error})") from error
        self._processes[tunnel.pid] = tunnel
        deadline = time.monotonic() + TUNNEL_TIMEOUT
        while time.monotonic() < deadline:
            if tunnel.poll() is not None:
                break
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.settimeout(1.0)
                if probe.connect_ex((LOOPBACK, local_port)) == 0:
                    return tunnel
            time.sleep(0.1)
        self._stop_process(tunnel.pid, _process_started(tunnel.pid))
        raise ServingError(
            f"the SSH tunnel from {LOOPBACK}:{local_port} to {self.host}'s port {remote_port} did not open "
            f"({_tail(folder / TUNNEL_LOG, 3) or 'no output'})"
        )

    def _tunnel_command(self, local_port: int, remote_port: int) -> list[str]:
        """Return a tunnel's ``ssh`` command, with the host's settings minus their forwards, and its own forward only.

        The host's settings come from ``ssh -G``, as ``~/.ssh/config`` and the manager's own SSH
        settings resolve them (its address, user, keys, and jump hosts), and are given again with
        ``-F none``. The port forwards and connection sharing that the config may set are left out,
        since a forward of the config whose port is taken here would end the tunnel
        (``ExitOnForwardFailure``), and ``ClearAllForwardings`` would also clear the tunnel's own
        forward.
        """
        try:
            result = subprocess.run(
                [*self.connection.ssh_command(), "-G", self.host], capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise ServingError(f"the SSH settings of {self.host} cannot be read (ssh -G: {error})") from error
        if result.returncode != 0:
            raise ServingError(f"the SSH settings of {self.host} cannot be read (ssh -G: {result.stderr.strip()})")
        options = []
        for line in result.stdout.splitlines():
            key, _, value = line.strip().partition(" ")
            if key and value and key.lower() not in TUNNEL_LEAVES_OUT:
                options += ["-o", f"{key}={value}"]
        return [
            "ssh",
            "-F",
            "none",
            *options,
            "-o",
            "BatchMode=yes",
            # The tunnel has a connection of its own, never a shared one, so that the forward lives
            # and ends with this process.
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-N",
            "-L",
            f"{LOOPBACK}:{local_port}:{LOOPBACK}:{remote_port}",
            self.host,
        ]

    def _call(self, action: str, server: dict[str, Any]) -> dict[str, Any]:
        """Run an action of the program on the machine, raising a ``ServingMachineError`` when SSH fails.

        An SSH failure says nothing about the version being served, so it is a ``ServingMachineError``,
        which the loop does not count against the version, and only what the program itself reports
        about a server is a ``ServingError``.
        """
        try:
            return self.connection._node(action, server)
        except TrainerError as error:
            raise ServingMachineError(str(error)) from error
