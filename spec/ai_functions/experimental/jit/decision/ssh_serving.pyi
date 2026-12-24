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

from collections.abc import Mapping, Sequence
from pathlib import Path

from .serving import DEFAULT_PORTS, ServerRecord, ServingManager
from .ssh_trainer import DEFAULT_INSTALL

TUNNEL_LOG: str
"""The file in a server's folder here that holds its SSH tunnel's output."""
TUNNEL_TIMEOUT: float
"""How long an SSH tunnel may take to open, in seconds."""
TUNNEL_LEAVES_OUT: frozenset[str]
"""The ``ssh -G`` options that a tunnel leaves out, namely forwards, connection sharing, the host's name, and the
options that the tunnel sets itself."""
NODE_STATUS_CHECK_SECONDS: float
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
    ) -> None: ...
    @property
    def host(self) -> str:
        """The machine the servers run on."""
        ...

    def check(self) -> None:
        """Check that the machine can be reached and has what servers need.

        Raises:
            ServingMachineError: The machine cannot be reached, or something is missing, which the
                error names.
        """
        ...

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
        ...

    def tidy(self, models_dir: str | Path) -> list[ServerRecord]:
        """Stop retired servers, forget ended ones, open ended tunnels again, and return the ones stopped or forgotten.

        Args:
            models_dir: The folder of the registries.

        Returns:
            The records of the servers stopped and of the ones forgotten.

        Raises:
            ServingMachineError: The machine cannot be reached over SSH.
        """
        ...
