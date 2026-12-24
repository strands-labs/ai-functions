"""Serving a decision point's versions, and following the live one from the program that uses the AI functions.

To make a version live, a serving manager starts a decision server for it, ``hmf decision-serve``
with the version's base model and adapter, and waits until the server serves exactly that adapter
and has answered a first question (``warm_up``). Only then does ``use_server`` mark the version
active in the registry and write the decision point's serving file,
``<models dir>/<decision point>.serving.json``, which names the live version, its server's address,
and the question it was trained on.

A function is given ``ServedDecisionModel(models_dir, decision_point)`` in the program that uses the
AI functions, and that model reads the serving file again whenever it changes, so that a swap takes
effect on the next call without restarting the program, even when the manager runs in another
process. While no version is live, or the live one was trained on another question than the function
now asks, the function's LLM answers its calls, as it did before any version existed, and the calls
are collected as labels. While the live version's server is down, the function's calls fall back to
the LLM as well.

``LocalServing`` runs the servers on the machine the AI functions run on. They listen on 127.0.0.1
only, since HMF's server has no authentication and refuses any other address. After a swap, the
previous version's server keeps running for ``grace_seconds``, for the calls already sent to it and
for a quick rollback, and the manager's next call after that stops it (``tidy``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strands.decisions import DecisionInput, DecisionModel, DecisionResult, Question

from .registry import Version

SERVING_SUFFIX: str
"""The end of a decision point's serving file's name, after the decision point's name."""
SERVERS_FOLDER: str
"""The folder, in the models' folder, that holds a folder for each server a manager started."""
SERVER_FILE: str
"""The file in a server's folder that says which process runs it, on which port, for which version."""
SERVER_LOG: str
"""The file in a server's folder that holds the server's output."""
SERVER_HISTORY: str
"""The file, in the servers' folder, to which each server is added once it has stopped, with its GPU time."""
LOOPBACK: str
"""The only address the servers listen on, and the one their addresses use."""
DEFAULT_PORTS: tuple[int, ...]
"""The ports a serving manager starts servers on, by default, from the first free one."""
HEALTH_TIMEOUT: float
"""The longest wait for one ``/health`` reply, in seconds."""
WARM_UP_TIMEOUT: float
"""The shortest wait for a new server's answer to its first question, in seconds."""
STOP_TIMEOUT: float
"""How long a stopped server may take to end, in seconds, before it is killed."""

class ServingError(RuntimeError):
    """A version cannot be served, since it cannot go live, its server did not start, or it serves another model."""

class ServingMachineError(RuntimeError):
    """The machine that serves cannot run servers, since it cannot be reached or lacks what they need.

    A ``ServingMachineError`` is not a ``ServingError``, so that the loop does not count it against
    the version being served, and tries again in the next round, once the machine is fixed.
    """

class ServingPaused(ServingError):
    """A version's server started, but its decision point was stopped meanwhile, so the version doesn't go live."""

class ServerUnreachable(ServingError):
    """A decision server cannot be reached, or does not answer ``/health`` yet."""

@dataclass(frozen=True)
class Serving:
    """What a decision point's serving file says about the live version, where it is served, and its question.

    Args:
        decision_point: The decision point.
        version: The live version's id, or ``None`` when no version is live.
        fingerprint: The fingerprint of the question the live version was trained on.
        url: The address of its server, such as ``http://127.0.0.1:8100``.
        max_len: The window its rows were exported with (its recipe's ``base_model.max_len``),
            within which long states are shortened before they are sent, or ``None`` to read it
            from the server.
        since: When it went live, in UTC.
        trained_at: When the live version was added to the registry (its ``created_at``), which
            tells it apart from a version of the same id in a registry made again from scratch.
    """

    decision_point: str
    version: str | None
    fingerprint: str | None = None
    url: str | None = None
    max_len: int | None = None
    since: str | None = None
    trained_at: str | None = None

@dataclass(frozen=True)
class ServerRecord:
    """A decision server a manager started, as its ``server.json`` records it.

    Args:
        decision_point: The decision point.
        version: The version it serves.
        port: Its port on 127.0.0.1.
        pid: Its process.
        process_started: When that process started, as ``ps`` reports it, which tells that process
            apart from a later process with the same pid.
        base: The base model's folder it serves.
        adapter: The adapter it serves.
        started_at: When it was started, in UTC.
        retire_at: When it is to be stopped, as a UNIX time, once another version has taken its
            place, or ``None`` while it is to keep running.
        node: For a server on another machine, where it runs there (its name, its port and GPUs
            on that machine, and the host), with ``port`` and ``pid`` those of the SSH tunnel to it
            here, or ``None`` for a server on this machine.
        gpus: How many GPUs it holds, or ``None`` when the record does not say.
    """

    decision_point: str
    version: str
    port: int
    pid: int
    process_started: str | None
    base: str
    adapter: str
    started_at: str
    retire_at: float | None = None
    node: dict[str, Any] | None = None
    gpus: int | None = None
    @property
    def url(self) -> str:
        """The server's address."""
        ...

def serving_path(models_dir: str | Path, decision_point: str) -> Path:
    """Return the serving file of a decision point.

    Args:
        models_dir: The folder of the registries.
        decision_point: The decision point.

    Returns:
        The serving file, ``<models dir>/<decision point>.serving.json``.
    """
    ...

def read_serving(models_dir: str | Path, decision_point: str) -> Serving | None:
    """Read what a decision point's serving file says.

    Args:
        models_dir: The folder of the registries.
        decision_point: The decision point.

    Returns:
        What the serving file says, or ``None`` when the decision point has none, or it cannot be read.
    """
    ...

def check_server(url: str, version: Version, timeout: float = HEALTH_TIMEOUT) -> dict[str, Any]:
    """Check that a decision server serves a version's base model and adapter, calibrated.

    A version whose recipe answers at the gate's threshold (``live.threshold: model``) also needs
    the server's gate.

    Args:
        url: The server's address.
        version: The version it must serve.
        timeout: The longest wait for the reply, in seconds.

    Returns:
        The server's ``/health``.

    Raises:
        ServerUnreachable: The server cannot be reached, or does not answer yet.
        ServingError: The server answers, but serves another model, or lacks the calibration or gate
            that the version needs.
    """
    ...

def warm_up(url: str, timeout: float = WARM_UP_TIMEOUT) -> None:
    """Ask a decision server one small question, so that it is known to answer before it goes live.

    A server's first answer may take a long time, as it compiles its kernels, and a request sent
    through a tunnel may fail even after ``/health`` has answered. Asking first, with a generous
    timeout, keeps a function's call from being the one that waits for that first answer.

    Args:
        url: The server's address.
        timeout: The longest wait for the answer, in seconds.

    Raises:
        ServingError: The server did not answer the question.
    """
    ...

def use_server(
    models_dir: str | Path,
    decision_point: str,
    version_id: str,
    fingerprint: str,
    url: str,
    unless_paused: bool = False,
) -> Serving:
    """Make a version live, served by a server that is already running.

    The server is checked first (see ``check_server``), and only then is the version marked active
    in the registry and named in the serving file, so that the program that uses the AI functions
    never follows a server that does not serve the version. A server started by hand, or by another
    tool, goes live this way.

    Args:
        models_dir: The folder of the registries.
        decision_point: The decision point.
        version_id: The version.
        fingerprint: The fingerprint of the function's current question.
        url: The server's address.
        unless_paused: Whether to refuse when the decision point is paused, as it is once its live
            version was stopped while this version's server started.

    Returns:
        What the serving file now says.

    Raises:
        ServingError: The version cannot go live (it was not accepted, or was trained on another
            question), the server does not serve it, or, with ``unless_paused``, the decision point
            is paused.
    """
    ...

def stop_serving(models_dir: str | Path, decision_point: str) -> Serving:
    """Take a decision point's live version down, so that its LLM answers every call, as before any version existed.

    Args:
        models_dir: The folder of the registries.
        decision_point: The decision point.

    Returns:
        What the serving file now says.
    """
    ...

class ServedDecisionModel(DecisionModel):
    """The decision model of a decision point's live version, wherever its serving file says it is served.

    A ``ServedDecisionModel`` reads the serving file again whenever the file changes, and asks the
    live version's server through an ``HMFDecisionModel``, so that a function follows each swap and
    rollback on its next call. It serves a function only while the live version was trained on the
    function's current question (``serves``). Otherwise, the function's LLM answers, and its calls
    are collected as labels, as before any version existed. Asked while no version is live, it
    raises, and the call falls back to the LLM.

    Given a ``version``, the model is pinned to that version and serves only while the serving file
    names it, leaving every other call to the LLM. Whatever chose the version, such as a run that
    pinned it at its start, then decides what answers, rather than a swap that something else made. Version
    ids are unique only within one registry, so a pin may also give the version's ``trained_at``
    (its ``created_at`` in the registry), and then a version of the same id in a registry made again
    from scratch, or in another machine's, is not served.

    Args:
        models_dir: The folder of the registries, where the serving files are.
        decision_point: The decision point.
        version: The version it is pinned to, or ``None`` to follow whichever version is live.
        trained_at: With ``version``, when the pinned version was added to its registry, which the
            serving file must name too, or ``None`` to pin the id alone.
        timeout: The longest wait for a reply, in seconds.
        default_min_confidence: The minimum confidence of an answer, for questions that allow
            ``Uncertain`` without setting their own (see ``HMFDecisionModel``).

    Raises:
        ValueError: ``trained_at`` is given without ``version``.

    Example:
        route = route.replace(decision_model=ServedDecisionModel("models", "route"))
    """

    def __init__(
        self,
        models_dir: str | Path,
        decision_point: str,
        *,
        version: str | None = None,
        trained_at: str | None = None,
        timeout: float = 30.0,
        default_min_confidence: float = 0.5,
    ) -> None: ...
    def __repr__(self) -> str:
        """Show the decision point, its serving file, and the version it is pinned to, if any."""
        ...

    @property
    def serving(self) -> Serving | None:
        """What the serving file says now, read again if it changed since it was last read."""
        ...

    def serves(self, fingerprint: str) -> bool:
        """Return whether the live version was trained on the question with ``fingerprint``, and is the pinned one.

        The model answers a function's calls for that question only while both hold, and the LLM
        otherwise. With no version pinned, the live version counts as the pinned one.

        Args:
            fingerprint: The fingerprint of the function's current question.

        Returns:
            Whether the model answers the function's calls for that question.
        """
        ...

    async def _ask(self, state: DecisionInput, questions: dict[str, Question], **kwargs: Any) -> DecisionResult:
        """Ask the live version's server."""
        ...

class ServingManager:
    """A serving manager, which serves a version, rolls back, takes a decision point down, and tidies up.

    A manager keeps a record of each server it started in ``<models dir>/servers/<decision
    point>/<version>/server.json``, next to the server's output. Where a server runs, and how it is
    started and stopped, is up to each kind of manager (``LocalServing``, and
    ``ai_functions.experimental.jit.decision.ssh_serving.SSHServing``).

    Args:
        ports: The first and last port servers may listen on.
        grace_seconds: How long a version's server keeps running after another version took its
            place, so that the calls already sent to it get their answers.
        cuda_graphs: Whether servers answer through CUDA graphs, which makes each reply several
            times faster on a GPU, and their start slower.
        start_timeout: How long a server may take to load its model and answer, in seconds.

    Raises:
        BackendError: ``ports``, ``grace_seconds``, ``cuda_graphs``, or ``start_timeout`` is not valid.
    """

    POLL_SECONDS = 1.0
    """How often a starting server is asked whether it is up, in seconds."""
    def __init__(
        self,
        ports: Sequence[int] | str = DEFAULT_PORTS,
        grace_seconds: float = 60.0,
        cuda_graphs: bool = False,
        start_timeout: float = 900.0,
    ) -> None: ...
    def check(self) -> None:
        """Check that servers can run where this manager runs them.

        Raises:
            ServingMachineError: Something is missing, which the error names.
        """
        ...

    def serve(self, models_dir: str | Path, decision_point: str, version_id: str, fingerprint: str) -> Serving:
        """Serve a version and make it live, once its server is up and serves it.

        A server already running for the version is used again. The previous live version's
        server is stopped ``grace_seconds`` later. When the version cannot go live, or its server
        does not start, nothing changes, and the previous version stays live.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point.
            version_id: The version to serve.
            fingerprint: The fingerprint of the function's current question.

        Returns:
            What the serving file now says.

        Raises:
            ServingError: The version cannot go live, its server did not start or serves another
                model, in which case the error ends with the end of the server's output, or the
                decision point was stopped while the server started.
            ServingMachineError: The machine that serves cannot run servers (see ``check``).
        """
        ...

    def rollback(self, models_dir: str | Path, decision_point: str, fingerprint: str) -> Serving:
        """Make the accepted version before the live one, for the same question, live again, as ``serve`` does.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point.
            fingerprint: The fingerprint of the function's current question.

        Returns:
            What the serving file now says.

        Raises:
            ServingError: No version is live, no accepted version of this question came before the
                live one, or the earlier version's server did not start.
            ServingMachineError: The machine that serves cannot run servers (see ``check``).
        """
        ...

    def stop(self, models_dir: str | Path, decision_point: str) -> Serving:
        """Take a decision point's live version down, and stop its servers, so that its LLM answers every call.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point.

        Returns:
            What the serving file now says.
        """
        ...

    def stop_servers(
        self, models_dir: str | Path, decision_point: str | None = None, version: str | None = None
    ) -> list[ServerRecord]:
        """Stop the servers of one decision point or every one, and leave the serving files and registries as they are.

        Unlike ``stop``, no version is taken down, so the live version stays named in its serving
        file, its calls fall back to the LLM while it has no server, and ``serve`` can start its
        server again.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point, or ``None`` for every one.
            version: Only the server of this version of the decision point, or ``None`` for the
                servers of every version.

        Returns:
            The records of the servers stopped.
        """
        ...

    def resume(self, models_dir: str | Path, decision_point: str) -> None:
        """Let the loop compile and serve a stopped decision point again, without making any version live.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point.
        """
        ...

    def servers(self, models_dir: str | Path, decision_point: str | None = None) -> list[ServerRecord]:
        """Return the servers this manager's records name, for one decision point or every one, running or not.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point, or ``None`` for every one.

        Returns:
            The servers' records.
        """
        ...

    def tidy(self, models_dir: str | Path) -> list[ServerRecord]:
        """Stop the servers whose grace period has passed, forget the ones that ended, and return both kinds.

        A live version's server that ended stays named in its serving file, so that its calls fall
        back to the LLM until it is served again.

        Args:
            models_dir: The folder of the registries.

        Returns:
            The records of the servers stopped and of the ones forgotten.
        """
        ...

class LocalServing(ServingManager):
    """A serving manager that runs decision servers on the machine the AI functions run on.

    Each server runs ``hmf decision-serve`` in an HMF environment on this machine, listening on
    127.0.0.1 at the first free port of ``ports``. It runs detached, so that it keeps serving if the
    program that started it stops. Its folder, ``<models dir>/servers/<decision point>/<version>``,
    holds its output and a record of its process.

    Args:
        hmf_dir: HMF's ``training/`` folder, which servers run from.
        env: The HMF environment's folder, or ``None`` for the ``hmf`` on ``PATH``.
        environment: More environment variables for the servers.
        prefix: A command each server runs under, such as ``nice`` or ``taskset``.
        ports: The first and last port servers may listen on.
        grace_seconds: How long a version's server keeps running after another version took its
            place, so that the calls already sent to it get their answers.
        cuda_graphs: Whether servers answer through CUDA graphs, which makes each reply several
            times faster on a GPU, and their start slower.
        devices: The GPUs servers run on (``CUDA_VISIBLE_DEVICES``), or ``None`` for the first.
        start_timeout: How long a server may take to load its model and answer, in seconds.

    Raises:
        BackendError: A setting is not valid, which the error names.
    """

    def __init__(
        self,
        hmf_dir: str | Path,
        env: str | Path | None = None,
        environment: Mapping[str, str | int | float] | None = None,
        prefix: Sequence[str] | str = (),
        ports: Sequence[int] | str = DEFAULT_PORTS,
        grace_seconds: float = 60.0,
        cuda_graphs: bool = False,
        devices: str | None = None,
        start_timeout: float = 900.0,
    ) -> None: ...
    def check(self) -> None:
        """Check that servers can run here, on a supported system, with HMF's folder and ``hmf`` in the environment.

        Raises:
            ServingMachineError: Something is missing, with the instructions to set it up on this
                system.
        """
        ...

def serve_command(base: str, adapter: str, port: int, cuda_graphs: bool) -> list[str]:
    """Return the ``hmf decision-serve`` command that serves an adapter on a port of 127.0.0.1, and nowhere else.

    With ``--strict_window``, the server reads prompts at the base model's own window and refuses a
    longer prompt rather than cut it, so that the LLM answers that call. States are shortened before
    they are sent, by the same rule as in training (see ``ai_functions.experimental.jit.decision.states``), so a
    prompt that still does not fit is one that the decision model was never trained to read.

    Args:
        base: The base model's folder.
        adapter: The adapter's folder.
        port: The port on 127.0.0.1.
        cuda_graphs: Whether the server answers through CUDA graphs.

    Returns:
        The command's words.
    """
    ...

def load_serving(path: str | Path) -> ServingManager:
    """Return the serving manager that a backend file describes, with its ``serving`` section's settings.

    A backend file's ``kind``, which ``ai_functions.experimental.jit.decision.trainers.load_trainer`` reads too, says
    where servers run. ``local`` runs them here, with the file's ``hmf_dir``, ``env``,
    ``environment``, and ``prefix`` (see ``LocalServing``), and ``ssh`` runs them on the file's
    ``host``, with the file's other settings for that machine (see
    ``ai_functions.experimental.jit.decision.ssh_serving.SSHServing``). The optional ``serving`` section sets the
    manager's own ``ports`` (as ``8100-8199`` or two numbers), ``grace_seconds``, ``cuda_graphs``,
    ``start_timeout``, and, for ``local``, ``devices``.

    Args:
        path: The backend file.

    Returns:
        The serving manager.

    Raises:
        BackendError: The file cannot be read, its kind has no serving manager, or its settings
            are not valid.
    """
    ...

SSH_SETTINGS: tuple[str, ...]
"""The settings of an ``ssh`` backend file that its serving manager takes, besides its ``serving`` section."""

def port_is_free(port: int) -> bool:
    """Return whether nothing listens on a port of 127.0.0.1, and it can be bound.

    A port is held when something accepts a connection on it, and otherwise free if it binds as a
    server's own listener does (``SO_REUSEADDR``), so that a port that only closed lately counts as
    free. The connection is tried first because, on macOS, such a bind succeeds even where a
    listener that set the same option holds the port.

    Args:
        port: The port.

    Returns:
        Whether the port is free.
    """
    ...
