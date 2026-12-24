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

import json
import os
import posixpath
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from strands.decisions import DecisionInput, DecisionModel, DecisionResult, Question

from .hmf_decision_model import HEALTH_PATH, SYSTEMONE_PATH, HMFDecisionModel, trust_env
from .registry import Registry, RegistryError, Version
from .trainers import (
    BackendError,
    TrainerError,
    _check_local,
    _environment_settings,
    _local_environment,
    _prefix_words,
    _process_started,
    _read_backend,
    _read_json,
    _write_atomically,
)

SERVING_SUFFIX = ".serving.json"
"""The end of a decision point's serving file's name, after the decision point's name."""

SERVERS_FOLDER = "servers"
"""The folder, in the models' folder, that holds a folder for each server a manager started."""

SERVER_FILE = "server.json"
"""The file in a server's folder that says which process runs it, on which port, for which version."""

SERVER_LOG = "serve.log"
"""The file in a server's folder that holds the server's output."""

SERVER_HISTORY = "history.jsonl"
"""The file, in the servers' folder, to which each server is added once it has stopped, with its GPU time."""

LOOPBACK = "127.0.0.1"
"""The only address the servers listen on, and the one their addresses use."""

DEFAULT_PORTS = (8100, 8199)
"""The ports a serving manager starts servers on, by default, from the first free one."""

HEALTH_TIMEOUT = 10.0
"""The longest wait for one ``/health`` reply, in seconds."""

WARM_UP_TIMEOUT = 300.0
"""The shortest wait for a new server's answer to its first question, in seconds."""

STOP_TIMEOUT = 10.0
"""How long a stopped server may take to end, in seconds, before it is killed."""

_LOCAL_PORTS_LOCK = threading.Lock()
"""Held while a server's port on this machine is chosen and its record saved, for starts at once in one process."""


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
        return f"http://{LOOPBACK}:{self.port}"


def serving_path(models_dir: str | Path, decision_point: str) -> Path:
    """Return the serving file of a decision point.

    Args:
        models_dir: The folder of the registries.
        decision_point: The decision point.

    Returns:
        The serving file, ``<models dir>/<decision point>.serving.json``.
    """
    return Path(models_dir).expanduser() / f"{decision_point}{SERVING_SUFFIX}"


def read_serving(models_dir: str | Path, decision_point: str) -> Serving | None:
    """Read what a decision point's serving file says.

    Args:
        models_dir: The folder of the registries.
        decision_point: The decision point.

    Returns:
        What the serving file says, or ``None`` when the decision point has none, or it cannot be read.
    """
    data = _read_json(serving_path(models_dir, decision_point))
    if data.get("decision_point") != decision_point:
        return None
    try:
        return Serving(**data)
    except TypeError:
        return None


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
    try:
        reply = httpx.get(url.rstrip("/") + HEALTH_PATH, timeout=timeout, trust_env=trust_env(url))
    except httpx.HTTPError as error:
        raise ServerUnreachable(f"{url} cannot be reached ({type(error).__name__}: {error})") from error
    if reply.status_code != 200:
        raise ServerUnreachable(f"{url}{HEALTH_PATH} replied with status {reply.status_code}")
    try:
        health = reply.json()
    except ValueError as error:
        raise ServingError(f"{url}{HEALTH_PATH} gave no JSON") from error
    if not isinstance(health, dict) or health.get("status") != "ok":
        raise ServingError(f"{url}{HEALTH_PATH} does not say it is ok, got {str(health)[:200]}")
    served = health.get("adapter_name_or_path")
    if not isinstance(served, str) or _normal(served) != _normal(version.adapter):
        raise ServingError(f"{url} serves the adapter {served!r}, not {version.id}'s {version.adapter!r}")
    base = _base_folder(version)
    found = health.get("model_name_or_path")
    if base is not None and (not isinstance(found, str) or _normal(found) != _normal(base)):
        raise ServingError(f"{url} serves the base model {found!r}, not {version.id}'s {base!r}")
    if health.get("calibrated") is not True:
        raise ServingError(f"{url} serves {version.id} without its calibration")
    live = version.recipe.get("live") if isinstance(version.recipe, dict) else None
    if isinstance(live, dict) and live.get("threshold") == "model" and not health.get("gate"):
        raise ServingError(f"{url} serves {version.id} without the gate that its recipe's live.threshold uses")
    return health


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
    question = {"type": "noul", "instructions": "Is this text a greeting?"}
    try:
        reply = httpx.post(
            url.rstrip("/") + SYSTEMONE_PATH,
            json={"state": "Hello.", "questions": {"warm_up": question}},
            timeout=timeout,
            trust_env=trust_env(url),
        )
    except httpx.HTTPError as error:
        raise ServingError(f"{url} did not answer a first question ({type(error).__name__}: {error})") from error
    if reply.status_code != 200:
        raise ServingError(f"{url} answered a first question with status {reply.status_code} ({reply.text[:200]})")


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
    with Registry.edit(models_dir, decision_point) as registry:
        if unless_paused and registry.paused:
            raise ServingPaused(f"{decision_point!r} was stopped while the server of {version_id} started")
        version = _live_candidate(registry, version_id, fingerprint)
        check_server(url, version)
        registry.activate(version_id, fingerprint)
        serving = Serving(
            decision_point=decision_point,
            version=version_id,
            fingerprint=fingerprint,
            url=url,
            max_len=_recipe_window(version),
            since=datetime.now(UTC).isoformat(),
            trained_at=version.created_at,
        )
        # The registry and the serving file are written under the registry's lock, so that two swaps
        # at once leave them naming the same version.
        registry._write()
        _write_serving(models_dir, serving)
    return serving


def stop_serving(models_dir: str | Path, decision_point: str) -> Serving:
    """Take a decision point's live version down, so that its LLM answers every call, as before any version existed.

    Args:
        models_dir: The folder of the registries.
        decision_point: The decision point.

    Returns:
        What the serving file now says.
    """
    with Registry.edit(models_dir, decision_point) as registry:
        registry.deactivate()
        serving = Serving(decision_point=decision_point, version=None, since=datetime.now(UTC).isoformat())
        registry._write()
        _write_serving(models_dir, serving)
    return serving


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
    ) -> None:
        if trained_at is not None and version is None:
            raise ValueError("trained_at pins a version, so it needs version too")
        self.models_dir = Path(models_dir).expanduser()
        self.decision_point = decision_point
        self.version = version
        self.trained_at = trained_at
        self.timeout = timeout
        self.default_min_confidence = default_min_confidence
        self._seen: tuple[int, int, int] | None = None
        self._serving: Serving | None = None
        self._model: HMFDecisionModel | None = None

    def __repr__(self) -> str:
        """Show the decision point, its serving file, and the version it is pinned to, if any."""
        pinned = "" if self.version is None else f", version={self.version!r}"
        return f"ServedDecisionModel({str(self.models_dir)!r}, {self.decision_point!r}{pinned})"

    @property
    def serving(self) -> Serving | None:
        """What the serving file says now, read again if it changed since it was last read."""
        self._refresh()
        return self._serving

    def serves(self, fingerprint: str) -> bool:
        """Return whether the live version was trained on the question with ``fingerprint``, and is the pinned one.

        The model answers a function's calls for that question only while both hold, and the LLM
        otherwise. With no version pinned, the live version counts as the pinned one.

        Args:
            fingerprint: The fingerprint of the function's current question.

        Returns:
            Whether the model answers the function's calls for that question.
        """
        serving = self.serving
        return (
            serving is not None
            and serving.version is not None
            and serving.fingerprint == fingerprint
            and self._is_pinned(serving)
        )

    def _is_pinned(self, serving: Serving) -> bool:
        """Return whether the serving file names the pinned version (and its ``trained_at``), or none is pinned."""
        if self.version is None:
            return True
        return serving.version == self.version and (self.trained_at is None or serving.trained_at == self.trained_at)

    async def _ask(self, state: DecisionInput, questions: dict[str, Question], **kwargs: Any) -> DecisionResult:
        """Ask the live version's server."""
        self._refresh()
        if self._model is None:
            raise ServingError(f"no version of {self.decision_point!r} is live")
        if self._serving is not None and not self._is_pinned(self._serving):
            live = self._serving.version
            if live == self.version:
                raise ServingError(
                    f"version {self.version} of {self.decision_point!r} trained at {self.trained_at} is not live "
                    f"(a {live} trained at {self._serving.trained_at} is)"
                )
            raise ServingError(f"version {self.version} of {self.decision_point!r} is not live ({live} is)")
        return await self._model._ask(state, questions, **kwargs)

    def _refresh(self) -> None:
        path = serving_path(self.models_dir, self.decision_point)
        try:
            stat = path.stat()
        except OSError:
            self._seen, self._serving, self._model = None, None, None
            return
        seen = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        if seen == self._seen:
            return
        self._seen = seen
        serving = read_serving(self.models_dir, self.decision_point)
        if serving == self._serving:
            return
        self._serving = serving
        if serving is None or serving.version is None or serving.url is None:
            self._model = None
            return
        self._model = HMFDecisionModel(
            serving.url,
            timeout=self.timeout,
            default_min_confidence=self.default_min_confidence,
            max_len=serving.max_len if serving.max_len is not None else "server",
        )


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
    ) -> None:
        self.ports = _port_range(ports)
        if isinstance(grace_seconds, bool) or not isinstance(grace_seconds, int | float) or grace_seconds < 0:
            raise BackendError(f"grace_seconds must be a number of seconds of at least 0, got {grace_seconds!r}")
        if isinstance(start_timeout, bool) or not isinstance(start_timeout, int | float) or start_timeout <= 0:
            raise BackendError(f"start_timeout must be a positive number of seconds, got {start_timeout!r}")
        if not isinstance(cuda_graphs, bool):
            raise BackendError(f"cuda_graphs must be true or false, got {cuda_graphs!r}")
        self.grace_seconds = float(grace_seconds)
        self.cuda_graphs = cuda_graphs
        self.start_timeout = float(start_timeout)
        self._checked = False
        self._processes: dict[int, subprocess.Popen[bytes]] = {}

    def check(self) -> None:
        """Check that servers can run where this manager runs them.

        Raises:
            ServingMachineError: Something is missing, which the error names.
        """
        raise NotImplementedError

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
        if not self._checked:
            self.check()
        models = Path(models_dir).expanduser().resolve()
        registry = Registry.load(models, decision_point)
        version = _live_candidate(registry, version_id, fingerprint)
        # A stop while the server starts, which holds no lock, pauses the decision point, and the
        # version mustn't then go live over it.
        paused = registry.paused
        self.tidy(models)
        record = self._record(models, decision_point, version_id)
        if record is not None and not self._usable(record, version):
            self._stop(models, record)
            record = None
        started = record is None
        if record is None:
            record = self._start(models, decision_point, version)
        elif record.retire_at is not None:
            record = self._save(models, replace(record, retire_at=None))
        try:
            serving = use_server(models, decision_point, version_id, fingerprint, record.url, unless_paused=not paused)
        except ServingError:
            if started:
                self._stop(models, record)
            raise
        retire_at = time.time() + self.grace_seconds
        for other in self.servers(models, decision_point):
            if other.version != version_id and other.retire_at is None:
                self._save(models, replace(other, retire_at=retire_at))
        if self.grace_seconds == 0:
            self.tidy(models)
        return serving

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
        registry = Registry.load(Path(models_dir).expanduser(), decision_point)
        try:
            target = registry.rollback(fingerprint)
        except RegistryError as error:
            raise ServingError(str(error)) from error
        return self.serve(models_dir, decision_point, target.id, fingerprint)

    def stop(self, models_dir: str | Path, decision_point: str) -> Serving:
        """Take a decision point's live version down, and stop its servers, so that its LLM answers every call.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point.

        Returns:
            What the serving file now says.
        """
        models = Path(models_dir).expanduser().resolve()
        serving = stop_serving(models, decision_point)
        for record in self.servers(models, decision_point):
            self._stop(models, record)
        return serving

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
        models = Path(models_dir).expanduser().resolve()
        records = [
            record for record in self.servers(models, decision_point) if version is None or record.version == version
        ]
        for record in records:
            self._stop(models, record)
        return records

    def resume(self, models_dir: str | Path, decision_point: str) -> None:
        """Let the loop compile and serve a stopped decision point again, without making any version live.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point.
        """
        with Registry.edit(Path(models_dir).expanduser().resolve(), decision_point) as registry:
            registry.resume()

    def servers(self, models_dir: str | Path, decision_point: str | None = None) -> list[ServerRecord]:
        """Return the servers this manager's records name, for one decision point or every one, running or not.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point, or ``None`` for every one.

        Returns:
            The servers' records.
        """
        root = Path(models_dir).expanduser() / SERVERS_FOLDER
        points = [root / decision_point] if decision_point is not None else sorted(root.glob("*"))
        records = []
        for point in points:
            for path in sorted(point.glob(f"*/{SERVER_FILE}")):
                data = _read_json(path)
                try:
                    records.append(ServerRecord(**data))
                except TypeError:
                    continue
        return records

    def tidy(self, models_dir: str | Path) -> list[ServerRecord]:
        """Stop the servers whose grace period has passed, forget the ones that ended, and return both kinds.

        A live version's server that ended stays named in its serving file, so that its calls fall
        back to the LLM until it is served again.

        Args:
            models_dir: The folder of the registries.

        Returns:
            The records of the servers stopped and of the ones forgotten.
        """
        models = Path(models_dir).expanduser().resolve()
        records = self.servers(models)
        self._fetch_states(records)
        done = []
        for record in records:
            retired = record.retire_at is not None and record.retire_at <= time.time()
            if retired or (not self._alive(record) and self._repair(models, record) is None):
                self._stop(models, record)
                done.append(record)
        return done

    def _start(self, models: Path, decision_point: str, version: Version) -> ServerRecord:
        """Start a version's server, and wait until it serves the version, or stop it and say why."""
        raise NotImplementedError

    def _alive(self, record: ServerRecord) -> bool:
        """Return whether a server runs, as far as this manager can confirm."""
        raise NotImplementedError

    def _stop(self, models: Path, record: ServerRecord) -> None:
        """Stop a server, and forget it."""
        raise NotImplementedError

    def _fetch_states(self, records: list[ServerRecord]) -> None:
        """Query the state of the servers that ``tidy`` is about to check, in one request, for a manager that can."""

    def _repair(self, models: Path, record: ServerRecord) -> ServerRecord | None:
        """Mend a server that ``_alive`` says is not running, returning its new record, or ``None`` if it stays down.

        This manager mends nothing, and a manager that can, such as ``SSHServing``, overrides this
        method.
        """
        return None

    def _usable(self, record: ServerRecord, version: Version) -> bool:
        if not self._alive(record):
            return False
        try:
            check_server(record.url, version)
        except ServingError:
            return False
        return True

    def _await_server(
        self,
        models: Path,
        record: ServerRecord,
        version: Version,
        ended: Callable[[], str | None],
        log: Callable[[], str],
    ) -> ServerRecord:
        """Wait until a started server serves its version, or stop it and say why.

        Args:
            models: The folder of the registries.
            record: The server.
            version: The version it is to serve.
            ended: A function that says why the server ended, or ``None`` while it runs.
            log: A function that gives the end of the server's output, for the error.
        """
        deadline = time.monotonic() + self.start_timeout
        while True:
            reason = ended()
            if reason is not None:
                break
            try:
                check_server(record.url, version, timeout=min(HEALTH_TIMEOUT, self.POLL_SECONDS * 3))
            except ServerUnreachable as error:
                if time.monotonic() > deadline:
                    reason = f"the server did not answer within {self.start_timeout:.0f} s ({error})"
                    break
            except ServingError as error:
                reason = str(error)
                break
            else:
                try:
                    warm_up(record.url, max(WARM_UP_TIMEOUT, deadline - time.monotonic()))
                    return record
                except ServingError as error:
                    reason = str(error)
                    break
            time.sleep(self.POLL_SECONDS)
        tail = log()
        self._stop(models, record)
        raise ServingError(f"version {version.id} of {record.decision_point!r} cannot be served ({reason})\n{tail}")

    def _process_alive(self, pid: int, started: str | None) -> bool:
        """Return whether a process here runs, as this manager's child or with its recorded pid and start time.

        A process whose start time cannot be confirmed (none was recorded, or ``ps`` cannot tell
        it now) counts as gone, so that the manager forgets its record rather than signal a
        process that may be another's, which took the pid after a restart.
        """
        process = self._processes.get(pid)
        if process is not None:
            return process.poll() is None
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        if started is None:
            return False
        return _process_started(pid) == started

    def _stop_process(self, pid: int, started: str | None) -> None:
        """Stop a process of this machine that this manager started, and everything it started."""
        if self._process_alive(pid, started):
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            deadline = time.monotonic() + STOP_TIMEOUT
            while self._process_alive(pid, started) and time.monotonic() < deadline:
                time.sleep(0.1)
            if self._process_alive(pid, started):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        process = self._processes.pop(pid, None)
        if process is not None:
            try:
                process.wait(timeout=STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                pass

    def _record(self, models: Path, decision_point: str, version_id: str) -> ServerRecord | None:
        data = _read_json(models / SERVERS_FOLDER / decision_point / version_id / SERVER_FILE)
        try:
            return ServerRecord(**data) if data else None
        except TypeError:
            return None

    def _save(self, models: Path, record: ServerRecord) -> ServerRecord:
        _write_atomically(self._folder(models, record) / SERVER_FILE, json.dumps(record.__dict__, indent=2) + "\n")
        return record

    def _forget(self, models: Path, record: ServerRecord, ended_at: str | None = None) -> None:
        """Forget a stopped server, adding it to the servers' history, from which reports read its GPU time.

        Args:
            models: The folder of the registries.
            record: The server.
            ended_at: When a server that died ended, as its last sign of life tells, or ``None``
                for one stopped now.
        """
        folder = self._folder(models, record)
        if (folder / SERVER_FILE).exists():
            entry = {
                "decision_point": record.decision_point,
                "version": record.version,
                "started_at": record.started_at,
                "stopped_at": ended_at or datetime.now(UTC).isoformat(),
                "gpus": self._gpus_of(record),
                "host": record.node.get("host") if record.node else None,
            }
            with open(models / SERVERS_FOLDER / SERVER_HISTORY, "a", encoding="utf-8") as history:
                history.write(json.dumps(entry) + "\n")
        (folder / SERVER_FILE).unlink(missing_ok=True)

    def _gpus_of(self, record: ServerRecord) -> int:
        """Return how many GPUs a server holds, as its own record or else its machine's record says, or one GPU."""
        if record.gpus:
            return record.gpus
        devices = record.node.get("devices") if record.node else None
        return len(devices) if devices else 1

    def _folder(self, models: Path, record: ServerRecord) -> Path:
        return models / SERVERS_FOLDER / record.decision_point / record.version

    def _free_local_port(self, held: set[int]) -> int:
        """Return the first port of the range that is not in ``held``, and that nothing on this machine listens on."""
        first, last = self.ports
        for port in range(first, last + 1):
            if port not in held and port_is_free(port):
                return port
        raise ServingError(f"no port from {first} to {last} is free on {LOOPBACK}")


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
    ) -> None:
        super().__init__(ports, grace_seconds, cuda_graphs, start_timeout)
        self.hmf_dir = Path(hmf_dir).expanduser().resolve()
        self.env = None if env is None else Path(env).expanduser().resolve()
        self.environment = _environment_settings(environment)
        self.prefix = _prefix_words(prefix)
        if devices is not None and not isinstance(devices, str | int):
            raise BackendError(f"devices must be GPU numbers, such as '1' or '1,2', got {devices!r}")
        self.devices = None if devices is None else str(devices)

    def check(self) -> None:
        """Check that servers can run here, on a supported system, with HMF's folder and ``hmf`` in the environment.

        Raises:
            ServingMachineError: Something is missing, with the instructions to set it up on this
                system.
        """
        try:
            _check_local(self.hmf_dir, self.env, self.environment)
        except TrainerError as error:
            raise ServingMachineError(str(error)) from error
        self._checked = True

    def _start(self, models: Path, decision_point: str, version: Version) -> ServerRecord:
        # The port is chosen and its record saved under one lock, so that starts at once in this
        # process never choose the same port.
        with _LOCAL_PORTS_LOCK:
            held = {record.port for record in self.servers(models) if self._alive(record)}
            port = self._free_local_port(held)
            folder = models / SERVERS_FOLDER / decision_point / version.id
            folder.mkdir(parents=True, exist_ok=True)
            base = _base_folder(version) or version.base_model
            command = [*self.prefix, *serve_command(base, version.adapter, port, self.cuda_graphs)]
            environment = _local_environment(self.env, self.environment)
            if self.devices is not None:
                environment["CUDA_VISIBLE_DEVICES"] = self.devices
            with open(folder / SERVER_LOG, "wb") as log:
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=self.hmf_dir,
                        env=environment,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except OSError as error:
                    raise ServingError(
                        f"the server for version {version.id} of {decision_point!r} could not be started ({error})"
                    ) from error
            self._processes[process.pid] = process
            record = self._save(
                models,
                ServerRecord(
                    decision_point=decision_point,
                    version=version.id,
                    port=port,
                    pid=process.pid,
                    process_started=_process_started(process.pid),
                    base=base,
                    adapter=version.adapter,
                    started_at=datetime.now(UTC).isoformat(),
                    gpus=len(self.devices.split(",")) if self.devices else 1,
                ),
            )

        def ended() -> str | None:
            code = process.poll()
            return None if code is None else f"the server exited with status {code}"

        def log() -> str:
            return f"--- the end of {folder / SERVER_LOG} ---\n{_tail(folder / SERVER_LOG)}"

        return self._await_server(models, record, version, ended, log)

    def _alive(self, record: ServerRecord) -> bool:
        return self._process_alive(record.pid, record.process_started)

    def _gpus_of(self, record: ServerRecord) -> int:
        return record.gpus or (len(self.devices.split(",")) if self.devices else 1)

    def _stop(self, models: Path, record: ServerRecord) -> None:
        """Stop a server's process, and everything it started, then forget it.

        A server that had died is recorded as ending when its output last changed, its last sign of
        life.
        """
        ended = None if self._alive(record) else _modified_at(self._folder(models, record) / SERVER_LOG)
        self._stop_process(record.pid, record.process_started)
        self._forget(models, record, ended)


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
    return [
        "hmf",
        "decision-serve",
        base,
        "--adapter_name_or_path",
        adapter,
        "--host",
        LOOPBACK,
        "--port",
        str(port),
        "--strict_window",
        *(["--cuda_graphs"] if cuda_graphs else []),
    ]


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
    kind, settings, serving = _read_backend(path)
    if kind == "manual":
        raise BackendError(
            f"{path} names a manual backend, which has no serving manager, so serve a version by hand and make it "
            "live with ai_functions.experimental.jit.decision.serving.use_server"
        )
    if kind == "ssh":
        from .ssh_serving import SSHServing

        names = SSH_SETTINGS
        manager: type[ServingManager] = SSHServing
    else:
        names = ("hmf_dir", "env", "environment", "prefix")
        manager = LocalServing
    shared = {name: settings[name] for name in names if name in settings}
    try:
        return manager(**shared, **serving)
    except TypeError as error:
        raise BackendError(f"{path} has a bad serving section ({error})") from error


SSH_SETTINGS = (
    "host",
    "remote_root",
    "hmf_dir",
    "image",
    "install",
    "env",
    "environment",
    "prefix",
    "mounts",
    "models_root",
    "port",
    "identity_file",
    "ssh_options",
    "gpus_total",
)
"""The settings of an ``ssh`` backend file that its serving manager takes, besides its ``serving`` section."""


def _live_candidate(registry: Registry, version_id: str, fingerprint: str) -> Version:
    """Return a version that may go live for the function's question, or raise ``ServingError`` with the reason."""
    try:
        version = registry.version(version_id)
        trial = Registry(registry.path, registry.decision_point, list(registry.versions), registry.active)
        trial.activate(version_id, fingerprint)
    except RegistryError as error:
        raise ServingError(str(error)) from error
    return version


def _write_serving(models_dir: str | Path, serving: Serving) -> None:
    path = serving_path(models_dir, serving.decision_point)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(path, json.dumps(serving.__dict__, indent=2) + "\n")


def _base_folder(version: Version) -> str | None:
    """Return the folder of a version's base model where it was trained, or ``None`` when its record does not say."""
    if version.base_folder is not None:
        return version.base_folder
    return version.base_model if version.base_model.startswith("/") else None


def _recipe_window(version: Version) -> int | None:
    base = version.recipe.get("base_model") if isinstance(version.recipe, dict) else None
    window = base.get("max_len") if isinstance(base, dict) else None
    return window if isinstance(window, int) and not isinstance(window, bool) and window > 0 else None


def _normal(path: str) -> str:
    return posixpath.normpath(path)


def _port_range(ports: Sequence[int] | str) -> tuple[int, int]:
    """Read a range of ports from ``8100-8199`` or two numbers, within the unprivileged ports."""
    if isinstance(ports, str):
        parts = ports.split("-")
        values: list[Any] = [part.strip() for part in parts]
        values = [int(value) if value.isdigit() else value for value in values]
    else:
        values = list(ports) if isinstance(ports, Sequence) else [ports]
    if (
        len(values) != 2
        or not all(isinstance(value, int) and not isinstance(value, bool) for value in values)
        or not 1024 <= values[0] <= values[1] <= 65535
    ):
        raise BackendError(f"ports must be a range of ports from 1024 to 65535, such as 8100-8199, got {ports!r}")
    return values[0], values[1]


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
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        if probe.connect_ex((LOOPBACK, port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((LOOPBACK, port))
        except OSError:
            return False
    return True


def _modified_at(path: Path) -> str | None:
    """Return when a file last changed, in UTC, or ``None`` when it does not exist."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    except OSError:
        return None


def _tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""
