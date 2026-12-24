"""Runs, each one execution of an agent or a program on one task, which JIT records and answers within.

A driver wraps each run in ``run``, and spawns the run's agents inside it:

.. code-block:: python

    with jit.run(folder, task=task.id, session=conversation_id) as current:
        handle = await coordinator.spawn(agent.replace(model=JITModel(model)))
        await handle.run(task.prompt)
        current.reward(1.0)  # optional

Code that runs inside the block finds the run through a context variable, which every asyncio task
started inside the block inherits. So a ``JITModel`` or a function that ``attach.function``
wrapped finds the run as long as its agent was spawned inside the block. An agent spawned in an
earlier run, such as a chat app's thread that lives across the turns of a conversation, still sees
that earlier run, which has ended, so its calls aren't recorded until ``Run.attach`` binds its model
to the new run.

A run holds what is the same for all of its calls, which is its id, its session, the settings with
which its calls are answered, from ``config.yaml``'s ``live`` section, whether its session is
explored, and its record (``records.py``). A session is one or more runs of the same conversation,
and the session, not the run, is explored, so that a conversation is left wholly to the LLM or not at
all.

A run reads the folder's gates file once, at its start, so that a change to it takes effect at the
next run, and it uses the file only while it is the applied one, the file that the last check
applied (see ``review.check``), leaving out the gates that the check holds. A run that starts on
another hash, such as that of a hand edit the runner hasn't checked yet, has no gates, so that the
LLM takes every step, and it says so in a warning and in the log. Each gate's live version is
the one its serving file names, as the runner serves it, pinned at the run's start, so that it answers
only while the serving file still names it, and only the question it was trained on, by its
fingerprint. A version that is stopped, retired, or swapped out mid-run sends the rest of the run's
calls to the LLM at once, even while its server's grace period lasts, so a backend's
``grace_seconds`` (60 by default) matters only to calls already sent. ``live`` overrides the serving
files, for tests and drivers.

An evaluation run (``evaluation=True``) is one kept only to measure the system. It is answered as the
system serves, with no audits and no exploration, and writes no label rows, so that it is never
trained on. Its record says it is one, so that ``evaluation_sessions`` can name its session, whose
other runs are kept out of training and of ``jit optimize`` too.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import secrets
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from strands.decisions import DecisionModel
from strands.types.streaming import StreamEvent

from ai_functions.types import CustomEvent

from .config import Config, ConfigError, LiveSettings, load_config
from .decision.ask import DECISION_MODEL_EVENT
from .decision.calls import CallRecord, CallSettings
from .decision.data import DECISION_MODEL_ROW, LLM_ROW
from .decision.labels import DECISION_LABEL_EVENT
from .decision.serving import ServedDecisionModel, read_serving
from .decision.settings import should_explore
from .gates import labels as gate_labels
from .gates.caps import FireCaps, caps_path, read_caps
from .gates.file import DEFAULT_AGENT, Gate, GateOption, GatesFile, load_gates
from .gates.labels import Step
from .gates.runtime import ActiveGate, AgentGates
from .quality import StatesView
from .records import (
    DECISION,
    LABELER,
    MODEL_CALL,
    REWARD,
    RUN_ENDED,
    RUN_STARTED,
    Conversations,
    Message,
    RecordWriter,
    first_line,
    summarize_stream,
)
from .store import Store, StoreError

if TYPE_CHECKING:
    from .attach import JITModel

_log = logging.getLogger(__name__)

OK = "ok"
"""The status of a run whose block ended without an error."""

ERROR = "error"
"""The status of a run whose block raised."""

CANCELLED = "cancelled"
"""The status of a run whose block was cancelled or interrupted."""

TOKEN_KINDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
"""The kinds of tokens a run's record counts, for each model call and in the run's totals."""

UNCHECKED_GATES = "unchecked_gates"
"""The kind of the log's entry for a gates file that a run found unchecked, so that it ran with no gates."""

_CURRENT: contextvars.ContextVar[Run | None] = contextvars.ContextVar("ai_functions_jit_run", default=None)

_reported: set[tuple[str, str]] = set()
"""The gates files, by folder and hash, whose trouble this process has reported, which it reports once."""


@dataclass(frozen=True)
class LiveVersion:
    """A decision point's live version, as a test or a driver gives it to ``run`` in place of the registry.

    Args:
        decision_model: The version's decision model.
        version: The version's name, such as ``v3``, which its label rows record.
        fingerprint: The fingerprint of the question it was trained on. It answers only a gate whose
            question still has this fingerprint, so that a changed question is never answered by a
            version trained on another.
        caps: The caps it learned, for the gate's ``max_fires: learned``, or ``None`` for none.
        states: Its options' states, which say whether each option answers now (see ``quality``), or
            ``None`` for every option answering, as for a version a test or a driver gives.
    """

    decision_model: DecisionModel
    version: str
    fingerprint: str
    caps: FireCaps | None = None
    states: StatesView | None = None


class RunError(RuntimeError):
    """A run was used in a way it can't be, such as a reward reported after the run ended."""


class Run:
    """One run, which ``run`` starts and ends, and whose calls JIT records and answers.

    Args:
        folder: The JIT folder.
        task: The run's task, as the driver names it, such as a task's id.
        session: The run's session, or ``None`` for a session of its own.
        evaluation: Whether the run is kept only to measure the system.
        config: The folder's settings, or ``None`` to read them from its ``config.yaml``.
        live: Each decision point's live version, by name, which overrides the registry, for tests
            and drivers, or ``None`` for none.
    """

    def __init__(
        self,
        folder: Path,
        task: object = None,
        session: str | None = None,
        evaluation: bool = False,
        config: Config | None = None,
        live: Mapping[str, LiveVersion] | None = None,
    ) -> None:
        self.store: Store = Store(folder)
        self.config: Config = config or load_config(folder)
        self.id: str = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        self.session: str = session or uuid.uuid4().hex
        self.task: object = task
        self.evaluation: bool = evaluation
        self.settings: CallSettings = self.settings_for(self.config.live)
        self.live: Mapping[str, LiveVersion] = dict(live or {})
        self.gates_file: GatesFile | None = None
        self.explored: bool = should_explore(self.settings.explore_rate, self.settings.explore_seed, self.session)
        self.path: Path = self.store.runs_dir / f"{self.id}.jsonl"
        self._writer: RecordWriter = RecordWriter(self.path)
        self._conversations: Conversations = Conversations()
        self._lock: threading.Lock = threading.Lock()
        self._open: bool = False
        self._ended: bool = False
        self._started: float = 0.0
        self._reward: float | None = None
        self._tokens: dict[str, int] = dict.fromkeys(TOKEN_KINDS, 0)
        self._labeler_tokens: dict[str, int] = dict.fromkeys(TOKEN_KINDS, 0)
        self._counts: dict[str, int] = dict.fromkeys(
            ("model_calls", "decision_model_replies", "function_calls", "function_answers", "labeler_calls"), 0
        )
        self._gates: dict[str, list[ActiveGate]] = {}
        self._agents: dict[str, AgentGates | None] = {}
        self._agent_models: dict[str, int] = {}
        self._shared: set[str] = set()
        self._labelers: dict[tuple[str, str], DecisionModel] = {}
        self._function_models: dict[str, LiveVersion | None] = {}

    @property
    def is_open(self) -> bool:
        """Whether the run has started and not yet ended."""
        return self._open

    def start(self) -> None:
        """Start the run, which writes its record's first line.

        Raises:
            RunError: The run has started before.
        """
        if self._open or self._ended:
            raise RunError(f"run {self.id} has started before")
        self._started = time.monotonic()
        self._open = True
        self._load_gates()
        self._writer.write(
            RUN_STARTED,
            run=self.id,
            session=self.session,
            task=self.task,
            evaluation=self.evaluation,
            explored=self.explored,
            gates=None if self.gates_file is None else self.gates_file.hash,
            gated=bool(self._gates),
        )

    def end(self, status: str = OK, error: str | None = None) -> None:
        """End the run, which writes its record's last line, with its totals.

        Calls that come after it are no longer recorded, and ending a run twice changes nothing.

        Args:
            status: ``ok``, ``error``, or ``cancelled``.
            error: Why the run failed, or ``None`` when it didn't.
        """
        if not self._open:
            return
        self._open = False
        self._ended = True
        with self._lock:
            totals: dict[str, object] = {
                **self._counts,
                "tokens": dict(self._tokens),
                "labeler_tokens": dict(self._labeler_tokens),
            }
        fields: dict[str, object] = {"status": status}
        if error is not None:
            fields["error"] = error
        self._writer.write(
            RUN_ENDED, **fields, seconds=round(time.monotonic() - self._started, 3), reward=self._reward, **totals
        )

    def reward(self, value: float) -> None:
        """Record the run's reward, of which the last one reported counts.

        Args:
            value: The reward, a number.

        Raises:
            TypeError: The reward isn't a number.
            RunError: The run isn't open.
        """
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"a run's reward must be a number, got {value!r}")
        if not self._open:
            raise RunError(f"run {self.id} isn't open, so it can't record a reward")
        self._reward = float(value)
        self._writer.write(REWARD, value=self._reward)

    def attach(self, model: JITModel) -> None:
        """Bind a model to this run, so that its calls are recorded here wherever its agent was spawned.

        This is for an agent spawned before the run, such as a chat app's thread that lives across
        the runs of one conversation. A bound model records to this run until the run ends, and then
        to the run its agent's task sees, if that run is open.

        Args:
            model: The ``JITModel`` of the agent.

        Raises:
            TypeError: ``model`` isn't a ``JITModel``.
            RunError: The run isn't open.
        """
        from .attach import JITModel

        if not isinstance(model, JITModel):
            raise TypeError(f"only a JITModel can be attached to a run, got {type(model).__name__}")
        if not self._open:
            raise RunError(f"run {self.id} isn't open, so no model can be attached to it")
        model.bound_run = self

    def settings_for(self, live: LiveSettings) -> CallSettings:
        """Return how a decision point's calls are answered in this run, from its live settings.

        An evaluation run has no audits and no exploration, whatever its decision points set.

        Args:
            live: The decision point's live settings.

        Returns:
            The settings.
        """
        if self.evaluation:
            return CallSettings(threshold=live.threshold)
        return CallSettings(
            threshold=live.threshold,
            audit_rate=live.audit_rate,
            audit_seed=live.audit_seed,
            explore_rate=live.explore_rate,
            explore_seed=live.explore_seed,
        )

    def agent_gates(self, agent: str, model: object) -> AgentGates | None:
        """Return the gates of an agent in this run, with their state, or ``None`` when the agent has none.

        Each agent's gates keep their own fires and open turn. Two models that name the same agent in
        one run share them, which is logged once, since a sub-agent that doesn't name itself is
        decided by the gates of the agent it shares the name with.

        Args:
            agent: The agent's name, which its gates name as their ``agent``.
            model: The ``JITModel`` that asks.

        Returns:
            The agent's gates, or ``None`` when it has none in this run.
        """
        with self._lock:
            known = self._agent_models.setdefault(agent, id(model))
            if known != id(model) and agent not in self._shared:
                self._shared.add(agent)
                _log.warning(
                    "two models of run %s name the agent %r, so they share its gates, fires, and open turn, and each "
                    "agent needs a name of its own, given with JITModel(..., agent=...)",
                    self.id,
                    agent,
                )
            if agent not in self._agents:
                gates = self._gates.get(agent)
                self._agents[agent] = None if not gates else AgentGates(gates, self._gate_record, self._ask_labeler)
            return self._agents[agent]

    def call_record(
        self, function_name: str, decision_point: str, gate: bool = False, fields: Mapping[str, object] | None = None
    ) -> CallRecord:
        """Return where the events and rows of a call at a decision point go, for this run.

        Each event goes to the record as a ``decision`` line, and each row to the folder's
        ``state/data/``, unless the run is an evaluation run, which writes none, and every event and
        row names the run.

        Args:
            function_name: The name of what makes the call, such as the AI function's.
            decision_point: The decision point's name.
            gate: Whether the call is a gate's, at an agent's model call. A gate's state is the
                conversation, which the record rebuilds from its model calls, so its ``decision``
                lines leave it out, and its LLM's cost is that of its model call, so it isn't counted
                again. A function's ``decision`` lines keep its state, its rendered prompt, and its
                LLM's cost counts toward the run's.

            fields: More fields of the call's events and rows, beside the run, or ``None`` for none.

        Returns:
            The call's record.
        """
        return CallRecord(
            function_name=function_name,
            decision_point=decision_point,
            session=self.session,
            on_event=partial(self._decision_event, gate),
            data_dir=self.store.data_dir,
            write_rows=not self.evaluation,
            fields={"run": self.id, **(fields or {})},
        )

    def record_labeler(self, gate: str, call: gate_labels.LabelerCall) -> None:
        """Record a call of a gate's labeler, as a ``labeler`` line, with its tokens kept apart from the agent's.

        Args:
            gate: The gate's name.
            call: What the labeler answered, and what it cost.
        """
        if not self._open:
            return
        with self._lock:
            self._counts["labeler_calls"] += 1
            for kind in TOKEN_KINDS:
                self._labeler_tokens[kind] += call.tokens.get(kind, 0)
        self._writer.write(
            LABELER, gate=gate, model=call.model, label=call.label, tokens=dict(call.tokens), latency_ms=call.latency_ms
        )

    def _load_gates(self) -> None:
        """Read the folder's gates file for this run, and keep its gates but the held ones, if it is the applied one."""
        try:
            self.gates_file = load_gates(self.store.folder, self.config)
        except ConfigError as error:
            self._report("unreadable", f"the gates file can't be read ({error}), so run {self.id} has no gates")
            return
        if self.gates_file is None:
            return
        try:
            applied = self.store.applied()
        except StoreError as error:
            self._report("applied", f"{error}, so run {self.id} has no gates")
            return
        if applied is None or applied.hash != self.gates_file.hash:
            found = self.gates_file.hash
            self._report(
                found,
                f"the gates file {found} isn't checked yet, so run {self.id} has no gates, and the LLM takes every "
                "step; run `jit run`, or `jit check`, to check it",
                log=True,
            )
            return
        for loaded in self.gates_file.gates:
            reasons = applied.held.get(loaded.gate.name)
            if reasons:
                self._report(
                    f"{applied.hash}:{loaded.gate.name}",
                    f"the gate {loaded.gate.name} is held, so runs leave it out ({'; '.join(reasons)})",
                )
                continue
            version = self.live.get(loaded.gate.name)
            if version is None:
                version = self._served(loaded.gate.name, loaded.question.fingerprint)
            elif version.fingerprint != loaded.question.fingerprint:
                self._report(
                    f"{loaded.gate.name}:{version.fingerprint}",
                    f"the live version {version.version} of {loaded.gate.name} was trained on the question "
                    f"{version.fingerprint}, but the gate now asks {loaded.question.fingerprint}, so no version "
                    "answers it",
                )
                version = None
            gate = loaded.gate.with_caps(None if version is None else version.caps, live=version is not None)
            active = ActiveGate(
                gate,
                loaded.question,
                self.settings_for(loaded.live),
                None if version is None else version.decision_model,
                None if version is None else version.version,
                None if version is None or version.states is None else version.states.answering,
            )
            self._gates.setdefault(gate.agent, []).append(active)

    def served_model(self, decision_point: str, fingerprint: str) -> DecisionModel | None:
        """Return the decision model of a function's decision point for this run, pinned at its first call.

        It is the decision point's version in ``live`` when one is given, and otherwise the version its
        serving file names, as for a gate, and only for the question it was trained on.

        Args:
            decision_point: The decision point's name.
            fingerprint: The fingerprint of the function's question.

        Returns:
            The decision model, or ``None`` when no version of the question is live.
        """
        found = self.function_version(decision_point, fingerprint)
        return None if found is None else found.decision_model

    def function_version(self, decision_point: str, fingerprint: str) -> LiveVersion | None:
        """Return the live version of a function's decision point for this run, pinned at its first call.

        Args:
            decision_point: The decision point's name.
            fingerprint: The fingerprint of the function's question.

        Returns:
            The live version, with its option states, or ``None`` when no version of the question is
            live (see ``served_model``).
        """
        with self._lock:
            if decision_point not in self._function_models:
                given = self.live.get(decision_point)
                found = given if given is not None else self._served(decision_point, fingerprint)
                usable = found is not None and found.fingerprint == fingerprint
                self._function_models[decision_point] = found if usable else None
            return self._function_models[decision_point]

    def _served(self, decision_point: str, fingerprint: str) -> LiveVersion | None:
        """Return the pinned live version that a decision point's serving file names, if it was trained on the question.

        The version is pinned, so that it answers only while its serving file still names it, and a
        stopped, retired, or swapped version sends the rest of the run's calls to the LLM at once.
        """
        models = self.store.models_dir
        serving = read_serving(models, decision_point)
        if serving is None or serving.version is None or serving.fingerprint != fingerprint:
            return None
        caps = (
            None
            if serving.trained_at is None
            else read_caps(caps_path(models, decision_point, serving.version), serving.trained_at)
        )
        model = ServedDecisionModel(models, decision_point, version=serving.version, trained_at=serving.trained_at)
        states = StatesView(models, decision_point, serving.version, serving.trained_at)
        return LiveVersion(model, serving.version, serving.fingerprint, caps, states)

    def _report(self, what: str, message: str, log: bool = False) -> None:
        """Warn once in this process about a trouble with the folder's gates file, and log it when asked."""
        key = (str(self.store.folder), what)
        if key in _reported:
            return
        _reported.add(key)
        _log.warning(message)
        if log:
            try:
                self.store.log(UNCHECKED_GATES, gates=what, run=self.id)
            except OSError as error:
                _log.warning("the log of %s could not be written (%s)", self.store.folder, error)

    def place_call(
        self, messages: Sequence[Message], system_prompt: str | None, tool_specs: Sequence[Any] | None
    ) -> dict[str, object] | None:
        """Reserve a model call's place in the run's record as it starts, its conversation and number, or ``None``.

        A call is placed as it starts, under the conversations' lock, so that two calls that start at
        once, as parallel sub-agents' do, never get the same number, and the gate that decides the call
        names the call its row came from. ``record_model_call`` writes the call's line with the reply
        once it ends.

        Args:
            messages: The messages the call is sent.
            system_prompt: Its system prompt.
            tool_specs: Its tool specs.

        Returns:
            The call's place, as ``records.Conversations.place`` gives it, or ``None`` when the run
            isn't open, or the call can't be placed.
        """
        if not self._open:
            return None
        try:
            return self._conversations.place(messages, system_prompt, tool_specs)
        except Exception as error:  # noqa: BLE001 -- placing a call never fails it, which is placed as it ends
            _log.warning("a model call of run %s could not be placed (%s)", self.id, error)
            return None

    def _gate_record(self, active: ActiveGate, call: tuple[int, int] | None) -> CallRecord:
        """Return where the events and rows of a gate's call go, naming the gates file, the live version, and the call.

        The call is the model call's conversation and number in the run's record (``call``), which it
        reserved as it started, so that a row leads to the messages it was decided on.
        """
        found = self.gates_file
        return self.call_record(
            active.gate.name,
            active.gate.name,
            gate=True,
            fields={
                "gates": None if found is None else found.hash,
                "version": active.version,
                "call": None if call is None else list(call),
            },
        )

    async def _ask_labeler(self, gate: Gate, options: Sequence[GateOption], step: Step, newest: str) -> str | None:
        """Ask a gate's labeler which option a step is, record the call, and return its label.

        The labeler is built at its first step to label, once per run. An uncertain answer, or a
        failed call, gives no label, and a failure is logged.
        """
        if gate.labeler is None:
            return None
        try:
            key = (gate.labeler.provider, gate.labeler.model)
            labeler = self._labelers.get(key)
            if labeler is None:
                labeler = self._labelers[key] = gate_labels.build_labeler(gate.labeler)
            call = await gate_labels.ask_labeler(labeler, gate, options, step, newest)
        except Exception as error:  # noqa: BLE001 -- a labeler that fails leaves the step without a label
            _log.warning("the labeler of the gate %s failed, so the step gets no label (%s)", gate.name, error)
            return None
        self.record_labeler(gate.name, call)
        return call.label

    def record_model_call(
        self,
        messages: Sequence[Message],
        system_prompt: str | None,
        tool_specs: Sequence[Any] | None,
        events: Sequence[StreamEvent],
        answered_by: str,
        latency_ms: int,
        error: str | None = None,
        agent: str = DEFAULT_AGENT,
        placed: Mapping[str, object] | None = None,
    ) -> None:
        """Record one call of an agent's model, as a ``model_call`` line, and never fail the call.

        Args:
            messages: The messages the call was sent, as they were when it was made.
            system_prompt: Its system prompt.
            tool_specs: Its tool specs.
            events: The events of its reply, as far as the reply got.
            answered_by: ``llm``, or ``decision_model`` for a reply JIT sent in the LLM's place.
            latency_ms: How long the call took, in milliseconds.
            error: Why the call failed, or ``None`` when it didn't.
            agent: The agent whose model made the call, as its ``JITModel`` names it.
            placed: The call's place, as ``place_call`` reserved it when the call started, or ``None`` to
                place it now.
        """
        if not self._open:
            return
        try:
            summary = summarize_stream(events)
            ids = [call.get("id") for call in summary.tool_calls]
            if placed is None:
                placed = self._conversations.place(messages, system_prompt, tool_specs, failed=error is not None)
                self._conversations.replied(int(str(placed["conversation"])), ids)
            else:
                self._conversations.finished(int(str(placed["conversation"])), ids, failed=error is not None)
            cost: dict[str, object] = {**summary.usage, "latency_ms": latency_ms}
            with self._lock:
                self._counts["model_calls"] += 1
                if answered_by == DECISION_MODEL_ROW:
                    self._counts["decision_model_replies"] += 1
                else:
                    self._add_tokens(summary.usage)
            fields: dict[str, object] = {
                **placed,
                "agent": agent,
                "reply": summary.reply,
                "answered_by": answered_by,
                "stop_reason": summary.stop_reason,
                "cost": cost,
            }
            if error is not None:
                fields["error"] = error
            self._writer.write(MODEL_CALL, **fields)
        except Exception as raised:  # noqa: BLE001 -- recording never fails the agent's call
            _log.warning(
                "a model call of run %s could not be recorded (%s: %s)", self.id, type(raised).__name__, raised
            )

    def _decision_event(self, gate: bool, event: CustomEvent) -> None:
        """Write a call's event as a ``decision`` line, without what the record holds already."""
        if not self._open:
            return
        payload = dict(event.payload)
        for name in ("question", "run", "session"):
            payload.pop(name, None)
        if gate:
            payload.pop("state", None)
        if event.kind == DECISION_LABEL_EVENT:
            payload["answered_by"] = LLM_ROW
        elif event.kind == DECISION_MODEL_EVENT and payload.get("outcome") == "answered":
            payload["answered_by"] = DECISION_MODEL_ROW
        if not gate:
            with self._lock:
                if event.kind == DECISION_LABEL_EVENT:
                    self._counts["function_calls"] += 1
                    cost = payload.get("cost")
                    if isinstance(cost, dict):
                        llm_cost = cast("dict[str, object]", cost)
                        self._add_tokens({kind: llm_cost.get(f"llm_{kind}") for kind in TOKEN_KINDS})
                elif payload.get("answered_by") == DECISION_MODEL_ROW:
                    self._counts["function_calls"] += 1
                    self._counts["function_answers"] += 1
        self._writer.write(DECISION, event=event.kind, **payload)

    def _add_tokens(self, usage: Mapping[str, object]) -> None:
        """Add a call's tokens to the run's totals, under the run's lock."""
        for kind in TOKEN_KINDS:
            count = usage.get(kind)
            if isinstance(count, int) and not isinstance(count, bool):
                self._tokens[kind] += count


@contextmanager
def run(
    folder: str | Path,
    *,
    task: object = None,
    session: str | None = None,
    evaluation: bool = False,
    live: Mapping[str, LiveVersion] | None = None,
) -> Iterator[Run]:
    """Start a run, which the code inside the block runs in, and end it when the block ends.

    The run's record is ``state/runs/<run>.jsonl`` of the JIT folder. A block that raises, or is
    cancelled, still ends the run, with the status ``error`` or ``cancelled``, and the error goes on.

    Args:
        folder: The JIT folder, such as ``my_project/jit/``.
        task: The run's task, as the driver names it, such as a task's id, which the record keeps.
        session: The run's session, which the runs of one conversation share, or ``None`` for a
            session of the run's own.
        evaluation: Whether the run is kept only to measure the system, so that it is answered as the
            system serves, with no audits and no exploration, and is never trained on.
        live: Each decision point's live version, by name, which overrides the registry, for tests and
            drivers, or ``None`` for none. A version answers only the question it was trained on.

    Yields:
        The run.

    Raises:
        ConfigError: The folder's ``config.yaml`` can't be read, or a setting is wrong.
    """
    current = Run(Path(folder), task=task, session=session, evaluation=evaluation, live=live)
    current.start()
    token = _CURRENT.set(current)
    status, error = OK, None
    try:
        yield current
    except (asyncio.CancelledError, KeyboardInterrupt) as raised:
        status, error = CANCELLED, f"{type(raised).__name__}: {raised}"
        raise
    except BaseException as raised:
        status, error = ERROR, f"{type(raised).__name__}: {raised}"
        raise
    finally:
        _CURRENT.reset(token)
        current.end(status, error)


def current_run() -> Run | None:
    """Return the run that the code calling this runs in, which may have ended, or ``None`` outside any run.

    Returns:
        The run that the innermost ``run`` block around the calling code started, as its asyncio task
        inherited it, or ``None``.
    """
    return _CURRENT.get()


def evaluation_sessions(folder: str | Path) -> set[str]:
    """Return the sessions of a JIT folder that have any evaluation run, which are kept out of training.

    Args:
        folder: The JIT folder.

    Returns:
        The sessions, as each record's first line names them.
    """
    runs_dir = Store(Path(folder)).runs_dir
    if not runs_dir.exists():
        return set()
    found: set[str] = set()
    for path in sorted(runs_dir.glob("*.jsonl")):
        head = first_line(path)
        if head is not None and head.get("evaluation") is True:
            found.add(str(head.get("session")))
    return found
