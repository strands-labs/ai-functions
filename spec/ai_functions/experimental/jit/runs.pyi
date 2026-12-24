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

from .attach import JITModel as JITModel
from .config import (
    Config as Config,
    ConfigError as ConfigError,
    LiveSettings as LiveSettings,
    load_config as load_config,
)
from .decision.ask import DECISION_MODEL_EVENT as DECISION_MODEL_EVENT
from .decision.calls import CallRecord as CallRecord, CallSettings as CallSettings
from .decision.data import DECISION_MODEL_ROW as DECISION_MODEL_ROW, LLM_ROW as LLM_ROW
from .decision.labels import DECISION_LABEL_EVENT as DECISION_LABEL_EVENT
from .decision.serving import ServedDecisionModel as ServedDecisionModel, read_serving as read_serving
from .decision.settings import should_explore as should_explore
from .gates import labels as gate_labels
from .gates.caps import FireCaps as FireCaps, caps_path as caps_path, read_caps as read_caps
from .gates.file import (
    DEFAULT_AGENT as DEFAULT_AGENT,
    Gate as Gate,
    GateOption as GateOption,
    GatesFile as GatesFile,
    load_gates as load_gates,
)
from .gates.labels import Step as Step
from .gates.runtime import ActiveGate as ActiveGate, AgentGates as AgentGates
from .quality import StatesView as StatesView
from .records import (
    Conversations as Conversations,
    DECISION as DECISION,
    LABELER as LABELER,
    MODEL_CALL as MODEL_CALL,
    Message as Message,
    REWARD as REWARD,
    RUN_ENDED as RUN_ENDED,
    RUN_STARTED as RUN_STARTED,
    RecordWriter as RecordWriter,
    first_line as first_line,
    summarize_stream as summarize_stream,
)
from .store import Store as Store, StoreError as StoreError
from ai_functions.types import CustomEvent as CustomEvent
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from strands.decisions import DecisionModel as DecisionModel
from strands.types.streaming import StreamEvent as StreamEvent
from typing import Any

OK: str
"""The status of a run whose block ended without an error."""
ERROR: str
"""The status of a run whose block raised."""
CANCELLED: str
"""The status of a run whose block was cancelled or interrupted."""
TOKEN_KINDS: tuple[str, ...]
"""The kinds of tokens a run's record counts, for each model call and in the run's totals."""
UNCHECKED_GATES: str
"""The kind of the log's entry for a gates file that a run found unchecked, so that it ran with no gates."""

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
    caps: FireCaps | None = ...
    states: StatesView | None = ...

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

    store: Store
    config: Config
    id: str
    session: str
    task: object
    evaluation: bool
    settings: CallSettings
    live: Mapping[str, LiveVersion]
    gates_file: GatesFile | None
    explored: bool
    path: Path
    def __init__(
        self,
        folder: Path,
        task: object = None,
        session: str | None = None,
        evaluation: bool = False,
        config: Config | None = None,
        live: Mapping[str, LiveVersion] | None = None,
    ) -> None: ...
    @property
    def is_open(self) -> bool:
        """Whether the run has started and not yet ended."""
    def start(self) -> None:
        """Start the run, which writes its record's first line.

        Raises:
            RunError: The run has started before.
        """
    def end(self, status: str = ..., error: str | None = None) -> None:
        """End the run, which writes its record's last line, with its totals.

        Calls that come after it are no longer recorded, and ending a run twice changes nothing.

        Args:
            status: ``ok``, ``error``, or ``cancelled``.
            error: Why the run failed, or ``None`` when it didn't.
        """
    def reward(self, value: float) -> None:
        """Record the run's reward, of which the last one reported counts.

        Args:
            value: The reward, a number.

        Raises:
            TypeError: The reward isn't a number.
            RunError: The run isn't open.
        """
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
    def settings_for(self, live: LiveSettings) -> CallSettings:
        """Return how a decision point's calls are answered in this run, from its live settings.

        An evaluation run has no audits and no exploration, whatever its decision points set.

        Args:
            live: The decision point's live settings.

        Returns:
            The settings.
        """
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
    def record_labeler(self, gate: str, call: gate_labels.LabelerCall) -> None:
        """Record a call of a gate's labeler, as a ``labeler`` line, with its tokens kept apart from the agent's.

        Args:
            gate: The gate's name.
            call: What the labeler answered, and what it cost.
        """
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
    def function_version(self, decision_point: str, fingerprint: str) -> LiveVersion | None:
        """Return the live version of a function's decision point for this run, pinned at its first call.

        Args:
            decision_point: The decision point's name.
            fingerprint: The fingerprint of the function's question.

        Returns:
            The live version, with its option states, or ``None`` when no version of the question is
            live (see ``served_model``).
        """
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
    def record_model_call(
        self,
        messages: Sequence[Message],
        system_prompt: str | None,
        tool_specs: Sequence[Any] | None,
        events: Sequence[StreamEvent],
        answered_by: str,
        latency_ms: int,
        error: str | None = None,
        agent: str = ...,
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

def current_run() -> Run | None:
    """Return the run that the code calling this runs in, which may have ended, or ``None`` outside any run.

    Returns:
        The run that the innermost ``run`` block around the calling code started, as its asyncio task
        inherited it, or ``None``.
    """

def evaluation_sessions(folder: str | Path) -> set[str]:
    """Return the sessions of a JIT folder that have any evaluation run, which are kept out of training.

    Args:
        folder: The JIT folder.

    Returns:
        The sessions, as each record's first line names them.
    """
