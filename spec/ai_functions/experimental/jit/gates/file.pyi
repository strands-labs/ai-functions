"""The gates file, ``gates.yaml``, which places decision points at the model calls of an agent.

A gate is a decision point at an agent's model calls, such as the agent's next step, or the team a
support message goes to. The gates file names each gate by its decision point's name, with the calls
it decides and the options that the agent's step is one of, each with what the agent does when the
gate's decision model picks it:

.. code-block:: yaml

    user_tools:
      replies: [send_message_to_user]
      messages: [send_message_to_user]
    gates:
      route:
        agent: main                # the agent's calls (the default)
        calls: every_turn          # required: which calls the gate decides
        options:
          - {id: billing, reply: "Billing will look into it today."}
          - {id: technical, reply: "Technical support will look into it today."}

``calls`` is ``every_turn``, for the first model call of every turn, ``{user_message: <regex>}``,
for the first model call of a turn whose newest user message matches, or ``every_call``, for every
model call, those that follow a tool's result too. ``state`` is ``messages`` (the default), for the
text of every message of the call, or ``last_user_message``, for the user's newest words only.
``agent`` names the agent whose ``JITModel`` the gate decides, ``main`` by default.

When the gate's decision model picks an option with a ``reply``, the agent gets that text as the
model's answer, and when it picks one with a ``tool_call``, ``{name: <tool>, input: {...}}``, the
agent makes the call as its own. An option with neither hands the step to the LLM, and it may label
the LLM's steps that no other option fits, with ``labels: other_tool_calls`` or ``labels:
other_answers``. An option may instead ``expand`` into one candidate call of a tool per set of values
for its arguments that the call's conversation holds (see ``expand``), at most ``max_candidates`` of
them. An option with ``shadow: always`` never answers, though it keeps its action and its place in
the question, so that its picks are still compared with the LLM's.

The same option never fires twice in a row with no step of the LLM between them, unless ``repeat:
true`` allows it, for the gate or for one option, and ``max_fires`` caps how often a gate, or one of
its options, fires in a run, as a number, or ``learned``, for the cap that each version learns from
the sessions the LLM handled whole.

The LLM's step at a call a gate decides is labeled with the option it is (see ``Gate.label`` and
``Gate.label_tool_call``). Under ``label: reply``, only an answer equal to an option's reply is
labeled, and under ``label: llm``, the gate's ``labeler``, a small LLM, labels what no reply or tool
call of an option matches (see ``labels``).

Each gate's question is a choice between its options' ids, with their descriptions, and, for a gate
whose options expand, with how they expand. Its text comes from the gate's entry in
``decision_points.yaml``. The question's fingerprint covers all of these, so that a change to any of
them starts the gate's labels over, while a change to a reply, a tool call, ``repeat``, ``max_fires``,
or ``shadow`` keeps it.
"""

import re
from ..config import (
    Config as Config,
    ConfigError as ConfigError,
    LiveSettings as LiveSettings,
    load_config as load_config,
)
from ..decision.questions import DecisionQuestion as DecisionQuestion, question_for as question_for
from ..decision_points import load_decision_points as load_decision_points
from ..store import gates_hash as gates_hash
from .caps import FireCaps as FireCaps
from .expand import (
    Argument as Argument,
    CANDIDATE_SEPARATOR as CANDIDATE_SEPARATOR,
    DEFAULT_MAX_CANDIDATES as DEFAULT_MAX_CANDIDATES,
    Expansion as Expansion,
    MAX_ARGUMENTS as MAX_ARGUMENTS,
    TYPES as TYPES,
    candidate_name as candidate_name,
    includes as includes,
)
from .user_tools import (
    NO_USER_TOOLS as NO_USER_TOOLS,
    USER_TOOLS_KEY as USER_TOOLS_KEY,
    UserTools as UserTools,
    parse_user_tools as parse_user_tools,
)
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_AGENT: str
"""The agent a gate decides the calls of when it names none."""
EVERY_TURN: str
"""The ``calls`` of a gate that decides the first model call of every turn."""
EVERY_CALL: str
"""The ``calls`` of a gate that decides every model call, those that follow a tool's result too."""
STATES: tuple[str, ...]
"""What a gate's decision model reads: every message's text, or the user's newest words."""
LABELINGS: tuple[str, ...]
"""How a gate labels the LLM's steps: by an option's reply or the one id they name, by a reply only, or by its labeler
too."""
LABELED_BY: tuple[str, ...]
"""How a step got its label, which its row records as ``labeled_by``."""
OTHER_LABELS: tuple[str, ...]
"""The kinds of LLM steps that an option without an effect may label when no other option fits them."""
LEARNED: str
"""The ``max_fires`` of a cap that each version learns from the sessions the LLM handled whole."""
SHADOW_ALWAYS: str
"""The one value of an option's ``shadow``, for an option that never answers."""

@dataclass(frozen=True)
class ToolCall:
    """A tool call that an option makes when the gate's decision model picks it.

    Args:
        name: The tool's name.
        input: The call's arguments.
        types: For a candidate call, each argument's type, to which another call's value is converted
            before it is compared with this call's, or none, for values compared as they are.
    """

    name: str
    input: Mapping[str, object] = field(default_factory=dict[str, object])
    types: Mapping[str, str] = field(default_factory=dict[str, str])
    def matches(self, name: str, arguments: Mapping[str, object]) -> bool:
        """Return whether a call of the tool ``name`` with ``arguments`` is this call, with any more arguments.

        Args:
            name: The called tool's name.
            arguments: The call's arguments.

        Returns:
            Whether the names are the same and every argument of this call has the same value there,
            once converted to its type, if it has one.
        """

@dataclass(frozen=True)
class Price:
    """What a model charges, in dollars per million tokens of each kind.

    Args:
        input: Per million input tokens.
        output: Per million output tokens.
        cache_read: Per million tokens read from the prompt cache, or ``None`` when the model has no
            price for them.
        cache_write: Per million tokens written to the prompt cache, or ``None`` when the model has no
            price for them.
    """

    input: float
    output: float
    cache_read: float | None = ...
    cache_write: float | None = ...

LABELER_PROVIDERS: tuple[str, ...]
"""The providers a labeler's model may run on, each through its Strands model."""

@dataclass(frozen=True)
class Labeler:
    """The small LLM that labels a gate's steps that its options' replies and tool calls don't (``label: llm``).

    Args:
        model: The model's id, as its provider names it, such as a Bedrock model id, or ``openai/gpt-5-mini``
            for LiteLLM.
        price: What the model charges, so that its calls' tokens can be priced, or ``None`` for none.
        provider: Where the model runs, one of ``LABELER_PROVIDERS``.
    """

    model: str
    price: Price | None = ...
    provider: str = ...

@dataclass(frozen=True)
class GateOption:
    """One option of a gate, with its id, which is its name in the gate's question, and its effect.

    An option has a reply, a tool call, or neither. When the gate's decision model picks an option
    without either, the LLM takes the step.

    Args:
        id: The option's id.
        reply: The text the agent gets as the model's answer when the gate's decision model picks it.
        tool_call: The tool call the agent makes when the gate's decision model picks it.
        labels: For an option without an effect, the LLM's steps it labels when no other option fits
            them, one of ``OTHER_LABELS``, or ``None``.
        repeat: Whether the option may fire again right after it fired, or ``None`` for the gate's setting.
        max_fires: The most times the option fires in one run, ``LEARNED`` for the cap its gate's
            live version learned, or ``None`` for no limit.
        description: What the option is, or ``None``. The gate's decision model reads it beside the
            option's id, and its labeler is shown it in place of the option's effect. It is part of
            the gate's question, so changing it starts the gate's labels over.
        expand: For an option that expands into candidate calls at each model call, how it does,
            or ``None``.
        made_from: For a candidate call, the id of the option that made it, whose ``repeat`` and
            ``max_fires`` it shares, or ``None``.
        shadow: Whether the option never answers (``shadow: always``), though the gate's decision
            model still picks it, and its picks are compared with the LLM's.
    """

    id: str
    reply: str | None = ...
    tool_call: ToolCall | None = ...
    labels: str | None = ...
    repeat: bool | None = ...
    max_fires: int | str | None = ...
    description: str | None = ...
    expand: Expansion | None = ...
    made_from: str | None = ...
    shadow: bool = ...
    @property
    def shown(self) -> str:
        """What the gate's labeler is told the option is, its description, or else its effect, or else its id."""
    @property
    def fires(self) -> bool:
        """Whether the option has an effect, so that the decision model's pick of it answers the call."""
    @property
    def guarded_as(self) -> str:
        """The id the gate's guards count the option's fires by, which is the option that made it, for a candidate."""

@dataclass(frozen=True)
class Gate:
    """A decision point at an agent's model calls, as its entry in the gates file gives it.

    Args:
        name: The decision point's name.
        options: The options the agent's step is one of.
        agent: The agent whose model calls the gate decides.
        user_message: With ``calls: {user_message: ...}``, the pattern that the user's newest words in
            a turn must match for the gate to decide it, or ``None`` for every turn.
        state: What the decision model reads, one of ``STATES``.
        labeling: How the LLM's answers are labeled, one of ``LABELINGS``.
        every_call: Whether the gate decides every model call (``calls: every_call``), rather than
            the first of a turn.
        repeat: Whether an option may fire again right after it fired, with no step of the LLM between.
        max_fires: The most times the gate's options fire in one run, ``LEARNED`` for the cap its
            live version learned, or ``None`` for no limit.
        labeler: With ``label: llm``, the LLM that labels the steps the other rules don't.
        max_candidates: The most candidate calls its options that expand make at one model call, together.
        user_tools: The gates file's ``user_tools``, which every gate of the file shares. It tells
            where the user's words and a turn's start and answer are, and isn't part of the
            gate's question.
    """

    name: str
    options: tuple[GateOption, ...]
    agent: str = ...
    user_message: re.Pattern[str] | None = ...
    state: str = ...
    labeling: str = ...
    every_call: bool = ...
    repeat: bool = ...
    max_fires: int | str | None = ...
    labeler: Labeler | None = ...
    max_candidates: int = ...
    user_tools: UserTools = ...
    @property
    def learned(self) -> tuple[str, ...]:
        """The ids of the options whose ``max_fires`` each version learns, in their order."""
    @property
    def learns_caps(self) -> bool:
        """Whether the gate, or one of its options, has a ``max_fires`` that each version learns."""
    def with_caps(self, caps: FireCaps | None, live: bool) -> Gate:
        """Return the gate with each learned ``max_fires`` set from its live version's caps.

        Args:
            caps: The live version's learned caps, or ``None`` when it has none.
            live: Whether a version is live, without which nothing fires, so that no cap is needed.

        Returns:
            The gate with a number for every learned cap, from ``caps``, or 1 for a live version
            without caps, or with ``None`` for every learned cap when no version is live.
        """
    @property
    def expanded_tools(self) -> frozenset[str]:
        """The tools that the gate's options expand into calls of, which none do for most gates."""
    def at_call(self, messages: Sequence[Mapping[str, object]], offered: set[str]) -> Gate:
        """Return the gate with one model call's options, its options that expand replaced by their candidates.

        Each option that expands is replaced, in its place, by a candidate call per set of values
        that the call's conversation holds for its arguments, but none of a tool the call doesn't
        offer, and the gate's options make at most ``max_candidates`` of them, in their order.

        Args:
            messages: The model call's messages, as Strands messages.
            offered: The tools the call offers.

        Returns:
            The gate with the call's options, or the gate itself when none of its options expand.
        """
    def decides(self, newest_user_text: str, starts_turn: bool = True) -> bool:
        """Return whether the gate decides a call, by whether it starts a turn and the user's newest words.

        Args:
            newest_user_text: The user's newest words (see ``user_tools.user_words``).
            starts_turn: Whether the call is the first of a turn (see ``user_tools.starts_turn``).

        Returns:
            Whether the gate's ``calls`` take the call.
        """
    def option(self, option: str) -> GateOption:
        """Return an option by its id.

        Args:
            option: The option's id.

        Returns:
            The option.

        Raises:
            KeyError: The gate has no option of that id.
        """
    def other(self, kind: str) -> str | None:
        """Return the id of the option that labels the LLM's steps of ``kind`` that no other option is, if any.

        Args:
            kind: One of ``OTHER_LABELS``.

        Returns:
            The option's id, or ``None`` when no option labels them.
        """
    def to_label(self, step: str | tuple[str, Mapping[str, object]]) -> tuple[GateOption, ...]:
        """Return the options the gate's labeler picks from for an LLM's step that the other rules leave unlabeled.

        With ``label: llm``, an answer is asked about with the options that have a reply, and a tool
        call with the options that call its tool, each time with every option without an effect. A
        call of a tool that no option calls is never asked about. Otherwise, there are none.

        Args:
            step: The LLM's answer, or its tool call, as the tool's name and the call's arguments.

        Returns:
            The options, in the gates file's order, or none.
        """
    def label_tool_call(self, name: str, arguments: Mapping[str, object]) -> str | None:
        """Return the option a tool call of the LLM is, as its label, or ``None`` when it is none of them.

        A call is the option whose tool call it makes, with any more arguments, and when several are,
        the one that fixes the most arguments. A call of a tool that no option calls is the option
        that labels ``other_tool_calls``, if there is one. A call of a tool that options call, but
        none with these arguments, such as a message in the LLM's own words, gets no label. A call
        that matches none of a model call's candidates is another tool call, unless an option that
        doesn't expand calls its tool too.

        Args:
            name: The called tool's name.
            arguments: The call's arguments.

        Returns:
            The option's id, or ``None``.
        """
    def labeled_by(self, step: str | tuple[str, Mapping[str, object]], label: str) -> str:
        """Return how a step got its label, one of ``LABELED_BY`` but ``llm``, for its row's ``labeled_by``.

        Args:
            step: The LLM's answer, or its tool call, as the tool's name and the call's arguments.
            label: The label that ``label`` or ``label_tool_call`` gave the step.

        Returns:
            ``reply``, ``tool_call``, ``other`` (an option that labels the others), or ``id``.
        """
    def label(self, answer: str) -> str | None:
        """Return the option an answer is, as its label, or ``None`` when it is none of them or several.

        An answer is the option whose reply it equals, after spaces at its ends, or else, unless the
        gate's ``labeling`` is ``reply``, the one option whose id it names as a word, in any case.
        Under ``llm``, an answer that equals no reply gets no label here, since the gate's labeler
        labels it. An answer that names no option is the option that labels ``other_answers``, if
        there is one, and one that names several gets no label.

        Args:
            answer: The LLM's answer.

        Returns:
            The option's id, or ``None``.
        """

@dataclass(frozen=True)
class LoadedGate:
    """A gate of the JIT folder, with its question and the live settings of its decision point.

    Args:
        gate: The gate, as the gates file gives it.
        question: The question its decision model is asked.
        live: How its live version answers, from ``config.yaml`` and its entry in ``decision_points.yaml``.
    """

    gate: Gate
    question: DecisionQuestion
    live: LiveSettings

@dataclass(frozen=True)
class GatesFile:
    """A JIT folder's gates file, with each gate loaded.

    Args:
        text: The file's text.
        hash: The hash it is kept under once checked (see ``store.gates_hash``).
        gates: Its gates, in the file's order.
    """

    text: str
    hash: str
    gates: tuple[LoadedGate, ...]

def load_gates(folder: Path, config: Config | None = None) -> GatesFile | None:
    """Read a JIT folder's gates file, with each gate's question and live settings.

    A gate's question has the text of its entry in ``decision_points.yaml``, which needs an entry for
    every gate.

    Args:
        folder: The JIT folder.
        config: The folder's settings, or ``None`` to read them from its ``config.yaml``.

    Returns:
        The gates file, or ``None`` when the folder has none yet, as before the first placement.

    Raises:
        ConfigError: The gates file or ``decision_points.yaml`` can't be read or isn't valid, or
            ``decision_points.yaml`` has no entry for a gate.
    """

def gates_file(folder: Path, text: str, config: Config | None = None) -> GatesFile:
    """Load a gates file's text, such as a kept one's, with the questions and live settings the folder gives now.

    Args:
        folder: The JIT folder, whose ``decision_points.yaml`` gives each gate's question text.
        text: The gates file's text.
        config: The folder's settings, or ``None`` to read them from its ``config.yaml``.

    Returns:
        The gates file.

    Raises:
        ConfigError: The text or ``decision_points.yaml`` isn't valid, or ``decision_points.yaml`` has
            no entry for a gate.
    """

def parse_gates(text: str, name: str) -> tuple[Gate, ...]:
    """Parse a gates file's text, in the order it lists the gates.

    Args:
        text: The file's text.
        name: The file's name, which error messages give as the place of what is wrong.

    Returns:
        The gates.

    Raises:
        ConfigError: The text isn't valid YAML, names a gate twice, or has a gate or a ``user_tools``
            that isn't valid, whose error names its place in the file.
    """

def gate_question(gate: Gate, text: str | None = None) -> DecisionQuestion:
    """Return a gate's question, a choice between its options' ids, with their descriptions.

    For a gate whose options expand, each call has its own options, so the question's fingerprint
    covers how they are made instead (``options_from``), which is each option's id and description,
    how each option that expands does, and the most candidates a call has. Nothing else of an option,
    such as its reply, its tool call, or ``shadow``, is part of the question.

    Args:
        gate: The gate.
        text: The question's text, from the gate's entry in ``decision_points.yaml``, or ``None`` for
            the generic question.

    Returns:
        The question.

    Raises:
        ConfigError: The options' ids can't make a question.
    """

PRICE_KEYS: tuple[str, ...]
"""A labeler's price keys, in dollars per million tokens, of which ``input`` and ``output`` must be set."""

def labeler_setting(value: object, where: str) -> Labeler:
    """Return a labeler from its setting as plain data, such as ``config.yaml``'s ``optimize.labeler``.

    It takes what a gate's ``labeler`` takes, ``provider`` (``bedrock`` by default), ``model``, and
    ``price``.

    Args:
        value: The setting.
        where: The setting's name, for errors.

    Returns:
        The labeler.

    Raises:
        ConfigError: The setting isn't a labeler.
    """

def labeler_entry(labeler: Labeler) -> dict[str, object]:
    """Return a labeler as a gates file's ``labeler`` holds it, the inverse of ``labeler_setting``.

    Args:
        labeler: The labeler.

    Returns:
        Its ``provider``, ``model``, and, when it has one, its ``price``, without the cache prices it lacks.
    """
