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

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from .. import _yaml
from ..config import Config, ConfigError, LiveSettings, load_config
from ..decision.questions import DecisionQuestion, question_for
from ..decision_points import load_decision_points
from ..store import gates_hash
from .expand import (
    CANDIDATE_SEPARATOR,
    DEFAULT_MAX_CANDIDATES,
    MAX_ARGUMENTS,
    TYPES,
    Argument,
    Expansion,
    candidate_name,
    includes,
)
from .user_tools import NO_USER_TOOLS, USER_TOOLS_KEY, UserTools, parse_user_tools

if TYPE_CHECKING:
    from .caps import FireCaps

DEFAULT_AGENT = "main"
"""The agent a gate decides the calls of when it names none."""

EVERY_TURN = "every_turn"
"""The ``calls`` of a gate that decides the first model call of every turn."""

EVERY_CALL = "every_call"
"""The ``calls`` of a gate that decides every model call, those that follow a tool's result too."""

STATES = ("messages", "last_user_message")
"""What a gate's decision model reads: every message's text, or the user's newest words."""

LABELINGS = ("reply_or_id", "reply", "llm")
"""How a gate labels the LLM's steps: by an option's reply or the one id they name, by a reply only, or by its labeler
too."""

LABELED_BY = ("reply", "id", "tool_call", "other", "llm")
"""How a step got its label, which its row records as ``labeled_by``."""

OTHER_LABELS = ("other_tool_calls", "other_answers")
"""The kinds of LLM steps that an option without an effect may label when no other option fits them."""

LEARNED = "learned"
"""The ``max_fires`` of a cap that each version learns from the sessions the LLM handled whole."""

SHADOW_ALWAYS = "always"
"""The one value of an option's ``shadow``, for an option that never answers."""

_GATE_KEYS = {"agent", "calls", "options", "state", "label", "labeler", "repeat", "max_fires", "max_candidates"}
_OPTION_KEYS = {"id", "reply", "tool_call", "labels", "description", "repeat", "max_fires", "expand", "shadow"}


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
        return name == self.name and includes(arguments, self.input, self.types)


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
    cache_read: float | None = None
    cache_write: float | None = None


LABELER_PROVIDERS: tuple[str, ...] = ("bedrock", "anthropic", "openai", "litellm")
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
    price: Price | None = None
    provider: str = "bedrock"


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
    reply: str | None = None
    tool_call: ToolCall | None = None
    labels: str | None = None
    repeat: bool | None = None
    max_fires: int | str | None = None
    description: str | None = None
    expand: Expansion | None = None
    made_from: str | None = None
    shadow: bool = False

    @property
    def shown(self) -> str:
        """What the gate's labeler is told the option is, its description, or else its effect, or else its id."""
        if self.description is not None:
            return self.description
        if self.reply is not None:
            return f"the answer {self.reply!r}"
        if self.tool_call is not None:
            return f"the call {self.tool_call.name}({json.dumps(dict(self.tool_call.input), sort_keys=True)})"
        return self.id

    @property
    def fires(self) -> bool:
        """Whether the option has an effect, so that the decision model's pick of it answers the call."""
        return self.reply is not None or self.tool_call is not None

    @property
    def guarded_as(self) -> str:
        """The id the gate's guards count the option's fires by, which is the option that made it, for a candidate."""
        return self.id if self.made_from is None else self.made_from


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
    agent: str = DEFAULT_AGENT
    user_message: re.Pattern[str] | None = None
    state: str = "messages"
    labeling: str = "reply_or_id"
    every_call: bool = False
    repeat: bool = False
    max_fires: int | str | None = None
    labeler: Labeler | None = None
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    user_tools: UserTools = NO_USER_TOOLS

    @property
    def learned(self) -> tuple[str, ...]:
        """The ids of the options whose ``max_fires`` each version learns, in their order."""
        return tuple(option.id for option in self.options if option.max_fires == LEARNED)

    @property
    def learns_caps(self) -> bool:
        """Whether the gate, or one of its options, has a ``max_fires`` that each version learns."""
        return self.max_fires == LEARNED or bool(self.learned)

    def with_caps(self, caps: FireCaps | None, live: bool) -> Gate:
        """Return the gate with each learned ``max_fires`` set from its live version's caps.

        Args:
            caps: The live version's learned caps, or ``None`` when it has none.
            live: Whether a version is live, without which nothing fires, so that no cap is needed.

        Returns:
            The gate with a number for every learned cap, from ``caps``, or 1 for a live version
            without caps, or with ``None`` for every learned cap when no version is live.
        """
        if not self.learns_caps:
            return self

        def cap(learned: int) -> int | None:
            return learned if live else None

        options = tuple(
            replace(option, max_fires=cap(caps.options.get(option.id, 1) if caps else 1))
            if option.max_fires == LEARNED
            else option
            for option in self.options
        )
        gate_cap = cap(caps.gate if caps else 1) if self.max_fires == LEARNED else self.max_fires
        return replace(self, options=options, max_fires=gate_cap)

    @property
    def expanded_tools(self) -> frozenset[str]:
        """The tools that the gate's options expand into calls of, which none do for most gates."""
        return frozenset(option.expand.tool for option in self.options if option.expand is not None)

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
        if not self.expanded_tools:
            return self
        options: list[GateOption] = []
        left = self.max_candidates
        for option in self.options:
            if option.expand is None:
                options.append(option)
                continue
            if option.expand.tool not in offered:
                continue
            for arguments in option.expand.candidates(messages, left):
                name = candidate_name(option.id, option.expand.tool, arguments)
                call = ToolCall(option.expand.tool, arguments, option.expand.types)
                options.append(replace(option, id=name, tool_call=call, expand=None, made_from=option.id))
                left -= 1
        return replace(self, options=tuple(options))

    def decides(self, newest_user_text: str, starts_turn: bool = True) -> bool:
        """Return whether the gate decides a call, by whether it starts a turn and the user's newest words.

        Args:
            newest_user_text: The user's newest words (see ``user_tools.user_words``).
            starts_turn: Whether the call is the first of a turn (see ``user_tools.starts_turn``).

        Returns:
            Whether the gate's ``calls`` take the call.
        """
        if self.every_call:
            return True
        return starts_turn and (self.user_message is None or self.user_message.search(newest_user_text) is not None)

    def option(self, option: str) -> GateOption:
        """Return an option by its id.

        Args:
            option: The option's id.

        Returns:
            The option.

        Raises:
            KeyError: The gate has no option of that id.
        """
        for found in self.options:
            if found.id == option:
                return found
        raise KeyError(option)

    def other(self, kind: str) -> str | None:
        """Return the id of the option that labels the LLM's steps of ``kind`` that no other option is, if any.

        Args:
            kind: One of ``OTHER_LABELS``.

        Returns:
            The option's id, or ``None`` when no option labels them.
        """
        return next((option.id for option in self.options if option.labels == kind), None)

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
        if self.labeling != "llm":
            return ()
        if isinstance(step, str):
            kind = [option for option in self.options if option.reply is not None]
        else:
            # A candidate call is never asked about, since a call that is none of them is another tool call.
            kind = [
                option
                for option in self.options
                if option.tool_call and option.made_from is None and option.tool_call.name == step[0]
            ]
            if not kind:
                return ()
        return tuple(option for option in self.options if option in kind or not option.fires)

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
        matched = [option for option in self.options if option.tool_call and option.tool_call.matches(name, arguments)]
        if matched:
            widest = max(len(option.tool_call.input) for option in matched if option.tool_call)
            best = [option.id for option in matched if option.tool_call and len(option.tool_call.input) == widest]
            return best[0] if len(best) == 1 else None
        if any(
            option.tool_call and option.made_from is None and option.tool_call.name == name for option in self.options
        ):
            return None
        return self.other("other_tool_calls")

    def labeled_by(self, step: str | tuple[str, Mapping[str, object]], label: str) -> str:
        """Return how a step got its label, one of ``LABELED_BY`` but ``llm``, for its row's ``labeled_by``.

        Args:
            step: The LLM's answer, or its tool call, as the tool's name and the call's arguments.
            label: The label that ``label`` or ``label_tool_call`` gave the step.

        Returns:
            ``reply``, ``tool_call``, ``other`` (an option that labels the others), or ``id``.
        """
        option = self.option(label)
        if option.labels is not None:
            return "other"
        if isinstance(step, str):
            return "reply" if option.reply is not None and step.strip() == option.reply.strip() else "id"
        return "tool_call"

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
        text = answer.strip()
        for option in self.options:
            if option.reply is not None and text == option.reply.strip():
                return option.id
        if self.labeling == "llm":
            return None
        if self.labeling == "reply_or_id":
            named = [
                option.id
                for option in self.options
                if re.search(rf"(?<!\w){re.escape(option.id)}(?!\w)", text, re.IGNORECASE) is not None
            ]
            if len(named) == 1:
                return named[0]
            if named:
                return None
        return self.other("other_answers")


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
    settings = config or load_config(folder)
    path = folder / settings.gates
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"{settings.gates}: can't be read ({error})") from error
    return gates_file(folder, text, settings)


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
    settings = config or load_config(folder)
    points = load_decision_points(folder, settings)
    loaded: list[LoadedGate] = []
    for gate in parse_gates(text, settings.gates):
        try:
            entry = points.point(gate.name)
        except ConfigError as error:
            raise ConfigError(f"{error}, so the gate {gate.name} has no entry there") from error
        loaded.append(LoadedGate(gate, gate_question(gate, entry.question), entry.live))
    return GatesFile(text, gates_hash(text), tuple(loaded))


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
    node = _yaml.Node(_yaml.load(text, name), name)
    node.mapping(allowed={"gates", USER_TOOLS_KEY}, required={"gates"})
    tools = parse_user_tools(node.get(USER_TOOLS_KEY))
    entries = node.get("gates")
    found = [] if entries is None else entries.entries()
    if not found:
        raise (node if entries is None else entries).error("must name at least one gate")
    return tuple(replace(_gate(gate, entry), user_tools=tools) for gate, entry in found)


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
    try:
        # A Literal of the options' ids, the type whose question is a choice between them.
        options = cast("object", Literal[tuple(option.id for option in gate.options)])  # pyright: ignore[reportInvalidTypeForm]
        question = question_for(options)
    except TypeError as error:
        raise ConfigError(f"gates.{gate.name}.options: {error}") from error
    question = replace(question, descriptions=tuple(option.description for option in gate.options))
    if gate.expanded_tools:
        question = replace(question, options_from=_options_from(gate))
    if text is not None:
        question = replace(question, text=text)
    return question


def _options_from(gate: Gate) -> str:
    """Return how a gate whose options expand makes each call's options, as JSON, for its question's fingerprint."""
    options: list[dict[str, object]] = []
    for option in gate.options:
        entry: dict[str, object] = {"id": option.id, "description": option.description}
        if option.expand is not None:
            entry["expand"] = option.expand.settings()
        options.append(entry)
    return json.dumps({"options": options, "max_candidates": gate.max_candidates}, sort_keys=True, ensure_ascii=False)


def _gate(name: str, node: _yaml.Node) -> Gate:
    """Return a gate from its entry in the gates file."""
    if not name.isidentifier():
        raise node.error("a gate's name must be a decision point's name, which is an identifier")
    node.mapping(allowed=_GATE_KEYS, required={"calls", "options"})
    agent = node.get("agent")
    calls = node.get("calls")
    if calls is None:
        raise node.error("calls: must be set")
    user_message: re.Pattern[str] | None = None
    every_call = calls.value == EVERY_CALL
    if isinstance(calls.value, Mapping):
        calls.mapping(allowed={"user_message"}, required={"user_message"})
        pattern = calls.get("user_message")
        if pattern is None:
            raise calls.error("user_message: must be set")
        try:
            user_message = re.compile(pattern.string())
        except re.error as error:
            raise pattern.error(f"not a valid regular expression ({error})") from error
    elif calls.string() not in (EVERY_TURN, EVERY_CALL):
        raise calls.error(f"must be {EVERY_TURN}, {EVERY_CALL}, or {{user_message: <regex>}}")
    options_node = node.get("options")
    if options_node is None:
        raise node.error("options: must list at least 2 options with distinct ids")
    options = [_option(item) for item in options_node.items()]
    ids = [option.id for option in options]
    if len(options) < 2 or len(set(ids)) != len(ids):
        raise options_node.error("must list at least 2 options with distinct ids")
    for kind in OTHER_LABELS:
        if sum(option.labels == kind for option in options) > 1:
            raise options_node.error(f"more than one option labels {kind}")
    state = node.get("state")
    state_name = "messages" if state is None else state.string()
    if state_name not in STATES:
        raise node.error(f"state: must be one of {list(STATES)}, got {state_name!r}")
    label = node.get("label")
    labeling = "reply_or_id" if label is None else label.string()
    if labeling not in LABELINGS:
        raise node.error(f"label: must be one of {list(LABELINGS)}, got {labeling!r}")
    labeler = _labeler(node.get("labeler"))
    if (labeling == "llm") != (labeler is not None):
        raise node.error("label: llm needs a labeler, and a labeler needs label: llm")
    if labeler is not None and "uncertain" in ids:
        raise options_node.error("an option's id can't be 'uncertain' with label: llm, since the labeler answers it")
    if any(option.expand is not None for option in options):
        if not every_call:
            raise options_node.error(
                f"an option that expands needs calls: {EVERY_CALL}, since its candidates are the LLM's tool calls"
            )
        if any(CANDIDATE_SEPARATOR in option_id for option_id in ids):
            raise options_node.error(
                f"an option's id can't have {CANDIDATE_SEPARATOR!r} in a gate whose options expand, since a "
                "candidate's name has it"
            )
    max_candidates = _count(node, "max_candidates")
    return Gate(
        name,
        tuple(options),
        agent=DEFAULT_AGENT if agent is None else agent.string(),
        user_message=user_message,
        state=state_name,
        labeling=labeling,
        every_call=every_call,
        repeat=_flag(node, "repeat") or False,
        max_fires=_fires(node),
        labeler=labeler,
        max_candidates=DEFAULT_MAX_CANDIDATES if max_candidates is None else max_candidates,
    )


def _labeler(node: _yaml.Node | None) -> Labeler | None:
    """Return a gate's labeler from its ``labeler`` setting, or ``None`` when it has none."""
    if node is None:
        return None
    node.mapping(allowed={"model", "price", "provider"}, required={"model"})
    model, price, where = node.get("model"), node.get("price"), node.get("provider")
    if model is None:
        raise node.error("model: must be set")
    provider = "bedrock" if where is None else where.string()
    if where is not None and provider not in LABELER_PROVIDERS:
        raise where.error(f"must be one of {', '.join(LABELER_PROVIDERS)}, got {provider!r}")
    if price is None:
        return Labeler(model.string(), provider=provider)
    price.mapping(allowed={"input", "output", "cache_read", "cache_write"}, required={"input", "output"})
    values: dict[str, float | None] = {}
    for key in ("input", "output", "cache_read", "cache_write"):
        found = price.get(key)
        if found is not None and (isinstance(found.value, bool) or not isinstance(found.value, int | float)):
            raise found.error(f"must be a number of dollars per million tokens, got {found.value!r}")
        values[key] = None if found is None else float(cast("float", found.value))
    return Labeler(
        model.string(),
        Price(
            cast("float", values["input"]), cast("float", values["output"]), values["cache_read"], values["cache_write"]
        ),
        provider,
    )


PRICE_KEYS: tuple[str, ...] = ("input", "output", "cache_read", "cache_write")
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
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping of provider, model, and price, or null, got {value!r}")
    found = cast("dict[str, object]", value)
    unknown = sorted(str(key) for key in found if key not in {"provider", "model", "price"})
    if unknown:
        raise ConfigError(f"{where} has settings it doesn't know: {', '.join(unknown)} (known: model, price, provider)")
    model, provider, price = found.get("model"), found.get("provider", "bedrock"), found.get("price")
    if not isinstance(model, str) or not model:
        raise ConfigError(f"{where}.model must be the model's id, got {model!r}")
    if provider not in LABELER_PROVIDERS:
        raise ConfigError(f"{where}.provider must be one of {', '.join(LABELER_PROVIDERS)}, got {provider!r}")
    if price is None:
        return Labeler(model, provider=cast("str", provider))
    if not isinstance(price, dict) or not {"input", "output"} <= set(price) or not set(price) <= set(PRICE_KEYS):
        raise ConfigError(
            f"{where}.price must be a mapping of input, output, and optionally cache_read and cache_write"
        )
    values = cast("dict[str, object]", price)
    for key, amount in values.items():
        if isinstance(amount, bool) or not isinstance(amount, int | float):
            raise ConfigError(f"{where}.price.{key} must be a number of dollars per million tokens, got {amount!r}")
    numbers = {key: float(cast("float", amount)) for key, amount in values.items()}
    priced = Price(numbers["input"], numbers["output"], numbers.get("cache_read"), numbers.get("cache_write"))
    return Labeler(model, priced, cast("str", provider))


def labeler_entry(labeler: Labeler) -> dict[str, object]:
    """Return a labeler as a gates file's ``labeler`` holds it, the inverse of ``labeler_setting``.

    Args:
        labeler: The labeler.

    Returns:
        Its ``provider``, ``model``, and, when it has one, its ``price``, without the cache prices it lacks.
    """
    entry: dict[str, object] = {"provider": labeler.provider, "model": labeler.model}
    if labeler.price is not None:
        prices = (labeler.price.input, labeler.price.output, labeler.price.cache_read, labeler.price.cache_write)
        entry["price"] = {key: amount for key, amount in zip(PRICE_KEYS, prices, strict=True) if amount is not None}
    return entry


def _option(item: _yaml.Node) -> GateOption:
    """Return a gate's option from its entry in the gates file."""
    item.mapping(allowed=_OPTION_KEYS, required={"id"})
    option_id, reply, call, labels = item.get("id"), item.get("reply"), item.get("tool_call"), item.get("labels")
    description, expand, shadow = item.get("description"), item.get("expand"), item.get("shadow")
    if option_id is None:
        raise item.error("id: must be set")
    if not isinstance(option_id.value, str):
        raise option_id.error(f'must be a string, got {option_id.value!r} (quote it, as in id: "1")')
    if reply is not None and call is not None:
        raise item.error("an option has a reply or a tool call, not both")
    if expand is not None and (reply is not None or call is not None or labels is not None):
        raise item.error("an option that expands has no reply, tool call, or labels")
    tool_call: ToolCall | None = None
    if call is not None:
        call.mapping(allowed={"name", "input"}, required={"name"})
        name, arguments = call.get("name"), call.get("input")
        if name is None:
            raise call.error("name: must be set")
        if arguments is not None and not isinstance(arguments.value, Mapping):
            raise arguments.error("must be a mapping of the call's arguments")
        values = {} if arguments is None else dict(cast("Mapping[str, object]", arguments.value))
        tool_call = ToolCall(name.string(), values)
    labels_kind: str | None = None
    if labels is not None:
        labels_kind = labels.string()
        if labels_kind not in OTHER_LABELS:
            raise labels.error(f"must be one of {list(OTHER_LABELS)}, got {labels_kind!r}")
        if reply is not None or tool_call is not None:
            raise labels.error("only an option without a reply or a tool call labels the LLM's other steps")
    if shadow is not None and shadow.value != SHADOW_ALWAYS:
        raise shadow.error(f"must be {SHADOW_ALWAYS}, for an option that never answers, got {shadow.value!r}")
    return GateOption(
        option_id.string(),
        None if reply is None else reply.string(),
        tool_call,
        labels_kind,
        _flag(item, "repeat"),
        _fires(item),
        None if description is None else description.string(),
        None if expand is None else _expansion(expand),
        shadow=shadow is not None,
    )


def _expansion(node: _yaml.Node) -> Expansion:
    """Return how an option expands, from its ``expand`` setting."""
    node.mapping(allowed={"tool", "arguments"}, required={"tool", "arguments"})
    tool, arguments = node.get("tool"), node.get("arguments")
    if tool is None or arguments is None:
        raise node.error("tool and arguments: must be set")
    entries = arguments.entries()
    if not 1 <= len(entries) <= MAX_ARGUMENTS:
        raise arguments.error(f"must name 1 to {MAX_ARGUMENTS} arguments, got {len(entries)}")
    found: list[Argument] = []
    for name, setting in entries:
        if setting.value is None:
            found.append(Argument(name))
            continue
        setting.mapping(allowed={"keys", "pattern", "type"})
        keys, pattern, kind = setting.get("keys"), setting.get("pattern"), setting.get("type")
        compiled: re.Pattern[str] | None = None
        if pattern is not None:
            try:
                compiled = re.compile(pattern.string())
            except re.error as error:
                raise pattern.error(f"not a valid regular expression ({error})") from error
        found.append(
            Argument(
                name,
                () if keys is None else keys.strings(),
                compiled,
                "string" if kind is None else kind.choice(TYPES),
            )
        )
    return Expansion(tool.string(), tuple(found))


def _flag(node: _yaml.Node, key: str) -> bool | None:
    """Return a setting that is a boolean, or ``None`` when it isn't set."""
    found = node.get(key)
    if found is None:
        return None
    if not isinstance(found.value, bool):
        raise found.error(f"must be true or false, got {found.value!r}")
    return found.value


def _fires(node: _yaml.Node) -> int | str | None:
    """Return a ``max_fires`` setting, a positive integer or ``LEARNED``, or ``None`` when it isn't set."""
    found = node.get("max_fires")
    if found is not None and found.value == LEARNED:
        return LEARNED
    if found is not None and (isinstance(found.value, bool) or not isinstance(found.value, int) or found.value < 1):
        raise found.error(f"must be a positive integer or {LEARNED}, got {found.value!r}")
    return _count(node, "max_fires")


def _count(node: _yaml.Node, key: str) -> int | None:
    """Return a setting that is a positive integer, or ``None`` when it isn't set."""
    found = node.get(key)
    if found is None:
        return None
    if isinstance(found.value, bool) or not isinstance(found.value, int) or found.value < 1:
        raise found.error(f"must be a positive integer, got {found.value!r}")
    return found.value
