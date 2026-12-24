"""How much of the LLM's work a gates file would cover, measured on recorded runs.

``coverage`` replays each step of the runs (see ``conversations``) through the gates of a gates
file, as they decide at run time. The first gate whose agent and calls take a step decides it, with
the step's own options, an option that expands becoming one candidate per set of values the
conversation holds. The LLM's step is then labeled as at run time, by the gate's rules first, and,
under ``label: llm``, by the gate's labeler, an LLM, for a step the rules leave. A step is
**covered** when its label is an option that acts (a reply or a tool call), so that a decision model
could take it, and the share of covered steps among those a gate decides is the file's coverage.

A step that a decision model took, or a turn it answered, isn't the LLM's work, so it is decided but
never labeled or covered (``by_model``). A step inside a turn that a covered turn's option replaces
is decided and labeled, but covers nothing, since it wouldn't happen once the option answers the
turn, so no step's cost counts twice.

The labeler is asked only with ``labeler``. Its answers are kept in a ``cache``, by the step and the
options it was asked with (``label_key``), so that scoring another gates file asks only about what
changed. A call that fails is tried again after a wait (``RETRY_WAITS``), and one that fails every
try leaves its step unlabeled, counted apart, and not cached. Once ``DOWN_AFTER`` steps in a row
have failed every try, the labeler counts as down, and the remaining steps go unlabeled without
asking (``labeler_skipped``), so that an outage doesn't make each step wait out its retries. An
answer in another shape than the question's (``StructuredOutputException``), which a provider
without strict mode can give, shows that the labeler is up, so it is no failure: its step gets no
label, and is counted apart (``labeler_malformed``). It is kept in the cache as ``MALFORMED``, so that
the update's later tries don't ask again, and ``kept_answers`` leaves it out of what the update keeps,
so that the next update does, since such an answer is often a one-off. The tokens
of a call that raises, for either reason, aren't known, so its cost isn't counted, and it reaches
AutoHelix's usage file with no cost, which marks the update's total as incomplete.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from strands.decisions import DecisionModel
from strands.types.exceptions import StructuredOutputException

from ..decision.jobs import CostSettings
from ..gates.file import Gate, GateOption, Labeler
from ..gates.labels import Step as Taken
from ..gates.labels import ask_labeler, build_labeler
from ..records import RunRecord
from .conversations import Decided, Step, decided_steps, steps

_log = logging.getLogger(__name__)

type Labelers = Callable[[Gate], DecisionModel]
"""Builds a gate's labeler, as ``gates.labels.build_labeler`` does from the gate's ``labeler``."""

RETRY_WAITS: tuple[float, ...] = (1.0, 4.0)
"""The seconds to wait before each retry of a labeler call that failed, so that a brief outage labels every step."""

DOWN_AFTER = 3
"""The steps in a row whose labeler calls failed every try, after which the labeler counts as down."""

USAGE_SOURCE = "ai_functions.experimental.jit.optimize.coverage"
"""The ``source`` of the labeler's calls in AutoHelix's usage file."""


@dataclass
class RunCover:
    """What one gate decides of one run, and what the steps it covers cost the LLM.

    Args:
        steps: The run's steps the gate decides.
        covered: Those labeled with an option that acts.
        dollars: What the covered steps' model calls cost, at the recipe's prices, or ``None`` when it
            has none.
        tokens: Their input and output tokens.
        by_option: The covered steps' numbers by the option that labels them, a candidate counting as
            the option it came from, which a gates file's score rates one by one.
    """

    steps: int = 0
    covered: int = 0
    dollars: float | None = None
    tokens: int = 0
    by_option: dict[str, RunCover] = field(default_factory=dict[str, "RunCover"])

    def add(self, cost: Mapping[str, object], prices: CostSettings | None) -> None:
        """Add a covered step's model call to the dollars and the tokens.

        Args:
            cost: The call's ``cost``, with its tokens, as its record has it.
            prices: The recipe's ``cost`` section, or ``None``.
        """
        dollars = step_dollars(cost, prices)
        if dollars is not None:
            self.dollars = (self.dollars or 0.0) + dollars
        for kind in ("input_tokens", "output_tokens"):
            count = cost.get(kind)
            self.tokens += count if isinstance(count, int) else 0


@dataclass
class GateCoverage:
    """What one gate decides of the runs, and how its options label the LLM's steps.

    Args:
        gate: The gate's name.
        steps: The steps it decides.
        covered: The steps labeled with an option that acts.
        unlabeled: The steps the LLM took that were left without a label.
        by_model: The steps it decides that a decision model took or answered, which get no label.
        labels: How many steps each label got, by option, a candidate counting as the option it came from.
        by_run: What it decides and covers of each run, by the run's id.
        turn_starts: The steps it decides that start a turn.
        words: The user's newest words at the first step it decides, for checking ``user_tools``.
        answer: For a gate of turns, the first answer of a turn it decides.
        passed: The tool calls that a pass-through labels, by the call and its arguments, which repeat word
            for word.
        passed_messages: The LLM's messages to the user that a pass-through labels, at most one of each run,
            up to ``PASSED_MESSAGES``, since a message is worded anew each time, so that a question the LLM
            asks again and again in its own words can be seen and given an option.
        passed_message_count: How many of those messages there were, sampled or not.
    """

    gate: str
    steps: int = 0
    covered: int = 0
    unlabeled: int = 0
    by_model: int = 0
    labels: Counter[str] = field(default_factory=Counter[str])
    by_run: dict[str, RunCover] = field(default_factory=dict[str, RunCover])
    turn_starts: int = 0
    words: str | None = None
    answer: Taken | None = None
    passed: Counter[str] = field(default_factory=Counter[str])
    passed_messages: dict[str, str] = field(default_factory=dict[str, str])
    passed_message_count: int = 0

    @property
    def share(self) -> float:
        """The covered share of the steps the gate decides, 0 when it decides none."""
        return self.covered / self.steps if self.steps else 0.0


@dataclass
class Coverage:
    """What a gates file covers of the runs, each gate's numbers, the steps no gate decides, and the labeler's cost.

    Args:
        gates: Each gate's coverage, in the file's order.
        runs: The runs read.
        undecided: The steps no gate decides.
        labeler_calls: The labeler's calls that answered, not counting answers from the cache.
        labeler_failures: The labeler's calls that failed every try, whose steps are unlabeled.
        labeler_malformed: The labeler's calls that answered in another shape than the question's, whose
            steps are unlabeled, and which don't count toward ``DOWN_AFTER``.
        labeler_dollars: What the calls that answered cost, for the labelers with a price.
        labeler_skipped: The steps left unlabeled without asking, since the labeler was down by then.
        failed_in_a_row: The steps in a row, so far, whose labeler calls failed every try.
        run_ids: The runs' ids, in their order.
        all_steps: Every step of the runs, those no gate decides included.
        untokened: The steps whose model call recorded no tokens.
    """

    gates: list[GateCoverage]
    runs: int = 0
    undecided: int = 0
    labeler_calls: int = 0
    labeler_failures: int = 0
    labeler_malformed: int = 0
    labeler_dollars: float = 0.0
    labeler_skipped: int = 0
    failed_in_a_row: int = 0
    run_ids: list[str] = field(default_factory=list[str])
    all_steps: int = 0
    untokened: int = 0

    @property
    def labeler_down(self) -> bool:
        """Whether ``DOWN_AFTER`` steps in a row failed every try, after which the labeler isn't asked."""
        return self.failed_in_a_row >= DOWN_AFTER

    @property
    def steps(self) -> int:
        """The steps the gates decide."""
        return sum(gate.steps for gate in self.gates)

    @property
    def covered(self) -> int:
        """The steps labeled with an option that acts."""
        return sum(gate.covered for gate in self.gates)

    @property
    def share(self) -> float:
        """The covered share of the steps the gates decide, 0 when they decide none."""
        return self.covered / self.steps if self.steps else 0.0


MALFORMED = False
"""The cache's value for a step whose labeler answered in another shape, no label within the update that asked."""


def kept_answers(cache: Mapping[str, str | bool | None]) -> dict[str, str | None]:
    """Return the labeler's answers an update keeps for the next, those in another shape left out.

    Args:
        cache: The answers of the update, by ``label_key``.

    Returns:
        The answers to keep.
    """
    return {key: value for key, value in cache.items() if not isinstance(value, bool)}


def label_key(gate: Gate, options: Sequence[GateOption], step: Taken, newest: str) -> str:
    """Return the cache key of a labeler's answer, from everything the labeler's call depends on.

    That is the gate, its labeler's provider and model, the options the labeler picks from with what
    it is told each is, the step, and the user's newest words, so that a try that changes only an
    option's description asks the labeler again, and one model's name on two providers is two
    labelers.

    Args:
        gate: The gate.
        options: The options the labeler picks from.
        step: The LLM's answer, or its tool call.
        newest: The user's newest words, which the labeler reads with the step.

    Returns:
        The key, as JSON.
    """
    shown: object = step if isinstance(step, str) else [step[0], dict(step[1])]
    labeler = None if gate.labeler is None else [gate.labeler.provider, gate.labeler.model]
    listed = [[option.id, option.shown] for option in options]
    return json.dumps([gate.name, labeler, listed, shown, newest], sort_keys=True, ensure_ascii=False)


def step_dollars(cost: object, prices: CostSettings | None) -> float | None:
    """Return what a model call cost at the recipe's prices of the LLM, or ``None`` when it has no prices or tokens.

    Args:
        cost: The call's ``cost``, with its tokens, as its record has it.
        prices: The recipe's ``cost`` section, or ``None``.

    Returns:
        The dollars.
    """
    if prices is None or prices.llm_input_per_million is None or prices.llm_output_per_million is None:
        return None
    tokens = cost if isinstance(cost, dict) else {}
    pairs = [
        (tokens.get("input_tokens"), prices.llm_input_per_million),
        (tokens.get("output_tokens"), prices.llm_output_per_million),
        (tokens.get("cache_read_tokens"), prices.llm_cache_read_per_million),
        (tokens.get("cache_write_tokens"), prices.llm_cache_write_per_million),
    ]
    if not isinstance(pairs[0][0], int):
        return None
    return sum(count * price / 1e6 for count, price in pairs if isinstance(count, int) and price is not None)


def labeler_dollars(labeler: Labeler | None, tokens: dict[str, int]) -> float | None:
    """Return what a labeler call cost at its price, or ``None`` when the labeler has none.

    Args:
        labeler: The gate's labeler.
        tokens: The call's tokens.

    Returns:
        The dollars.
    """
    if labeler is None or labeler.price is None:
        return None
    price = labeler.price
    found = tokens.get("input_tokens", 0) * price.input + tokens.get("output_tokens", 0) * price.output
    found += tokens.get("cache_read_tokens", 0) * (price.cache_read or 0.0)
    found += tokens.get("cache_write_tokens", 0) * (price.cache_write or 0.0)
    return found / 1e6


async def coverage(
    gates: Sequence[Gate],
    records: Iterable[RunRecord],
    labeler: Labelers | None = None,
    cache: MutableMapping[str, str | bool | None] | None = None,
    usage: Path | None = None,
    prices: CostSettings | None = None,
) -> Coverage:
    """Measure what the gates would cover of the runs' steps.

    Args:
        gates: The gates, in the gates file's order.
        records: The runs' records.
        labeler: Builds a gate's labeler, to label the steps the gate's rules don't under ``label:
            llm``, or ``None`` to ask no LLM.
        cache: The labeler's answers so far, by ``label_key``, which this reads and adds to.
        usage: AutoHelix's usage file, to which each labeler call and its cost is appended, or ``None``.
        prices: The recipe's ``cost`` section, which prices the LLM's tokens, or ``None``.

    Returns:
        The coverage.
    """
    result = Coverage([GateCoverage(gate.name) for gate in gates])
    built: dict[str, DecisionModel] = {}
    answers: MutableMapping[str, str | bool | None] = {} if cache is None else cache
    for record in records:
        found = steps(record)
        result.runs += 1
        result.run_ids.append(record.run)
        by_position = {decided.position: decided for decided in decided_steps(gates, found)}
        # The last step that a covered turn's option replaces, whose cost that turn counts already.
        replaced = -1
        for position, step in enumerate(found):
            result.all_steps += 1
            if not isinstance(step.cost.get("input_tokens"), int):
                result.untokened += 1
            decided = by_position.get(position)
            if decided is None:
                result.undecided += 1
                continue
            replaced = await _decide(
                gates[decided.gate],
                result,
                found,
                decided,
                replaced,
                labeler,
                built,
                answers,
                usage,
                record.run,
                prices,
            )
    return result


async def _decide(
    gate: Gate,
    result: Coverage,
    found: Sequence[Step],
    decided: Decided,
    replaced: int,
    labeler: Labelers | None,
    built: dict[str, DecisionModel],
    answers: MutableMapping[str, str | bool | None],
    usage: Path | None,
    run: str,
    prices: CostSettings | None,
) -> int:
    """Label a decided step by the step that answers it, count it, and return the last step a covered turn replaces."""
    numbers = result.gates[decided.gate]
    at_call = decided.at_call
    numbers.steps += 1
    numbers.turn_starts += decided.starts
    if numbers.words is None:
        numbers.words = decided.words
    in_run = numbers.by_run.setdefault(run, RunCover())
    in_run.steps += 1
    if decided.answer is None:
        # A turn that ends without an answer has no label, as at run time.
        numbers.unlabeled += 1
        return replaced
    if not decided.labeled:
        numbers.by_model += 1
        return max(replaced, decided.span[-1])
    taken = found[decided.answer].taken
    if not gate.every_call and numbers.answer is None:
        numbers.answer = taken
    label = await step_label(gate, decided.at_call, taken, decided.words, labeler, built, answers, result, usage)
    if label is None:
        numbers.unlabeled += 1
        return replaced
    option = at_call.option(label)
    name = option.made_from or option.id
    numbers.labels[name] += 1
    if option.labels is not None:
        message = _message(gate, taken)
        if message is None:
            numbers.passed[_shown(taken)] += 1
        else:
            numbers.passed_message_count += 1
            if run not in numbers.passed_messages and len(numbers.passed_messages) < PASSED_MESSAGES:
                numbers.passed_messages[run] = message
    if not option.fires or decided.position <= replaced:
        # A step inside a covered turn wouldn't happen once the turn's option answers it, so it covers nothing.
        return replaced
    numbers.covered += 1
    in_run.covered += 1
    by_option = in_run.by_option.setdefault(name, RunCover())
    by_option.covered += 1
    for position in decided.span:
        if position <= replaced:
            continue
        in_run.add(found[position].cost, prices)
        by_option.add(found[position].cost, prices)
    return max(replaced, decided.span[-1])


async def step_label(
    gate: Gate,
    at_call: Gate,
    taken: Taken,
    words: str,
    labeler: Labelers | None,
    built: dict[str, DecisionModel],
    answers: MutableMapping[str, str | bool | None],
    result: Coverage,
    usage: Path | None,
) -> str | None:
    """Label the LLM's step at a call by the gate's rules, and by its labeler for a step the rules leave.

    Args:
        gate: The gate, whose ``labeler`` says whether it has one.
        at_call: The gate with the call's own options (see ``Gate.at_call``).
        taken: The LLM's step, its tool call as its name and arguments, or else its text.
        words: The user's newest words at the call, which the labeler reads with the step.
        labeler: Builds a gate's labeler, or ``None`` to ask no LLM.
        built: The labelers built so far, by gate, which this adds to.
        answers: The labeler's answers so far, by ``label_key``, which this reads and adds to.
        result: The coverage that counts the labeler's calls, failures, and skipped steps.
        usage: AutoHelix's usage file, or ``None``.

    Returns:
        The label, the name of one of the call's options, or ``None`` when the step gets none.
    """
    label = at_call.label(taken) if isinstance(taken, str) else at_call.label_tool_call(*taken)
    candidates = at_call.to_label(taken) if label is None else ()
    if not candidates or labeler is None or gate.labeler is None:
        return label
    key = label_key(at_call, candidates, taken, words)
    if key in answers:
        found = answers[key]
        return found if isinstance(found, str) else None
    if result.labeler_down:
        result.labeler_skipped += 1
        return None
    answered, label = await _ask(at_call, candidates, taken, words, labeler, built, result, usage)
    if answered:
        answers[key] = label
    return label if isinstance(label, str) else None


async def _ask(
    gate: Gate,
    candidates: Sequence[GateOption],
    step: Taken,
    newest: str,
    labeler: Labelers,
    built: dict[str, DecisionModel],
    result: Coverage,
    usage: Path | None,
) -> tuple[bool, str | bool | None]:
    """Ask the gate's labeler about a step, counting the call and its cost, and return whether it answered, and how."""
    if gate.name not in built:
        built[gate.name] = labeler(gate)
    failure: Exception | None = None
    for wait in (0.0, *RETRY_WAITS):
        if failure is not None:
            await asyncio.sleep(wait)
        # Each try is a call of its own, which costs what it costs, so each is reported apart.
        call = uuid.uuid4().hex
        _report_usage(usage, call, None)
        try:
            answered = await ask_labeler(built[gate.name], gate, candidates, step, newest)
        except StructuredOutputException as error:
            # The labeler is up, and answered in another shape, so the step has no label, and asking goes on.
            result.labeler_malformed += 1
            result.failed_in_a_row = 0
            _log.warning(
                "the labeler of the gate %s answered in another shape, so the step gets no label (%s)", gate.name, error
            )
            return True, MALFORMED
        except Exception as error:  # noqa: BLE001 -- a labeler that fails is tried again, then leaves no label
            failure = error
            continue
        dollars = labeler_dollars(gate.labeler, answered.tokens)
        result.labeler_calls += 1
        result.labeler_dollars += dollars or 0.0
        result.failed_in_a_row = 0
        _report_usage(usage, call, dollars)
        return True, answered.label
    result.failed_in_a_row += 1
    _log.warning(
        "the labeler of the gate %s failed %d times, so the step gets no label (%s)",
        gate.name,
        1 + len(RETRY_WAITS),
        failure,
    )
    result.labeler_failures += 1
    return False, None


def _report_usage(usage: Path | None, call: str, dollars: float | None) -> None:
    """Append a labeler call to AutoHelix's usage file, with its cost, ``None`` while it isn't known."""
    if usage is None:
        return
    line = {"id": call, "source": USAGE_SOURCE, "cost_usd": dollars}
    try:
        with usage.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
    except OSError as error:
        # Reporting a cost decides nothing about the gates file, so a usage file that can't be written fails no check.
        _log.warning("couldn't report a labeler call to the usage file %s (%s)", usage, error)


EXAMPLE_LENGTH = 200
"""The most characters of an example the report shows."""

PASSED_EXAMPLES = 10
"""The most tool calls the report shows of a gate's steps that a pass-through labels."""

PASSED_MESSAGES = 20
"""The most messages the report shows of a gate's steps that a pass-through labels, one of each run."""


def report(result: Coverage) -> list[str]:
    """Return the coverage as lines of text, then as ``##autohelix[name=value]`` lines.

    Args:
        result: The coverage.

    Returns:
        The lines.
    """
    unlabeled = sum(gate.unlabeled for gate in result.gates)
    lines = [f"{result.runs} runs, {result.steps} steps decided, {result.undecided} by no gate"]
    for gate in result.gates:
        lines.append(
            f"{gate.gate}: {gate.covered} of {gate.steps} steps covered ({gate.share:.1%}), "
            f"{gate.unlabeled} unlabeled, {gate.by_model} taken by a decision model"
        )
        lines += [f"  {label}: {count}" for label, count in gate.labels.most_common()]
        lines += _passed_lines(gate)
        lines += _turn_lines(gate)
    if result.labeler_calls or result.labeler_failures or result.labeler_malformed:
        malformed = f"{result.labeler_malformed} answered in another shape, " if result.labeler_malformed else ""
        lines.append(
            f"labeler: {result.labeler_calls} calls answered, {malformed}{result.labeler_failures} failed, "
            f"${result.labeler_dollars:.4f}"
        )
    if result.labeler_skipped:
        lines.append(
            f"labeler: down after {DOWN_AFTER} steps in a row failed every try, so {result.labeler_skipped} more "
            "steps were left unlabeled without asking"
        )
    lines += [
        f"##autohelix[coverage={result.share:.4f}]",
        f"##autohelix[steps={result.steps}]",
        f"##autohelix[unlabeled={unlabeled}]",
        f"##autohelix[labeler_failures={result.labeler_failures}]",
        f"##autohelix[labeler_skipped={result.labeler_skipped}]",
        f"##autohelix[labeler_dollars={result.labeler_dollars:.4f}]",
    ]
    return lines


def _passed_lines(gate: GateCoverage) -> list[str]:
    """Return how many of a gate's steps the pass-throughs label, their tool calls, and a sample of their messages."""
    calls, messages = sum(gate.passed.values()), gate.passed_message_count
    if not calls + messages:
        return []
    lines = [
        f"  left to the pass-throughs: {calls + messages} of {gate.steps} steps "
        f"({(calls + messages) / gate.steps:.1%}), where a step that recurs is a candidate for an option of its own:"
    ]
    if calls:
        lines.append(f"    tool calls, {calls}, the most common first:")
        lines += [f"      {count}x {_shortened(shown)}" for shown, count in gate.passed.most_common(PASSED_EXAMPLES)]
    if messages:
        lines.append(
            f"    messages to the user, {messages}, worded anew each time, so read them for a question or an "
            f"instruction that recurs, {len(gate.passed_messages)} of them, one of each run:"
        )
        lines += [f"      - {_shortened(text)}" for text in gate.passed_messages.values()]
    return lines


def _message(gate: Gate, taken: Taken) -> str | None:
    """Return the LLM's step as its message to the user, its text or a messages tool's, or ``None`` for a tool call."""
    if isinstance(taken, str):
        return " ".join(taken.split())
    name, arguments = taken
    if name not in gate.user_tools.messages:
        return None
    texts = [value for value in arguments.values() if isinstance(value, str)]
    return " ".join((texts[0] if len(texts) == 1 else json.dumps(dict(arguments), sort_keys=True)).split())


def _shown(taken: Taken) -> str:
    """Return the LLM's step as one line, its message, or its tool call with the call's arguments."""
    text = taken if isinstance(taken, str) else f"{taken[0]}({json.dumps(dict(taken[1]), sort_keys=True)})"
    return " ".join(text.split())


def _turn_lines(gate: GateCoverage) -> list[str]:
    """Return what a gate takes as the user's words and its turns, so that its ``user_tools`` can be checked."""
    if not gate.steps:
        return []
    words = (gate.words or "").replace("\n", " ")
    lines = [
        f"  steps that start a turn: {gate.turn_starts} of {gate.steps}",
        f"  the user's newest words at its first step: {_shortened(words) or '(none)'}",
    ]
    if gate.answer is not None:
        shown = gate.answer if isinstance(gate.answer, str) else f"{gate.answer[0]}({json.dumps(dict(gate.answer[1]))})"
        lines.append(f"  a turn's answer: {_shortened(shown)}")
    return lines


def _shortened(text: str) -> str:
    """Return a text cut at ``EXAMPLE_LENGTH`` characters."""
    return text if len(text) <= EXAMPLE_LENGTH else text[: EXAMPLE_LENGTH - 3] + "..."


def main(argv: Sequence[str] | None = None) -> int:
    """Print what the gates file in the current folder covers of an update's read runs, for AutoHelix.

    It reads the update's ``score.json`` (see ``optimize.score``) for the JIT folder, its read runs,
    and the labeler's answers, which it writes back, and it asks each gate's labeler about the steps
    the gate's rules leave.

    A labeler that the folder didn't choose, as the score check judges it
    (``optimize.score.unknown_labelers``), is refused before any labeler is asked, so that no run's
    steps go to a provider nobody chose.

    Args:
        argv: The command's arguments, ``sys.argv[1:]`` by default.

    Returns:
        0, 1 when the config or the gates file isn't valid or names such a labeler, or 2 when no
        read run can be read.
    """
    from ..config import load_config
    from ..decision.jobs import Recipe
    from ..gates.file import gates_file
    from ..records import RecordError, read_record
    from ..store import Store
    from .score import read_check_config, unknown_labelers

    parser = argparse.ArgumentParser(
        prog="python -m ai_functions.experimental.jit.optimize.coverage", description=(__doc__ or "").split("\n")[0]
    )
    parser.add_argument("--config", type=Path, required=True, help="the update's score.json")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        config = read_check_config(args.config)
        settings = load_config(config.folder)
        prices = Recipe.load(config.folder / settings.recipe).cost
        gates = gates_file(root, (root / settings.gates).read_text(encoding="utf-8"), settings).gates
        current_path = config.current / settings.gates
        current = (
            gates_file(config.current, current_path.read_text(encoding="utf-8"), settings).gates
            if current_path.is_file()
            else ()
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"the config or the gates file isn't valid ({type(error).__name__}: {error})", file=sys.stderr)
        return 1
    if unknown := unknown_labelers(gates, current, settings.optimize.labeler):
        for reason in unknown:
            print(f"the gates file isn't valid: {reason}", file=sys.stderr)
        return 1
    runs_dir = Store(config.folder).runs_dir
    try:
        records = [read_record(runs_dir / f"{run}.jsonl") for run in config.read]
    except (OSError, RecordError) as error:
        print(f"the read runs can't be read ({type(error).__name__}: {error})", file=sys.stderr)
        return 2
    if not records:
        print("the update has no read runs", file=sys.stderr)
        return 2
    cache: dict[str, str | bool | None] = {}
    if config.cache is not None and config.cache.is_file():
        cache = json.loads(config.cache.read_text(encoding="utf-8"))
    found = os.environ.get("AUTOHELIX_USAGE_FILE")
    usage = Path(found) if found else None
    result = asyncio.run(coverage([loaded.gate for loaded in gates], records, default_labelers, cache, usage, prices))
    if config.cache is not None:
        config.cache.write_text(json.dumps(cache, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(report(result)))
    return 0


def default_labelers(gate: Gate) -> DecisionModel:
    """Build a gate's labeler from its ``labeler`` setting, on the provider that setting names.

    Args:
        gate: The gate, which has a labeler.

    Returns:
        The labeler.

    Raises:
        ValueError: The gate has no labeler.
    """
    if gate.labeler is None:
        raise ValueError(f"the gate {gate.name} has no labeler")
    return build_labeler(gate.labeler)


if __name__ == "__main__":
    sys.exit(main())
