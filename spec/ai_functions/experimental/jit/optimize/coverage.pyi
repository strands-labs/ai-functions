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

from ..decision.jobs import CostSettings as CostSettings
from ..gates.file import Gate as Gate, GateOption as GateOption, Labeler as Labeler
from ..gates.labels import Step as Taken, ask_labeler as ask_labeler, build_labeler as build_labeler
from ..records import RunRecord as RunRecord
from .conversations import Decided as Decided, Step as Step, decided_steps as decided_steps, steps as steps
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from strands.decisions import DecisionModel

type Labelers = Callable[[Gate], DecisionModel]
RETRY_WAITS: tuple[float, ...]
"""The seconds to wait before each retry of a labeler call that failed, so that a brief outage labels every step."""
DOWN_AFTER: int
"""The steps in a row whose labeler calls failed every try, after which the labeler counts as down."""
USAGE_SOURCE: str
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

    steps: int = ...
    covered: int = ...
    dollars: float | None = ...
    tokens: int = ...
    by_option: dict[str, RunCover] = field(default_factory=dict[str, "RunCover"])
    def add(self, cost: Mapping[str, object], prices: CostSettings | None) -> None:
        """Add a covered step's model call to the dollars and the tokens.

        Args:
            cost: The call's ``cost``, with its tokens, as its record has it.
            prices: The recipe's ``cost`` section, or ``None``.
        """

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
    steps: int = ...
    covered: int = ...
    unlabeled: int = ...
    by_model: int = ...
    labels: Counter[str] = field(default_factory=Counter[str])
    by_run: dict[str, RunCover] = field(default_factory=dict[str, RunCover])
    turn_starts: int = ...
    words: str | None = ...
    answer: Taken | None = ...
    passed: Counter[str] = field(default_factory=Counter[str])
    passed_messages: dict[str, str] = field(default_factory=dict[str, str])
    passed_message_count: int = ...
    @property
    def share(self) -> float:
        """The covered share of the steps the gate decides, 0 when it decides none."""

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
    runs: int = ...
    undecided: int = ...
    labeler_calls: int = ...
    labeler_failures: int = ...
    labeler_malformed: int = ...
    labeler_dollars: float = ...
    labeler_skipped: int = ...
    failed_in_a_row: int = ...
    run_ids: list[str] = field(default_factory=list[str])
    all_steps: int = ...
    untokened: int = ...
    @property
    def labeler_down(self) -> bool:
        """Whether ``DOWN_AFTER`` steps in a row failed every try, after which the labeler isn't asked."""
    @property
    def steps(self) -> int:
        """The steps the gates decide."""
    @property
    def covered(self) -> int:
        """The steps labeled with an option that acts."""
    @property
    def share(self) -> float:
        """The covered share of the steps the gates decide, 0 when they decide none."""

MALFORMED: bool
"""The cache's value for a step whose labeler answered in another shape, no label within the update that asked."""

def kept_answers(cache: Mapping[str, str | bool | None]) -> dict[str, str | None]:
    """Return the labeler's answers an update keeps for the next, those in another shape left out.

    Args:
        cache: The answers of the update, by ``label_key``.

    Returns:
        The answers to keep.
    """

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

def step_dollars(cost: object, prices: CostSettings | None) -> float | None:
    """Return what a model call cost at the recipe's prices of the LLM, or ``None`` when it has no prices or tokens.

    Args:
        cost: The call's ``cost``, with its tokens, as its record has it.
        prices: The recipe's ``cost`` section, or ``None``.

    Returns:
        The dollars.
    """

def labeler_dollars(labeler: Labeler | None, tokens: dict[str, int]) -> float | None:
    """Return what a labeler call cost at its price, or ``None`` when the labeler has none.

    Args:
        labeler: The gate's labeler.
        tokens: The call's tokens.

    Returns:
        The dollars.
    """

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

EXAMPLE_LENGTH: int
"""The most characters of an example the report shows."""
PASSED_EXAMPLES: int
"""The most tool calls the report shows of a gate's steps that a pass-through labels."""
PASSED_MESSAGES: int
"""The most messages the report shows of a gate's steps that a pass-through labels, one of each run."""

def report(result: Coverage) -> list[str]:
    """Return the coverage as lines of text, then as ``##autohelix[name=value]`` lines.

    Args:
        result: The coverage.

    Returns:
        The lines.
    """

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

def default_labelers(gate: Gate) -> DecisionModel:
    """Build a gate's labeler from its ``labeler`` setting, on the provider that setting names.

    Args:
        gate: The gate, which has a labeler.

    Returns:
        The labeler.

    Raises:
        ValueError: The gate has no labeler.
    """
