"""The estimated savings of a gates file on recorded runs, quality first, and the check of each try of a revision.

``score`` replays the scored runs through a gates file, labeling each step as ``coverage`` does,
and estimates what its gates' decision models would save per run over a horizon of ``H`` runs
(``ScoreSettings.horizon_runs``). It rates each option of a gate on its own:

- ``C``: an option's covered cost per run, what the LLM's steps that the option labels would cost,
  averaged over the runs.
- ``r``: the share of those steps the decision model takes with the option. For a gate whose live
  version stays, since its question stays, the rate follows the option's state in ``stats.json``
  (see ``quality``). An answering option has the rate measured since it started answering, or,
  with too little data, its expected rate. An option in its version's shadow start, or one that
  started in shadow under the held-out floor, hasn't been judged live yet, so it counts at its
  expected rate, the share of the held-out steps it labels that the version answers rightly at its
  threshold. A distrusted option saves nothing, which is one the guard sent back to shadow or the
  backstop keeps there, one of a version that ``jit resume`` served again after a stop, or one whose
  ``shadow: always`` was set or has only just been removed, and
  so does an option that has ``shadow: always`` in the file being scored. An option with neither
  rate, and every option of a new, renamed, or changed gate, has ``assumed_answer_rate``, by default
  the mean of the live gates' measured rates, or 0.5 when there are none. So a try can't win just by
  arriving while a version is in its shadow start, and setting ``shadow: always`` on an option
  already sent back costs nothing.
- ``W``: for a new, renamed, or changed gate, the runs it waits before its model passes, during
  which it saves nothing: ``(first_labels + (E - 1) * growth_before_live) / s``, where ``s`` is the
  gate's steps per run and ``E`` the compiles it is expected to need, one over the share of its
  compiles that were accepted, at most ``MAX_COMPILES``, or ``expected_compiles`` without a history.
  No version of its question is live while it waits, so the growth between compiles is the recipe's
  ``growth_before_live``. A gate that keeps its question but has no live version yet counts the
  labels it has toward ``first_labels``. ``W`` leaves out the new version's shadow start, which
  needs ``compile.min_audits`` picks, counted at most ``compile.max_picks_per_session`` a session,
  so at least five sessions at the defaults, since it is small beside the wait for labels and the
  same for every try that restarts a gate.
- ``K``: one compile's cost, the gate's last compile's GPU hours times the recipe's ``cost.gpu_hour``,
  in dollars only.

An option saves ``r * C`` per run, and one of a new, renamed, or changed gate saves
``r * C * max(H - W, 0) / H``. A gate saves the sum over its options, less ``E * K / H`` for a gate
that waits. A removed gate saves nothing. The score is the sum over the gates, so a change to a live
gate costs exactly the savings it loses while it waits, and a rename costs the same.

**The unit** is dollars when every step of the runs recorded its tokens and the recipe has the LLM's
prices (``cost.llm_input_per_million`` and ``cost.llm_output_per_million``), else tokens (input and
output) when every step recorded them, else steps, each counting 1, so that a score compares two
files in one unit. The compile cost ``K`` counts only in dollars.

**Each try is checked** by ``python -m ai_functions.experimental.jit.optimize.score --config
<score.json>``, AutoHelix's check, whose config ``jit optimize`` writes. The check scores the try, the current
file (the snapshot ``jit optimize`` took when the update started), and the last kept file (``git
show HEAD:<gates file>``) on the scored runs, and rejects the try, exiting 1 with one reason a line,
when the file isn't valid, when it breaks a rule of ``gates.revise``, when it doesn't resolve a
flagged gate's disagreements (``flagged_reasons``), when it touches a live gate without beating the
current file by ``live_change_margin``, when its gain over the last kept file is within
``min_gain_se`` standard errors of a paired bootstrap that resamples scored sessions, or when it
couldn't be judged, such as when the labeler was down. It prints ``##autohelix[savings=...]``,
``gain``, ``gain_se``, and ``coverage`` first, whatever it finds, so that AutoHelix always has the
metrics.

**A flagged gate's disagreements** are the audit and shadow rows of its flagged version where the
model picked a flagged option and the LLM did something else. Each is replayed through the try at
the call its row names (``call``). It is resolved when no gate of the try decides that step, when
the deciding gate no longer offers the option there, when the option has ``shadow: always``, or when
the LLM's step now gets a label that is neither the option nor its old label, so that the model can
learn it. Rewording the option's description alone resolves nothing, since that can't be checked
without training, and it changes the question, which restarts the gate. The try passes when the
guard's own send-back test, on the option's picks without the resolved disagreements and counted the
same way, would no longer fire. One gap is left on purpose, since renaming the option the LLM's
step had also counts as resolving it, though nothing else changed. A rename changes the question,
so the score charges its restart, and a person reviews the proposal.
"""

from ..config import Config as Config, ConfigError as ConfigError, load_config as load_config
from ..decision.acceptance import wilson_interval as wilson_interval
from ..decision.jobs import CostSettings as CostSettings, Recipe as Recipe
from ..decision.labels import AUDIT as AUDIT
from ..decision.planner import read_rows as read_rows
from ..decision.registry import (
    ACCEPTED as ACCEPTED,
    FAILED as FAILED,
    LIVE as LIVE,
    REJECTED as REJECTED,
    RETIRED as RETIRED,
    STOPPED as STOPPED,
)
from ..decision_points import load_decision_points as load_decision_points
from ..gates.file import Gate as Gate, Labeler as Labeler, LoadedGate as LoadedGate, gates_file as gates_file
from ..gates.revise import (
    ADDED as ADDED,
    CHANGED as CHANGED,
    GateChange as GateChange,
    REMOVED as REMOVED,
    decision_points_changes as decision_points_changes,
    gate_changes as gate_changes,
    moved_live_gates as moved_live_gates,
    run_data as run_data,
    run_text as run_text,
)
from ..gates.user_tools import USER_TOOLS_KEY as USER_TOOLS_KEY
from ..quality import (
    ANSWERING as ANSWERING,
    DISTRUSTED as DISTRUSTED,
    SHADOW as SHADOW,
    base_option as base_option,
    counted as counted,
)
from ..records import RecordError as RecordError, RunRecord as RunRecord, read_record as read_record
from ..runs import evaluation_sessions as evaluation_sessions
from ..store import Store as Store
from .conversations import Step as Step, decided_steps as decided_steps, known_tools as known_tools, steps as steps
from .coverage import (
    Coverage as Coverage,
    GateCoverage as GateCoverage,
    Labelers as Labelers,
    RunCover as RunCover,
    coverage as coverage,
    default_labelers as default_labelers,
    step_label as step_label,
)
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from strands.decisions import DecisionModel as DecisionModel

DOLLARS: str
"""The unit of a score whose runs' steps all have a price."""
TOKENS: str
"""The unit of a score whose runs' steps all recorded their tokens, but not all have a price."""
STEPS: str
"""The unit of a score whose runs' steps didn't all record their tokens, each step counting 1."""
MEASURED: str
"""The basis of an option's rate measured since it started answering."""
EXPECTED: str
"""The basis of an option's rate expected from its version's held-out steps."""
ASSUMED: str
"""The basis of an option's rate when it has neither a measured nor an expected one."""
DISTRUSTED_BASIS: str
"""The basis of an option that saves nothing, since the guard or ``shadow: always`` keeps it in shadow."""
MAX_COMPILES: float
"""The most compiles a gate is expected to need, however few of its compiles were accepted."""
ACCEPTED_STAGES: tuple[str, ...]
"""The registry stages of a compile that was accepted, as ``stats.json`` lists them."""
JUDGED_STAGES: tuple[str, ...]
"""The stages of a compile that ended, accepted or not."""

@dataclass(frozen=True)
class ScoreSettings:
    """How a gates file is scored.

    Args:
        horizon_runs: The runs a gate's savings are counted over, its wait included.
        assumed_answer_rate: The answer rate of an option with no rate of its own, or ``None`` for the
            mean of the live gates' measured rates, or 0.5 when there are none.
        expected_compiles: The compiles a gate with no history of its own is expected to need.
    """

    horizon_runs: int = ...
    assumed_answer_rate: float | None = ...
    expected_compiles: float = ...

@dataclass(frozen=True)
class OptionScore:
    """One option's share of a gate's score.

    Args:
        name: The option's name.
        rate: Its answer rate.
        basis: Where the rate comes from, ``MEASURED``, ``EXPECTED``, ``ASSUMED``, or
            ``DISTRUSTED_BASIS``.
        covered: Its covered cost per run, in the score's unit.
    """

    name: str
    rate: float
    basis: str
    covered: float

@dataclass(frozen=True)
class GateScore:
    """One gate's share of a score.

    Args:
        name: The gate's name.
        options: Its options that cover a step, each with its rate.
        covered: Its covered cost per run, in the score's unit.
        wait: The runs it waits before its model passes, 0 for a live gate whose question stays.
        compile_cost: What it is expected to cost to compile, per run of the horizon, in dollars.
        savings: What it saves per run, over the horizon.
    """

    name: str
    options: tuple[OptionScore, ...]
    covered: float
    wait: float
    compile_cost: float
    savings: float

@dataclass
class Score:
    """A gates file's estimated savings per run, with how each gate and each run add up to it.

    Args:
        unit: ``DOLLARS``, ``TOKENS``, or ``STEPS``.
        unit_reason: Why that unit, for a note.
        gates: Each gate's share.
        changes: How each gate differs from the current file.
        per_run: Each scored run's savings, in the runs' order, which average to ``savings``.
        coverage: The coverage the score was computed from.
        run_ids: The scored runs' ids, in their order.
        sessions: Each scored run's session, in the runs' order.
    """

    unit: str
    unit_reason: str
    gates: list[GateScore]
    changes: list[GateChange]
    per_run: list[float] = field(default_factory=list[float])
    coverage: Coverage | None = ...
    run_ids: list[str] = field(default_factory=list[str])
    sessions: list[str] = field(default_factory=list[str])
    @property
    def savings(self) -> float:
        """The estimated savings per run."""

def choose_unit(result: Coverage, prices: CostSettings | None) -> tuple[str, str]:
    """Return the unit a score of these runs is in, and why.

    Args:
        result: The runs' coverage, which counts their steps without tokens.
        prices: The recipe's ``cost`` section, or ``None``.

    Returns:
        The unit and its reason.
    """

def cost_of(run: RunCover | None, unit: str) -> float:
    """Return what covered steps of one run cost, in a unit, 0 for none.

    Args:
        run: The covered steps' numbers, or ``None``.
        unit: The score's unit.

    Returns:
        The cost.
    """

def live_versions(stats: Mapping[str, object], names: Iterable[str]) -> dict[str, str | None]:
    """Return each gate's live version, as ``stats.json`` records it.

    Args:
        stats: ``stats.json``'s content.
        names: The gates' names.

    Returns:
        Each gate's live version, by its name, or ``None``.
    """

def measured_rate(stats: Mapping[str, object], name: str) -> float | None:
    """Return the answer rate ``stats.json`` measured for a live gate, or ``None`` when it has none.

    Args:
        stats: ``stats.json``'s content.
        name: The gate's name.

    Returns:
        The rate.
    """

def option_rate(entry: object, assumed: float) -> tuple[float, str]:
    """Return an option's rate in a gate whose live version stays, by its state in ``stats.json``, and its basis.

    Args:
        entry: The option's entry in its gate's ``options``, or ``None`` when ``stats.json`` has none.
        assumed: The rate of an option with no rate of its own.

    Returns:
        The rate and its basis.
    """

def expected_compiles(stats: Mapping[str, object], name: str, default: float) -> float:
    """Return the compiles a gate is expected to need, from the share of its compiles that were accepted.

    Args:
        stats: ``stats.json``'s content.
        name: The gate's name.
        default: The compiles of a gate with no compile that ended.

    Returns:
        The compiles, at most ``MAX_COMPILES``.
    """

async def score(
    revised: Sequence[LoadedGate],
    current: Sequence[LoadedGate],
    live: Mapping[str, str | None],
    records: Sequence[RunRecord],
    stats: Mapping[str, object],
    recipes: Mapping[str, Recipe],
    settings: ScoreSettings = ...,
    labeler: Labelers | None = None,
    cache: MutableMapping[str, str | bool | None] | None = None,
    usage: Path | None = None,
    prices: CostSettings | None = None,
) -> Score:
    """Score a gates file on the scored runs.

    Args:
        revised: The scored file's gates, as ``gates_file`` loads them.
        current: The current file's gates, which say which gates keep their live version.
        live: Each current gate's live version, by its name, or ``None``.
        records: The scored runs' records.
        stats: ``stats.json``'s content for the current gates.
        recipes: Each of the scored file's gates' recipe, by its name.
        settings: How to score.
        labeler: Builds a gate's labeler, or ``None`` to ask no LLM.
        cache: The labeler's answers so far, which the score reads and adds to.
        usage: AutoHelix's usage file, for the labeler's calls, or ``None``.
        prices: The recipe's ``cost`` section, which prices the LLM's tokens, or ``None``.

    Returns:
        The score, with ``per_run``, ``run_ids``, and ``sessions`` in the runs' order, each run's
        session its record's, or the run's own id for a run without one.
    """

def margin_reasons(revised: Score, current: Score, margin: float) -> list[str]:
    """Return why a revision that changes, removes, or shadows a live gate doesn't beat the current file by the margin.

    A live gate is shadowed when it keeps its question but decides fewer of the scored runs' steps,
    since a gate put before it takes some of its calls.

    Args:
        revised: The revision's score.
        current: The current file's score, on the same runs.
        margin: The share by which the revision must beat the current file.

    Returns:
        The reason, one line, or none.
    """

def paired_gain(revised: Score, kept: Score, samples: int, seed: int = 0) -> tuple[float, float]:
    """Return how much more a revision saves per run than the last kept file, and the standard error of that gain.

    Both are scored on the same runs, so the gain's spread comes from a bootstrap of the paired
    differences, which resamples scored sessions, a session's runs together, so that the several
    runs of one conversation move as one.

    Args:
        revised: The revision's score.
        kept: The last kept file's score.
        samples: The resamples of the sessions.
        seed: The resampling's seed, so that a check gives the same answer each time.

    Returns:
        The gain and its standard error, which is infinite with fewer than two sessions.

    Raises:
        ValueError: The two scores aren't of the same runs in the same order.
    """

@dataclass(frozen=True)
class Flag:
    """A gate the quality guard flagged, with the options whose disagreements a try must resolve.

    Args:
        gate: The gate's name.
        version: Its live version when it was flagged, whose audit and shadow rows hold the
            disagreements.
        options: The flagged options, none for a flag that a stop raised, which names none.
    """

    gate: str
    version: str
    options: tuple[str, ...] = ...

@dataclass(frozen=True)
class CheckConfig:
    """What the check of a try reads, as ``jit optimize`` writes it in ``score.json``.

    Args:
        folder: The JIT folder, for its settings, its recipe, its runs' records, and its label rows.
        current: A folder that holds the current gates file and decision points file, at the names
            ``config.yaml`` gives, as they were when the update started.
        read: The runs the agent reads, by id.
        scored: The runs only the check replays, by id.
        stats: ``stats.json``, written when the update started, whose live versions and option states
            the scores use.
        cache: The labeler's answers, read and written back, or ``None``.
        settings: How to score.
        live_change_margin: The share by which a revision that touches a live gate must beat the
            current file.
        min_gain_se: The standard errors a try's gain over the last kept file must exceed.
        bootstrap_samples: The resamples of the paired bootstrap.
        flagged: The flagged gates whose disagreements a try must resolve.
        details: The folder each check writes its per-gate lines and logging to, ``<iteration>.txt``,
            outside the agent's copy, or ``None`` to print them.
    """

    folder: Path
    current: Path
    read: tuple[str, ...]
    scored: tuple[str, ...]
    stats: Path
    cache: Path | None = ...
    settings: ScoreSettings = ...
    live_change_margin: float = ...
    min_gain_se: float = ...
    bootstrap_samples: int = ...
    flagged: tuple[Flag, ...] = ...
    details: Path | None = ...

def read_check_config(path: Path) -> CheckConfig:
    """Read ``score.json``.

    Args:
        path: The file.

    Returns:
        The config.

    Raises:
        OSError: The file can't be read.
        ValueError: It isn't JSON, or isn't a JSON object.
        KeyError: A required setting is missing.
        TypeError: A setting is of the wrong type.
    """

@dataclass
class CheckResult:
    """What the check of a try found.

    Args:
        metrics: The metrics AutoHelix reads, ``savings``, ``gain``, ``gain_se``, and ``coverage``.
        lines: The per-gate lines, which go to the details file.
        reasons: Why the try is rejected, none when it is kept.
    """

    metrics: dict[str, float] = field(default_factory=dict[str, float])
    lines: list[str] = field(default_factory=list[str])
    reasons: list[str] = field(default_factory=list[str])

UNPAID_KEYS: tuple[str, ...]
"""The settings of a gate or an option that the score doesn't model, so that a try changing them changes no savings."""
TEXT_KEYS: tuple[str, ...]
"""The settings of an option that are its fixed text, which change no question."""
SHADOW_KEY: str
"""The setting of an option that keeps it in shadow, which changes no question, though the score counts it."""

def text_only(revised: str, kept: str) -> bool:
    """Return whether two gates files differ only in fixed text, comments, caps, ``repeat``, and ``shadow``.

    A try that changes only these keeps every question, so every live version stays, and only the
    savings of the change count. Comments are no part of the file, and the score doesn't model caps
    or ``repeat``, which the person approving judges. An option with ``shadow`` keeps its place in
    the question, though it saves nothing. The files are compared as parsed
    YAML, ``user_tools`` and the gates in their order, without ``max_fires``, ``repeat``, ``shadow``,
    and options' fixed text. An option only one file has still differs by its id. A file that newly
    spells out a default isn't text-only, which errs on the side of the noise rule.

    Args:
        revised: The try's gates file.
        kept: The last kept try's.

    Returns:
        Whether the try changes only what keeps every question.
    """

def unknown_user_tools(gates: Sequence[Gate], records: Iterable[RunRecord]) -> list[str]:
    """Return a reason when the gates file's ``user_tools`` names a tool no recorded run's agent had or called.

    Args:
        gates: The try's gates, which share its ``user_tools``.
        records: Every run the update has, read and scored.

    Returns:
        The reason, or none.
    """

async def flagged_reasons(
    revised: Sequence[LoadedGate],
    current: Sequence[LoadedGate],
    flags: Sequence[Flag],
    store: Store,
    recipes: Mapping[str, Recipe],
    labeler: Labelers | None,
    cache: MutableMapping[str, str | bool | None],
    usage: Path | None,
) -> tuple[list[str], list[str], int]:
    """Return why a try doesn't resolve the flagged options' disagreements, with a line for each option.

    Each disagreement is replayed through the try at its row's call, as the module's docstring says.
    The option's picks without the resolved disagreements are then judged by the guard's send-back
    test, at most ``compile.max_picks_per_session`` of a session counting, on at least
    ``compile.min_audits``, by the upper end of their interval, ``compile.agreement_z`` wide, against
    ``compile.agreement_target``, so that a try passes when the guard would no longer send the option
    back on that evidence.

    Args:
        revised: The try's gates.
        current: The current file's gates, whose questions name the rows.
        flags: The flagged gates.
        store: The JIT folder's state, with its rows and runs' records.
        recipes: Each current gate's recipe, by its name.
        labeler: Builds a gate's labeler, or ``None`` to ask no LLM.
        cache: The labeler's answers so far, which this reads and adds to.
        usage: AutoHelix's usage file, or ``None``.

    Returns:
        The reasons, one line each, or none, the lines, and the steps the labeler left unlabeled
        without asking, since it was down.
    """

def unknown_labelers(
    revised: Sequence[LoadedGate], current: Sequence[LoadedGate], default: Labeler | None
) -> list[str]:
    """Return why each labeler of a try that the folder didn't choose isn't allowed, none when every one is.

    A try may give a gate the folder's ``optimize.labeler`` or a labeler the current gates file already
    uses, provider, model, and price alike, so that an update never runs a model, or prices one, that
    nobody chose, and never one the preflight didn't test. A person changes a labeler by hand, with
    ``jit check``, which this doesn't judge.

    Args:
        revised: The try's gates.
        current: The current gates file's gates, none on a first placement.
        default: The folder's ``optimize.labeler``, or ``None``.

    Returns:
        One reason per gate whose labeler isn't allowed.
    """

async def check(
    root: Path, config: CheckConfig, labeler: Labelers | None = ..., usage: Path | None = None
) -> CheckResult:
    """Check a try, the revision in ``root``, against the current file and the last kept one.

    Args:
        root: The folder of the try, the checks' copy of the scratch repository.
        config: What the check reads.
        labeler: Builds a gate's labeler, or ``None`` to ask no LLM.
        usage: AutoHelix's usage file, for the labeler's calls, or ``None``.

    Returns:
        The metrics, the lines for the details file, and the reasons the try is rejected, none when
        it is kept. A try with neither a gates file nor a decision points file, when neither the last
        kept try nor the current file has a gates file, is the baseline of a first placement, which
        saves nothing and isn't rejected. A try with a decision points file but no gates file, or one
        that deletes a gates file that either has, is rejected, since it isn't valid.
    """

OUTSIDE_FLAG: str
"""The flag that lets a person run the check by hand, outside AutoHelix's checks."""

def main(argv: Sequence[str] | None = None) -> int:
    """Check a try of a gates file, as an AutoHelix gate command.

    What it prints, which AutoHelix shows the agent when a try fails, is only the metrics and the
    reasons. Each gate's numbers, the unit's reason, the flagged options' lines, and the command's
    logging go to ``<details>/<iteration>.txt`` instead, beside the scratch repository, since they
    come from the scored runs, which the agent mustn't see, and so do the warnings of the libraries
    it calls. Only an uncaught exception's traceback can still reach stderr, which the check makes
    rare by turning its own errors into reasons. It refuses to run outside AutoHelix's checks, which
    set ``AUTOHELIX_CALL`` and the agent's own shell doesn't, unless a person passes
    ``--outside-autohelix``, a speed bump rather than a lock, since the agent could set either itself.

    Args:
        argv: The command's arguments, ``sys.argv[1:]`` by default.

    Returns:
        0 when the try is kept, 1 when it is rejected, with the reason as the last line printed, and
        2 when it was run outside AutoHelix's checks without the flag.
    """
