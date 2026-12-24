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

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import yaml
from strands.decisions import DecisionModel

from ..config import Config, ConfigError, load_config
from ..decision.acceptance import wilson_interval
from ..decision.jobs import CostSettings, Recipe
from ..decision.labels import AUDIT
from ..decision.planner import read_rows
from ..decision.registry import ACCEPTED, FAILED, LIVE, REJECTED, RETIRED, STOPPED
from ..decision_points import load_decision_points
from ..gates.file import Gate, Labeler, LoadedGate, gates_file
from ..gates.revise import (
    ADDED,
    CHANGED,
    REMOVED,
    GateChange,
    decision_points_changes,
    gate_changes,
    moved_live_gates,
    run_data,
    run_text,
)
from ..gates.user_tools import USER_TOOLS_KEY
from ..quality import ANSWERING, DISTRUSTED, SHADOW, base_option, counted
from ..records import RecordError, RunRecord, read_record
from ..runs import evaluation_sessions
from ..store import Store
from .conversations import Step, decided_steps, known_tools, steps
from .coverage import Coverage, GateCoverage, Labelers, RunCover, coverage, default_labelers, step_label

DOLLARS = "dollars"
"""The unit of a score whose runs' steps all have a price."""

TOKENS = "tokens"
"""The unit of a score whose runs' steps all recorded their tokens, but not all have a price."""

STEPS = "steps"
"""The unit of a score whose runs' steps didn't all record their tokens, each step counting 1."""

MEASURED = "measured"
"""The basis of an option's rate measured since it started answering."""

EXPECTED = "expected"
"""The basis of an option's rate expected from its version's held-out steps."""

ASSUMED = "assumed"
"""The basis of an option's rate when it has neither a measured nor an expected one."""

DISTRUSTED_BASIS = "distrusted"
"""The basis of an option that saves nothing, since the guard or ``shadow: always`` keeps it in shadow."""

MAX_COMPILES = 5.0
"""The most compiles a gate is expected to need, however few of its compiles were accepted."""

ACCEPTED_STAGES: tuple[str, ...] = (ACCEPTED, LIVE, RETIRED, STOPPED)
"""The registry stages of a compile that was accepted, as ``stats.json`` lists them."""

JUDGED_STAGES: tuple[str, ...] = (*ACCEPTED_STAGES, REJECTED, FAILED)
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

    horizon_runs: int = 200
    assumed_answer_rate: float | None = None
    expected_compiles: float = 2.0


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
    coverage: Coverage | None = None
    run_ids: list[str] = field(default_factory=list[str])
    sessions: list[str] = field(default_factory=list[str])

    @property
    def savings(self) -> float:
        """The estimated savings per run."""
        return sum(self.per_run) / len(self.per_run) if self.per_run else 0.0


def choose_unit(result: Coverage, prices: CostSettings | None) -> tuple[str, str]:
    """Return the unit a score of these runs is in, and why.

    Args:
        result: The runs' coverage, which counts their steps without tokens.
        prices: The recipe's ``cost`` section, or ``None``.

    Returns:
        The unit and its reason.
    """
    priced = prices is not None and None not in (prices.llm_input_per_million, prices.llm_output_per_million)
    if result.all_steps and not result.untokened and priced:
        return DOLLARS, "every step's model call recorded its tokens, at the recipe's LLM prices"
    if result.all_steps and not result.untokened:
        return TOKENS, "the recipe has no LLM prices (cost.llm_input_per_million and cost.llm_output_per_million)"
    return STEPS, f"{result.untokened} of {result.all_steps} steps' model calls recorded no tokens"


def cost_of(run: RunCover | None, unit: str) -> float:
    """Return what covered steps of one run cost, in a unit, 0 for none.

    Args:
        run: The covered steps' numbers, or ``None``.
        unit: The score's unit.

    Returns:
        The cost.
    """
    if run is None:
        return 0.0
    if unit == DOLLARS:
        return run.dollars or 0.0
    return float(run.tokens) if unit == TOKENS else float(run.covered)


def _entry(stats: Mapping[str, object], name: str) -> Mapping[str, object]:
    """Return a gate's entry of ``stats.json``, or an empty one."""
    entry = stats.get(name)
    return cast("Mapping[str, object]", entry) if isinstance(entry, Mapping) else {}


def _get(value: object, *keys: str) -> object:
    """Return the value at a path of keys in nested mappings, or ``None`` where one is missing."""
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = cast("Mapping[str, object]", value).get(key)
    return value


def _number(value: object) -> float | None:
    """Return a number as a float, or ``None`` for anything else, such as a note of too little data."""
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def live_versions(stats: Mapping[str, object], names: Iterable[str]) -> dict[str, str | None]:
    """Return each gate's live version, as ``stats.json`` records it.

    Args:
        stats: ``stats.json``'s content.
        names: The gates' names.

    Returns:
        Each gate's live version, by its name, or ``None``.
    """
    found: dict[str, str | None] = {}
    for name in names:
        version = _entry(stats, name).get("live_version")
        found[name] = str(version) if version else None
    return found


def measured_rate(stats: Mapping[str, object], name: str) -> float | None:
    """Return the answer rate ``stats.json`` measured for a live gate, or ``None`` when it has none.

    Args:
        stats: ``stats.json``'s content.
        name: The gate's name.

    Returns:
        The rate.
    """
    return _number(_get(_entry(stats, name), "since_live", "answer_rate", "rate"))


def option_rate(entry: object, assumed: float) -> tuple[float, str]:
    """Return an option's rate in a gate whose live version stays, by its state in ``stats.json``, and its basis.

    Args:
        entry: The option's entry in its gate's ``options``, or ``None`` when ``stats.json`` has none.
        assumed: The rate of an option with no rate of its own.

    Returns:
        The rate and its basis.
    """
    if not isinstance(entry, Mapping):
        return assumed, ASSUMED
    found = cast("Mapping[str, object]", entry)
    if found.get("cause") in DISTRUSTED:
        return 0.0, DISTRUSTED_BASIS
    measured = _number(_get(found, "answer_rate", "rate"))
    if found.get("state") == ANSWERING and measured is not None:
        return measured, MEASURED
    expected = _number(found.get("expected_rate"))
    if expected is not None:
        return expected, EXPECTED
    return assumed, ASSUMED


def expected_compiles(stats: Mapping[str, object], name: str, default: float) -> float:
    """Return the compiles a gate is expected to need, from the share of its compiles that were accepted.

    Args:
        stats: ``stats.json``'s content.
        name: The gate's name.
        default: The compiles of a gate with no compile that ended.

    Returns:
        The compiles, at most ``MAX_COMPILES``.
    """
    compiles = _entry(stats, name).get("compiles")
    stages = [_get(item, "stage") for item in cast("Sequence[object]", compiles if isinstance(compiles, list) else [])]
    judged = [stage for stage in stages if stage in JUDGED_STAGES]
    if not judged:
        return default
    accepted = sum(1 for stage in judged if stage in ACCEPTED_STAGES)
    return MAX_COMPILES if not accepted else min(len(judged) / accepted, MAX_COMPILES)


def _labels(stats: Mapping[str, object], name: str) -> int:
    """Return the labels ``stats.json`` counts for a gate, of every source."""
    labels = _entry(stats, name).get("labels")
    if not isinstance(labels, Mapping):
        return 0
    return sum(int(count) for count in cast("Mapping[str, object]", labels).values() if isinstance(count, int))


def _option_names(numbers: GateCoverage) -> list[str]:
    """Return the options that cover a step of any run, in order."""
    return sorted({name for run in numbers.by_run.values() for name in run.by_option})


def _option_cover(numbers: GateCoverage, run: str, option: str) -> RunCover | None:
    """Return what an option covers of one run, or ``None`` when it covers nothing of it."""
    found = numbers.by_run.get(run)
    return None if found is None else found.by_option.get(option)


def _pinned(gate: Gate, name: str) -> bool:
    """Return whether a gate's option has ``shadow: always``, and ``False`` for an option it doesn't have."""
    try:
        return gate.option(name).shadow
    except KeyError:
        return False


async def score(
    revised: Sequence[LoadedGate],
    current: Sequence[LoadedGate],
    live: Mapping[str, str | None],
    records: Sequence[RunRecord],
    stats: Mapping[str, object],
    recipes: Mapping[str, Recipe],
    settings: ScoreSettings = ScoreSettings(),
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
    changes = gate_changes(current, revised, live)
    kinds = {change.name: change.kinds for change in changes}
    result = await coverage([loaded.gate for loaded in revised], records, labeler, cache, usage, prices)
    unit, reason = choose_unit(result, prices)
    runs = result.run_ids
    measured = [rate for name in live if live[name] and (rate := measured_rate(stats, name)) is not None]
    assumed = settings.assumed_answer_rate
    if assumed is None:
        assumed = sum(measured) / len(measured) if measured else 0.5
    horizon = float(settings.horizon_runs)
    per_run = [0.0] * len(runs)
    gates: list[GateScore] = []
    for loaded, numbers in zip(revised, result.gates, strict=True):
        name = loaded.gate.name
        starts_over = ADDED in kinds[name] or CHANGED in kinds[name]
        keeps = live.get(name) is not None and not starts_over
        states = _get(_entry(stats, name), "options")
        if keeps:
            # It keeps its live version, so it saves from the first run of the horizon.
            wait = compile_cost = 0.0
        else:
            # A new or changed question has no history of its own, so its old record says nothing of it.
            default = settings.expected_compiles
            compiles = default if starts_over else expected_compiles(stats, name, default)
            rules = recipes[name]
            # A gate that keeps its question collects on from the labels it has, while a new or changed one starts over.
            have = 0 if starts_over else _labels(stats, name)
            needed = max(rules.compile.first_labels - have, 0) + (compiles - 1) * rules.compile.growth_before_live
            per_step = numbers.steps / len(runs) if runs else 0.0
            wait = needed / per_step if per_step else horizon
            hours, price = _number(_entry(stats, name).get("last_compile_gpu_hours")), rules.cost.gpu_hour
            compile_cost = compiles * hours * price / horizon if unit == DOLLARS and hours and price else 0.0
        share = max(horizon - wait, 0.0) / horizon
        options: list[OptionScore] = []
        for option in _option_names(numbers):
            if _pinned(loaded.gate, option):
                rate, basis = 0.0, DISTRUSTED_BASIS
            elif keeps:
                rate, basis = option_rate(_get(states, option), assumed)
            else:
                rate, basis = assumed, ASSUMED
            costs = [cost_of(_option_cover(numbers, run, option), unit) for run in runs]
            for index, cost in enumerate(costs):
                per_run[index] += rate * cost * share
            options.append(OptionScore(option, rate, basis, sum(costs) / len(costs) if costs else 0.0))
        for index in range(len(runs)):
            per_run[index] -= compile_cost
        covered = sum(option.covered for option in options)
        savings = sum(option.rate * option.covered for option in options) * share - compile_cost
        gates.append(GateScore(name, tuple(options), covered, wait, compile_cost, savings))
    session_of = {record.run: record.session or record.run for record in records}
    return Score(unit, reason, gates, changes, per_run, result, list(runs), [session_of[run] for run in runs])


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
    touched = [
        change.name
        for change in revised.changes
        if change.live is not None and (CHANGED in change.kinds or REMOVED in change.kinds)
    ]
    if revised.coverage is not None and current.coverage is not None:
        before = {numbers.gate: numbers.steps for numbers in current.coverage.gates}
        kept = {change.name for change in revised.changes if change.live is not None and CHANGED not in change.kinds}
        for numbers in revised.coverage.gates:
            if numbers.gate in kept and numbers.steps < before.get(numbers.gate, 0):
                touched.append(f"{numbers.gate} (shadowed)")
    if not touched:
        return []
    needed = current.savings + margin * abs(current.savings)
    if revised.savings >= needed:
        return []
    return [
        f"the revision changes live gates ({', '.join(touched)}), so it must save at least {needed:.4g} "
        f"{revised.unit} per run, {margin:.0%} more than the current file's {current.savings:.4g}, but saves "
        f"{revised.savings:.4g}"
    ]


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
    if revised.run_ids != kept.run_ids or revised.sessions != kept.sessions:
        raise ValueError("a paired gain needs both files scored on the same runs, in the same order")
    by_session: dict[str, list[float]] = {}
    for session, ours, theirs in zip(revised.sessions, revised.per_run, kept.per_run, strict=True):
        by_session.setdefault(session, []).append(ours - theirs)
    groups = list(by_session.values())
    runs = sum(len(group) for group in groups)
    gain = sum(sum(group) for group in groups) / runs if runs else 0.0
    if len(groups) < 2:
        return gain, float("inf")
    draw = random.Random(seed)
    means: list[float] = []
    for _ in range(samples):
        picked = [groups[draw.randrange(len(groups))] for _ in groups]
        means.append(sum(sum(group) for group in picked) / sum(len(group) for group in picked))
    center = sum(means) / len(means)
    return gain, (sum((mean - center) ** 2 for mean in means) / (len(means) - 1)) ** 0.5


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
    options: tuple[str, ...] = ()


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
    cache: Path | None = None
    settings: ScoreSettings = ScoreSettings()
    live_change_margin: float = 0.1
    min_gain_se: float = 1.0
    bootstrap_samples: int = 1000
    flagged: tuple[Flag, ...] = ()
    details: Path | None = None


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
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"{path} isn't a JSON object")
    found = cast("Mapping[str, object]", data)
    scoring = cast("Mapping[str, object]", found.get("settings", {}))
    assumed = scoring.get("assumed_answer_rate")
    flags = cast("Sequence[Mapping[str, object]]", found.get("flagged", []))

    def path_of(key: str) -> Path | None:
        return None if found.get(key) is None else Path(str(found[key]))

    return CheckConfig(
        folder=Path(str(found["folder"])),
        current=Path(str(found["current"])),
        read=tuple(str(run) for run in cast("Sequence[object]", found.get("read", []))),
        scored=tuple(str(run) for run in cast("Sequence[object]", found["scored"])),
        stats=Path(str(found["stats"])),
        cache=path_of("cache"),
        settings=ScoreSettings(
            horizon_runs=int(cast("int", scoring.get("horizon_runs", 200))),
            assumed_answer_rate=None if assumed is None else float(cast("float", assumed)),
            expected_compiles=float(cast("float", scoring.get("expected_compiles", 2.0))),
        ),
        live_change_margin=float(cast("float", found.get("live_change_margin", 0.1))),
        min_gain_se=float(cast("float", found.get("min_gain_se", 1.0))),
        bootstrap_samples=int(cast("int", found.get("bootstrap_samples", 1000))),
        flagged=tuple(
            Flag(
                str(flag["gate"]),
                str(flag["version"]),
                tuple(str(option) for option in cast("Sequence[object]", flag.get("options", []))),
            )
            for flag in flags
        ),
        details=path_of("details"),
    )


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


UNPAID_KEYS: tuple[str, ...] = ("max_fires", "repeat")
"""The settings of a gate or an option that the score doesn't model, so that a try changing them changes no savings."""

TEXT_KEYS: tuple[str, ...] = ("reply", "tool_call")
"""The settings of an option that are its fixed text, which change no question."""

SHADOW_KEY = "shadow"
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
    try:
        new, old = yaml.safe_load(revised), yaml.safe_load(kept)
    except yaml.YAMLError:
        return False
    return _comparable(new) == _comparable(old)


def _comparable(data: object) -> object:
    """Return a gates file's ``user_tools`` and its gates, in order, without what keeps every question."""
    # A change to user_tools changes the user's words and the turns, which the score counts.
    found: list[object] = [_get(data, USER_TOOLS_KEY)]
    for name, entry in _gates_of(data):
        kept = {key: value for key, value in entry.items() if key not in UNPAID_KEYS}
        kept["options"] = [
            {key: value for key, value in option.items() if key not in (*UNPAID_KEYS, *TEXT_KEYS, SHADOW_KEY)}
            for option in _options_of(entry)
        ]
        found.append((name, kept))
    return found


def _gates_of(data: object) -> list[tuple[str, dict[str, object]]]:
    """Return a parsed gates file's gates, by name, in order."""
    gates = _get(data, "gates")
    if not isinstance(gates, Mapping):
        return []
    return [
        (str(name), dict(cast("Mapping[str, object]", entry)))
        for name, entry in cast("Mapping[object, object]", gates).items()
        if isinstance(entry, Mapping)
    ]


def _options_of(entry: Mapping[str, object]) -> list[dict[str, object]]:
    """Return a parsed gate's options, in order."""
    options = entry.get("options")
    if not isinstance(options, list):
        return []
    return [
        dict(cast("Mapping[str, object]", option))
        for option in cast("list[object]", options)
        if isinstance(option, Mapping)
    ]


def unknown_user_tools(gates: Sequence[Gate], records: Iterable[RunRecord]) -> list[str]:
    """Return a reason when the gates file's ``user_tools`` names a tool no recorded run's agent had or called.

    Args:
        gates: The try's gates, which share its ``user_tools``.
        records: Every run the update has, read and scored.

    Returns:
        The reason, or none.
    """
    if not gates:
        return []
    known: set[str] = set()
    for record in records:
        known |= known_tools(record)
    unknown = sorted(gates[0].user_tools.names - known)
    if not unknown:
        return []
    return [f"the gates file isn't valid: user_tools names {', '.join(unknown)}, which no recorded run's agent has"]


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
    gates = [loaded.gate for loaded in revised]
    before = {loaded.gate.name: loaded for loaded in current}
    excluded = frozenset(evaluation_sessions(store.folder))
    tally = Coverage([])
    built: dict[str, DecisionModel] = {}
    found: dict[str, list[Step] | None] = {}
    reasons: list[str] = []
    lines: list[str] = []
    for flag in flags:
        old = before.get(flag.gate)
        if old is None:
            continue
        if not flag.options:
            lines.append(
                f"flagged {flag.gate} ({flag.version}): the flag names no option, so no "
                "disagreements are replayed, and the try is judged on its savings"
            )
            continue
        rules = recipes[flag.gate].compile
        rows = [
            row
            for row in read_rows(store.data_dir, flag.gate, old.question.fingerprint, excluded)
            if row.get("version") == flag.version and (row.get("source") == AUDIT or row.get("held") == SHADOW)
        ]
        for option in flag.options:
            kept: list[tuple[str, bool]] = []
            resolved = disagreements = 0
            for row in rows:
                if base_option(row.get("decision_model_answer")) != option:
                    continue
                agrees = row.get("label") == row.get("decision_model_answer")
                if not agrees:
                    disagreements += 1
                    if await _resolved(row, option, gates, store, found, labeler, built, cache, tally, usage):
                        resolved += 1
                        continue
                kept.append((str(row.get("session")), agrees))
            count, agreed = counted(kept, rules.max_picks_per_session)
            high = wilson_interval(agreed / count, count, rules.agreement_z)[1] if count else 1.0
            lines.append(
                f"flagged {flag.gate}.{option} ({flag.version}): resolves {resolved} of {disagreements} "
                f"disagreements, {agreed} of {count} counted picks left agree, high end {high:.3f}"
            )
            if count >= rules.min_audits and high < rules.agreement_target:
                reasons.append(
                    f"the try doesn't resolve enough disagreements of the flagged option {option} of {flag.gate} "
                    f"({flag.version}): it resolves {resolved} of {disagreements}, so {agreed} of the {count} counted "
                    f"picks left agree, high end {high:.3f}, below the target {rules.agreement_target:g}, and the "
                    "guard would send it back again"
                )
    return reasons, lines, tally.labeler_skipped


async def _resolved(
    row: Mapping[str, object],
    option: str,
    gates: Sequence[Gate],
    store: Store,
    found: dict[str, list[Step] | None],
    labeler: Labelers | None,
    built: dict[str, DecisionModel],
    cache: MutableMapping[str, str | bool | None],
    tally: Coverage,
    usage: Path | None,
) -> bool:
    """Return whether the try resolves one disagreement, replayed at its row's call, and ``False`` when it can't be."""
    run, place = row.get("run"), row.get("call")
    if not run or not isinstance(place, list) or len(cast("list[object]", place)) != 2:
        return False
    if str(run) not in found:
        try:
            found[str(run)] = steps(read_record(store.runs_dir / f"{run}.jsonl"))
        except (OSError, RecordError):
            found[str(run)] = None
    taken = found[str(run)]
    call = tuple(cast("list[object]", place))
    position = next((index for index, step in enumerate(taken or ()) if step.call == call), None)
    if taken is None or position is None:
        return False
    decided = next((item for item in decided_steps(gates, taken) if item.position == position), None)
    if decided is None:
        # No gate of the try decides the step, so no option of it applies there.
        return True
    if _pinned(gates[decided.gate], option) or not any(
        (offered.made_from or offered.id) == option for offered in decided.at_call.options
    ):
        return True
    if decided.answer is None or not decided.labeled:
        return False
    gate = gates[decided.gate]
    label = await step_label(
        gate, decided.at_call, taken[decided.answer].taken, decided.words, labeler, built, cache, tally, usage
    )
    if label is None:
        return False
    chosen = decided.at_call.option(label)
    new = chosen.made_from or chosen.id
    return new != option and new != base_option(row.get("label"))


def _last_kept(root: Path, config: CheckConfig, names: Sequence[str]) -> Path | None:
    """Return a copy of the current folder with the last kept try's files, from git, or ``None`` outside git."""
    folder = Path(tempfile.mkdtemp(prefix="jit-last-kept-"))
    shutil.copytree(config.current, folder, dirs_exist_ok=True)
    for name in names:
        shown = subprocess.run(  # noqa: S603 -- git with fixed arguments and a file name from the config
            ["git", "show", f"HEAD:{name}"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if shown.returncode != 0:
            shutil.rmtree(folder, ignore_errors=True)
            return None
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(shown.stdout, encoding="utf-8")
    return folder


def _in_head(root: Path, name: str) -> bool:
    """Return whether the last kept try, the repository's ``HEAD``, has the file ``name``, and ``False`` outside git."""
    shown = subprocess.run(  # noqa: S603 -- git with fixed arguments and a file name from the config
        ["git", "cat-file", "-e", f"HEAD:{name}"],  # noqa: S607
        cwd=root,
        capture_output=True,
        check=False,
    )
    return shown.returncode == 0


def _text(root: Path, name: str) -> str:
    """Return a file's text, or an empty one when it isn't there."""
    path = root / name
    return path.read_text(encoding="utf-8") if path.is_file() else ""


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
    allowed = {loaded.gate.labeler for loaded in current if loaded.gate.labeler is not None}
    if default is not None:
        allowed.add(default)
    return [
        f"the labeler of the gate {loaded.gate.name} ({loaded.gate.labeler.provider}, {loaded.gate.labeler.model}) "
        "is neither optimize.labeler nor one the current gates file uses"
        for loaded in revised
        if loaded.gate.labeler is not None and loaded.gate.labeler not in allowed
    ]


def _load(folder: Path, settings: Config) -> tuple[LoadedGate, ...]:
    """Load the gates file of a folder, with the questions its decision points file gives, or raise ``ConfigError``."""
    path = folder / settings.gates
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"{settings.gates}: can't be read ({error})") from error
    return gates_file(folder, text, settings).gates


def _recipes(folder: Path, gates: Iterable[LoadedGate], settings: Config, recipe: Recipe) -> dict[str, Recipe]:
    """Return each gate's recipe, the folder's recipe with its decision points file's overrides."""
    points = load_decision_points(folder, settings)
    return {loaded.gate.name: points.point(loaded.gate.name).recipe(recipe) for loaded in gates}


async def check(
    root: Path, config: CheckConfig, labeler: Labelers | None = default_labelers, usage: Path | None = None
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
    found = CheckResult()
    try:
        settings = load_config(config.folder)
        recipe = Recipe.load(config.folder / settings.recipe)
    except (OSError, ValueError) as error:
        found.reasons.append(f"couldn't judge: the JIT folder's settings can't be read ({error})")
        return found
    gates_name, points_name = settings.gates, settings.decision_points
    written = (root / gates_name).exists() or (root / points_name).exists()
    if not any((written, (config.current / gates_name).is_file(), _in_head(root, gates_name))):
        # The baseline of a first placement has no gates yet, so it saves nothing, and there is nothing to judge.
        found.metrics = {"savings": 0.0, "gain": 0.0, "gain_se": 0.0, "coverage": 0.0}
        found.lines.append("no gates yet: neither the try, the last kept try, nor the current file has a gates file")
        return found
    current: tuple[LoadedGate, ...] = ()
    if (config.current / gates_name).is_file():
        try:
            current = _load(config.current, settings)
            current_recipes = _recipes(config.current, current, settings, recipe)
        except ConfigError as error:
            found.reasons.append(f"couldn't judge: the current gates don't load ({error})")
            return found
    else:
        current_recipes = {}
    try:
        revised = _load(root, settings)
        revised_recipes = _recipes(root, revised, settings, recipe)
    except ConfigError as error:
        found.reasons.append(f"the gates file isn't valid: {error}")
        return found
    if unknown := unknown_labelers(revised, current, settings.optimize.labeler):
        found.reasons += [f"the gates file isn't valid: {reason}" for reason in unknown]
        return found
    store = Store(config.folder)
    try:
        stats = cast("Mapping[str, object]", json.loads(config.stats.read_text(encoding="utf-8")))
        scored = [read_record(store.runs_dir / f"{run}.jsonl") for run in config.scored]
        every = [*(read_record(store.runs_dir / f"{run}.jsonl") for run in config.read), *scored]
    except (OSError, ValueError, RecordError) as error:
        found.reasons.append(f"couldn't judge: the runs or stats can't be read ({type(error).__name__}: {error})")
        return found
    if not scored:
        found.reasons.append("couldn't judge: score.json names no scored runs")
        return found
    live = live_versions(stats, (loaded.gate.name for loaded in current))
    cache: dict[str, str | bool | None] = {}
    if config.cache is not None and config.cache.is_file():
        cache = json.loads(config.cache.read_text(encoding="utf-8"))
    changes = gate_changes(current, revised, live)
    gates = [loaded.gate for loaded in revised]
    found.reasons += decision_points_changes(
        _text(config.current, points_name), _text(root, points_name), [gate.name for gate in gates], points_name
    )
    found.reasons += moved_live_gates(changes)
    found.reasons += run_data(gates, run_text(every), settings.allowed_fixed_values)
    found.reasons += unknown_user_tools(gates, every)
    prices = recipe.cost
    ours = await score(
        revised, current, live, scored, stats, revised_recipes, config.settings, labeler, cache, usage, prices
    )
    theirs = await score(
        current, current, live, scored, stats, current_recipes, config.settings, labeler, cache, usage, prices
    )
    flagged, lines, skipped = await flagged_reasons(
        revised, current, config.flagged, store, current_recipes, labeler, cache, usage
    )
    kept, names = theirs, [gates_name, points_name]
    kept_root = _last_kept(root, config, names)
    # The baseline is the last kept file itself, which has no gain to show.
    same = all(_text(root, name) == _text(kept_root or config.current, name) for name in names)
    kept_points = _text(kept_root or config.current, points_name)
    kept_gates = _text(kept_root or config.current, gates_name)
    if kept_root is not None:
        try:
            last = _load(kept_root, settings)
            last_recipes = _recipes(kept_root, last, settings, recipe)
            kept = await score(
                last, current, live, scored, stats, last_recipes, config.settings, labeler, cache, usage, prices
            )
        except ConfigError:
            kept = theirs
        finally:
            shutil.rmtree(kept_root, ignore_errors=True)
    if config.cache is not None:
        config.cache.write_text(json.dumps(cache, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    gain, se = paired_gain(ours, kept, config.bootstrap_samples)
    assert ours.coverage is not None
    found.metrics = {"savings": ours.savings, "gain": gain, "gain_se": se, "coverage": ours.coverage.share}
    found.lines.append(f"unit: {ours.unit} ({ours.unit_reason})")
    for gate in ours.gates:
        rates = ", ".join(f"{option.name} {option.rate:.2f} {option.basis}" for option in gate.options) or "none"
        found.lines.append(
            f"{gate.name}: saves {gate.savings:.4g} per run (covers {gate.covered:.4g}, waits {gate.wait:.0f} runs; "
            f"rates: {rates})"
        )
    found.lines += lines
    found.reasons += flagged
    skipped += ours.coverage.labeler_skipped + (kept.coverage.labeler_skipped if kept.coverage is not None else 0)
    if skipped:
        found.reasons.append(f"couldn't judge: the labeler was down, so {skipped} steps went unlabeled")
    found.reasons += margin_reasons(ours, theirs, config.live_change_margin)
    # A try that changes only what keeps every question has no noise to rise above, and needs only to save no less.
    # The reviewer and the person approving judge the change.
    unpaid = text_only(_text(root, gates_name), kept_gates) and _text(root, points_name) == kept_points
    if unpaid and not same and gain < 0:
        found.reasons.append(
            f"the try changes only fixed text, comments, caps, repeat, or shadow, but saves {-gain:.4g} {ours.unit} "
            "per run less than the last kept try"
        )
    elif not unpaid and not same and not gain > config.min_gain_se * se:
        found.reasons.append(
            f"the gain over the last kept file, {gain:.4g} {ours.unit} per run, isn't above {config.min_gain_se:g} "
            f"standard errors ({se:.4g}) of a paired bootstrap over {len(set(ours.sessions))} scored sessions"
        )
    return found


OUTSIDE_FLAG = "--outside-autohelix"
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
    parser = argparse.ArgumentParser(
        prog="python -m ai_functions.experimental.jit.optimize.score", description=(__doc__ or "").split("\n")[0]
    )
    parser.add_argument("--config", type=Path, required=True, help="the check's score.json, which jit optimize writes")
    parser.add_argument(OUTSIDE_FLAG, action="store_true", help="run by hand, outside AutoHelix's checks")
    args = parser.parse_args(argv)
    if not os.environ.get("AUTOHELIX_CALL") and not args.outside_autohelix:
        print(
            "this is AutoHelix's check of each try, which runs it after the try (AUTOHELIX_CALL is unset); "
            f"pass {OUTSIDE_FLAG} to run it by hand",
            file=sys.stderr,
        )
        return 2
    try:
        config = read_check_config(args.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"couldn't judge: {args.config} can't be read ({type(error).__name__}: {error})")
        return 1
    details = None
    handler: logging.Handler | None = None
    if config.details is not None:
        config.details.mkdir(parents=True, exist_ok=True)
        details = config.details / f"{os.environ.get('AUTOHELIX_ITERATION') or 'by-hand'}.txt"
        # The labeler's warnings, among others, quote scored steps, so they go to the file, and with a handler of
        # its own, the root logger no longer writes them to stderr.
        handler = logging.FileHandler(details, encoding="utf-8")
        logging.getLogger().addHandler(handler)
        # A library's warnings go there too, rather than to stderr.
        logging.captureWarnings(True)
    found = os.environ.get("AUTOHELIX_USAGE_FILE")
    try:
        result = asyncio.run(check(Path.cwd(), config, usage=Path(found) if found else None))
    finally:
        if handler is not None:
            logging.captureWarnings(False)
            logging.getLogger().removeHandler(handler)
            handler.close()
    if details is not None:
        with details.open("a", encoding="utf-8") as file:
            file.write("".join(line + "\n" for line in result.lines))
    else:
        print("\n".join(result.lines))
    print("\n".join(f"##autohelix[{name}={value:.6g}]" for name, value in result.metrics.items()))
    if result.reasons:
        # One line each, since AutoHelix's last line of the check's output is the reason the note gives, and an
        # error such as YAML's spans several.
        print("\n".join(" ".join(reason.split()) for reason in result.reasons))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
