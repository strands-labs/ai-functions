"""What happened with each gate of a JIT folder, for an agent that revises its gates file, as ``stats.json``.

``gate_stats`` gathers, for each gate of the applied gates file, the evidence an agent reads before
changing it: whether it has a live version and for how long, its labels and compiles, its held-out
accuracy per option, its audited agreement, how often its live version takes the steps its options
cover, its steps and fires per run, the calls its guards held back, each option's state (answering
or in shadow, and why, see ``quality``), the guard's flags since the version went live, and the
reward of the runs of unexplored sessions beside that of explored ones. ``write_stats`` writes it.
A gates file's score (``score``) reads its options' states and rates too, so that the agent and the
score see the same numbers.

A number with too little data behind it is replaced by a note that says so, so that the agent
doesn't act on it.

**The answer rate** is the share of the steps that an option that acts covers which the live
version takes, since it went live. Each call counts once. The version took a call when it answered
with an option that acts, in a row of its own or, for an audit, in the audit's label row. It had a
chance at a call it didn't take when the LLM's label is an option that acts. Rows of exploration
and collecting are left out, since the version had no chance at them.

**Each option's rates** are its ``answer_rate``, measured the same way but for its own steps alone
since it last started answering (``option_answer_rate``), and its ``expected_rate``, the share of
the held-out steps it labels that the version answers rightly at its threshold, from the
acceptance check's ``heldout_by_label`` (``expected_rates``).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from ..config import Config, load_config
from ..decision.data import DECISION_MODEL_ROW, LLM_ROW, read_rows_file
from ..decision.jobs import Recipe
from ..decision.labels import AUDIT, BLOCKED, COLLECTING, EXPLORATION
from ..decision.loop import DecisionPoint
from ..decision.planner import CompilePlan, read_rows
from ..decision.registry import Registry, Version
from ..decision.report import jit_report, job_gpu_hours
from ..decision_points import load_decision_points
from ..gates.file import Gate, gates_file
from ..gates.runtime import HELD_FIELD
from ..quality import ANSWERING, FLAGGED, MIN_REWARD_RUNS, OptionState, base_option, read_states
from ..records import RecordError, read_record
from ..runs import evaluation_sessions
from ..store import Store, write_atomically

STATS_FILE = "stats.json"
"""The file ``write_stats`` writes."""

NOT_RECORDED = "not recorded"
"""What a number is when the data it comes from isn't recorded, such as a job without held-out rows."""

MIN_STEPS = 20
"""The steps an answer rate needs, below which it is too little data."""

NO_CHANCE: tuple[str, ...] = (EXPLORATION, COLLECTING)
"""The sources of label rows at which the live version had no chance."""


def acts(gate: Gate, name: object) -> bool:
    """Return whether an option of the gate acts, a candidate as the option it was made from.

    Args:
        gate: The gate.
        name: An option's name, or a candidate's.

    Returns:
        Whether it has a reply or a tool call, or expands into calls.
    """
    try:
        option = gate.option(base_option(name))
    except (KeyError, ValueError):
        return False
    return option.fires or option.expand is not None


def answer_rate(rows: Iterable[Mapping[str, object]], gate: Gate) -> tuple[int, int]:
    """Count the steps an acting option covers that the live version took, and those it had a chance at.

    Args:
        rows: The gate's rows since its live version went live.
        gate: The gate.

    Returns:
        The steps it took, and the steps it had a chance at, which include those it took.
    """
    taken = chances = 0
    for row in rows:
        if row.get("type") == DECISION_MODEL_ROW:
            if acts(gate, row.get("answer")):
                taken += 1
                chances += 1
            continue
        if row.get("type") != LLM_ROW or row.get("source") in NO_CHANCE:
            continue
        if row.get("source") == AUDIT and acts(gate, row.get("decision_model_answer")):
            # The version would have taken the audited step, and its label row is the call's only row.
            taken += 1
            chances += 1
        elif acts(gate, row.get("label")):
            chances += 1
    return taken, chances


def option_answer_rate(rows: Iterable[Mapping[str, object]], option: str, since: str) -> tuple[int, int]:
    """Count the steps an option labels that the live version took with it, and those it had a chance at.

    A row of the version's own answer with the option counts as taken, and an audit counts as taken
    when the version picked the option and the LLM's label is it too. Any other row whose label is
    the option is a chance it missed. Rows of exploration and collecting are left out, as are rows
    recorded before ``since``.

    Args:
        rows: The gate's rows since its live version went live.
        option: The option, a candidate counting as the option it came from.
        since: When the option last started answering, in UTC, as ISO 8601.

    Returns:
        The steps it took, and the steps it had a chance at, which include those it took.
    """
    taken = chances = 0
    for row in rows:
        if str(row.get("recorded_at", "")) < since:
            continue
        if row.get("type") == DECISION_MODEL_ROW:
            if base_option(row.get("answer")) == option:
                taken += 1
                chances += 1
            continue
        if row.get("type") != LLM_ROW or row.get("source") in NO_CHANCE or base_option(row.get("label")) != option:
            continue
        chances += 1
        if row.get("source") == AUDIT and base_option(row.get("decision_model_answer")) == option:
            taken += 1
    return taken, chances


def expected_rates(version: Version) -> dict[str, float]:
    """Return the share of the held-out steps each option labels that a version answers rightly at its threshold.

    A candidate's steps count toward the option it came from, but only the answers with the candidate
    itself count as right, since another candidate of the option, such as another line's lookup, is
    a wrong answer.

    Args:
        version: The version, whose acceptance check recorded ``heldout_by_label``.

    Returns:
        Each option's share, by its name, or none when the check didn't record the numbers.
    """
    numbers = (version.acceptance or {}).get("numbers") or {}
    by_label = numbers.get("heldout_by_label") if isinstance(numbers, dict) else None
    if not isinstance(by_label, dict):
        return {}
    labeled: Counter[str] = Counter()
    answered: Counter[str] = Counter()
    for label, entry in cast("dict[str, Any]", by_label).items():
        if not isinstance(entry, dict):
            continue
        name = base_option(label)
        labeled[name] += int(entry.get("rows") or 0)
        answers = cast("dict[str, Any]", entry.get("taken_as") or {})
        answered[name] += sum(int(count) for given, count in answers.items() if given == label)
    return {name: round(answered[name] / count, 4) for name, count in sorted(labeled.items()) if count}


def option_entry(
    state: OptionState, expected: float | None, rows: Sequence[Mapping[str, object]], name: str
) -> dict[str, object]:
    """Return an option's entry in ``stats.json``, with its state, why, and its rates.

    Args:
        state: Its state.
        expected: Its expected rate, or ``None`` when it has none.
        rows: The gate's rows since its live version went live.
        name: The option's name.

    Returns:
        ``state``, ``reason``, ``cause``, ``expected_rate``, and ``answer_rate``, the last two notes
        when there is too little data, or when the option doesn't answer.
    """
    measured: dict[str, object] | str = "in shadow"
    if state.state == ANSWERING:
        taken, chances = option_answer_rate(rows, name, state.since)
        measured = (
            {"taken": taken, "chances": chances, "rate": round(taken / chances, 3)}
            if chances >= MIN_STEPS
            else f"too little data ({chances} steps it labels since it started answering, fewer than {MIN_STEPS})"
        )
    return {
        "state": state.state,
        "reason": state.reason,
        "cause": state.cause,
        "expected_rate": NOT_RECORDED if expected is None else expected,
        "answer_rate": measured,
    }


def per_run(rows: Sequence[Mapping[str, object]], gate: Gate) -> dict[str, object]:
    """Return the gate's steps per run, and each acting option's fires per run, over the rows' runs.

    Args:
        rows: The gate's rows, each with the run it came from.
        gate: The gate.

    Returns:
        ``runs``, ``steps_per_run``, and ``fires_per_run`` by option, a candidate's fires counting as
        the option it came from.
    """
    runs = {row.get("run") for row in rows if row.get("run")}
    if not runs:
        return {"runs": 0}
    fires: Counter[str] = Counter(
        base_option(row.get("answer"))
        for row in rows
        if row.get("type") == DECISION_MODEL_ROW and acts(gate, row.get("answer"))
    )
    return {
        "runs": len(runs),
        "steps_per_run": round(sum(1 for row in rows if row.get("run")) / len(runs), 2),
        "fires_per_run": {option: round(count / len(runs), 3) for option, count in sorted(fires.items())},
    }


def blocked(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, int]]:
    """Count, by the option the live version picked, the calls a hold kept back, by the rule that did.

    Args:
        rows: The gate's rows.

    Returns:
        For each option, how many of its picks each rule held back (``cap``, ``repeat``,
        ``tool_not_offered``, or ``shadow``), or ``NOT_RECORDED`` for rows that don't say.
    """
    found: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row.get("type") == LLM_ROW and row.get("fallback_reason") == BLOCKED:
            rule = row.get(HELD_FIELD)
            found[base_option(row.get("decision_model_answer"))][str(rule) if rule else NOT_RECORDED] += 1
    return {option: dict(sorted(rules.items())) for option, rules in sorted(found.items())}


def heldout_by_option(version: Version | None, decision_point: str) -> dict[str, object] | str:
    """Return a version's held-out accuracy per option, and the pairs of options it confused most.

    The rows come from the version's job, ``reports/adapter_heldout_rows.jsonl``, with each held-out
    row's label by its position among the row's options and the version's answer, and the job's
    ``heldout.jsonl``, with each row's options. Candidates count as the option they were made from.

    Args:
        version: The version, or ``None``.
        decision_point: The decision point's name.

    Returns:
        ``by_option`` (for each option, its ``rows``, ``right``, and ``accuracy``) and ``confused``
        (the five most frequent pairs of a label and a wrong answer, with their counts), or
        ``NOT_RECORDED`` when the job has no such reports.
    """
    if version is None or not version.job:
        return NOT_RECORDED
    job = Path(version.job)
    answers_file = job / "reports" / "adapter_heldout_rows.jsonl"
    examples_file = job / "data" / decision_point / version.fingerprint / "heldout.jsonl"
    if not answers_file.is_file() or not examples_file.is_file():
        return NOT_RECORDED
    examples = read_rows_file(examples_file)
    totals: Counter[str] = Counter()
    right: Counter[str] = Counter()
    confused: Counter[tuple[str, str]] = Counter()
    for answer in read_rows_file(answers_file):
        position = answer.get("position")
        if not isinstance(position, int) or not 0 <= position < len(examples):
            continue
        label = _option_name(examples[position], answer.get("label"))
        if label is None:
            continue
        given = base_option(answer.get("answer_name"))
        totals[label] += 1
        if given == label:
            right[label] += 1
        else:
            confused[label, given] += 1
    if not totals:
        return NOT_RECORDED
    return {
        "by_option": {
            option: {"rows": count, "right": right[option], "accuracy": round(right[option] / count, 3)}
            for option, count in sorted(totals.items())
        },
        "confused": [[label, given, count] for (label, given), count in confused.most_common(5)],
    }


def _option_name(example: Mapping[str, object], label: object) -> str | None:
    """Return the option a held-out example's label is, from its position among the example's options."""
    options = example.get("options")
    if isinstance(options, str):
        try:
            options = cast("object", json.loads(options))
        except ValueError:
            return None
    try:
        index = int(str(label))
    except ValueError:
        return None
    if not isinstance(options, list):
        return None
    found = cast("list[object]", options)
    if not 0 <= index < len(found):
        return None
    option = found[index]
    if isinstance(option, list):
        named = cast("list[object]", option)
        return base_option(named[0]) if named else None
    return base_option(option)


def reward(
    rows: Iterable[Mapping[str, object]], runs_dir: Path, min_runs: int = MIN_REWARD_RUNS
) -> dict[str, object] | str:
    """Compare the reward of the runs of unexplored sessions with that of explored sessions, as the guard does.

    The groups are those of exploration's random draw of sessions, every run of an unexplored
    session against every run of an explored one, so that their difference is the effect of having
    the version live (see ``quality``).

    Args:
        rows: The gate's rows since its live version went live.
        runs_dir: The JIT folder's ``state/runs/``, whose records hold the rewards.
        min_runs: The runs each side needs.

    Returns:
        ``with_version`` and ``llm_only``, each with its ``runs`` and ``mean`` reward, or a note that
        one side has too little data.
    """
    found = list(rows)
    explored = {str(row.get("session")) for row in found if row.get("source") == EXPLORATION}
    sides: dict[str, set[str]] = {"with_version": set(), "llm_only": set()}
    for row in found:
        if row.get("run"):
            sides["llm_only" if str(row.get("session")) in explored else "with_version"].add(str(row["run"]))
    rewards: dict[str, list[float]] = {name: [] for name in sides}
    for name, runs in sides.items():
        for run in runs:
            try:
                value = read_record(runs_dir / f"{run}.jsonl").reward
            except (OSError, RecordError):
                continue
            if isinstance(value, int | float) and not isinstance(value, bool):
                rewards[name].append(float(value))
    short = [
        f"{name} has {len(values)} runs with a reward" for name, values in rewards.items() if len(values) < min_runs
    ]
    if short:
        return f"too little data ({', '.join(short)}, fewer than {min_runs})"
    return {
        name: {"runs": len(values), "mean": round(sum(values) / len(values), 4)} for name, values in rewards.items()
    }


def point_stats(
    point: DecisionPoint,
    gate: Gate,
    registry: Registry,
    rows: Sequence[Mapping[str, object]],
    plan: CompilePlan,
    labels: Mapping[str, int],
    store: Store,
    min_live_runs: int,
) -> dict[str, object]:
    """Return one gate's entry of ``stats.json``.

    Args:
        point: The gate's decision point.
        gate: The gate.
        registry: Its registry.
        rows: Its rows of its current question, in the order they were recorded.
        plan: The compile planner's view of it now (``PointReport.plan``).
        labels: Its labels by source (``PointReport.labels``).
        store: The JIT folder's state, with its runs, options files, and log.
        min_live_runs: The runs a live version needs before it is judgeable.

    Returns:
        The entry.
    """
    fingerprint = point.question.fingerprint
    versions = [version for version in registry.versions if version.fingerprint == fingerprint]
    live = next((version for version in versions if version.id == registry.active), None)
    entry: dict[str, object] = {
        "live_version": live.id if live else None,
        "labels": dict(sorted(labels.items())),
        "compiles": [
            {
                "version": version.id,
                "stage": version.stage,
                "labels": version.labels_at_compile,
                "reason": (version.acceptance or {}).get("reason"),
            }
            for version in versions
        ],
        "heldout": heldout_by_option(live or (versions[-1] if versions else None), point.name),
        # What its last compile took, which a revision's score charges again for each compile a changed gate needs.
        "last_compile_gpu_hours": job_gpu_hours(versions[-1].job) if versions else None,
        **per_run(rows, gate),
        "blocked": blocked(rows),
    }
    min_audits = point.recipe.compile.min_audits
    if plan.audits < min_audits or plan.agreement is None:
        entry["agreement"] = f"too little data ({plan.audits} audits in the recent window, fewer than {min_audits})"
    else:
        entry["agreement"] = {"audits": plan.audits, "agreement": round(plan.agreement, 3)}
    if live is None:
        entry["since_live"] = "no live version"
        return entry
    since = [row for row in rows if row.get("version") == live.id]
    states = read_states(store.models_dir, point.name)
    expected = expected_rates(live)
    entry["options"] = (
        {name: option_entry(state, expected.get(name), since, name) for name, state in sorted(states.options.items())}
        if states is not None and states.is_for(live.id, live.created_at)
        else NOT_RECORDED
    )
    entry["flagged"] = [
        {key: value for key, value in flag.items() if key in ("at", "option", "detail")}
        for flag in store.entries()
        if flag.get("kind") == FLAGGED and flag.get("point") == point.name and flag.get("version") == live.id
    ]
    entry["reward"] = reward(since, store.runs_dir)
    runs = len({row.get("run") for row in since if row.get("run")})
    taken, chances = answer_rate(since, gate)
    entry["since_live"] = {
        "runs": runs,
        "judgeable": runs >= min_live_runs,
        "answer_rate": (
            {"taken": taken, "chances": chances, "rate": round(taken / chances, 3)}
            if chances >= MIN_STEPS
            else f"too little data ({chances} steps an acting option covers, fewer than {MIN_STEPS})"
        ),
    }
    return entry


def gate_stats(folder: Path, config: Config | None = None, min_live_runs: int = 50) -> dict[str, object]:
    """Return ``stats.json``'s content for the gates of a JIT folder's applied gates file.

    Args:
        folder: The JIT folder.
        config: Its settings, or ``None`` to read them from its ``config.yaml``.
        min_live_runs: The runs a live version needs before it is judgeable.

    Returns:
        Each gate's entry, by its name, in the gates file's order, or none when no gates file is applied.
    """
    settings = config or load_config(folder)
    store = Store(folder)
    applied = store.applied()
    if applied is None:
        return {}
    loaded = gates_file(folder, store.gates_text(applied.hash), settings)
    recipe = Recipe.load(folder / settings.recipe)
    entries = load_decision_points(folder, settings)
    excluded = frozenset(evaluation_sessions(folder))
    points = [
        DecisionPoint(item.gate.name, item.question, entries.point(item.gate.name).recipe(recipe), item.live, excluded)
        for item in loaded.gates
    ]
    report = jit_report(store.models_dir, store.data_dir, points)
    found: dict[str, object] = {}
    for point, item, point_report in zip(points, loaded.gates, report.points, strict=True):
        rows = read_rows(store.data_dir, point.name, point.question.fingerprint, excluded)
        found[point.name] = point_stats(
            point,
            item.gate,
            Registry.load(store.models_dir, point.name),
            rows,
            point_report.plan,
            point_report.labels,
            store,
            min_live_runs,
        )
    return found


def write_stats(folder: Path, stats: Mapping[str, Any]) -> Path:
    """Write ``stats.json`` into a folder.

    Args:
        folder: The folder.
        stats: What ``gate_stats`` returned.

    Returns:
        The file written.
    """
    path = folder / STATS_FILE
    write_atomically(path, json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    return path
