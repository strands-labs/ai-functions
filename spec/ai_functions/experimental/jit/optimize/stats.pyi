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

from ..config import Config as Config, load_config as load_config
from ..decision.data import (
    DECISION_MODEL_ROW as DECISION_MODEL_ROW,
    LLM_ROW as LLM_ROW,
    read_rows_file as read_rows_file,
)
from ..decision.jobs import Recipe as Recipe
from ..decision.labels import AUDIT as AUDIT, BLOCKED as BLOCKED, COLLECTING as COLLECTING, EXPLORATION as EXPLORATION
from ..decision.loop import DecisionPoint as DecisionPoint
from ..decision.planner import CompilePlan as CompilePlan, read_rows as read_rows
from ..decision.registry import Registry as Registry, Version as Version
from ..decision.report import jit_report as jit_report, job_gpu_hours as job_gpu_hours
from ..decision_points import load_decision_points as load_decision_points
from ..gates.file import Gate as Gate, gates_file as gates_file
from ..gates.runtime import HELD_FIELD as HELD_FIELD
from ..quality import (
    ANSWERING as ANSWERING,
    FLAGGED as FLAGGED,
    MIN_REWARD_RUNS as MIN_REWARD_RUNS,
    OptionState as OptionState,
    base_option as base_option,
    read_states as read_states,
)
from ..records import RecordError as RecordError, read_record as read_record
from ..runs import evaluation_sessions as evaluation_sessions
from ..store import Store as Store, write_atomically as write_atomically
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

STATS_FILE: str
"""The file ``write_stats`` writes."""
NOT_RECORDED: str
"""What a number is when the data it comes from isn't recorded, such as a job without held-out rows."""
MIN_STEPS: int
"""The steps an answer rate needs, below which it is too little data."""
NO_CHANCE: tuple[str, ...]
"""The sources of label rows at which the live version had no chance."""

def acts(gate: Gate, name: object) -> bool:
    """Return whether an option of the gate acts, a candidate as the option it was made from.

    Args:
        gate: The gate.
        name: An option's name, or a candidate's.

    Returns:
        Whether it has a reply or a tool call, or expands into calls.
    """

def answer_rate(rows: Iterable[Mapping[str, object]], gate: Gate) -> tuple[int, int]:
    """Count the steps an acting option covers that the live version took, and those it had a chance at.

    Args:
        rows: The gate's rows since its live version went live.
        gate: The gate.

    Returns:
        The steps it took, and the steps it had a chance at, which include those it took.
    """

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

def per_run(rows: Sequence[Mapping[str, object]], gate: Gate) -> dict[str, object]:
    """Return the gate's steps per run, and each acting option's fires per run, over the rows' runs.

    Args:
        rows: The gate's rows, each with the run it came from.
        gate: The gate.

    Returns:
        ``runs``, ``steps_per_run``, and ``fires_per_run`` by option, a candidate's fires counting as
        the option it came from.
    """

def blocked(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, int]]:
    """Count, by the option the live version picked, the calls a hold kept back, by the rule that did.

    Args:
        rows: The gate's rows.

    Returns:
        For each option, how many of its picks each rule held back (``cap``, ``repeat``,
        ``tool_not_offered``, or ``shadow``), or ``NOT_RECORDED`` for rows that don't say.
    """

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

def reward(rows: Iterable[Mapping[str, object]], runs_dir: Path, min_runs: int = ...) -> dict[str, object] | str:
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

def gate_stats(folder: Path, config: Config | None = None, min_live_runs: int = 50) -> dict[str, object]:
    """Return ``stats.json``'s content for the gates of a JIT folder's applied gates file.

    Args:
        folder: The JIT folder.
        config: Its settings, or ``None`` to read them from its ``config.yaml``.
        min_live_runs: The runs a live version needs before it is judgeable.

    Returns:
        Each gate's entry, by its name, in the gates file's order, or none when no gates file is applied.
    """

def write_stats(folder: Path, stats: Mapping[str, Any]) -> Path:
    """Write ``stats.json`` into a folder.

    Args:
        folder: The folder.
        stats: What ``gate_stats`` returned.

    Returns:
        The file written.
    """
