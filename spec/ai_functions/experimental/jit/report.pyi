"""``jit report``, what JIT did in each run and for each version, built from the runs' records alone.

A run's report counts its steps, the calls at its decision points, a gate's model calls and a
function's calls alike, and of those, the steps a decision model answered, which are the LLM calls
the run saved. A saved step's tokens aren't recorded, since the LLM never ran, so they are
estimated, for each decision point, as the mean tokens of the steps the LLM answered there in every
run of the folder, whichever runs the report lists. The report also counts the run's LLM calls, its
labeler's calls and their tokens, and its reward.

A version's report adds up the runs whose steps name it, evaluation runs left out, and gives the
mean reward of its explored and unexplored sessions' runs apart, as the quality guard splits them,
since only exploration's random draw makes the two groups alike. The difference of the two means
is the version's effect on the reward, once each group has enough runs. Evaluation runs are reported
apart, with their own mean reward.

``report(folder)`` returns the report as an object, whose ``lines`` are what ``jit report`` prints,
and whose ``as_json`` is what ``jit report --json`` prints, so that a driver can join its own fields
to the same rows by their run.
"""

from .decision.data import DECISION_MODEL_ROW as DECISION_MODEL_ROW, LLM_ROW as LLM_ROW
from .records import RunRecord as RunRecord, read_records as read_records
from .runs import TOKEN_KINDS as TOKEN_KINDS
from .store import Store as Store
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

LABEL_TOKENS: dict[str, str]
"""The token fields of a step the LLM answered, as its ``decision`` line records them, by their run's names."""

@dataclass(frozen=True)
class RunReport:
    """What JIT did in one run.

    Args:
        run: The run's id.
        session: Its session.
        task: Its task, as the driver gave it.
        started_at: When it started, in UTC, as ISO 8601.
        status: How it ended (``ok``, ``error``, or ``cancelled``), or ``None`` before it ended.
        evaluation: Whether it is an evaluation run.
        explored: Whether its session is explored, so that the LLM answered every call.
        versions: The versions its steps name, as ``point:version``, in order.
        steps: The calls at its decision points.
        by_model: The steps a decision model answered, each one LLM call saved.
        llm_calls: The LLM calls it made, an agent's model calls and a function's calls together.
        tokens: The tokens of its agents' LLM calls, by kind, as its end recorded them, none for a
            run that hasn't ended.
        saved_tokens: The tokens of the saved LLM calls, estimated, by kind.
        labeler_calls: Its gates' labeler calls.
        labeler_tokens: The tokens of those calls, by kind.
        reward: Its reward, or ``None`` when the driver reported none.
    """

    run: str
    session: str
    task: object
    started_at: str
    status: str | None
    evaluation: bool
    explored: bool
    versions: tuple[str, ...]
    steps: int
    by_model: int
    llm_calls: int
    tokens: Mapping[str, int]
    saved_tokens: Mapping[str, int]
    labeler_calls: int
    labeler_tokens: Mapping[str, int]
    reward: float | None
    @property
    def share(self) -> float:
        """The share of its steps that a decision model answered, 0 for a run with none."""

@dataclass(frozen=True)
class VersionReport:
    """What one version of a decision point did, over the runs whose steps name it, evaluation runs left out.

    Args:
        point: The decision point.
        version: The version's id.
        runs: The runs.
        explored_runs: Those of explored sessions.
        steps: Their steps at the decision point.
        by_model: Those the version answered.
        saved_tokens: The tokens of the LLM calls it saved, estimated, by kind.
        labeler_calls: The decision point's labeler calls in those runs.
        labeler_tokens: Their tokens, by kind.
        explored_reward: The mean reward of the explored sessions' runs, or ``None`` for none with a
            reward.
        explored_rewarded: How many of them reported a reward.
        unexplored_reward: The mean reward of the other sessions' runs, or ``None``.
        unexplored_rewarded: How many of them reported a reward.
    """

    point: str
    version: str
    runs: int
    explored_runs: int
    steps: int
    by_model: int
    saved_tokens: Mapping[str, int]
    labeler_calls: int
    labeler_tokens: Mapping[str, int]
    explored_reward: float | None
    explored_rewarded: int
    unexplored_reward: float | None
    unexplored_rewarded: int
    @property
    def share(self) -> float:
        """The share of the steps that the version answered, 0 for none."""

@dataclass(frozen=True)
class Report:
    """What JIT did, run by run and version by version.

    Args:
        runs: Each run, in the order they started.
        versions: Each version, by decision point and then version.
        evaluation_runs: How many runs are evaluation runs.
        evaluation_reward: The mean reward of the evaluation runs that reported one, or ``None``.
    """

    runs: tuple[RunReport, ...] = ...
    versions: tuple[VersionReport, ...] = ...
    evaluation_runs: int = ...
    evaluation_reward: float | None = ...
    def lines(self) -> list[str]:
        """Return the report as ``jit report`` prints it, a line per run, then a line per version.

        Returns:
            The lines.
        """
    def as_json(self) -> dict[str, object]:
        """Return the report as ``jit report --json`` prints it, each row with its share.

        Returns:
            The report, with ``runs``, ``versions``, ``evaluation_runs``, and ``evaluation_reward``.
        """

@dataclass
class _Totals:
    """A version's counts as the runs are added up."""

    runs: int = ...
    explored_runs: int = ...
    steps: int = ...
    by_model: int = ...
    saved: Counter[str] = field(default_factory=Counter[str])
    labeler_calls: int = ...
    labeler: Counter[str] = field(default_factory=Counter[str])
    rewards: dict[bool, list[float]] = ...

def report(folder: str | Path, last: int = 0) -> Report:
    """Return what JIT did in a JIT folder's runs, from their records alone, changing nothing.

    Args:
        folder: The JIT folder.
        last: Only the last ``last`` runs, by their start, or every run for 0. The saved tokens are
            estimated from every run, so that a run's estimate is the same whatever ``last`` is.

    Returns:
        The report.
    """

def main(argv: Sequence[str] | None = None) -> int:
    """Run ``jit report``, which prints what JIT did in a JIT folder's runs.

    Args:
        argv: The command's arguments, or ``None`` for the process's.

    Returns:
        The exit status.
    """
