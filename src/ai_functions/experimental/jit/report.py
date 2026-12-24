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

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .decision.data import DECISION_MODEL_ROW, LLM_ROW
from .records import RunRecord, read_records
from .runs import TOKEN_KINDS
from .store import Store

LABEL_TOKENS: dict[str, str] = {f"llm_{kind}": kind for kind in TOKEN_KINDS}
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
        return self.by_model / self.steps if self.steps else 0.0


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
        return self.by_model / self.steps if self.steps else 0.0


@dataclass(frozen=True)
class Report:
    """What JIT did, run by run and version by version.

    Args:
        runs: Each run, in the order they started.
        versions: Each version, by decision point and then version.
        evaluation_runs: How many runs are evaluation runs.
        evaluation_reward: The mean reward of the evaluation runs that reported one, or ``None``.
    """

    runs: tuple[RunReport, ...] = ()
    versions: tuple[VersionReport, ...] = ()
    evaluation_runs: int = 0
    evaluation_reward: float | None = None

    def lines(self) -> list[str]:
        """Return the report as ``jit report`` prints it, a line per run, then a line per version.

        Returns:
            The lines.
        """
        lines = [_run_line(found) for found in self.runs]
        if self.versions:
            lines += ["", "by version, evaluation runs left out:"]
            lines += [_version_line(found) for found in self.versions]
        if self.evaluation_runs:
            mean = "no reward" if self.evaluation_reward is None else f"mean reward {self.evaluation_reward:.3f}"
            lines += ["", f"evaluation runs: {self.evaluation_runs}, {mean}"]
        return lines

    def as_json(self) -> dict[str, object]:
        """Return the report as ``jit report --json`` prints it, each row with its share.

        Returns:
            The report, with ``runs``, ``versions``, ``evaluation_runs``, and ``evaluation_reward``.
        """
        return {
            "runs": [{**asdict(found), "share": found.share} for found in self.runs],
            "versions": [{**asdict(found), "share": found.share} for found in self.versions],
            "evaluation_runs": self.evaluation_runs,
            "evaluation_reward": self.evaluation_reward,
        }


@dataclass
class _Totals:
    """A version's counts as the runs are added up."""

    runs: int = 0
    explored_runs: int = 0
    steps: int = 0
    by_model: int = 0
    saved: Counter[str] = field(default_factory=Counter[str])
    labeler_calls: int = 0
    labeler: Counter[str] = field(default_factory=Counter[str])
    rewards: dict[bool, list[float]] = field(default_factory=lambda: {True: [], False: []})


def report(folder: str | Path, last: int = 0) -> Report:
    """Return what JIT did in a JIT folder's runs, from their records alone, changing nothing.

    Args:
        folder: The JIT folder.
        last: Only the last ``last`` runs, by their start, or every run for 0. The saved tokens are
            estimated from every run, so that a run's estimate is the same whatever ``last`` is.

    Returns:
        The report.
    """
    records = sorted(read_records(Store(Path(folder)).runs_dir), key=lambda record: record.started_at)
    means = _llm_step_tokens(records)
    if last > 0:
        records = records[-last:]
    runs = tuple(_run_report(record, means) for record in records)
    totals: dict[tuple[str, str], _Totals] = defaultdict(_Totals)
    for record, found in zip(records, runs, strict=True):
        if not record.evaluation:
            _add(totals, record, found, means)
    versions = tuple(_version_report(point, version, found) for (point, version), found in sorted(totals.items()))
    rewards = [found.reward for found in runs if found.evaluation and found.reward is not None]
    return Report(
        runs=runs,
        versions=versions,
        evaluation_runs=sum(found.evaluation for found in runs),
        evaluation_reward=sum(rewards) / len(rewards) if rewards else None,
    )


def _steps(record: RunRecord) -> list[Mapping[str, object]]:
    """Return a run's steps, its ``decision`` lines that say who answered the call."""
    return [line for line in record.decisions if line.get("answered_by") in (LLM_ROW, DECISION_MODEL_ROW)]


def _point(line: Mapping[str, object]) -> str:
    """Return the decision point of a ``decision`` line."""
    return str(line.get("decision_point") or line.get("function_name"))


def _llm_step_tokens(records: Iterable[RunRecord]) -> dict[str, dict[str, float]]:
    """Return the mean tokens, by kind, of the LLM's steps at each decision point, which estimate a saved step's."""
    sums: dict[str, Counter[str]] = defaultdict(Counter)
    counts: Counter[str] = Counter()
    for record in records:
        for line in _steps(record):
            cost = line.get("cost")
            if not isinstance(cost, Mapping):
                continue
            tokens = {kind: cost.get(name) for name, kind in LABEL_TOKENS.items()}
            if not isinstance(tokens["input_tokens"], int):
                continue
            counts[_point(line)] += 1
            sums[_point(line)].update({kind: value for kind, value in tokens.items() if isinstance(value, int)})
    return {point: {kind: sums[point][kind] / counts[point] for kind in TOKEN_KINDS} for point in counts}


def _saved(lines: Iterable[Mapping[str, object]], means: Mapping[str, Mapping[str, float]]) -> Counter[str]:
    """Return the estimated tokens of the LLM calls that the decision model's answers among some steps saved."""
    saved: Counter[str] = Counter()
    for line in lines:
        if line.get("answered_by") == DECISION_MODEL_ROW:
            for kind, value in means.get(_point(line), {}).items():
                saved[kind] += round(value)
    return saved


def _versions(lines: Iterable[Mapping[str, object]]) -> list[tuple[str, str]]:
    """Return the decision points and versions that some steps name, in order, each once."""
    found: dict[tuple[str, str], None] = {}
    for line in lines:
        if line.get("version"):
            found[(_point(line), str(line["version"]))] = None
    return list(found)


def _run_report(record: RunRecord, means: Mapping[str, Mapping[str, float]]) -> RunReport:
    """Return one run's report."""
    steps = _steps(record)
    labeler: Counter[str] = Counter()
    for line in record.labeler_calls:
        tokens = line.get("tokens")
        if isinstance(tokens, Mapping):
            labeler.update({kind: value for kind, value in tokens.items() if isinstance(value, int)})
    agent_calls = sum(call.answered_by == LLM_ROW for call in record.calls)
    function_calls = sum(line.get("answered_by") == LLM_ROW and line.get("call") is None for line in steps)
    status = None if record.ended is None else record.ended.get("status")
    ended_tokens = {} if record.ended is None else record.ended.get("tokens")
    tokens = (
        {kind: value for kind, value in ended_tokens.items() if isinstance(value, int)}
        if isinstance(ended_tokens, Mapping)
        else {}
    )
    return RunReport(
        run=record.run,
        session=record.session,
        task=record.task,
        started_at=record.started_at,
        status=None if status is None else str(status),
        evaluation=record.evaluation,
        explored=record.explored,
        versions=tuple(f"{point}:{version}" for point, version in _versions(steps)),
        steps=len(steps),
        by_model=sum(line.get("answered_by") == DECISION_MODEL_ROW for line in steps),
        llm_calls=agent_calls + function_calls,
        tokens=tokens,
        saved_tokens=dict(_saved(steps, means)),
        labeler_calls=len(record.labeler_calls),
        labeler_tokens=dict(labeler),
        reward=record.reward,
    )


def _add(
    totals: dict[tuple[str, str], _Totals],
    record: RunRecord,
    found: RunReport,
    means: Mapping[str, Mapping[str, float]],
) -> None:
    """Add one run to the totals of each version its steps name."""
    steps = _steps(record)
    for point, version in _versions(steps):
        mine = [line for line in steps if _point(line) == point and str(line.get("version")) == version]
        total = totals[(point, version)]
        total.runs += 1
        total.explored_runs += record.explored
        total.steps += len(mine)
        total.by_model += sum(line.get("answered_by") == DECISION_MODEL_ROW for line in mine)
        total.saved.update(_saved(mine, means))
        calls = [line for line in record.labeler_calls if str(line.get("gate")) == point]
        total.labeler_calls += len(calls)
        for line in calls:
            tokens = line.get("tokens")
            if isinstance(tokens, Mapping):
                total.labeler.update({kind: value for kind, value in tokens.items() if isinstance(value, int)})
        if found.reward is not None:
            total.rewards[record.explored].append(found.reward)


def _version_report(point: str, version: str, found: _Totals) -> VersionReport:
    """Return one version's report from its totals."""
    explored, unexplored = found.rewards[True], found.rewards[False]
    return VersionReport(
        point=point,
        version=version,
        runs=found.runs,
        explored_runs=found.explored_runs,
        steps=found.steps,
        by_model=found.by_model,
        saved_tokens=dict(found.saved),
        labeler_calls=found.labeler_calls,
        labeler_tokens=dict(found.labeler),
        explored_reward=sum(explored) / len(explored) if explored else None,
        explored_rewarded=len(explored),
        unexplored_reward=sum(unexplored) / len(unexplored) if unexplored else None,
        unexplored_rewarded=len(unexplored),
    )


def _tokens(found: Mapping[str, int]) -> str:
    """Return a count of tokens as a short text, its input and output tokens."""
    return f"{found.get('input_tokens', 0):,} in, {found.get('output_tokens', 0):,} out"


def _reward(mean: float | None, count: int) -> str:
    """Return a mean reward and how many runs it is of, as a short text."""
    return "none" if mean is None else f"{mean:.3f} ({count})"


def _run_line(found: RunReport) -> str:
    """Return one run's line."""
    kind = "evaluation" if found.evaluation else "explored" if found.explored else "run"
    reward = "no reward" if found.reward is None else f"reward {found.reward:g}"
    return (
        f"{found.run}  {kind}  {found.steps} steps, {found.by_model} by a decision model ({found.share:.0%}), "
        f"{found.llm_calls} LLM calls, saved about {_tokens(found.saved_tokens)}, labeler {found.labeler_calls} "
        f"calls ({_tokens(found.labeler_tokens)}), {reward}"
    )


def _version_line(found: VersionReport) -> str:
    """Return one version's line."""
    return (
        f"  {found.point} {found.version}  {found.runs} runs ({found.explored_runs} explored), {found.steps} steps, "
        f"{found.by_model} answered ({found.share:.0%}), saved about {_tokens(found.saved_tokens)}, labeler "
        f"{found.labeler_calls} calls ({_tokens(found.labeler_tokens)}), mean reward unexplored "
        f"{_reward(found.unexplored_reward, found.unexplored_rewarded)}, explored "
        f"{_reward(found.explored_reward, found.explored_rewarded)}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``jit report``, which prints what JIT did in a JIT folder's runs.

    Args:
        argv: The command's arguments, or ``None`` for the process's.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(prog="jit report", description="Report what JIT did in each run and version.")
    parser.add_argument("folder", type=Path, help="the JIT folder, such as my_project/jit")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--last", type=int, default=0, help="only the last N runs (default: all)")
    arguments = parser.parse_args(argv)
    found = report(arguments.folder, arguments.last)
    if arguments.json:
        print(json.dumps(found.as_json(), indent=1, ensure_ascii=False, default=str))
    else:
        for line in found.lines():
            print(line)
    return 0
