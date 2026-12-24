"""How the JIT loop's decision points stand, and what they cost, as ``jit_report`` tells.

``jit_report`` reads each decision point's recorded calls, its registry, its jobs' folders, and
its servers' files, and gives, for each decision point:

- its labels, by source, how many its label policy counts, how many an export cannot read, and how
  many are shortened to fit the base model's window
- the versions of its current question, each with its stage, its compile's trigger and labels,
  why it was accepted, rejected, or failed, and its training job's GPU-hours, which count from the
  start of its run to the job's exit, or, for a job that never wrote an exit code, to the last change
  of its output
- the recent window as the compile planner sees it, with the live version's share of answered
  calls, its agreement with the LLM on audits, the share of its calls that failed, and why the loop
  compiles now, or not (the planner's reason, or the loop's own, such as a compile training)
- its calls before its first version went live and since, with the LLM's tokens per call, which
  give what the decision model saved
- its servers' GPU-hours, from the servers' history and from the ones still running, with a running
  server counted up to now until the serving manager's next round finds that the server has stopped
- its training GPU-hours, over every version, earlier questions' included

GPU-hours and tokens are always given, and dollars are given only for what the recipe's optional
``cost`` section prices. ``str(report)`` is a short text summary.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .data import DECISION_MODEL_ROW, LLM_ROW, call_options
from .jobs import JOB_FILE, CostSettings
from .labels import COLLECTING, label_weight
from .loop import MAX_JOB_FAILURES, DecisionPoint, compile_blocker
from .planner import CompilePlan, plan_compile, read_rows
from .questions import DecisionQuestion
from .registry import Registry
from .serving import SERVER_FILE, SERVER_HISTORY, SERVERS_FOLDER
from .states import option_texts, shorten_state, state_budget
from .trainers import EXIT_FILE, LOG_FILE, STARTED_FILE

TOKEN_KINDS = ("input", "output", "cache_read", "cache_write")
"""The kinds of LLM tokens each call's cost records, as ``llm_<kind>_tokens``."""


@dataclass(frozen=True)
class Usage:
    """The calls of a span of a decision point's life, and the LLM tokens they used.

    Args:
        calls: The calls.
        answered: How many of them the decision model answered.
        tokens: The LLM's tokens, by kind (``input``, ``output``, ``cache_read``, ``cache_write``).
    """

    calls: int
    answered: int
    tokens: dict[str, int]

    @property
    def tokens_per_call(self) -> float | None:
        """The LLM's tokens of every kind per call, or ``None`` without calls."""
        return sum(self.tokens.values()) / self.calls if self.calls else None

    @property
    def answered_share(self) -> float | None:
        """The share of the calls the decision model answered, or ``None`` without calls."""
        return self.answered / self.calls if self.calls else None


@dataclass(frozen=True)
class VersionReport:
    """One version of a decision point.

    Args:
        id: The version.
        stage: Its stage, or ``None`` in a record that has no stage.
        trigger: The planner's trigger of its compile.
        labels: The labels counted when its compile was planned.
        reason: Why it was accepted, rejected, or failed, or ``None`` before it was judged.
        live_utilization: Its share of answered calls after it went live, or ``None`` until that share
            is measured.
        gpu_hours: Its training job's GPU-hours, or ``None`` when its job's run is not recorded.
    """

    id: str
    stage: str | None
    trigger: str | None
    labels: int
    reason: str | None
    live_utilization: float | None
    gpu_hours: float | None


@dataclass(frozen=True)
class PointReport:
    """How one decision point stands, and what it cost.

    Args:
        name: The decision point.
        live: Its live version, or ``None``.
        paused: Whether a person took it down.
        labels: Its labels, by source.
        counted: The labels its label policy counts.
        unreadable: The labels an export cannot read (no session, or a label that is not an option).
        shortened: The labels whose state is shortened to fit the base model's window.
        versions: Its versions, in the order they were trained.
        plan: The compile planner's view of it now, with the recent window's numbers.
        blocked: Why the loop submits no compile now, whatever the planner says (see
            ``ai_functions.experimental.jit.decision.loop.compile_blocker``), or ``None``.
        before_live: Its calls before its first version went live, or ``None`` when none has.
        since_live: Its calls since, or ``None``.
        training_gpu_hours: Its training jobs' GPU-hours, over every version of every question, or
            ``None`` when no job's run was recorded (such as jobs run by hand).
        serving_gpu_hours: Its servers' GPU-hours.
        cost: The recipe's prices.
    """

    name: str
    live: str | None
    paused: bool
    labels: dict[str, int]
    counted: int
    unreadable: int
    shortened: int
    versions: list[VersionReport]
    plan: CompilePlan
    blocked: str | None
    before_live: Usage | None
    since_live: Usage | None
    training_gpu_hours: float | None
    serving_gpu_hours: float
    cost: CostSettings = field(default_factory=CostSettings)

    @property
    def tokens_saved(self) -> float | None:
        """The LLM tokens the decision model saved since its first version went live, against the calls before."""
        if self.before_live is None or self.since_live is None:
            return None
        before, since = self.before_live.tokens_per_call, self.since_live.tokens_per_call
        if before is None or since is None:
            return None
        return (before - since) * self.since_live.calls

    def llm_dollars(self, usage: Usage | None) -> float | None:
        """Return what some calls' LLM tokens cost, or ``None`` without calls or a price for every kind they used.

        Args:
            usage: The calls, such as ``before_live`` or ``since_live``, or ``None``.

        Returns:
            The cost in dollars, at the prices of the recipe's ``cost`` section, or ``None`` when
            ``usage`` is ``None``, or when the calls used a kind of token that has no price.
        """
        if usage is None:
            return None
        total = 0.0
        for kind in TOKEN_KINDS:
            count = usage.tokens.get(kind, 0)
            price = getattr(self.cost, f"llm_{kind}_per_million")
            if count and price is None:
                return None
            total += count * (price or 0.0) / 1_000_000
        return total

    @property
    def gpu_dollars(self) -> float | None:
        """What its training and serving cost, or ``None`` without a GPU-hour price."""
        if self.cost.gpu_hour is None:
            return None
        return ((self.training_gpu_hours or 0.0) + self.serving_gpu_hours) * self.cost.gpu_hour

    def __str__(self) -> str:
        """Return a short text summary."""
        lines = [f"{self.name}: " + (f"live {self.live}" if self.live else "no live version")]
        if self.paused:
            lines[0] += " (paused)"
        sources = ", ".join(f"{source} {count}" for source, count in sorted(self.labels.items()))
        lines.append(
            f"  labels: {sum(self.labels.values())} ({sources or 'none'}); {self.counted} counted; "
            f"{self.unreadable} unreadable; {self.shortened} shortened to fit"
        )
        plan = self.plan
        recent = [
            f"answers {_percent(plan.utilization)}",
            f"agrees on {_percent(plan.agreement)} of {plan.audits} audits",
            f"{_percent(plan.failed_share)} failed",
        ]
        if self.blocked is not None:
            why = self.blocked
        else:
            why = ("compiles: " if plan.compile else "") + plan.reason
        lines.append(f"  recent: {', '.join(recent)}; {why}")
        for version in self.versions:
            hours = "" if version.gpu_hours is None else f", {version.gpu_hours:.2f} GPU-h"
            measured = "" if version.live_utilization is None else f", answered {version.live_utilization:.0%}"
            lines.append(
                f"  {version.id} {version.stage or '-'}: {version.trigger or '-'} compile on {version.labels} labels"
                f"{hours}{measured}" + (f"; {version.reason}" if version.reason else "")
            )
        if self.before_live is not None and self.since_live is not None:
            saved = self.tokens_saved
            before, since = self.before_live, self.since_live
            change = ""
            if before.tokens_per_call and since.tokens_per_call is not None:
                change = f" ({1 - since.tokens_per_call / before.tokens_per_call:.0%} fewer)"
            lines.append(
                f"  calls: {before.calls} before live at {_number(before.tokens_per_call)} LLM tokens each; "
                f"{since.calls} since at {_number(since.tokens_per_call)}{change}, "
                f"{_percent(since.answered_share)} answered; {_number(saved)} tokens saved"
            )
        lines.append(f"  GPU-hours: training {_hours(self.training_gpu_hours)}, serving {self.serving_gpu_hours:.2f}")
        dollars = []
        before_cost, since_cost = self.llm_dollars(self.before_live), self.llm_dollars(self.since_live)
        if before_cost is not None and since_cost is not None:
            dollars.append(f"LLM ${before_cost:.2f} before live, ${since_cost:.2f} since")
        if self.gpu_dollars is not None:
            dollars.append(f"GPUs ${self.gpu_dollars:.2f}")
        if dollars:
            lines.append("  cost: " + "; ".join(dollars))
        return "\n".join(lines)


@dataclass(frozen=True)
class JITReport:
    """How every decision point of the JIT loop stands, and what they cost.

    Args:
        points: Each decision point's report.
        made_at: When the report was made, in UTC.
    """

    points: list[PointReport]
    made_at: str

    @property
    def training_gpu_hours(self) -> float | None:
        """Every decision point's training GPU-hours, or ``None`` when no job's run was recorded."""
        return _known_sum([point.training_gpu_hours for point in self.points])

    @property
    def serving_gpu_hours(self) -> float:
        """Every decision point's serving GPU-hours."""
        return sum(point.serving_gpu_hours for point in self.points)

    def __str__(self) -> str:
        """Return a short text summary, with a block per decision point, and the totals."""
        blocks = [str(point) for point in self.points]
        blocks.append(
            f"total GPU-hours: training {_hours(self.training_gpu_hours)}, serving {self.serving_gpu_hours:.2f}"
        )
        return "\n\n".join(blocks)


def jit_report(
    models_dir: str | Path,
    data_dir: str | Path,
    points: Sequence[DecisionPoint],
    now: datetime | None = None,
    max_job_failures: int = MAX_JOB_FAILURES,
) -> JITReport:
    """Report how each decision point of the loop stands, and what it cost (see the module's docstring).

    Args:
        models_dir: The folder of the registries.
        data_dir: The folder the decision points' calls are recorded in.
        points: The decision points.
        now: The time that running jobs and servers are counted up to, by default now.
        max_job_failures: The loop's ``max_job_failures``, so that the report says the same as the
            loop about a decision point whose jobs failed.

    Returns:
        The report, whose ``str`` is a short text summary.
    """
    moment = now or datetime.now(UTC)
    models = Path(models_dir).expanduser()
    history = _server_history(models)
    return JITReport(
        [_point_report(models, Path(data_dir), point, history, moment, max_job_failures) for point in points],
        moment.isoformat(),
    )


def _point_report(
    models: Path,
    data_dir: Path,
    point: DecisionPoint,
    history: list[dict[str, Any]],
    now: datetime,
    max_job_failures: int,
) -> PointReport:
    fingerprint = point.question.fingerprint
    rows = read_rows(data_dir, point.name, fingerprint, point.exclude_sessions)
    registry = Registry.load(models, point.name)
    llm = [row for row in rows if row.get("type") == LLM_ROW]
    labels = Counter(str(row.get("source", COLLECTING)) for row in llm)
    policy = point.recipe.compile.label_policy
    counted = [row for row in llm if label_weight(row, policy) is not None]
    unreadable = shortened = 0
    for row in counted:
        try:
            names, descriptions = _asked_options(point.question, row)
        except ValueError:
            unreadable += 1
            continue
        if not row.get("session") or row.get("label") not in names:
            unreadable += 1
        budget = state_budget(
            point.recipe.base_model.max_len, [(point.question.text, option_texts(names, descriptions))]
        )
        if isinstance(row.get("state"), str) and shorten_state(row["state"], budget)[1]:
            shortened += 1
    hours = {version.id: job_gpu_hours(version.job) for version in registry.versions}
    versions = [
        VersionReport(
            id=version.id,
            stage=version.stage,
            trigger=version.trigger,
            labels=version.labels_at_compile,
            reason=(version.acceptance or {}).get("reason"),
            live_utilization=version.live_utilization,
            gpu_hours=hours[version.id],
        )
        for version in registry.versions
        if version.fingerprint == fingerprint
    ]
    starts = [
        version.live_from_row
        for version in registry.versions
        if version.fingerprint == fingerprint and version.live_from_row is not None
    ]
    first_live = min(starts) if starts else None
    before = _usage(rows[:first_live]) if first_live is not None else None
    since = _usage(rows[first_live:]) if first_live is not None else None
    return PointReport(
        name=point.name,
        live=registry.active,
        paused=registry.paused,
        labels=dict(labels),
        counted=len(counted),
        unreadable=unreadable,
        shortened=shortened,
        versions=versions,
        plan=plan_compile(rows, registry.compile_state(fingerprint), point.recipe.compile),
        blocked=compile_blocker(registry, rows, point, max_job_failures),
        before_live=before,
        since_live=since,
        training_gpu_hours=_known_sum(list(hours.values())),
        serving_gpu_hours=_serving_gpu_hours(models, point.name, history, now),
        cost=point.recipe.cost,
    )


def _usage(rows: list[dict[str, Any]]) -> Usage:
    calls = [row for row in rows if row.get("type") in (LLM_ROW, DECISION_MODEL_ROW)]
    tokens = dict.fromkeys(TOKEN_KINDS, 0)
    for row in calls:
        cost = row.get("cost") or {}
        for kind in TOKEN_KINDS:
            value = cost.get(f"llm_{kind}_tokens")
            if isinstance(value, int) and not isinstance(value, bool):
                tokens[kind] += value
    answered = sum(1 for row in calls if row.get("type") == DECISION_MODEL_ROW)
    return Usage(calls=len(calls), answered=answered, tokens=tokens)


def job_gpu_hours(job_folder: str | None) -> float | None:
    """Return a training job's GPU-hours, from when its run started to when it ended, times its GPUs.

    A job ended when it wrote its exit code, or, if it never did (it is running, or it died), at
    its last sign of life, when its output last changed.

    Args:
        job_folder: The job's folder on this machine, or ``None`` for a version trained by hand.

    Returns:
        The job's GPU-hours, or ``None`` when there is no folder, or its run has not started or
        cannot be read.
    """
    if job_folder is None:
        return None
    folder = Path(job_folder)
    try:
        started = json.loads((folder / STARTED_FILE).read_text(encoding="utf-8"))
        described = json.loads((folder / JOB_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    begun = _moment(started.get("started_at") if isinstance(started, dict) else None)
    if begun is None:
        return None
    gpus = _count(described.get("gpus") if isinstance(described, dict) else None)
    ended = begun
    for last in (EXIT_FILE, LOG_FILE):
        if (folder / last).exists():
            ended = datetime.fromtimestamp((folder / last).stat().st_mtime, UTC)
            break
    return max(0.0, (ended - begun).total_seconds() / 3600) * gpus


def _server_history(models: Path) -> list[dict[str, Any]]:
    path = models / SERVERS_FOLDER / SERVER_HISTORY
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def _serving_gpu_hours(models: Path, decision_point: str, history: list[dict[str, Any]], now: datetime) -> float:
    """Return a decision point's servers' GPU-hours, from the history's stopped ones and the running ones up to now."""
    hours = 0.0
    for entry in history:
        if entry.get("decision_point") != decision_point:
            continue
        begun, ended = _moment(entry.get("started_at")), _moment(entry.get("stopped_at"))
        if begun is not None and ended is not None:
            hours += max(0.0, (ended - begun).total_seconds() / 3600) * _count(entry.get("gpus"))
    for path in (models / SERVERS_FOLDER / decision_point).glob(f"*/{SERVER_FILE}"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        begun = _moment(record.get("started_at")) if isinstance(record, dict) else None
        if begun is not None:
            node = record.get("node") if isinstance(record.get("node"), dict) else {}
            devices = node.get("devices") if node else None
            gpus = _count(record.get("gpus")) if record.get("gpus") else (len(devices) if devices else 1)
            hours += max(0.0, (now - begun).total_seconds() / 3600) * gpus
    return hours


def _moment(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 1


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f}"


def _known_sum(values: list[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def _hours(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _asked_options(question: DecisionQuestion, row: dict[str, Any]) -> tuple[list[str], list[str | None] | None]:
    """Return the options a labeled call was asked with, which are the question's, or the call's own when they vary."""
    if question.varies:
        return call_options(row)
    return list(question.names), list(question.descriptions) or None
