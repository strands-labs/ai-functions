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

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .jobs import CostSettings
from .loop import MAX_JOB_FAILURES, DecisionPoint
from .planner import CompilePlan

TOKEN_KINDS: tuple[str, ...]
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
        ...

    @property
    def answered_share(self) -> float | None:
        """The share of the calls the decision model answered, or ``None`` without calls."""
        ...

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
        ...

    def llm_dollars(self, usage: Usage | None) -> float | None:
        """Return what some calls' LLM tokens cost, or ``None`` without calls or a price for every kind they used.

        Args:
            usage: The calls, such as ``before_live`` or ``since_live``, or ``None``.

        Returns:
            The cost in dollars, at the prices of the recipe's ``cost`` section, or ``None`` when
            ``usage`` is ``None``, or when the calls used a kind of token that has no price.
        """
        ...

    @property
    def gpu_dollars(self) -> float | None:
        """What its training and serving cost, or ``None`` without a GPU-hour price."""
        ...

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
        ...

    @property
    def serving_gpu_hours(self) -> float:
        """Every decision point's serving GPU-hours."""
        ...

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
    ...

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
    ...
