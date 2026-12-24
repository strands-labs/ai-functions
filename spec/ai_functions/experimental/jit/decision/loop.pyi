"""The JIT loop, which takes each decision point's compiles from the labels its calls record to a live decision model.

``advance`` does one round for every decision point and returns what it did. Whoever runs the AI
functions calls it when it suits them, such as after each batch of sessions, on a timer, or from a
pipeline that versions and ships an agent's changes. A round takes each decision point through four
steps, in order, and each step is a function of its own, so that such a pipeline can call the ones
it needs.

1. ``follow_jobs`` follows the jobs of the decision point's versions still in training, checking a
   finished job's reports for acceptance, and recording a failed job's version as failed, with the
   reason.
2. ``serve_newest`` serves the newest accepted version of the decision point's current question
   that is newer than the live one, which makes it live once its server answers (see
   ``ai_functions.experimental.jit.decision.serving``). A server that fails to start leaves the live version in
   place and is tried again in later rounds, up to ``max_serve_failures`` times.
3. ``measure_live`` measures the live version's share of answered calls once its
   ``measure_sessions`` sessions have passed since it went live, which the planner compares later
   windows against.
4. ``plan_and_submit`` plans a compile when none is training, and submits it when the planner says
   it is due.

A decision point whose live version a person took down (``stop_serving``) is paused. The loop still
follows its jobs, but it neither serves nor compiles the decision point until a version is made live
again or the decision point is resumed (``ServingManager.resume``). After that, the loop never serves
the version taken down unless a person makes it live. Servers whose grace period has passed are
stopped at the end of every round. An error with one decision point is reported as a step of its
own, and the round goes on with the other decision points. Everything a round needs to know is in
the registry (each version's job and stage), so that a loop that stopped, or ran in another process,
picks up where it left off.

The runner of a JIT folder calls ``advance`` at each of its ticks, with the decision points of the
folder's gates file and functions.

Example:
    points = [DecisionPoint("route", question, recipe, live)]
    for batch in batches:
        ...  # run the agent or program on the batch
        advance("models", "data", points, trainer, serving)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import LiveSettings
from .jobs import Recipe, Trainer
from .questions import DecisionQuestion
from .registry import Registry, Version
from .serving import ServingManager

MAX_SERVE_FAILURES: int
"""How many times a version's server may fail to start before the loop stops trying it."""
MAX_JOB_FAILURES: int
"""How many jobs of a decision point's question may fail in a row before the loop stops submitting more."""

MAX_JUDGE_FAILURES: int
"""How many rounds a finished job's reports may be unreadable before its version is recorded as failed."""

@dataclass(frozen=True)
class DecisionPoint:
    """A decision point the loop compiles, with its current question, recipe, and live settings.

    Args:
        name: The decision point's name, which names its registry and its data folder.
        question: The decision point's current question.
        recipe: How its compiles train and when they are accepted, with the changes of its entry in
            the decision points file.
        live: How its live version answers, of which the loop reads ``measure_sessions``.
        exclude_sessions: The sessions whose calls the loop never plans from, measures, or trains on,
            such as those with an evaluation run.
    """

    name: str
    question: DecisionQuestion
    recipe: Recipe
    live: LiveSettings = field(default_factory=LiveSettings)
    exclude_sessions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Refuse a recipe whose acceptance check can't judge the decision point's question."""
        ...

@dataclass(frozen=True)
class Step:
    """One thing a round did for a decision point.

    Args:
        decision_point: The decision point.
        action: What it did, which is ``submitted``, ``accepted``, ``rejected``, ``failed``,
            ``live``, ``serve_failed``, ``measured``, ``stopped`` (a retired server), or ``error``
            (for a decision point whose round failed, with the error). ``follow_jobs`` given
            ``unfinished=True`` also reports a job it found still ``waiting`` to be run or
            ``training``.
        version: The version it concerns, or ``None``.
        detail: Why, or what came of it, in a sentence.
    """

    decision_point: str
    action: str
    version: str | None
    detail: str

@dataclass
class Round:
    """What a round of the loop did, step by step, and where each decision point stands after it.

    Args:
        steps: What it did, in order.
        live: Each decision point's live version, or ``None``.
        training: Each decision point's versions still in training.
        planned: Why each decision point compiles now, or why not yet.
    """

    steps: list[Step] = field(default_factory=list)
    live: dict[str, str | None] = field(default_factory=dict)
    training: dict[str, list[str]] = field(default_factory=dict)
    planned: dict[str, str] = field(default_factory=dict)

def advance(
    models_dir: str | Path,
    data_dir: str | Path,
    points: Sequence[DecisionPoint],
    trainer: Trainer,
    serving: ServingManager | None,
    max_serve_failures: int = MAX_SERVE_FAILURES,
    max_job_failures: int = MAX_JOB_FAILURES,
) -> Round:
    """Do one round of the loop for every decision point, and return what it did.

    Args:
        models_dir: The folder of the registries.
        data_dir: The folder the decision points' calls are recorded in.
        points: The decision points.
        trainer: Where compiles train.
        serving: Where accepted versions are served, or ``None`` for a backend that serves nothing,
            such as a manual one, whose accepted versions wait for a person to serve them.
        max_serve_failures: How many times a version's server may fail to start before the loop
            stops trying it.
        max_job_failures: How many jobs of a question may fail in a row before no more are
            submitted.

    Returns:
        What the round did, and where each decision point stands.
    """
    ...

def follow_jobs(
    models_dir: str | Path, point: DecisionPoint, trainer: Trainer, *, unfinished: bool = False
) -> list[Step]:
    """Judge each finished job of a decision point's versions, or record its failure, and report the others when asked.

    The jobs it follows are those of the decision point's versions still in training, as its registry
    records them.

    Args:
        models_dir: The folder of the registries.
        point: The decision point.
        trainer: Where its compiles train.
        unfinished: Whether to report each job that hasn't ended too, as ``waiting`` or
            ``training``, with how long ago its version was submitted, for a caller that shows how
            each compile stands. ``unfinished`` is off by default, so that a round's steps list only
            what the round did.

    A finished job whose reports can't be read, such as one whose reports are still being written or
    copied back, isn't judged, and its version stays in training, with an ``unjudged`` step, to be
    judged at a later round. A rejection is final, so an unreadable report never rejects a version.
    After ``MAX_JUDGE_FAILURES`` rounds without readable reports, the version is recorded as failed,
    which counts toward the jobs that fail in a row.

    Returns:
        A step for each job that ended, ``accepted``, ``rejected``, or ``failed``, an ``unjudged`` step
        for each finished job whose reports can't be read yet, and, with ``unfinished``, a
        ``waiting`` or ``training`` step for each other job.
    """
    ...

def serve_newest(
    models_dir: str | Path,
    data_dir: str | Path,
    point: DecisionPoint,
    serving: ServingManager,
    max_serve_failures: int = MAX_SERVE_FAILURES,
) -> list[Step]:
    """Make the newest accepted version of the decision point's question live, if it is newer than the live one.

    Args:
        models_dir: The folder of the registries.
        data_dir: The folder the decision point's calls are recorded in.
        point: The decision point.
        serving: Where accepted versions are served.
        max_serve_failures: How many times a version's server may fail to start before the loop
            stops trying it.

    Returns:
        A ``live`` step for a version that went live, a ``serve_failed`` step for one whose server
        did not start, or no steps when no version is to be served.

    Raises:
        ServingMachineError: The machine that serves cannot run servers. Such an error does not count
            as one of the version's serve failures.
    """
    ...

def measure_live(models_dir: str | Path, data_dir: str | Path, point: DecisionPoint) -> list[Step]:
    """Record the live version's share of answered calls over its first sessions, once they have passed.

    The share is measured over the first ``point.live.measure_sessions`` sessions after going live in
    which at most ``compile.max_failed_share`` of its calls failed, so that a server that was down at
    first does not set too low a baseline for the planner's utilization trigger.

    Args:
        models_dir: The folder of the registries.
        data_dir: The folder the decision point's calls are recorded in.
        point: The decision point.

    Returns:
        A ``measured`` step once the share is recorded, or no steps.
    """
    ...

def rejudge(models_dir: str | Path, point: DecisionPoint, version_id: str) -> Step:
    """Judge a version's saved reports again under the decision point's recipe, without training again.

    Use it after the recipe's acceptance rules changed. A rejected version that now passes becomes
    ``accepted``, which the next round serves if it is the newest, and an accepted one that now fails
    becomes ``rejected``. A version that was rolled back from, or taken down, and still passes keeps
    its stage, so that the loop does not serve it again unless a person makes it live. The live
    version is never judged again, so that it is not rejected after the fact. To judge it, take it
    down or roll back first.

    A version's saved reports are judged as they are, with the gate's threshold the job fitted,
    which is the one its server applies, and without fitting the gate again. Rules about the answers
    the gate takes (``target``, ``min_taken``, ``z``) can therefore be changed this way, but a
    higher ``min_threshold`` than the version's threshold rejects it, since its held-out answers
    were taken at the version's own threshold. Changing how the gate is fitted needs a new compile.

    Args:
        models_dir: The folder of the registries.
        point: The decision point, with its current question and recipe.
        version_id: The version's id.

    Returns:
        The ``accepted`` or ``rejected`` step, with the acceptance check's reason.

    Raises:
        ValueError: The version is live, was trained on another question than the decision
            point's current one, has no job, or its job left no reports (it failed).
        RegistryError: The decision point has no such version.
    """
    ...

def plan_and_submit(
    models_dir: str | Path,
    data_dir: str | Path,
    point: DecisionPoint,
    trainer: Trainer,
    max_job_failures: int = MAX_JOB_FAILURES,
) -> tuple[list[Step], str]:
    """Plan the decision point's next compile, unless one is training, and submit it when it is due.

    After a failed job, the next job waits out the recipe's cooldown, so that a broken machine is not
    sent a job every round. After ``max_job_failures`` failed jobs in a row, no job is submitted
    until a person checks the machine and lifts the block with ``jit resume``.

    Args:
        models_dir: The folder of the registries.
        data_dir: The folder the decision point's calls are recorded in.
        point: The decision point.
        trainer: Where its compiles train.
        max_job_failures: How many jobs of the question may fail in a row before no more are
            submitted.

    Returns:
        The steps taken, and why the decision point compiles now, or why not.

    Raises:
        ValueError: A recompile's recipe names another base model than the live version's.
        RegistryError: The question's earlier versions split their labels with another seed.
        HubError: A base model on the Hub cannot be resolved.
    """
    ...

def compile_blocker(
    registry: Registry, rows: Sequence[dict[str, Any]], point: DecisionPoint, max_job_failures: int = MAX_JOB_FAILURES
) -> str | None:
    """Return why the loop submits no compile for a decision point now, whatever the planner says, or ``None``.

    The loop submits no compile while one is training or the decision point is paused, after
    ``max_job_failures`` jobs failed in a row (``failed_in_a_row``), until a person lifts the block with
    ``jit resume``, or until the cooldown after a failed job has passed.
    ``plan_and_submit`` and ``ai_functions.experimental.jit.decision.report.jit_report`` both call this function, so
    that they agree.

    Args:
        registry: The decision point's registry.
        rows: The calls the decision point recorded for its current question.
        point: The decision point.
        max_job_failures: How many jobs of the question may fail in a row before no more are
            submitted.

    Returns:
        The reason, or ``None`` when the loop may submit what the planner plans.
    """
    ...

def failed_in_a_row(registry: Registry, fingerprint: str) -> int:
    """Return how many of a question's newest jobs failed in a row, since a person last lifted the block.

    A person lifts the block with ``jit resume`` (``Registry.lift_failures``), after which the jobs
    failed before it no longer count.

    Args:
        registry: The decision point's registry.
        fingerprint: The question's fingerprint.

    Returns:
        The count.
    """
    ...

def newest_to_serve(registry: Registry, fingerprint: str, max_serve_failures: int) -> Version | None:
    """Return the newest version of the question to serve, whose server may still be tried, or ``None``.

    It is the newest accepted version, newer than the live one when one is live. After a rollback,
    when the live version was trained on another question, or when no version is live and a rollback
    of the gates file restored this question (``Registry.restored``), it may also be a retired
    version of this question, newer or older than the live one, since a retired version passed the
    same acceptance check on this question when it went live. Otherwise, with no version live, as
    after a stopped version's decision point was resumed, a retired version is never brought back,
    since it may share the fault that the version taken down after it was stopped for. A stopped
    version, which a person or the quality guard took down, is never served again here, unless
    ``jit resume`` asked for it (``Registry.resumed``), with no version live.

    Args:
        registry: The decision point's registry.
        fingerprint: The fingerprint of the decision point's current question.
        max_serve_failures: How many times a version's server may fail to start before it is no
            longer tried.

    Returns:
        The version, or ``None`` when no version is to be served.
    """
