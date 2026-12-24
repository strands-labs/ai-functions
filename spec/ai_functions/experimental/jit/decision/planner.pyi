"""Deciding when a decision point should compile a new decision model, from the calls it recorded.

``plan_compile`` reads one decision point's recorded calls, for one question, together with the state
of its last compile and the rules, and decides whether a compile is due, and why. It is a plain
function of its inputs, with no infrastructure, so that a script, a test, or JIT's runner can
call it after each batch of calls.

A decision point compiles for the first time once it has enough labels, with enough of them in the
calibration and held-out splits to check the result. It compiles again when its labels grew by a
set number since a compile that was not accepted, when its labels grew by a set factor since the
compile of the live version, when the live version answers a smaller share of the calls than it
did when it went live, or when it agrees with the LLM on fewer of the audited calls than the target.
A cooldown keeps it from compiling again too soon.

Agreement is measured on the audits of the recent window, often only a few dozen, so it falls below
the target by chance now and then. The agreement trigger therefore fires only when the upper end of
the Wilson score interval of the agreement, ``agreement_z`` standard deviations wide, is below the
target, which means the live version is probably worse than the target and not just unlucky. The
agreement trigger's reason gives the counts, the interval with its confidence, and its upper end.
For example, at the default ``agreement_z`` of 1.0, an agreement trigger might give the reason "the
live version agreed with the LLM on 30 of 39 recent audits (76.9%), with a 68% confidence interval
of [69.6%, 82.9%], whose upper end, 82.9%, is below the 85.0% target".

Labels are counted under the label policy (see ``ai_functions.experimental.jit.decision.labels.label_weight``). The
recent behavior of the live version and the cooldown are measured in sessions.

Default compile rules (``CompileRules``) suit runs of about 1,000 tasks.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .labels import DEFAULT_LABEL_POLICY

FIRST: str
"""The trigger of a decision point's first compile."""

GROWTH: str
"""The trigger of a compile because enough new labels arrived."""

UTILIZATION: str
"""The trigger of a compile because the live version answers a smaller share of the calls."""

AGREEMENT: str
"""The trigger of a compile because the live version agrees with the LLM on fewer audited calls."""

@dataclass(frozen=True)
class CompileRules:
    """When a decision point compiles.

    Args:
        first_labels: The labels needed for the first compile.
        min_split_labels: The labels needed in the calibration split and in the held-out split, so
            that a compile's result can be checked.
        growth_before_live: The new labels, since the last compile, that trigger another compile
            while no version is live (because the last one was not accepted).
        growth_factor_live: The factor by which the labels must grow, since the compile of the live
            version, to trigger another compile. At 1, a recompile starts each time the cooldown passes
            while a version is live.
        growth_after_rejected: The new labels, since a recompile that was not accepted while a model
            is live, that any trigger waits for before another compile, so that a rejected recompile
            is not followed by others trained on almost the same labels. Until a recompile is
            accepted, growth is still measured from the live version's compile, and the other
            triggers still fire.
        utilization_ratio: A compile is triggered when the live version answers a share of the recent
            calls below this fraction of the share it answered when it went live.
        agreement_target: A compile is triggered when the live version agrees with the LLM on fewer
            of the recent audited calls than this share, by the upper end of the agreement's
            interval (see ``agreement_z``). It is a setting of its own, apart from the acceptance
            check's target, even when the two are the same.
        min_audits: The audited calls needed in the recent window to judge agreement, which the
            quality guard also needs of an option's shadow picks and audits before it moves the option.
        max_picks_per_session: The most of one session's shadow picks or audits that count toward
            ``min_audits`` when the quality guard judges an option, so that one long conversation,
            whose picks are linked, can't make up most of the evidence.
        agreement_z: The width of the Wilson score interval of the agreement, in standard deviations
            on each side, whose upper end must be below ``agreement_target`` for a compile to be
            triggered, so that agreement measured on few audits must fall further. At the default
            of 1.0, it is a 68% confidence interval, and at 0, the measured agreement itself is
            compared with the target.
        window_sessions: The number of most recent sessions whose calls measure the live version.
        cooldown_sessions: The sessions that must pass after a compile before another one.
        label_policy: How labels are counted (one of ``ai_functions.experimental.jit.decision.labels.LABEL_POLICIES``).
        split_seed: The seed of the assignment of sessions to splits, which must be the export's.
        max_failed_share: The largest share of the live version's recent calls that may have failed
            (its server could not be reached, or failed) for the window to judge the live version.
            Above that share, the utilization and agreement triggers do not fire, and the first
            measurement after going live waits, so that a broken server does not look like a poor
            model.
    """

    first_labels: int = 1000
    min_split_labels: int = 50
    growth_before_live: int = 750
    growth_factor_live: float = 2.0
    growth_after_rejected: int = 750
    utilization_ratio: float = 0.8
    agreement_target: float = 0.85
    min_audits: int = 20
    max_picks_per_session: int = 4
    window_sessions: int = 50
    cooldown_sessions: int = 24
    label_policy: str = DEFAULT_LABEL_POLICY
    split_seed: int = 0
    max_failed_share: float = 0.05
    agreement_z: float = 1.0

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Any]) -> CompileRules:
        """Read the rules that a recipe's ``compile`` section sets, with the defaults for the others.

        Args:
            settings: The ``compile`` section, a mapping of rule names to values.

        Returns:
            The rules.

        Raises:
            ValueError: ``settings`` has a key that is not a rule.
        """
        ...

@dataclass(frozen=True)
class CompileState:
    """What a decision point's last compile left behind.

    Args:
        compiled_at_session: The number of sessions seen when the last compile was planned, or
            ``None`` before the first compile.
        labels_at_compile: The labels counted when the last compile was planned.
        live: Whether a compiled version is live.
        live_utilization: The share of calls the live version answered when it went live.
        adapter: The live version's adapter, which a recompile continues from.
        label_policy: The label policy that the live version's labels were counted under, or ``None``
            when it is not known.
        rejected_labels: With a version live, the labels counted when the last compile was planned, if
            that compile came after the live version's and was not accepted, or ``None``.
    """

    compiled_at_session: int | None = None
    labels_at_compile: int = 0
    live: bool = False
    live_utilization: float | None = None
    adapter: str | None = None
    label_policy: str | None = None
    rejected_labels: int | None = None

@dataclass(frozen=True)
class CompilePlan:
    """Whether a decision point should compile now, and the numbers behind the decision.

    Args:
        compile: Whether to compile now.
        trigger: The trigger that fired (``first``, ``growth``, ``utilization``, or ``agreement``),
            or ``None``.
        reason: Why, in a sentence.
        labels: The labels counted under the label policy.
        split_labels: The labels counted in each split.
        sessions: The sessions seen.
        utilization: The share of the recent calls the live version was confident about (it answered
            them, or they were audited), or ``None`` when no model was asked.
        agreement: The share of the recent audited calls on which the live version agreed with the
            LLM, or ``None`` when there were too few.
        audits: The audited calls in the recent window.
        continue_from: The adapter a recompile continues from, or ``None`` for a first compile.
        continue_from_labels: The labels that adapter was trained on, counted when its compile was
            planned, or ``None``. A recompile that trains on new labels only skips these.
        continue_from_policy: The label policy those labels were counted under, or ``None``.
        failed_share: The share of the recent calls the live version was asked that failed, or
            ``None`` when it was asked none.
    """

    compile: bool
    trigger: str | None
    reason: str
    labels: int
    split_labels: dict[str, int]
    sessions: int
    utilization: float | None
    agreement: float | None
    audits: int
    continue_from: str | None
    continue_from_labels: int | None = None
    continue_from_policy: str | None = None
    failed_share: float | None = None

def read_rows(
    data_dir: str | Path, decision_point: str, fingerprint: str, exclude_sessions: Collection[str] = ()
) -> list[dict[str, Any]]:
    """Return the calls a decision point recorded for one question, in the order they were recorded.

    Args:
        data_dir: The data folder.
        decision_point: The decision point's name.
        fingerprint: The question's fingerprint, since a compile trains on one question only.
        exclude_sessions: The sessions whose rows are left out, such as those with an evaluation run,
            which are never trained on, planned from, or measured.

    Returns:
        The rows, or an empty list when none were recorded.
    """
    ...

def plan_compile(rows: Iterable[dict[str, Any]], state: CompileState, rules: CompileRules) -> CompilePlan:
    """Decide whether a decision point should compile now.

    Args:
        rows: The calls it recorded for its current question, in the order they were recorded (see
            ``read_rows``).
        state: What its last compile left behind.
        rules: When it compiles.

    Returns:
        The plan, with the trigger that fired, or the reason no compile is due.
    """
    ...

def failed_share(rows: Iterable[dict[str, Any]]) -> float | None:
    """Return the share of the calls the decision model was asked that failed, or ``None`` when it was asked none.

    A call counts as asked when the decision model answered it, when it was audited or deferred, or
    when it fell back. A call failed when it fell back because the decision model's server could not
    be reached, timed out, or failed (``fallback_reason`` ``error``), and not when the model's own
    answer could not be used.

    Args:
        rows: The recorded calls to count, such as those of the recent window.

    Returns:
        The share of the asked calls that failed, or ``None`` when the decision model was asked none.
    """
    ...
