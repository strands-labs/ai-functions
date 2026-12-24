"""Deciding whether a newly trained decision model is accepted, from HMF's reports on it.

A compile ends with HMF's calibration file (``decision_calibration.json``, which
``hmf decision-eval calibrate --gate ...`` writes next to the adapter), whose gate holds the
threshold fitted on the calibration split, and HMF's evaluation of the held-out split (which
``hmf decision-eval evaluate --out ...`` writes), whose gate section says how many held-out answers
that threshold takes, and how accurate they are. A new model is accepted only if the gate found a
threshold and the answers that the threshold takes on the held-out split, which the model was not
fitted to, are accurate enough. The lower end of the Wilson score interval of their accuracy must
reach the target, so the margin grows when there are few answers. The interval's width is set by the
recipe's ``acceptance.z``, in standard deviations on each side, so that the default of 1.0 gives a
68% confidence interval and 1.96 a 95% one. Each acceptance decision comes with a reason that gives
the counts, the interval with its confidence, and its lower end. For example, a model rejected at
the default ``z`` might get the reason "rejected: 62 of 72 held-out answers taken at the threshold
0.612 were right (86.1%), with a 68% confidence interval of [81.5%, 89.7%], whose lower end, 81.5%,
is below the 85.0% target".

A gate's threshold must be at least ``min_threshold`` (0.5 by default), so that the model never
answers when it is less sure than that, and at most 1. HMF fits the threshold as low as the gate's
target allows, and when every calibration answer together meets the target, the lowest is just the
confidence of the least sure one, which may be below 0.5 without meaning anything. So a job raises
such a threshold to ``min_threshold`` right after calibrating (its ``gate_floor.py``). The held-out
answers are then judged at the raised threshold, which the server applies too, and the model is
accepted only if it is accurate enough there. The fitted threshold is kept in the calibration file,
under ``gate_floor``, and the acceptance check's reason gives both thresholds. A threshold still
below ``min_threshold`` is rejected.

A decision point whose answers are unbalanced, such as a yes-or-no question whose answer is no nine
times in ten, can be judged by the F1 of the pipeline instead (``measure`` ``pipeline_f1``). The
pipeline answers each held-out call with the model's answer when the threshold takes it, and with
the LLM's label otherwise, which is what goes live, so that its only errors are the model's wrongly
taken answers. Its F1 against the LLM's labels is that of the answer ``true`` for a ``noul``
question, and the mean F1 over the labels for a ``choice`` or ``score`` question, and it is judged
by the lower end of a bootstrap interval of the same confidence as ``z`` sets. Unlike accuracy, it
is not met by a model that answers only the common answer, since a model that wrongly answers no on
a true yes lowers the F1 of yes as much as one wrong yes does, however rare the yeses are. A model
that leaves every yes to the LLM loses nothing, since the LLM answers those, but it still needs
``min_taken`` taken answers to be judged. The F1 is computed from the held-out report's ``by_label``
table, which says for each label how many rows have it, how many are taken, and what the taken
answers are.

A pipeline F1 alone is lenient with a model that takes few answers, since the rows it leaves to the
LLM count as right and dilute its errors (with 100 of 1,000 rows true, a model that takes 30
answers, 10 of them wrong, still makes a pipeline F1 of 0.947 on true). So under ``pipeline_f1``,
the taken answers must also be accurate on their own, which means that the lower end of the Wilson
interval of their held-out accuracy must reach ``gate_target`` (or ``target`` when it is unset).
That is the accuracy that the gate's threshold was fitted to on the calibration split, now verified
on rows that the threshold was not fitted on. A model is accepted only when its pipeline F1 and the
accuracy of its taken answers both reach their targets, and the reason says of each whether it
reaches its target. A ``noul`` question with no held-out label or answer ``true`` has no F1 to give,
so its model is rejected.

With ``compare_to_live``, a recompile is judged against the version it would replace rather than
against fixed targets, so that a version that answers the stream better than the live one goes live
even where the LLM's labels are too noisy for any version to reach the targets, as after a shift in
what the calls are about. A recompile's job also evaluates the live version on the same held-out
rows, at the live version's own gate, and both evaluations write each row's answer (HMF's
``--rows_out``). Each version is then scored by its value on those rows, which is one for each right
answer it takes, and minus the cost of a wrong one for each wrong answer it takes, where the rows it
leaves to the LLM count nothing. A wrong answer costs ``t / (1 - t)`` right ones, ``t`` being the
accuracy the gate is fitted to (``gate_target``, or ``target`` when it is unset), since that is the
cost at which taking an answer breaks even when it is right with probability ``t``. At a
``gate_target`` of 0.97, for example, a wrong answer costs about 32 right ones. So a version gains
by answering more, as long as its extra answers are as accurate as the gate aims for, and loses by
answering wrongly. Since both versions are scored against the same labels, the LLM's own errors
weigh on both alike. The new version is accepted when its value per row is not lower than the live
version's by more than ``margin``, judged by the lower end of a paired bootstrap interval of the
difference, whose confidence ``z`` sets. Each resample draws the same rows for both versions. A
first compile, with no version live, still faces the fixed targets, and so does a recompile whose
comparison cannot be made (a file missing, or rows that do not match), whose reason then says why.
The checks that come before (a threshold found, within bounds, taking ``min_taken`` answers) apply
either way.

Since a recompile is judged by the difference's interval, the default ``margin`` of 0 lets it
replace the live version only when its value is clearly not lower. Two equally good versions that
answer some rows differently then pass only about one time in six at a ``z`` of 1.0, which costs
nothing, since swapping in an equally good version gains nothing. A margin that let equally good
versions pass about half the time would have to be about as wide as the difference's noise, which on
a thousand held-out rows can be several right answers per hundred, and it would then also let
somewhat worse versions through, one recompile after another. The held-out rows span the whole
history of the decision point, so a recompile that is better only on recent calls, as after a shift,
has its gain diluted by the older rows. Under ``compare_to_live``, ``measure`` governs only first
compiles and the fallback. A version's value counts a wrong answer the same whether its label is
common or rare, where ``pipeline_f1`` makes errors on a rare label weigh more, although at a gate
target of 0.97 each wrong answer already costs about 32 right ones.

``read_reports`` is the only place that reads HMF's formats, and it reads only the few fields that
acceptance needs, so that a change to HMF's reports means changing one function. When a report
cannot be read, or lacks a field, ``check_acceptance`` rejects the model, naming the file and the
field, so that a change of format can never let an unchecked model go live.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CALIBRATION_FILE: str
"""The name of HMF's calibration file, next to the adapter."""
GATE_FLOOR_KEY: str
"""The field of the calibration file where a job keeps the thresholds it raised to ``min_threshold``."""
PIPELINE_F1: str
"""The measure that judges a version by the F1 of the pipeline it answers in."""

MEASURES: tuple[str, ...]
"""What a model is judged by, either the accuracy of its taken answers or the F1 of the pipeline it makes."""
NOUL_POSITIVE: str
"""The answer of a ``noul`` question whose F1 ``pipeline_f1`` measures."""
BOOTSTRAP_SAMPLES: int
"""The resamples of the held-out rows that the pipeline F1's interval, and the paired interval of
``compare_to_live``, are drawn from."""
BOOTSTRAP_SEED: int
"""The seed of those resamples, so that the same reports always give the same interval."""

class ReportError(ValueError):
    """One of HMF's reports could not be read, or lacks a field that acceptance needs."""

@dataclass(frozen=True)
class AcceptanceRules:
    """When a newly trained decision model is accepted.

    Args:
        target: The accuracy, against the LLM's labels, that the answers taken at the gate's
            threshold must reach on the held-out split.
        min_taken: The fewest held-out answers taken at the threshold to judge the model by.
        z: The width of the Wilson score interval of the held-out accuracy, in standard deviations
            on each side, whose lower end must reach ``target``, so that a model judged on few
            answers must be more accurate. At the default of 1.0, it is a 68% confidence interval,
            and the true accuracy is above its lower end about 84% of the time.
        min_threshold: The lowest threshold accepted, on the probability of the answer taken, so
            that the model never answers when it is less sure than that (below 0.5, it would answer
            when it finds its answer more likely wrong than right). A job raises a lower fitted
            threshold to ``min_threshold``, and the held-out answers are judged at the raised one.
        measure: What the held-out answers are judged by, ``accuracy`` (of the taken answers) or
            ``pipeline_f1`` (of the pipeline that answers with the LLM's labels where the model's
            answers are not taken), which ``target`` then applies to. A pipeline F1 target is not
            comparable with an accuracy target, since the rows left to the LLM count as right. Under
            ``pipeline_f1``, the taken answers must therefore also reach ``gate_target`` on their
            own.
        gate_target: The accuracy the gate's threshold is fitted to on the calibration split, and,
            under ``pipeline_f1``, the accuracy the taken answers must reach on the held-out split,
            or ``None`` for ``target``. A decision point judged by its pipeline F1 needs a gate
            target well above the share of its most common answer, since a gate fitted to accuracy
            may otherwise take many wrong answers of the rare kind.
        compare_to_live: Whether a recompile is judged against the live version on the same held-out
            rows, rather than against ``target`` and ``gate_target`` (see the module's docstring).
        margin: How much lower than the live version's a recompile's value per held-out row may be
            and still be accepted, judged by the lower end of the difference's interval (0.01 is one
            right answer per hundred rows). At 0, a recompile must show its value is clearly not
            lower, which an equally good version does only about one time in six at a ``z`` of 1.0
            (see the module's docstring).
    """

    target: float = 0.9
    min_taken: int = 20
    z: float = 1.0
    min_threshold: float = 0.5
    measure: str = "accuracy"
    gate_target: float | None = None
    compare_to_live: bool = False
    margin: float = 0.0

@dataclass(frozen=True)
class ReportNumbers:
    """The few numbers of HMF's reports that acceptance reads.

    Args:
        kind: The kind of the decision point's question (``choice``, ``noul``, or ``score``).
        threshold: The gate's threshold for that kind, fitted on the calibration split (and raised
            to ``min_threshold`` when it was below), or ``None`` when no threshold reached the
            gate's target.
        heldout_rows: The held-out rows of that kind.
        heldout_taken: How many of them the threshold takes.
        heldout_accuracy: The accuracy of the taken answers, or ``None`` when none are taken.
        heldout_overall_accuracy: The accuracy of every held-out answer, at no gate.
        base_overall_accuracy: The same for the base model without the adapter, when its report was
            given.
        fitted_threshold: The threshold the gate fitted, when the job raised it to ``min_threshold``,
            or ``None``.
        heldout_by_label: For each held-out label, by its option's name, how many rows have it, how
            many are taken, and the taken answers by name (``rows``, ``taken``, ``taken_as``), when
            the pipeline F1 was asked for, or ``None``.
        heldout_f1: The pipeline F1 on the held-out split, when it was asked for, or ``None``.
    """

    kind: str
    threshold: float | None
    heldout_rows: int
    heldout_taken: int
    heldout_accuracy: float | None
    heldout_overall_accuracy: float
    base_overall_accuracy: float | None = None
    fitted_threshold: float | None = None
    heldout_by_label: dict[str, dict[str, Any]] | None = None
    heldout_f1: float | None = None

@dataclass(frozen=True)
class AcceptanceResult:
    """Whether a newly trained decision model is accepted, why, and the numbers behind it.

    Args:
        accepted: Whether it is accepted.
        reason: Why, in a sentence.
        numbers: The numbers read from HMF's reports, or ``None`` when they could not be read.
    """

    accepted: bool
    reason: str
    numbers: ReportNumbers | None

def read_reports(
    calibration_path: str | Path,
    heldout_path: str | Path,
    kind: str,
    base_path: str | Path | None = None,
    by_label: bool = False,
) -> ReportNumbers:
    """Read the numbers acceptance needs from HMF's reports on one compile.

    Args:
        calibration_path: HMF's calibration file, which must hold a gate.
        heldout_path: HMF's evaluation of the adapter on the held-out split.
        kind: The kind of the decision point's question.
        base_path: HMF's evaluation of the base model on the held-out split, or ``None``.
        by_label: Whether to read the held-out report's ``by_label`` table too, which the pipeline
            F1 needs, and a report without the table is then an error.

    Returns:
        The numbers.

    Raises:
        ReportError: A report cannot be read, or lacks a field, which the error names.
    """
    ...

def check_acceptance(
    calibration_path: str | Path,
    heldout_path: str | Path,
    kind: str,
    rules: AcceptanceRules,
    base_path: str | Path | None = None,
    live_paths: tuple[Path, Path, Path] | None = None,
) -> AcceptanceResult:
    """Decide whether a newly trained decision model is accepted.

    Args:
        calibration_path: HMF's calibration file, next to the adapter.
        heldout_path: HMF's evaluation of the adapter on the held-out split.
        kind: The kind of the decision point's question.
        rules: When a model is accepted.
        base_path: HMF's evaluation of the base model on the held-out split, for comparison, or
            ``None``.
        live_paths: For a recompile, the new adapter's answers, and the live version's evaluation and
            answers, on the held-out rows (``live_report_paths``), which ``compare_to_live`` judges by,
            or ``None`` for a first compile.

    Returns:
        The result, which rejects the model when a report cannot be read, with the reason.

    Raises:
        ValueError: ``rules.measure`` is not one of ``MEASURES``, which a recipe checks as it is read,
            although rules built directly are not checked.
    """
    ...

def read_answers(path: str | Path) -> list[dict[str, Any]]:
    """Read each held-out row's answer from HMF's ``--rows_out`` file, in the order the rows were scored.

    Args:
        path: HMF's ``--rows_out`` file, with one JSON object per line.

    Returns:
        The rows, each with at least its ``position``, ``label``, ``answer``, and ``taken``.

    Raises:
        ReportError: The file cannot be read, or a line lacks a field the comparison needs.
    """
    ...

def pipeline_confusion(by_label: dict[str, dict[str, Any]]) -> Counter[tuple[str, str]]:
    """Count the pipeline's answers against the labels, as (label, answer) pairs.

    A taken row is answered with the model's answer, and a row not taken with its label, since the
    LLM, whose labels these are, answers it.

    Args:
        by_label: The held-out report's ``by_label`` table, as ``ReportNumbers.heldout_by_label``
            holds it.

    Returns:
        The count of each (label, answer) pair that occurs.
    """
    ...

def pipeline_f1(confusion: Counter[tuple[str, str]], positives: list[str] | None = None) -> float:
    """Return the mean F1 of the given answers, or, with ``None``, of every label and answer that occurs.

    An answer's F1 is twice its right answers over twice those plus its wrong answers and its
    misses. An answer that no row has as its label, and that the pipeline never gives, counts as 1,
    since the pipeline makes no error on it.

    Args:
        confusion: The pipeline's counts of (label, answer) pairs (see ``pipeline_confusion``).
        positives: The answers whose F1s are averaged, or ``None`` for every label and answer that
            occurs.

    Returns:
        The mean F1, or 1 when there is no answer to measure.
    """
    ...

def bootstrap_interval(
    confusion: Counter[tuple[str, str]], positives: list[str] | None, z: float
) -> tuple[float, float]:
    """Return the pipeline F1's interval of the confidence that ``z`` sets, from resamples of the held-out rows.

    The rows are drawn with replacement, as many as there are, ``BOOTSTRAP_SAMPLES`` times with a fixed
    seed, and the interval's ends are the quantiles of the resampled F1s that leave out the share of a
    normal distribution beyond ``z`` standard deviations on each side (about 16% at 1.0).

    Args:
        confusion: The pipeline's counts of (label, answer) pairs on the held-out rows (see
            ``pipeline_confusion``).
        positives: The answers whose F1s are averaged, or ``None`` for every label and answer that
            occurs (see ``pipeline_f1``).
        z: The interval's width, in standard deviations on each side.

    Returns:
        The interval's lower and upper ends, or (0, 1) when there are no rows.
    """
    ...

ADAPTER_ROWS_FILE: str
"""The file of a job's ``reports/`` with the new adapter's answer to each held-out row (HMF's ``--rows_out``)."""
LIVE_REPORT_FILE: str
"""The file of a recompile's ``reports/`` with the live version's evaluation on the same held-out rows."""
LIVE_ROWS_FILE: str
"""The file of a recompile's ``reports/`` with the live version's answer to each of those rows."""

def live_report_paths(job_dir: str | Path) -> tuple[Path, Path, Path]:
    """Return the files that compare a recompile with the live version on the held-out rows, in a job folder.

    A recompile that continues from the live version also evaluates that version on the job's
    held-out split, at its own gate, and both evaluations write each row's answer, so that the two
    can be compared on the same rows. A first compile has none of these files, and neither does a job
    whose commands do not evaluate the live version.

    Args:
        job_dir: The job's folder.

    Returns:
        The new adapter's answers, the live version's evaluation, and the live version's answers, in
        the job's ``reports/``.
    """
    ...

def job_report_paths(job_dir: str | Path) -> tuple[Path, Path, Path]:
    """Return the calibration file and the held-out evaluations of the adapter and the base, in a job folder.

    A job folder holds the adapter in ``adapter/``, with its calibration file, and the evaluations
    in ``reports/adapter_heldout.json`` and ``reports/base_heldout.json``.

    Args:
        job_dir: The job's folder.

    Returns:
        The calibration file, the adapter's held-out evaluation, and the base model's.
    """
    ...

def wilson_interval(share: float, count: int, z: float) -> tuple[float, float]:
    """Return the Wilson score interval of a share measured on ``count`` trials, ``z`` standard deviations wide.

    Unlike the share plus or minus ``z`` standard errors, the Wilson interval stays between 0 and 1,
    and it does not shrink to a point when the share is 0 or 1 (for 20 right of 20 at a ``z`` of 1.0,
    it is [0.952, 1]). With no trials, it is [0, 1].

    Args:
        share: The share measured, between 0 and 1.
        count: The trials it was measured on.
        z: The interval's width, in standard deviations on each side.

    Returns:
        The interval's lower and upper ends.
    """
    ...

def wilson_lower_bound(accuracy: float, count: int, z: float) -> float:
    """Return the lower end of the Wilson score interval of an accuracy measured on ``count`` answers.

    Args:
        accuracy: The accuracy measured, between 0 and 1.
        count: The answers it was measured on.
        z: The interval's width, in standard deviations on each side.

    Returns:
        The interval's lower end (see ``wilson_interval``).
    """
    ...
