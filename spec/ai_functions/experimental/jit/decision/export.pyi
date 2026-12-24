"""Exporting the calls recorded at decision points as training data for HMF's decision models.

An export reads a data folder written at decision points (see ``ai_functions.experimental.jit.decision.data``), and
writes each labeled call as a row of HMF's decision format, which holds the question's kind, the
state, the question's text as the instructions, the options, the index of the label, and the
decision point's name as the task. Calls that the decision model answered have no label, so they are
left out. The label policy (see ``ai_functions.experimental.jit.decision.labels.label_weight``) decides which labels
are kept, and with what weight, and by default keeps every label with the same weight. A weight
other than 1 is written as the row's ``weight``.

Rows are split, for each decision point and fingerprint, into a training, a calibration, and a
held-out file, by session, so that every call of one session ends up in the same file. A session's
file comes from a hash of the session and a seed, rather than from a shuffle, so that a session
never moves to another file as more data is collected, and so that one session is put in the same
file for every decision point. A ``dataset_info.json`` registers every file for HMF.

An export can also be run from the command line, with the data folder and the output folder as its
arguments.

Example:
    python -m ai_functions.experimental.jit.decision.export path/to/data path/to/export
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .labels import DEFAULT_LABEL_POLICY

SPLITS: tuple[str, ...]
"""The files each decision point and fingerprint's rows are split into, in this order."""

DEFAULT_FRACTIONS: tuple[float, ...]
"""The default share of sessions in the training, calibration, and held-out splits, respectively."""

@dataclass
class ExportSummary:
    """What an export wrote.

    Args:
        rows: The number of rows written to each dataset, by the dataset's name in
            ``dataset_info.json``.
        skipped: The number of labeled calls left out, because their label or question could not be
            read.
        excluded: The number of labeled calls that the label policy left out.
        new_training_rows: For an export that trains on new labels only (``train_after``), the
            training rows recorded after the first ``train_after`` labels, by dataset name.
        replayed_rows: For such an export, the earlier training rows replayed with them, by dataset
            name.
        shortened_rows: For an export with a window (``max_len``), the rows whose state was too
            long and was shortened, by dataset name.
    """

    rows: dict[str, int] = field(default_factory=dict)
    skipped: int = 0
    excluded: int = 0
    new_training_rows: dict[str, int] = field(default_factory=dict)
    replayed_rows: dict[str, int] = field(default_factory=dict)
    shortened_rows: dict[str, int] = field(default_factory=dict)

def split_of(session: str, seed: int = 0, fractions: Sequence[float] = DEFAULT_FRACTIONS) -> str:
    """Return the split that a session's calls go to.

    Args:
        session: The session.
        seed: The seed hashed with each session, so that another seed moves every session at once.
        fractions: The share of sessions in the training, calibration, and held-out splits (``SPLITS``),
            which must sum to 1.

    Returns:
        One of ``SPLITS``, which is the same for a session whatever other sessions exist.
    """
    ...

def row_split(row: dict[str, Any], seed: int = 0, fractions: Sequence[float] = DEFAULT_FRACTIONS) -> str:
    """Return the split that a recorded call goes to: its session's, except for a backfilled label of a read run.

    The agent that placed a decision point chose its options by reading some recorded runs, so their
    backfilled labels fit those options a little better than other runs' would. They go to training,
    never to calibration or held-out, so that no check of a decision model is judged on them.

    Args:
        row: The call, with its ``session``, and its ``source`` and ``backfilled_from`` when it has them.
        seed: The seed hashed with each session (see ``split_of``).
        fractions: The share of sessions in each split (see ``split_of``).

    Returns:
        One of ``SPLITS``.

    Raises:
        KeyError: The row has no ``session``.
    """

def hmf_options(
    kind: str, names: Sequence[str], descriptions: Sequence[str | None] | None = None
) -> list[list[str | None]] | None:
    """Return a question's options for a row of HMF's decision format, as HMF's server reads them from a request.

    A decision model must be trained on the prompts it is later asked, so the rows hold the options
    that HMF's server builds from what ``HMFDecisionModel`` sends. A yes-or-no question has no
    options, and HMF shows its own default descriptions for that question. A rating has its levels'
    names as their descriptions, and a choice has the names with their descriptions, if they have
    any.

    Args:
        kind: The question's kind (``noul``, ``choice``, or ``score``).
        names: The names of its options, in order.
        descriptions: A choice's descriptions, in the same order, with ``None`` for an option
            without one, or ``None`` (the default) for the whole list when no option has one.

    Returns:
        The options as ``[name, description]`` pairs, or ``None`` for a yes-or-no question.
    """
    ...

def row_options(row: dict[str, Any], question: dict[str, Any]) -> tuple[list[str], list[str | None] | None]:
    """Return the options a labeled call was asked with, which are its question's, or its own when they vary.

    Args:
        row: An ``llm`` row of a data file.
        question: The question its fingerprint stands for, from the ``.question.json`` file.

    Returns:
        The options' names and their descriptions, or ``None`` for descriptions when no option has
        one.

    Raises:
        ValueError: The question's options vary and the row records none.
    """
    ...

def hmf_row(row: dict[str, Any], question: dict[str, Any], weight: float = 1.0) -> dict[str, Any]:
    """Convert one labeled call into a row of HMF's decision format.

    Args:
        row: An ``llm`` row of a data file.
        question: The question its fingerprint stands for, from the ``.question.json`` file.
        weight: The row's weight in training, which is written only when it is not 1.

    Returns:
        The row, with the label as the index of its option.

    Raises:
        ValueError: The label is none of the question's options, or, for a question whose options
            vary, the row records none.
    """
    ...

def export(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 0,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    decision_points: Sequence[str] | None = None,
    labels: str = DEFAULT_LABEL_POLICY,
    train_after: int | None = None,
    replay: float = 1.0,
    replay_seed: int = 0,
    max_len: int | None = None,
    exclude_sessions: Collection[str] = (),
) -> ExportSummary:
    """Export a data folder's labeled calls as HMF decision datasets.

    Each decision point and fingerprint gets the files
    ``<out>/<decision point>/<fingerprint>/{train,calibration,heldout}.jsonl``, registered in
    ``<out>/dataset_info.json`` as ``<decision point>_<fingerprint>_<split>``. Splits with no rows are
    not written.

    A recompile that continues an adapter can train on the new labels only. With ``train_after``,
    the training split holds the training rows recorded after the first ``train_after`` labels
    (counted in the order they were recorded, under the label policy, as the compile planner counts
    them). It also holds ``replay`` times as many of the earlier training rows, so that the adapter
    does not forget them, picked by a hash of ``replay_seed``, ``train_after``, and their position,
    so that each recompile replays a fresh sample. The calibration and held-out splits always hold
    all their rows, so that the new adapter is checked as fully as the first. When no training row
    is new, the training split holds every training row.

    Args:
        data_dir: The data folder that decision points wrote to.
        out_dir: The folder to write the datasets to.
        seed: The seed hashed with each session to pick its split (see ``split_of``).
        fractions: The share of sessions in the training, calibration, and held-out splits (``SPLITS``),
            which must sum to 1.
        decision_points: The decision points to export, by name, or ``None`` for every one in the folder.
        labels: The label policy, one of ``ai_functions.experimental.jit.decision.labels.LABEL_POLICIES``, which
            decides which labels are kept and their weights. The default, ``all``, keeps every
            label, with the same weight.
        train_after: The number of labels that the adapter being continued was trained on, or
            ``None`` to train on every label.
        replay: With ``train_after``, the earlier training rows replayed per new one.
        replay_seed: With ``train_after``, the seed that picks the replayed rows.
        max_len: The decision model's window, in tokens, within which each state is shortened as
            ``HMFDecisionModel`` shortens the states of the calls it answers (see
            ``ai_functions.experimental.jit.decision.states``), or ``None`` to keep every state as it was recorded.
        exclude_sessions: The sessions whose calls are left out, such as those with an evaluation run,
            which are never trained on.

    Returns:
        An ``ExportSummary`` of the rows written to each dataset, the labeled calls left out, and the
        rows that were new, replayed, or shortened.

    Raises:
        ValueError: ``fractions`` does not have one non-negative share for each split, or its shares
            do not sum to 1, ``labels`` is not a label policy, ``train_after`` or ``replay`` is
            negative, or ``max_len`` is not a positive integer.
    """
    ...

def main(argv: Sequence[str] | None = None) -> None:
    """Export a data folder from the command line, and print what was written.

    Args:
        argv: The command-line arguments, or ``None`` for those the process was started with.
    """
    ...
