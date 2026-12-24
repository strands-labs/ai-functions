"""Backfilled labels, a new or changed gate's first training labels, from runs recorded before it existed.

When ``jit optimize`` keeps a try, each new or changed gate has no labels of its own yet. Its
recorded runs had the LLM take most steps, so labeling those steps through the gate, as at run time,
gives it labels at once. ``backfill`` writes them with the gates' own labeling (``gates.labels.step_label``)
and ``record_label``, so that a backfilled row is what a run would have recorded, but for its source
(``backfilled``) and the runs it came from (``backfilled_from``, ``read`` or ``scored``, since a read
run's labels are fitted to the options and should only ever train). Each row names its run and call,
which lead to the messages it was labeled from.

Only the steps the LLM took are labeled. A step a decision model took is the model's, not the
LLM's, and so is a turn it answered, so neither gets a row (see ``conversations.Decided.labeled``),
and nothing trains on a version's own picks. Evaluation runs are never backfilled.

The rows go to the proposal's folder (``state/proposals/<id>/labels/``), laid out as the data folder
is, and ``jit approve`` moves them in (``move_labels``) once it has applied the proposal's files, each
row once, by its run and call, and only into a question the applied gates file still asks.
"""

from ..decision.calls import (
    CallRecord as CallRecord,
    CallSettings as CallSettings,
    Deferral as Deferral,
    record_label as record_label,
)
from ..decision.data import read_rows_file as read_rows_file
from ..decision.labels import BACKFILLED as BACKFILLED, BACKFILLED_FROM as BACKFILLED_FROM
from ..gates.file import Gate as Gate, GateOption as GateOption, LoadedGate as LoadedGate
from ..gates.labels import ask_labeler as ask_labeler, step_label as step_label
from ..gates.state import gate_state as gate_state
from ..records import RunRecord as RunRecord
from ..store import write_atomically as write_atomically
from .conversations import Step as Step, decided_steps as decided_steps, steps as steps
from .coverage import Labelers as Labelers, label_key as label_key, labeler_dollars as labeler_dollars
from collections.abc import Iterable, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from strands.decisions import DecisionModel as DecisionModel
from typing import Any

@dataclass
class Backfill:
    """What ``backfill`` wrote, the rows by gate, and what its labeler calls cost.

    Args:
        rows: The rows written, by gate.
        labeler_dollars: What the labeler's calls cost, for the labelers with a price.
    """

    rows: dict[str, int] = field(default_factory=dict[str, int])
    labeler_dollars: float = ...

async def backfill(
    gates: Sequence[LoadedGate],
    names: Iterable[str],
    runs: Iterable[tuple[str, RunRecord]],
    folder: Path,
    labeler: Labelers | None = None,
    cache: MutableMapping[str, str | bool | None] | None = None,
) -> Backfill:
    """Label the steps of recorded runs through the named gates, as at run time, into a folder laid out as data.

    Each step goes to the first gate whose agent and calls take it, so a gate that isn't backfilled
    can still take a step from one that is. A gate of turns labels the step that starts a turn by the
    turn's answer, with what the first step read and the cost of the turn's model calls, and a turn
    without an answer, or one a decision model answered, gets no row. A step the rules leave is asked
    of the gate's labeler, from ``cache`` first, which holds the answers the try's checks got.

    Args:
        gates: The kept try's gates, in its gates file's order.
        names: The gates to backfill, the new and changed ones.
        runs: Each run's record, after ``read`` or ``scored``, the part of the update's runs it was.
            Evaluation runs are passed over.
        folder: The folder the rows go to, such as a proposal's ``labels/``.
        labeler: Builds a gate's labeler, or ``None`` to label by the rules alone.
        cache: The labeler's answers so far, by ``coverage.label_key``, which this reads and adds to.

    Returns:
        The rows written, and what the labeler's calls cost.
    """

def row_key(row: dict[str, Any]) -> tuple[str, str] | None:
    """Return what tells a row's step apart from another's, its run and its call, or ``None`` for a row without them.

    Args:
        row: A label row.

    Returns:
        The run and the call, as text.
    """

def move_labels(source: Path, data_dir: Path, fingerprints: Iterable[str]) -> dict[str, int]:
    """Move a proposal's backfilled rows into the data folder, each row once, for the questions the gates file asks.

    A row whose run and call a row of the data folder has already, as after approving twice, isn't
    moved again. A question that the applied gates file no longer asks moves nothing, so a proposal
    applied and then overridden doesn't train a question nobody asks.

    Args:
        source: The proposal's ``labels/`` folder.
        data_dir: The JIT folder's ``state/data/``.
        fingerprints: The questions' fingerprints that the applied gates file asks.

    Returns:
        The rows moved, by decision point.
    """
