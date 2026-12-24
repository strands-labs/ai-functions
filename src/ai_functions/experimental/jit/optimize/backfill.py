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

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import filelock
from strands.decisions import DecisionModel

from ..decision.calls import CallRecord, CallSettings, Deferral, record_label
from ..decision.data import read_rows_file
from ..decision.labels import BACKFILLED, BACKFILLED_FROM
from ..gates.file import Gate, GateOption, LoadedGate
from ..gates.labels import Step as Taken
from ..gates.labels import ask_labeler, step_label
from ..gates.state import gate_state
from ..records import RunRecord
from ..store import write_atomically
from .conversations import Step, decided_steps, steps
from .coverage import Labelers, label_key, labeler_dollars

_log = logging.getLogger(__name__)


@dataclass
class Backfill:
    """What ``backfill`` wrote, the rows by gate, and what its labeler calls cost.

    Args:
        rows: The rows written, by gate.
        labeler_dollars: What the labeler's calls cost, for the labelers with a price.
    """

    rows: dict[str, int] = field(default_factory=dict[str, int])
    labeler_dollars: float = 0.0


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
    wanted = set(names)
    answers: MutableMapping[str, str | bool | None] = {} if cache is None else cache
    found = Backfill()
    built: dict[str, DecisionModel] = {}

    async def ask(gate: Gate, candidates: Sequence[GateOption], step: Taken, newest: str) -> str | None:
        key = label_key(gate, candidates, step, newest)
        if key in answers:
            found = answers[key]
            return found if isinstance(found, str) else None
        if labeler is None:
            return None
        if gate.name not in built:
            built[gate.name] = labeler(gate)
        try:
            call = await ask_labeler(built[gate.name], gate, candidates, step, newest)
        except Exception as error:  # noqa: BLE001 -- a step the labeler can't label gets no label
            _log.warning("the labeler of the gate %s failed while backfilling (%s)", gate.name, error)
            return None
        found.labeler_dollars += labeler_dollars(gate.labeler, call.tokens) or 0.0
        answers[key] = call.label
        return call.label

    for part, record in runs:
        if record.evaluation:
            continue
        run_steps = steps(record)
        for decided in decided_steps([loaded.gate for loaded in gates], run_steps):
            loaded = gates[decided.gate]
            if loaded.gate.name not in wanted or not decided.labeled or decided.answer is None:
                continue
            at_call = decided.at_call
            question = loaded.question
            if at_call is not loaded.gate:
                ids = [option.id for option in at_call.options]
                question = question.with_options(ids, ids, [option.description for option in at_call.options])
            labeled = await step_label(at_call, loaded.gate, run_steps[decided.answer].taken, decided.words, ask)
            if labeled is None:
                continue
            label, fields = labeled
            first = run_steps[decided.position]
            call_record = CallRecord(
                loaded.gate.name,
                loaded.gate.name,
                record.session,
                _ignore,
                folder,
                fields={"run": record.run, "call": list(first.call), BACKFILLED_FROM: part},
            )
            settings = CallSettings(threshold=loaded.live.threshold, audit_rate=0.0)
            record_label(
                question,
                gate_state(at_call, list(first.messages)),
                label,
                Deferral(BACKFILLED),
                settings,
                call_record,
                _summed(run_steps, decided.span),
                fields,
            )
            found.rows[loaded.gate.name] = found.rows.get(loaded.gate.name, 0) + 1
    return found


def _summed(found: Sequence[Step], span: range) -> dict[str, int | None]:
    """Return what the model calls of a decided step's span cost the LLM together, as a label's row records it."""
    total: dict[str, int] = {}
    latency = 0
    for position in span:
        cost = found[position].cost
        for kind in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
            value = cost.get(kind)
            if isinstance(value, int):
                total[kind] = total.get(kind, 0) + value
        value = cost.get("latency_ms")
        latency += value if isinstance(value, int) else 0
    return {
        "llm_input_tokens": total.get("input_tokens"),
        "llm_output_tokens": total.get("output_tokens"),
        "llm_cache_read_tokens": total.get("cache_read_tokens"),
        "llm_cache_write_tokens": total.get("cache_write_tokens"),
        "llm_latency_ms": latency,
        "decision_model_latency_ms": None,
    }


def _ignore(event: object) -> None:
    """Drop a backfilled label's event, since a backfill has no run to record it in."""


def row_key(row: dict[str, Any]) -> tuple[str, str] | None:
    """Return what tells a row's step apart from another's, its run and its call, or ``None`` for a row without them.

    Args:
        row: A label row.

    Returns:
        The run and the call, as text.
    """
    run, call = row.get("run"), row.get("call")
    return None if run is None or call is None else (str(run), json.dumps(call))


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
    asked = set(fingerprints)
    moved: dict[str, int] = {}
    if not source.is_dir():
        return moved
    for path in sorted(source.glob("*/*.jsonl")):
        fingerprint = path.name.removesuffix(".jsonl")
        if fingerprint not in asked:
            continue
        target = data_dir / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        question = path.with_name(f"{fingerprint}.question.json")
        if question.exists() and not target.with_name(question.name).exists():
            write_atomically(target.with_name(question.name), question.read_text(encoding="utf-8"))
        # Runs append to the same file under its lock, which the move holds too.
        with filelock.FileLock(str(target) + ".lock"):
            have = (
                {key for row in read_rows_file(target) if (key := row_key(row)) is not None}
                if target.exists()
                else set()
            )
            lines: list[str] = []
            for row in read_rows_file(path):
                key = row_key(row)
                if key is not None and key in have:
                    continue
                if key is not None:
                    have.add(key)
                lines.append(json.dumps(row, ensure_ascii=False))
            if lines:
                with target.open("a", encoding="utf-8") as file:
                    file.write("\n".join(lines) + "\n")
                moved[path.parent.name] = moved.get(path.parent.name, 0) + len(lines)
    return moved
