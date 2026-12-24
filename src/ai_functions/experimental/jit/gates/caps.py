"""The caps on a gate's fires that each of its versions learns, for the options and gates with ``max_fires: learned``.

A gate's ``max_fires`` stops a version that loops, such as one that asks the user the same thing
again and again. ``max_fires: learned`` sets it from how often the LLM itself took each option in
one run, when it handled the whole session, in the sessions collected before any version was live,
and in the sessions picked for exploration after, whose every call goes to the LLM. The steps a
live version answered aren't labels, and the ones it deferred are a sample that leaves them out, so
sessions where a version answered or deferred any call don't count, and the caps don't drift as
versions answer more.

For each option, the cap is the 90th percentile, by nearest rank, of the times the LLM took it in
one run, over the runs where it took it at least once, and a candidate call counts as the option
that made it. The gate's cap is the same over the times the LLM took any option that fires. A cap
is never below 1. A version's caps are written when it is compiled, from the rows it trains on, into
``state/models/<decision point>/fire_caps/<version>.json``, and a run reads the live version's caps
at its start. The file keeps when the version was trained, and caps of another model of the same id,
such as one a rebuilt registry gave it, aren't read.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..decision.data import LLM_ROW
from ..decision.labels import BACKFILLED, COLLECTING, EXPLORATION
from ..store import write_atomically
from .expand import CANDIDATE_SEPARATOR

if TYPE_CHECKING:
    from .file import Gate

PERCENTILE = 0.9
"""The share of the runs where the LLM took an option that its learned cap allows, by nearest rank."""

FULL_SESSION_SOURCES = (COLLECTING, EXPLORATION, BACKFILLED)
"""The sources of the labels of a session that the LLM handled from start to finish, which alone count.

A backfilled label is one, since it comes from a run recorded before its gate existed, every step of
which the LLM took."""

CAPS_FOLDER = "fire_caps"
"""The folder of a decision point's learned caps, by version, in the models folder."""

CAPS_FILE = "fire_caps.json"
"""The file of a version's learned caps in its job's folder."""

RUN_FIELD = "run"
"""The field of a row that names the run it was recorded in."""


@dataclass(frozen=True)
class FireCaps:
    """The caps that a version of a gate learned, from the runs of sessions the LLM handled whole.

    Args:
        options: Each option's cap, by its id.
        gate: The cap of all the gate's options that fire together.
        runs: How many runs they were learned from.
        trained_at: When the version they belong to was trained, as its registry gives it, since a
            rebuilt registry may give another model the same id.
    """

    options: Mapping[str, int] = field(default_factory=dict[str, int])
    gate: int = 1
    runs: int = 0
    trained_at: str = ""

    def to_data(self) -> dict[str, object]:
        """Return the caps as JSON data.

        Returns:
            The caps, the gate's, the runs, and when the version was trained.
        """
        return {"options": dict(self.options), "gate": self.gate, "runs": self.runs, "trained_at": self.trained_at}


def learned_caps(gate: Gate, rows: Iterable[Mapping[str, object]]) -> FireCaps:
    """Return the caps a version of a gate learns from the rows it trains on.

    A row's run is its ``run`` field, and a row without one counts its session as its run.

    Args:
        gate: The gate, as its gates file gives it, with its options that expand.
        rows: The rows of the gate's question, its labels and its decision model's answers.

    Returns:
        Each option's cap and the gate's, learned from the runs of sessions where the LLM took every
        step (see the module's docstring).
    """
    found = list(rows)
    whole = _whole_sessions(found)
    runs: dict[str, Counter[str]] = {}
    for row in found:
        session = str(row.get("session"))
        option = _option_of(gate, row.get("label"))
        if session not in whole or option is None:
            continue
        run = str(row.get(RUN_FIELD) or f"session {session}")
        runs.setdefault(run, Counter())[option] += 1
    fires = {option.id for option in gate.options if option.fires or option.expand is not None}
    options = {
        option.id: _percentile([counts[option.id] for counts in runs.values() if counts[option.id]])
        for option in gate.options
    }
    totals = [sum(count for option, count in counts.items() if option in fires) for counts in runs.values()]
    return FireCaps(options, _percentile([total for total in totals if total]), len(runs))


def caps_path(models_dir: Path, decision_point: str, version: str) -> Path:
    """Return the file of a version's learned caps in the models folder.

    Args:
        models_dir: The models folder, ``state/models/``.
        decision_point: The gate's decision point.
        version: The version.

    Returns:
        The file's path.
    """
    return models_dir / decision_point / CAPS_FOLDER / f"{version}.json"


def write_caps(path: Path, caps: FireCaps) -> None:
    """Write a version's learned caps, whole, so that a reader never sees half of them.

    Args:
        path: The version's file of caps (see ``caps_path``).
        caps: The caps.
    """
    write_atomically(path, json.dumps(caps.to_data(), indent=2, sort_keys=True))


def read_caps(path: Path, trained_at: str) -> FireCaps | None:
    """Return a version's learned caps, or ``None`` when it has none of its own.

    Args:
        path: The version's file of caps (see ``caps_path``).
        trained_at: When the version was trained, as the versions file and its registry give it.

    Returns:
        The caps, or ``None`` when the file is missing or can't be read, or holds the caps of another
        model of the same id, trained at another time.
    """
    try:
        data = cast("object", json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    found = cast("Mapping[str, object]", data)
    options, gate, runs = found.get("options"), found.get("gate"), found.get("runs")
    if not isinstance(options, Mapping) or not isinstance(gate, int) or not isinstance(runs, int) or gate < 1:
        return None
    if found.get("trained_at") != trained_at:
        return None
    caps = {str(name): cap for name, cap in cast("Mapping[object, object]", options).items()}
    if not all(isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1 for cap in caps.values()):
        return None
    return FireCaps(cast("dict[str, int]", caps), gate, runs, trained_at)


def shown(caps: FireCaps, learned: Sequence[str], gate_learned: bool) -> str:
    """Return a version's learned caps that a gate uses, as text, such as ``ask_reboot 3, the gate 12``.

    Args:
        caps: The version's caps.
        learned: The ids of the options whose caps are learned.
        gate_learned: Whether the gate's own cap is learned.

    Returns:
        The text.
    """
    parts = [f"{option} {caps.options.get(option, 1)}" for option in learned]
    if gate_learned:
        parts.append(f"the gate {caps.gate}")
    return ", ".join(parts) + f" (from {caps.runs} runs)"


def _whole_sessions(rows: Sequence[Mapping[str, object]]) -> set[str]:
    """Return the sessions the LLM handled from start to finish, whose every row is a label of such a session."""
    sessions: dict[str, bool] = {}
    for row in rows:
        session = str(row.get("session"))
        whole = row.get("type") == LLM_ROW and row.get("source") in FULL_SESSION_SOURCES
        sessions[session] = sessions.get(session, True) and whole
    return {session for session, whole in sessions.items() if whole}


def _option_of(gate: Gate, label: object) -> str | None:
    """Return the id of the option a label is, the option that made it for a candidate call, or ``None``."""
    if not isinstance(label, str):
        return None
    ids = {option.id for option in gate.options}
    if label in ids:
        return label
    made_from = label.split(CANDIDATE_SEPARATOR, 1)[0]
    expanding = {option.id for option in gate.options if option.expand is not None}
    return made_from if CANDIDATE_SEPARATOR in label and made_from in expanding else None


def _percentile(values: Sequence[int]) -> int:
    """Return the ``PERCENTILE`` of counts by nearest rank, and 1 for no counts."""
    if not values:
        return 1
    ordered = sorted(values)
    return max(1, ordered[math.ceil(PERCENTILE * len(ordered)) - 1])
