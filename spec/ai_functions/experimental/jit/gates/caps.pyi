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

from ..decision.data import LLM_ROW as LLM_ROW
from ..decision.labels import BACKFILLED as BACKFILLED, COLLECTING as COLLECTING, EXPLORATION as EXPLORATION
from ..store import write_atomically as write_atomically
from .expand import CANDIDATE_SEPARATOR as CANDIDATE_SEPARATOR
from .file import Gate as Gate
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

PERCENTILE: float
"""The share of the runs where the LLM took an option that its learned cap allows, by nearest rank."""
FULL_SESSION_SOURCES: tuple[str, ...]
"""The sources of the labels of a session that the LLM handled from start to finish, which alone count.

A backfilled label is one, since it comes from a run recorded before its gate existed, every step of
which the LLM took."""
CAPS_FOLDER: str
"""The folder of a decision point's learned caps, by version, in the models folder."""
CAPS_FILE: str
"""The file of a version's learned caps in its job's folder."""
RUN_FIELD: str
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
    gate: int = ...
    runs: int = ...
    trained_at: str = ...
    def to_data(self) -> dict[str, object]:
        """Return the caps as JSON data.

        Returns:
            The caps, the gate's, the runs, and when the version was trained.
        """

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

def caps_path(models_dir: Path, decision_point: str, version: str) -> Path:
    """Return the file of a version's learned caps in the models folder.

    Args:
        models_dir: The models folder, ``state/models/``.
        decision_point: The gate's decision point.
        version: The version.

    Returns:
        The file's path.
    """

def write_caps(path: Path, caps: FireCaps) -> None:
    """Write a version's learned caps, whole, so that a reader never sees half of them.

    Args:
        path: The version's file of caps (see ``caps_path``).
        caps: The caps.
    """

def read_caps(path: Path, trained_at: str) -> FireCaps | None:
    """Return a version's learned caps, or ``None`` when it has none of its own.

    Args:
        path: The version's file of caps (see ``caps_path``).
        trained_at: When the version was trained, as the versions file and its registry give it.

    Returns:
        The caps, or ``None`` when the file is missing or can't be read, or holds the caps of another
        model of the same id, trained at another time.
    """

def shown(caps: FireCaps, learned: Sequence[str], gate_learned: bool) -> str:
    """Return a version's learned caps that a gate uses, as text, such as ``ask_reboot 3, the gate 12``.

    Args:
        caps: The version's caps.
        learned: The ids of the options whose caps are learned.
        gate_learned: Whether the gate's own cap is learned.

    Returns:
        The text.
    """
