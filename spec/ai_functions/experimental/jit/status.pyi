"""Where a JIT folder stands, as a structured, read-only status, which ``jit status`` prints.

``status`` reads the folder's applied gates file, its registries, and its proposals, and changes
nothing. ``Status.training`` gives the versions in training by decision point, which a driver can
wait on, such as a benchmark that wants its next runs to use the new version. ``Status.lines`` gives
the text ``jit status`` prints, from the same object, so the two never disagree.
"""

from .config import load_config as load_config
from .decision.loop import (
    MAX_JOB_FAILURES as MAX_JOB_FAILURES,
    MAX_SERVE_FAILURES as MAX_SERVE_FAILURES,
    failed_in_a_row as failed_in_a_row,
    newest_to_serve as newest_to_serve,
)
from .decision.registry import FAILED as FAILED, REJECTED as REJECTED, Registry as Registry
from .decision.serving import SERVING_SUFFIX as SERVING_SUFFIX
from .quality import (
    ANSWERING as ANSWERING,
    KEPT as KEPT,
    OPTIONS_SUFFIX as OPTIONS_SUFFIX,
    OptionState as OptionState,
    PINNED as PINNED,
    RESUMED_CAUSE as RESUMED_CAUSE,
    SENT_BACK_CAUSE as SENT_BACK_CAUSE,
    UNPINNED as UNPINNED,
    read_states as read_states,
)
from .store import PENDING as PENDING, Store as Store, StoreError as StoreError, gates_hash as gates_hash
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

@dataclass(frozen=True)
class PointStatus:
    """Where one decision point stands.

    Args:
        name: The decision point's name.
        live: Its live version's id, or ``None``.
        answers: Whether its live version was trained on its current question, so that it answers.
        serve_failures: How many times its live version's server failed to start.
        stopped: Whether it was stopped, so that the LLM answers every call until ``jit resume``.
        training: Its versions in training.
        waiting: Its accepted version waiting to be served, or ``None``.
        last_ended: The stage and id of its last version that was rejected or failed, or ``None``.
        failed_jobs: How many of its current question's newest jobs failed in a row, which block its
            compiles at ``MAX_JOB_FAILURES`` until ``jit resume`` lifts the block.
        options: Each option's state for its live version, by option, none before a version is live.
    """

    name: str
    live: str | None = ...
    answers: bool = ...
    serve_failures: int = ...
    stopped: bool = ...
    training: tuple[str, ...] = ...
    waiting: str | None = ...
    last_ended: tuple[str, str] | None = ...
    failed_jobs: int = ...
    options: Mapping[str, OptionState] = field(default_factory=dict[str, OptionState])

@dataclass(frozen=True)
class PendingProposal:
    """A proposal that waits for a person.

    Args:
        id: Its id.
        created_at: When it was made, in UTC, as ISO 8601.
        files: The files it changes.
    """

    id: str
    created_at: str
    files: tuple[str, ...]

@dataclass(frozen=True)
class Status:
    """Where a JIT folder stands.

    Args:
        applied: The applied gates file's hash, or ``None`` before one is applied.
        applied_at: When it was applied, or ``None``.
        held: The applied file's held gates, each with why.
        unapplied: The hash of a gates file the folder has that isn't the applied one yet, or ``None``.
        error: Why the applied gates file couldn't be read, or ``None``.
        manual: Whether the folder's backend is manual, so that a person serves its versions.
        points: Each decision point, by name, in order.
        pending: The proposals that wait for a person, oldest first.
    """

    applied: str | None = ...
    applied_at: str | None = ...
    held: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])
    unapplied: str | None = ...
    error: str | None = ...
    manual: bool = ...
    points: tuple[PointStatus, ...] = ...
    pending: tuple[PendingProposal, ...] = ...
    @property
    def training(self) -> dict[str, list[str]]:
        """The versions in training, by decision point, none for a decision point with none."""
    def lines(self) -> list[str]:
        """Return the status as ``jit status`` prints it.

        Returns:
            The lines, the gates file's first, then one for each decision point, then the pending
            proposals.
        """

CAUSE_WORDS: dict[str, str]
"""How ``jit status`` names the cause of an option in shadow that the guard didn't merely start there."""

def status(folder: str | Path) -> Status:
    """Return where a JIT folder stands, reading its files and changing nothing.

    Args:
        folder: The JIT folder.

    Returns:
        The status.
    """
