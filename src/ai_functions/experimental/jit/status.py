"""Where a JIT folder stands, as a structured, read-only status, which ``jit status`` prints.

``status`` reads the folder's applied gates file, its registries, and its proposals, and changes
nothing. ``Status.training`` gives the versions in training by decision point, which a driver can
wait on, such as a benchmark that wants its next runs to use the new version. ``Status.lines`` gives
the text ``jit status`` prints, from the same object, so the two never disagree.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ._style import Styled, outcome
from .config import load_config
from .decision.loop import MAX_JOB_FAILURES, MAX_SERVE_FAILURES, failed_in_a_row, newest_to_serve
from .decision.registry import FAILED, REJECTED, Registry
from .decision.serving import SERVING_SUFFIX
from .quality import (
    ANSWERING,
    KEPT,
    OPTIONS_SUFFIX,
    PINNED,
    RESUMED_CAUSE,
    SENT_BACK_CAUSE,
    UNPINNED,
    OptionState,
    read_states,
)
from .store import PENDING, Store, StoreError, gates_hash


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
    live: str | None = None
    answers: bool = False
    serve_failures: int = 0
    stopped: bool = False
    training: tuple[str, ...] = ()
    waiting: str | None = None
    last_ended: tuple[str, str] | None = None
    failed_jobs: int = 0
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

    applied: str | None = None
    applied_at: str | None = None
    held: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])
    unapplied: str | None = None
    error: str | None = None
    manual: bool = False
    points: tuple[PointStatus, ...] = ()
    pending: tuple[PendingProposal, ...] = ()

    @property
    def training(self) -> dict[str, list[str]]:
        """The versions in training, by decision point, none for a decision point with none."""
        return {point.name: list(point.training) for point in self.points if point.training}

    def lines(self) -> list[str]:
        """Return the status as ``jit status`` prints it.

        Returns:
            The lines, the gates file's first, then one for each decision point, then the pending
            proposals.
        """
        lines = [] if self.error is None else [self.error]
        if self.applied is None:
            lines.append("no gates file is applied yet")
        else:
            lines.append(Styled(f"gates file {self.applied}, ", outcome("applied"), f" at {self.applied_at}"))
            lines += [
                Styled("  ", (name, "point"), "  ", outcome("held"), f": {'; '.join(reasons)}")
                for name, reasons in self.held.items()
            ]
        if self.unapplied is not None:
            lines.append(
                f"the gates file {self.unapplied} isn't applied yet; the runner checks it at its next tick, "
                "or run `jit check`"
            )
        if self.points:
            lines.append(Styled(("decision points:", "heading")))
        for point in self.points:
            lines.append(Styled("  ", (point.name, "point"), "  ", *self._point_parts(point)))
            lines += _option_lines(point)
        if self.pending:
            lines.append(Styled(("pending proposals:", "heading")))
            lines += [
                f"  {proposal.id}  made {proposal.created_at}, {', '.join(proposal.files)}" for proposal in self.pending
            ]
        return lines

    def _point_parts(self, point: PointStatus) -> list[str | tuple[str, str | None]]:
        """Return one decision point's line as the parts of a ``Styled`` line, each state marked by its meaning."""
        found: list[list[str | tuple[str, str | None]]] = []
        if point.live is not None:
            note = "" if point.answers else ", trained on another question, so it answers nothing"
            found.append([(point.live, "version"), " ", outcome("live"), note])
            if point.serve_failures:
                found.append(["its server ", outcome("failed"), f" to start {point.serve_failures} times"])
        elif point.stopped:
            found.append([outcome("stopped"), ", so the LLM answers every call"])
        else:
            found.append(["no version live"])
        if point.training:
            found.append([outcome("training"), " ", (", ".join(point.training), "version")])
        if point.waiting is not None:
            served = "waiting to be served (`jit serve`)" if self.manual else "served at the runner's next tick"
            found.append([(point.waiting, "version"), " ", outcome("accepted"), f", {served}"])
        if point.last_ended is not None:
            found.append(["last ", outcome(point.last_ended[0]), f": {point.last_ended[1]}"])
        if point.failed_jobs >= MAX_JOB_FAILURES:
            found.append(
                [
                    f"its last {point.failed_jobs} jobs ",
                    outcome("failed"),
                    ", so none is submitted until `jit resume` lifts the block",
                ]
            )
        parts: list[str | tuple[str, str | None]] = []
        for number, segment in enumerate(found):
            parts += (["; "] if number else []) + segment
        return parts


CAUSE_WORDS: dict[str, str] = {
    SENT_BACK_CAUSE: "sent back",
    KEPT: "kept in shadow",
    PINNED: "shadow: always",
    UNPINNED: "shadow: always removed",
    RESUMED_CAUSE: "resumed",
}
"""How ``jit status`` names the cause of an option in shadow that the guard didn't merely start there."""


def _option_lines(point: PointStatus) -> list[str]:
    """Return a decision point's lines of its live version's options, those answering and those in shadow."""
    if not point.options:
        return []
    answering = [name for name, found in point.options.items() if found.state == ANSWERING]
    shadow = [
        name + (f" ({CAUSE_WORDS[found.cause]})" if found.cause in CAUSE_WORDS else "")
        for name, found in point.options.items()
        if found.state != ANSWERING
    ]
    return [
        Styled("    ", outcome("answering"), f": {', '.join(answering) if answering else 'none'}"),
        Styled("    ", outcome("in shadow"), f": {', '.join(shadow) if shadow else 'none'}"),
    ]


def status(folder: str | Path) -> Status:
    """Return where a JIT folder stands, reading its files and changing nothing.

    Args:
        folder: The JIT folder.

    Returns:
        The status.
    """
    from .review import _applied_gate_names, _current_fingerprint, _is_manual  # noqa: PLC2701 -- one view of it

    root = Path(folder)
    store = Store(root)
    settings = load_config(root)
    error = None
    try:
        applied = store.applied()
    except StoreError as found:
        applied, error = None, str(found)
    path = root / settings.gates
    try:
        now = gates_hash(path.read_text(encoding="utf-8")) if path.exists() else None
    except OSError:
        now = None
    names = sorted({*_applied_gate_names(store, settings), *_folders(store.data_dir), *_registries(store.models_dir)})
    points: list[PointStatus] = []
    for name in names:
        registry = Registry.load(store.models_dir, name)
        fingerprint = _current_fingerprint(store, settings, name)
        live = registry.active_version()
        waiting = (
            None
            if registry.paused or fingerprint is None
            else newest_to_serve(registry, fingerprint, MAX_SERVE_FAILURES)
        )
        ended = [version for version in registry.versions if version.stage in (REJECTED, FAILED)]
        states = read_states(store.models_dir, name)
        options = (
            dict(states.options)
            if live is not None and states is not None and states.is_for(live.id, live.created_at)
            else {}
        )
        points.append(
            PointStatus(
                name=name,
                live=None if live is None else live.id,
                answers=live is not None and live.fingerprint == fingerprint,
                serve_failures=0 if live is None else live.serve_failures,
                stopped=registry.paused,
                training=tuple(version.id for version in registry.training()),
                waiting=None if waiting is None else waiting.id,
                last_ended=(str(ended[-1].stage), ended[-1].id) if ended else None,
                failed_jobs=0 if fingerprint is None else failed_in_a_row(registry, fingerprint),
                options=options,
            )
        )
    pending = tuple(
        PendingProposal(proposal.id, proposal.created_at, tuple(sorted(proposal.files)))
        for proposal in store.proposals()
        if proposal.status == PENDING
    )
    return Status(
        applied=None if applied is None else applied.hash,
        applied_at=None if applied is None else applied.at,
        held={name: tuple(reasons) for name, reasons in applied.held.items()} if applied is not None else {},
        unapplied=now if now is not None and (applied is None or now != applied.hash) else None,
        error=error,
        manual=_is_manual(root, settings),
        points=tuple(points),
        pending=pending,
    )


def _folders(folder: Path) -> list[str]:
    """Return the names of a folder's subfolders, or none when it doesn't exist."""
    return [path.name for path in folder.iterdir() if path.is_dir()] if folder.is_dir() else []


def _registries(models_dir: Path) -> list[str]:
    """Return the decision points that have a registry in the models folder, leaving out serving and options files."""
    if not models_dir.is_dir():
        return []
    return [
        path.stem
        for path in models_dir.glob("*.json")
        if not path.name.endswith(SERVING_SUFFIX) and not path.name.endswith(OPTIONS_SUFFIX)
    ]
