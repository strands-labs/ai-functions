"""When the runner starts ``jit optimize``, from the log, the runs' records, and the quality guard's flags.

``due`` says why an update is due, or that none is. Both triggers count from the last update that
started and wasn't stopped by the runner (``optimize_started``, whose ``optimize_ended`` isn't
``stopped_by_runner``), so that a runner stopped in the middle of an update starts it again when it
starts again, while an update that timed out, hit its budget, or failed uses up its trigger, which
keeps an always-due trigger from spending ``max_dollars`` every ``max_time``.

- **New runs make an update due** once ``optimize.trigger.new_runs`` (48) runs have ended since that
  update started, none of an evaluation session, and ``optimize.trigger.every`` (6h) has passed since
  it started. Only the records whose files changed since then are read.
- **A flag makes an update due at once,** whatever ``every`` says, when the quality guard flagged a
  gate after that update started (a ``flagged`` entry). A gate whose own flag started its last update needs
  audit rows newer than that update's start before another of its flags counts, so that a gate no
  try can fix doesn't start update after update.

The trigger of each update is in its ``optimize_started`` entry, ``flagged <gate>`` for a flag.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from ..config import Config
from ..decision.data import read_rows_file
from ..decision.labels import AUDIT
from ..quality import FLAGGED
from ..records import RecordError, read_record
from ..runs import evaluation_sessions
from ..store import Store
from .driver import ENDED, STARTED, STOPPED_BY_RUNNER

FLAG_TRIGGER = "flagged "
"""How the trigger of an update that a gate's flag started begins, before the gate's name."""


def counted_starts(entries: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Return the ``optimize_started`` entries of the updates that use up a trigger, oldest first.

    Args:
        entries: The log's entries, oldest first.

    Returns:
        Each update's start, but those the runner stopped.
    """
    stopped = {
        entry.get("update") for entry in entries if entry.get("kind") == ENDED and entry.get("end") == STOPPED_BY_RUNNER
    }
    return [entry for entry in entries if entry.get("kind") == STARTED and entry.get("update") not in stopped]


def new_runs(folder: Path, since: float | None) -> int:
    """Count the runs that ended after a time, none of an evaluation session.

    Args:
        folder: The JIT folder.
        since: The time, as seconds since the epoch, or ``None`` to count every run.

    Returns:
        The runs.
    """
    runs_dir = Store(folder).runs_dir
    if not runs_dir.is_dir():
        return 0
    excluded = set(evaluation_sessions(folder))
    count = 0
    for path in runs_dir.glob("*.jsonl"):
        try:
            if since is not None and path.stat().st_mtime <= since:
                continue
            record = read_record(path)
        except (OSError, RecordError):
            continue
        if record.ended is not None and not record.evaluation and record.session not in excluded:
            count += 1
    return count


def has_newer_audits(folder: Path, gate: str, since: str) -> bool:
    """Return whether a gate has an audit row recorded after a time, of any question.

    Args:
        folder: The JIT folder.
        gate: The gate's name.
        since: The time, in UTC, as ISO 8601.

    Returns:
        Whether it has one.
    """
    data = Store(folder).data_dir / gate
    files = sorted(data.glob("*.jsonl")) if data.is_dir() else []
    return any(
        row.get("source") == AUDIT and str(row.get("recorded_at", "")) > since
        for path in files
        for row in read_rows_file(path)
    )


def due(folder: Path, config: Config, now: datetime | None = None) -> str | None:
    """Return why an update of a JIT folder is due, or ``None`` when none is.

    Args:
        folder: The JIT folder.
        config: Its settings.
        now: The time now, for tests, or ``None``.

    Returns:
        The trigger, such as ``48 new runs`` or ``flagged next_step``, as the update's
        ``optimize_started`` entry gives it.
    """
    entries = Store(folder).entries()
    starts = counted_starts(entries)
    last = starts[-1] if starts else None
    last_at = None if last is None else str(last.get("at"))
    for entry in entries:
        if entry.get("kind") != FLAGGED or (last_at is not None and str(entry.get("at")) <= last_at):
            continue
        gate = str(entry.get("point"))
        own = [start for start in starts if start.get("trigger") == f"{FLAG_TRIGGER}{gate}"]
        if own and not has_newer_audits(folder, gate, str(own[-1].get("at"))):
            continue
        return f"{FLAG_TRIGGER}{gate}"
    trigger = config.optimize.trigger
    since = None if last_at is None else datetime.fromisoformat(last_at)
    if since is not None and ((now or datetime.now(since.tzinfo)) - since).total_seconds() < trigger.every:
        return None
    count = new_runs(folder, None if since is None else since.timestamp())
    return f"{count} new runs" if count >= trigger.new_runs else None
