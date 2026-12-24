"""The review commands of a JIT folder, which make it, check and apply its gates file, and review proposals.

``check`` runs the rules of ``gates.revise`` on the folder's gates file and applies it, so that runs
use it. Every new gates file goes through it, whether a person edited it by hand or a command wrote
it, and the runner checks a new one at its next tick. A check compares the file with the applied
one, and holds each gate that breaks a rule:

- a gate with a live version that moved under its own name, since its version would then answer
  calls it was never trained on. A version answers only at the place it went live at, which the
  applied file keeps as the gate's anchor, the hash of the gates file that placed it, so that a gate
  moved away and back is found where it was, and one moved twice is still held;
- a gate whose fixed message or call input holds an id-like value that the user messages or tool
  results of one of the ``CHECKED_RUNS`` newest runs hold, evaluation runs included, unless
  ``config.yaml``'s ``allowed_fixed_values`` allows it.

Runs leave a held gate out, as if the file didn't have it, so that it writes no label rows that mix
two kinds of input under one fingerprint, and sends no fixed text. The runner doesn't compile it. A
hold ends at the first check that finds the gate fixed, and keeps the gate's version as it is.

A gates file that isn't valid, such as one an editor is still saving, isn't applied, and runs leave
every gate to the LLM until a valid one is checked.

The other commands each take the JIT folder first. ``diff``, ``approve``, and ``reject`` review a
proposal. ``approve`` refuses a proposal that breaks a rule, since it is an agent's work, or that
was made before the gates file or the decision points file changed, unless forced, and it applies a
proposal's files before it settles the proposal. ``rollback`` makes a kept gates file the gates file
again, holding a gate that breaks a rule as a hand edit does, since a person chose the file.
``serve`` makes a version live on a server that a person started, as a manual backend needs.
``stop`` takes a live version down, and ``resume`` serves it again with every option in shadow.
``status`` and ``history`` show where things stand and the log. ``jit init`` is in the ``init``
module.
"""

from .config import Config as Config, ConfigError as ConfigError, load_config as load_config
from .decision.jobs import Recipe as Recipe
from .decision.loop import (
    MAX_JOB_FAILURES as MAX_JOB_FAILURES,
    MAX_SERVE_FAILURES as MAX_SERVE_FAILURES,
    failed_in_a_row as failed_in_a_row,
    newest_to_serve as newest_to_serve,
)
from .decision.registry import (
    ACCEPTED as ACCEPTED,
    RETIRED as RETIRED,
    Registry as Registry,
    RegistryError as RegistryError,
)
from .decision.serving import (
    ServingError as ServingError,
    load_serving as load_serving,
    stop_serving as stop_serving,
    use_server as use_server,
)
from .decision_points import load_decision_points as load_decision_points
from .gates.file import (
    Gate as Gate,
    GatesFile as GatesFile,
    LoadedGate as LoadedGate,
    gate_question as gate_question,
    gates_file as gates_file,
    load_gates as load_gates,
    parse_gates as parse_gates,
)
from .gates.revise import (
    ADDED as ADDED,
    CHANGED as CHANGED,
    FIXED as FIXED,
    GateChange as GateChange,
    MOVED as MOVED,
    REMOVED as REMOVED,
    UNCHANGED as UNCHANGED,
    decision_points_changes as decision_points_changes,
    gate_changes as gate_changes,
    gate_moves as gate_moves,
    moved_reason as moved_reason,
    run_data as run_data,
    run_text as run_text,
)
from .init import Backend as Backend, InitError as InitError, init as init, kind_name as kind_name
from .quality import (
    STOPPED as STOPPED,
    option_names as option_names,
    read_states as read_states,
    starting_states as starting_states,
    write_states as write_states,
)
from .records import RecordError as RecordError, RunRecord as RunRecord, read_record as read_record
from .store import (
    APPROVED as APPROVED,
    AppliedGates as AppliedGates,
    Proposal as Proposal,
    REJECTED as REJECTED,
    Store as Store,
    StoreError as StoreError,
    gates_hash as gates_hash,
    write_atomically as write_atomically,
)
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from rich.console import Console

CHECKED_RUNS: int
"""How many of the newest runs a check reads for values of fixed text, so that checks stay quick as runs pile up."""
GATES_APPLIED: str
"""The log entry of a gates file that a check applied."""

@dataclass(frozen=True)
class GatesCheck:
    """What one check of a JIT folder's gates file found, and whether it applied the file.

    Args:
        hash: The checked file's hash, or ``None`` when the folder has no gates file, or it can't be read.
        previous: The hash of the gates file applied before, or ``None`` for none.
        changes: How each gate differs from the gates file applied before.
        held: The reasons each held gate is held, by its name.
        runs: How many run records the check read for values of fixed text.
        unreadable: How many of those run records couldn't be read, and were passed over.
        error: Why the file wasn't applied, or ``None`` when it was, or there is none.
        gates: The gates file the check applied, or ``None``.
        answered: The gates whose question in the checked file a live version answers.
    """

    hash: str | None = ...
    previous: str | None = ...
    changes: tuple[GateChange, ...] = ...
    held: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])
    runs: int = ...
    unreadable: int = ...
    error: str | None = ...
    gates: GatesFile | None = ...
    answered: frozenset[str] = ...
    @property
    def applied(self) -> bool:
        """Whether the check applied the gates file, so that runs that start from now on use it."""
    def lines(self) -> list[str]:
        """Return what the check found, as the terminal shows it, one line for each gate.

        Returns:
            The lines.
        """

def check(folder: str | Path, config: Config | None = None) -> GatesCheck:
    """Run the rules on a JIT folder's gates file, and apply it, holding each gate that breaks one.

    The check holds the folder's gates lock, so that no other check or command writes the gates file
    meanwhile, and logs each file it applies.

    Args:
        folder: The JIT folder.
        config: The folder's settings, or ``None`` to read them from its ``config.yaml``.

    Returns:
        What the check found. A folder without a gates file has nothing to check, and a gates file
        that isn't valid isn't applied.

    Raises:
        ConfigError: ``config.yaml`` can't be read.
        StoreError: The applied gates file's record can't be read.
    """

@dataclass(frozen=True)
class _Evaluation:
    """What the rules found of a gates file, before it is applied, with the anchors to apply it with."""

    check: GatesCheck
    anchors: dict[str, tuple[str, str]]
    @property
    def held(self) -> Mapping[str, tuple[str, ...]]: ...
    @property
    def previous(self) -> str | None: ...
    @property
    def runs(self) -> int: ...

class ReviewError(RuntimeError):
    """A review command can't do what it was asked, such as approving a proposal that breaks a rule."""

ROLLED_BACK: str
"""The log entry of a rollback of the gates file."""
SERVED: str
"""The log entry of a version that ``jit serve`` made live."""
RESUMED: str
"""The log entry of a decision point that ``jit resume`` let serve again."""

def diff(folder: str | Path, proposal_id: str) -> list[str]:
    """Return what a proposal would change, for a person to review before approving or rejecting it.

    The lines are the proposal's notes, a unified diff of each of its files against the folder's,
    each gate's change against the applied gates file, any rule the proposal breaks, and the
    commands that approve and reject it.

    Args:
        folder: The JIT folder.
        proposal_id: The proposal's id.

    Returns:
        The lines.

    Raises:
        StoreError: No proposal has the id.
    """

def approve(folder: str | Path, proposal_id: str, force: bool = False) -> list[str]:
    """Apply a pending proposal's files, check and apply its gates file, and settle it as approved.

    A proposal that breaks a rule is refused, since it is an agent's work. Its files are applied
    first, its backfilled labels moved in next, each row once (see ``optimize.backfill.move_labels``),
    and it is settled as approved only after, so that a crash between them is repaired by approving
    it again, which applies an approved proposal's files again when they don't match the folder's.

    Args:
        folder: The JIT folder.
        proposal_id: The proposal's id.
        force: Whether to approve a stale proposal, one made before the folder's gates file or decision
            points file changed. It never skips a rule.

    Returns:
        What it did, one line each.

    Raises:
        ReviewError: The proposal was rejected, is stale without ``force``, or breaks a rule.
        StoreError: No proposal has the id.
    """

def reject(folder: str | Path, proposal_id: str) -> list[str]:
    """Settle a pending proposal as rejected, leaving the folder's files as they are.

    Args:
        folder: The JIT folder.
        proposal_id: The proposal's id.

    Returns:
        What it did, one line.

    Raises:
        StoreError: No proposal has the id, or it isn't pending.
    """

def rollback(folder: str | Path, found_hash: str) -> list[str]:
    """Make a kept gates file the folder's gates file again, check it as any new one, and say what each gate serves.

    A gate that breaks a rule is held, as after a hand edit, since a person chose the file. For each
    gate whose registry has no live version, the registry is told the question the rollback restored
    (``Registry.restore``), so that the runner serves that question's newest accepted or retired
    version, as it does after a rollback with a version of another question live. A stopped decision
    point stays stopped.

    Args:
        folder: The JIT folder.
        found_hash: The kept gates file's hash, all ``HASH_LENGTH`` hexadecimal digits of it.

    Returns:
        What it did, one line each.

    Raises:
        ReviewError: The kept file no longer loads with the folder's decision points file.
        StoreError: No gates file is kept under the hash.
    """

def serve(folder: str | Path, point: str, version_id: str, url: str) -> list[str]:
    """Make a version live on a server that a person started, so that the runs that start from then on use it.

    The version must be accepted, and trained on the decision point's current question, and the
    server must serve it, as ``decision.serving.use_server`` checks. The current question is the
    gate's in the applied gates file, or a function's, by its newest rows.

    Args:
        folder: The JIT folder.
        point: The decision point.
        version_id: The version.
        url: The server's address, such as ``http://127.0.0.1:8100``.

    Returns:
        What it did, one line.

    Raises:
        ReviewError: The decision point has no current question, or the version can't go live there.
    """

def stop(folder: str | Path, point: str) -> list[str]:
    """Take a decision point's live version down, so that the LLM answers every call until ``jit resume``.

    The version is ``stopped``, and the decision point paused, so that the runner neither serves nor
    compiles it, through the backend's serving manager, which stops its servers too, or, for a
    manual backend, through the registry and the serving file alone.

    Args:
        folder: The JIT folder.
        point: The decision point.

    Returns:
        What it did, one line.

    Raises:
        ReviewError: The decision point has no live version, or the backend can't be read.
    """

def resume(folder: str | Path, point: str) -> list[str]:
    """Serve a stopped decision point's version again, with every option in shadow, or lift its failed jobs' block.

    Its options then answer again only as their shadow picks agree with the LLM (see ``quality``). A
    stopped version of another question than the decision point's current one isn't served, and the
    decision point compiles again instead. A decision point whose current question's last
    ``MAX_JOB_FAILURES`` jobs failed in a row submits no more until a person checks the machine that
    trains and resumes it, which lifts that block, so that it compiles again when due.

    Args:
        folder: The JIT folder.
        point: The decision point.

    Returns:
        What it did, one line.

    Raises:
        ReviewError: The decision point is neither stopped nor blocked by failed jobs.
    """

def status(folder: str | Path) -> list[str]:
    """Return what is applied, held, live, training, waiting, and pending in a JIT folder, as ``jit status`` prints it.

    The lines come from ``status.status``, the structured status that a driver reads, so the two never
    disagree.

    Args:
        folder: The JIT folder.

    Returns:
        The lines, the gates file's first, then one for each decision point, then the pending
        proposals.
    """

def history(folder: str | Path, count: int = 20) -> list[str]:
    """Return the log's newest entries, newest first, one line each.

    Args:
        folder: The JIT folder.
        count: How many entries.

    Returns:
        The lines.
    """

COMMANDS: tuple[str, ...]
"""The review commands, by name."""

def main(command: str, argv: Sequence[str] | None = None, console: Console | None = None) -> int:
    """Run one of the review commands, each as ``jit <command> <folder> ...``.

    Args:
        command: The command, one of ``COMMANDS``.
        argv: Its arguments, or ``None`` for the process's.
        console: Where its lines go, or ``None`` for the terminal, where a diff's lines are colored.

    Returns:
        The exit status, 0 when the command did what it was asked, 1 when it couldn't, such as for a
        gates file that isn't valid or a proposal that breaks a rule, and 2 for a command that isn't
        one of ``COMMANDS`` or arguments that aren't the command's.
    """
