"""How a new gates file differs from the applied one, and the rules every new gates file must keep.

``gate_changes`` compares each gate of a new gates file with the applied file's gate of its name, by
the fingerprints of their questions, as ``gate_question`` builds them, so that a change to a gate's
question is exactly a change to what its decision model was trained on.

Each of these rules gives one line for each reason a gates file breaks it:

- ``moved_live_gates``: a gate with a live version may not change its ``calls``, ``agent``, or
  ``state`` under its own name, or the lists of ``user_tools`` that tell what it reads, since its
  fingerprint would stay, and its version would answer inputs it was never trained or checked on. A
  gate moves by getting a new name.
- ``decision_points_changes``: in the decision points file, a proposal may add an entry for a new
  gate and change an entry's ``question``, and nothing else, since the other settings, such as a
  threshold or a recipe's acceptance, are the person's.
- ``run_data``: no fixed message or fixed call input may hold an id-like value found in the
  tool results or user messages of a recorded run, since a fixed text goes to every user whose step
  it is. Runs share users, so a value found in several runs is still a user's. Only values in what
  the agent is always given, its system prompt and its tools' specs, as the runs recorded them, and
  the values of ``config.yaml``'s ``allowed_fixed_values``, are exempt.
"""

from ..config import ConfigError as ConfigError
from ..records import RunRecord as RunRecord
from .file import Gate as Gate, LoadedGate as LoadedGate
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

UNCHANGED: str
"""A gate whose question, fixed actions, and place are those of the applied file."""
CHANGED: str
"""A gate whose question changed, so that a version trained on the applied one no longer answers it."""
FIXED: str
"""A gate whose question stays, but some of whose options' fixed messages or call inputs changed."""
MOVED: str
"""A gate whose question stays, but whose ``calls``, ``agent``, ``state``, or ``user_tools`` changed what it reads."""
REMOVED: str
"""A gate of the applied file that the new one doesn't have."""
ADDED: str
"""A gate of the new file that the applied one doesn't have."""
PLACE_KEYS: tuple[str, ...]
"""The settings that place a gate, which calls it decides and what it reads, beside the lists of ``user_tools``."""
ID_LIKE: re.Pattern[str]
"""An id-like value, a word with a run of four or more digits (an id, a phone number, an amount), or an email."""
REDACTED: str
"""What ``redact_run_data`` puts in place of a run's value."""

@dataclass(frozen=True)
class GateChange:
    """How one gate of a new gates file differs from the applied one.

    Args:
        name: The gate's name.
        kinds: What changed, one or more of ``CHANGED``, ``FIXED``, and ``MOVED``, or only
            ``UNCHANGED``, ``REMOVED``, or ``ADDED``.
        live: The gate's live version, or ``None``.
        moved: For a ``MOVED`` gate, which of ``PLACE_KEYS`` changed, and which of ``user_tools``'s
            lists changed what the gate reads or labels (see ``gate_moves``).
        fixed: For a ``FIXED`` gate, the ids of the options whose fixed message or call input changed.
    """

    name: str
    kinds: tuple[str, ...]
    live: str | None = ...
    moved: tuple[str, ...] = ...
    fixed: tuple[str, ...] = ...

@dataclass(frozen=True)
class RunText:
    """What the recorded runs' users and tools said, and what their agents are always given, as one text each.

    Args:
        seen: Each run's user messages and tool results, one text a run.
        given: The runs' system prompts and tool specs.
        recorded: Whether any run recorded a system prompt or tool specs, so that ``given`` can tell
            apart the values the agent is always given.
    """

    seen: tuple[str, ...]
    given: str
    recorded: bool

def gate_changes(
    current: Sequence[LoadedGate], revised: Sequence[LoadedGate], live: Mapping[str, str | None]
) -> list[GateChange]:
    """Compare each gate of a new gates file with the applied file's gate of its name.

    Args:
        current: The applied file's gates, as ``gates_file`` loads them.
        revised: The new file's gates, loaded the same way.
        live: Each gate's live version, by its name, or ``None``.

    Returns:
        One change per gate of either file, the new file's gates first, in its order, then those it
        removed.
    """

def gate_moves(old: Gate, new: Gate) -> tuple[str, ...]:
    """Return what moved a gate from where it was, the ``PLACE_KEYS`` and the lists of ``user_tools`` that changed.

    A change to ``user_tools.replies`` changes the user's words, which a gate of turns matches and
    starts its turns at, and a gate with ``state: last_user_message`` reads. A change to
    ``user_tools.messages`` changes a turn's answer, which labels a gate of turns. A gate of every
    call that reads every message reads and is labeled the same either way, though its labeler then
    reads the user's real words.

    Args:
        old: The gate where it was.
        new: The gate where it is now.

    Returns:
        The names of what moved it, in the order of ``PLACE_KEYS``, then ``user_tools.replies`` and
        ``user_tools.messages``, or none when it is where it was.
    """

def moved_live_gates(changes: Iterable[GateChange]) -> list[str]:
    """Return a reason for each gate with a live version that moved under its own name.

    Args:
        changes: What ``gate_changes`` returned.

    Returns:
        The reasons, one line each, or none.
    """

def moved_reason(name: str, moved: Sequence[str], version: str) -> str:
    """Return the reason that a gate with a live version may not move under its own name.

    Args:
        name: The gate's name.
        moved: What moved it, as ``gate_moves`` gives it.
        version: Its live version.

    Returns:
        The reason, one line.
    """

def decision_points_changes(current: str, revised: str, gates: Iterable[str], name: str) -> list[str]:
    """Return a reason for each change to a decision points file other than a new gate's entry or a question.

    A proposal may add an entry for a gate the current file has no entry for, holding only its
    ``question``, may change an entry's ``question``, and may remove the entry of a gate the
    proposal no longer has. Every other setting stays as the current file has it.

    Args:
        current: The current decision points file's text.
        revised: The proposal's.
        gates: The names of the proposal's gates.
        name: The file's name, for the reasons.

    Returns:
        The reasons, one line each, or none.
    """

def run_text(records: Iterable[RunRecord]) -> RunText:
    """Gather what the recorded runs' users and tools said, and what their agents are always given.

    Args:
        records: The run records.

    Returns:
        Their text, for ``run_data`` and ``redact_run_data``.
    """

def run_data(gates: Iterable[Gate], runs: RunText, allowed: Iterable[str] = ()) -> list[str]:
    """Return a reason for each id-like value of a fixed text that some run's tool results or user messages hold.

    Args:
        gates: The new file's gates.
        runs: The recorded runs' text, as ``run_text`` gathers it.
        allowed: Values a fixed text may hold, as ``config.yaml``'s ``allowed_fixed_values`` gives them.

    Returns:
        The reasons, one line each, or none.
    """

def redact_run_data(text: str, runs: RunText, allowed: Iterable[str] = (), gates: Iterable[Gate] = ()) -> str:
    """Replace each id-like value of a text that some run's tool results or user messages hold, as fixed text may not.

    A value is id-like as in ``run_data``, a word with four or more digits, an email, or a match
    of one of the gates' ``expand`` patterns.

    Args:
        text: The text, such as the notes that the agent placing gates wrote while reading runs.
        runs: The recorded runs' text, as ``run_text`` gathers it.
        allowed: Values the text may hold, as ``config.yaml``'s ``allowed_fixed_values`` gives them.
        gates: The gates whose ``expand`` patterns find more values, such as the applied file's and a try's.

    Returns:
        The text, with each such value replaced by ``REDACTED``.
    """
