"""The quality guard, which keeps each option of a live version to the LLM's decisions.

Each option of a live version is answering or in shadow. An option in shadow still picks at each
call, and its confident picks that no other hold keeps back are recorded (``held: shadow``), but the
LLM answers, so the guard can compare the two. The states live in ``state/models/<point>.options.json``
(``OptionStates``), for the live version, by its id and when it was trained, and runs read the file
again at each call whenever it changes (``StatesView``), so that a move takes effect at the next call.

When a version goes live, each option starts in shadow under ``shadow_start``, and otherwise starts
answering only when its held-out precision clears the floor: the lower end of its Wilson score
interval, ``acceptance.z`` standard deviations wide, reaches ``acceptance.target``, on at least
``acceptance.min_taken`` taken answers. Then the guard (``guard``) moves the options:

- an option leaves shadow once its shadow picks agree with the LLM, by the lower end of the same
  interval reaching ``compile.agreement_target``, on at least ``compile.min_audits`` picks, counting
  at most ``compile.max_picks_per_session`` of each session, since picks of one conversation are
  linked, and only the picks since it last entered shadow;
- an answering option goes back to shadow once its audits over the recent ``compile.window_sessions``
  disagree, by the upper end of their interval, ``compile.agreement_z`` wide, falling below
  ``compile.agreement_target``, on as many audits, counted the same way. That flags its gate;
- an option sent back ``quality.max_returns_to_shadow`` times stays in shadow, for every version of
  its question, until its question changes;
- an option with ``shadow: always`` stays in shadow, and its clock restarts once the key is removed,
  so that it earns answering on picks of its own.

The guard stops the whole version only on reward, when the mean reward of the runs of the sessions
that weren't explored, whether or not the version answered in them, falls below that of the explored
sessions since the version went live by more than ``quality.reward_margin``, by the upper end of the
difference's interval, ``quality.reward_z`` standard errors wide, with at least ``MIN_REWARD_RUNS``
runs on each side. A stop pauses the decision point until a person resumes it, and the guard checks
at every pass, over rows that only grow, so a stop needs much stronger evidence than a move.
Exploration draws whole sessions at random, so the two groups differ only in having the version
live, while the runs it answered in would be the ones it was confident about. Options that disagree
are sent back one by one, so a version all of whose options disagree answers nothing anyway, and its
low agreement triggers a recompile, which a stop would pause.
"""

from .config import AUTO as AUTO, LiveSettings as LiveSettings
from .decision.acceptance import wilson_interval as wilson_interval
from .decision.jobs import Recipe as Recipe
from .decision.labels import AUDIT as AUDIT, EXPLORATION as EXPLORATION
from .decision.planner import read_rows as read_rows
from .decision.registry import Registry as Registry, Version as Version
from .decision.serving import ServingManager as ServingManager, stop_serving as stop_serving
from .gates.expand import CANDIDATE_SEPARATOR as CANDIDATE_SEPARATOR
from .records import RecordError as RecordError, read_record as read_record
from .store import Store as Store, write_atomically as write_atomically
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SHADOW: str
"""The state of an option that picks but doesn't answer, and the ``held`` of its picks' label rows."""
ANSWERING: str
"""The state of an option that answers the calls it is confident about."""
OPTIONS_SUFFIX: str
"""The suffix of a decision point's options file in the models folder."""
MIN_REWARD_RUNS: int
"""The runs each side of the reward comparison needs, below which the guard doesn't judge reward.

With 10 runs a side of rewards of 0 or 1, the difference of the means has a standard error of about
0.2, so not even a large real drop could clear a bound of ``quality.reward_z`` standard errors, and a
stop could only come of noise.
"""
ANSWERED: str
"""The log entry of an option the guard let answer."""
SENT_BACK: str
"""The log entry of an option the guard sent back to shadow."""
STOPPED: str
"""The log entry of a version the guard stopped."""
FLAGGED: str
"""The log entry of a gate the guard flagged for a revision, with why."""
START: str
"""The cause of an option in its version's shadow start, which hasn't been judged live yet."""
FLOOR: str
"""The cause of an option that started in shadow since its held-out precision didn't clear the floor."""
SENT_BACK_CAUSE: str
"""The cause of an option the guard sent back to shadow after its audits disagreed."""
KEPT: str
"""The cause of an option sent back ``quality.max_returns_to_shadow`` times, which stays in shadow."""
PINNED: str
"""The cause of an option that ``shadow: always`` keeps in shadow."""
UNPINNED: str
"""The cause of an option whose ``shadow: always`` was removed, which earns answering again."""
RESUMED_CAUSE: str
"""The cause of an option of a version that ``jit resume`` served again after a stop, which earns answering again."""
EARNED: str
"""The cause of an answering option, by its held-out precision or its shadow picks."""
DISTRUSTED: frozenset[str]
"""The causes of an option in shadow that was judged and not trusted, which saves nothing in a gates file's score."""

@dataclass(frozen=True)
class OptionState:
    """One option's state for a live version.

    Args:
        state: ``SHADOW`` or ``ANSWERING``.
        since: When it entered that state, in UTC, as ISO 8601, from which its shadow picks count.
        reason: Why it is in that state.
        pinned: Whether ``shadow: always`` keeps it in shadow.
        cause: What put it in that state, one of ``START``, ``FLOOR``, ``SENT_BACK_CAUSE``, ``KEPT``,
            ``PINNED``, ``UNPINNED``, ``RESUMED_CAUSE``, and ``EARNED``, which a gates file's score
            reads, while ``reason`` says it in words.
    """

    state: str
    since: str
    reason: str
    pinned: bool = ...
    cause: str = ...

@dataclass(frozen=True)
class OptionStates:
    """The states of a live version's options, as the options file keeps them.

    Args:
        version: The version's id.
        trained_at: When the version was trained, which tells it from a version of the same id
            trained again after its registry was reset.
        fingerprint: The question it was trained on.
        options: Each option's state, by its name.
        returns: How many times each option was sent back to shadow, by question fingerprint and then
            by option, kept across the versions of a question.
        counter: How many times the file was written, which every write increases.
    """

    version: str
    trained_at: str | None
    fingerprint: str
    options: Mapping[str, OptionState]
    returns: Mapping[str, Mapping[str, int]] = field(default_factory=dict[str, Mapping[str, int]])
    counter: int = ...
    def answering(self, option: str) -> bool:
        """Return whether an option answers, which no option that the file leaves out does.

        Args:
            option: The option's name, a candidate's as the option it was made from.

        Returns:
            Whether it answers.
        """
    def is_for(self, version: str, trained_at: str | None) -> bool:
        """Return whether the states are those of a version.

        Args:
            version: The version's id.
            trained_at: When it was trained.

        Returns:
            Whether they are.
        """

def base_option(name: object) -> str:
    """Return the option a pick names, a candidate call's as the option it was made from.

    Args:
        name: An option's name, or a candidate's.

    Returns:
        The option's name.
    """

def options_path(models_dir: str | Path, decision_point: str) -> Path:
    """Return a decision point's options file.

    Args:
        models_dir: The models folder.
        decision_point: The decision point.

    Returns:
        The file, ``<models dir>/<decision point>.options.json``.
    """

def read_states(models_dir: str | Path, decision_point: str) -> OptionStates | None:
    """Read a decision point's options file, or return ``None`` when it has none or it can't be read.

    Args:
        models_dir: The models folder.
        decision_point: The decision point.

    Returns:
        The states.
    """

def write_states(models_dir: str | Path, decision_point: str, states: OptionStates) -> OptionStates:
    """Write a decision point's options file atomically, with its counter one above the file's.

    Args:
        models_dir: The models folder.
        decision_point: The decision point.
        states: The states.

    Returns:
        The states, as written, with their counter.
    """

class StatesView:
    """A run's view of a live version's option states, read again whenever the options file changes.

    The file is written atomically, so each write is a new file, and the view compares its inode,
    its modification time in nanoseconds, and its size, which two writes within one second still
    change, before it reads the file again.

    Args:
        models_dir: The models folder.
        decision_point: The decision point.
        version: The live version the run is pinned to.
        trained_at: When it was trained.
    """

    path: Path
    models_dir: Path
    decision_point: str
    version: str
    trained_at: str | None
    def __init__(self, models_dir: str | Path, decision_point: str, version: str, trained_at: str | None) -> None: ...
    def answering(self, option: str) -> bool:
        """Return whether an option of the pinned version answers now, which none does without its states.

        Args:
            option: The option's name, a candidate's as the option it was made from.

        Returns:
            Whether it answers.
        """

def starts_in_shadow(live: LiveSettings, gate: bool) -> bool:
    """Return whether a new version's options start in shadow, by ``shadow_start``.

    Args:
        live: The decision point's live settings.
        gate: Whether the decision point is a gate, rather than a function's.

    Returns:
        Whether they start in shadow, which ``AUTO`` says for a gate.
    """

def starting_states(
    version: Version,
    options: Sequence[str],
    recipe: Recipe,
    shadow_start: bool,
    pinned: Iterable[str] = (),
    returns: Mapping[str, Mapping[str, int]] | None = None,
    now: str | None = None,
    resumed: bool = False,
) -> OptionStates:
    """Return the states a version's options start with when it goes live.

    Args:
        version: The version.
        options: Its question's options that answer, by name.
        recipe: The decision point's recipe.
        shadow_start: Whether every option starts in shadow (see ``starts_in_shadow``).
        pinned: The options with ``shadow: always``.
        returns: How many times each option was sent back, by question and option, from the
            decision point's earlier versions.
        now: The time to record, or ``None`` for now.
        resumed: Whether ``jit resume`` serves the version again after a stop, so that each option
            it would start in shadow is distrusted (``RESUMED_CAUSE``) until it earns answering.

    Returns:
        The states, without a counter yet.
    """

def counted(picks: Iterable[tuple[str, bool]], per_session: int) -> tuple[int, int]:
    """Count picks toward the guard's judgment, at most ``per_session`` of each session, in their order.

    Args:
        picks: Each pick's session, and whether the LLM agreed with it, in the order they were recorded.
        per_session: The most picks of one session that count.

    Returns:
        The picks that count, and how many of them the LLM agreed with.
    """

@dataclass(frozen=True)
class GuardPoint:
    """A decision point as the guard judges it.

    Args:
        name: The decision point's name.
        fingerprint: Its current question's fingerprint.
        options: Its options that answer, by name.
        recipe: Its recipe.
        live: Its live settings.
        gate: Whether it is a gate, rather than a function's.
        pinned: Its options with ``shadow: always``.
        exclude_sessions: The sessions whose rows are left out, such as those with an evaluation run.
    """

    name: str
    fingerprint: str
    options: tuple[str, ...]
    recipe: Recipe
    live: LiveSettings
    gate: bool = ...
    pinned: frozenset[str] = ...
    exclude_sessions: frozenset[str] = ...

def guard(store: Store, points: Sequence[GuardPoint], serving: ServingManager | None) -> list[str]:
    """Move each live version's options between shadow and answering, and stop a version whose reward falls.

    A live version without states gets its starting states first. Each move and stop is logged, and
    each send-back and stop flags the gate.

    Args:
        store: The JIT folder's state.
        points: The decision points.
        serving: The serving manager that stops a version's servers, or ``None`` for a manual backend.

    Returns:
        One line for each thing it did, as the terminal shows it.
    """

def option_names(options: Iterable[Any]) -> tuple[str, ...]:
    """Return the names of the options that answer, of a gate's options or a question's names.

    Args:
        options: A gate's options, each with ``id`` and ``fires``, or a function's option names.

    Returns:
        The names.
    """
