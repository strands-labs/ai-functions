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

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import filelock

from ._style import Styled, outcome
from .config import AUTO, LiveSettings
from .decision.acceptance import wilson_interval
from .decision.jobs import Recipe
from .decision.labels import AUDIT, EXPLORATION
from .decision.planner import read_rows
from .decision.registry import Registry, Version
from .decision.serving import ServingManager, stop_serving
from .gates.expand import CANDIDATE_SEPARATOR
from .records import RecordError, read_record
from .store import Store, write_atomically

_log = logging.getLogger(__name__)

SHADOW = "shadow"
"""The state of an option that picks but doesn't answer, and the ``held`` of its picks' label rows."""

ANSWERING = "answering"
"""The state of an option that answers the calls it is confident about."""

OPTIONS_SUFFIX = ".options.json"
"""The suffix of a decision point's options file in the models folder."""

MIN_REWARD_RUNS = 30
"""The runs each side of the reward comparison needs, below which the guard doesn't judge reward.

With 10 runs a side of rewards of 0 or 1, the difference of the means has a standard error of about
0.2, so not even a large real drop could clear a bound of ``quality.reward_z`` standard errors, and a
stop could only come of noise.
"""

ANSWERED = "answering"
"""The log entry of an option the guard let answer."""

SENT_BACK = "sent_back"
"""The log entry of an option the guard sent back to shadow."""

STOPPED = "stopped"
"""The log entry of a version the guard stopped."""

FLAGGED = "flagged"
"""The log entry of a gate the guard flagged for a revision, with why."""

START = "start"
"""The cause of an option in its version's shadow start, which hasn't been judged live yet."""

FLOOR = "floor"
"""The cause of an option that started in shadow since its held-out precision didn't clear the floor."""

SENT_BACK_CAUSE = "sent_back"
"""The cause of an option the guard sent back to shadow after its audits disagreed."""

KEPT = "kept"
"""The cause of an option sent back ``quality.max_returns_to_shadow`` times, which stays in shadow."""

PINNED = "pinned"
"""The cause of an option that ``shadow: always`` keeps in shadow."""

UNPINNED = "unpinned"
"""The cause of an option whose ``shadow: always`` was removed, which earns answering again."""

RESUMED_CAUSE = "resumed"
"""The cause of an option of a version that ``jit resume`` served again after a stop, which earns answering again."""

EARNED = "earned"
"""The cause of an answering option, by its held-out precision or its shadow picks."""

DISTRUSTED: frozenset[str] = frozenset({SENT_BACK_CAUSE, KEPT, PINNED, UNPINNED, RESUMED_CAUSE})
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
    pinned: bool = False
    cause: str = START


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
    counter: int = 0

    def answering(self, option: str) -> bool:
        """Return whether an option answers, which no option that the file leaves out does.

        Args:
            option: The option's name, a candidate's as the option it was made from.

        Returns:
            Whether it answers.
        """
        found = self.options.get(base_option(option))
        return found is not None and found.state == ANSWERING

    def is_for(self, version: str, trained_at: str | None) -> bool:
        """Return whether the states are those of a version.

        Args:
            version: The version's id.
            trained_at: When it was trained.

        Returns:
            Whether they are.
        """
        return self.version == version and self.trained_at == trained_at


def base_option(name: object) -> str:
    """Return the option a pick names, a candidate call's as the option it was made from.

    Args:
        name: An option's name, or a candidate's.

    Returns:
        The option's name.
    """
    return str(name).split(CANDIDATE_SEPARATOR, 1)[0]


def options_path(models_dir: str | Path, decision_point: str) -> Path:
    """Return a decision point's options file.

    Args:
        models_dir: The models folder.
        decision_point: The decision point.

    Returns:
        The file, ``<models dir>/<decision point>.options.json``.
    """
    return Path(models_dir) / f"{decision_point}{OPTIONS_SUFFIX}"


def read_states(models_dir: str | Path, decision_point: str) -> OptionStates | None:
    """Read a decision point's options file, or return ``None`` when it has none or it can't be read.

    Args:
        models_dir: The models folder.
        decision_point: The decision point.

    Returns:
        The states.
    """
    path = options_path(models_dir, decision_point)
    try:
        found = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
        return OptionStates(
            version=str(found["version"]),
            trained_at=found.get("trained_at"),
            fingerprint=str(found["fingerprint"]),
            options={str(name): OptionState(**state) for name, state in found["options"].items()},
            returns={str(key): dict(value) for key, value in found.get("returns", {}).items()},
            counter=int(found.get("counter", 0)),
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        _log.warning("the options file %s can't be read, so its options are taken as in shadow (%s)", path, error)
        return None


def write_states(models_dir: str | Path, decision_point: str, states: OptionStates) -> OptionStates:
    """Write a decision point's options file atomically, with its counter one above the file's.

    Args:
        models_dir: The models folder.
        decision_point: The decision point.
        states: The states.

    Returns:
        The states, as written, with their counter.
    """
    path = options_path(models_dir, decision_point)
    path.parent.mkdir(parents=True, exist_ok=True)
    with filelock.FileLock(f"{path}.lock"):
        before = read_states(models_dir, decision_point)
        written = replace(states, counter=(0 if before is None else before.counter) + 1)
        record = {
            "version": written.version,
            "trained_at": written.trained_at,
            "fingerprint": written.fingerprint,
            "options": {name: state.__dict__ for name, state in written.options.items()},
            "returns": {key: dict(value) for key, value in written.returns.items()},
            "counter": written.counter,
        }
        write_atomically(path, json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    return written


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

    def __init__(self, models_dir: str | Path, decision_point: str, version: str, trained_at: str | None) -> None:
        self.path: Path = options_path(models_dir, decision_point)
        self.models_dir: Path = Path(models_dir)
        self.decision_point: str = decision_point
        self.version: str = version
        self.trained_at: str | None = trained_at
        self._seen: tuple[int, int, int] | None = None
        self._states: OptionStates | None = None

    def answering(self, option: str) -> bool:
        """Return whether an option of the pinned version answers now, which none does without its states.

        Args:
            option: The option's name, a candidate's as the option it was made from.

        Returns:
            Whether it answers.
        """
        try:
            found = os.stat(self.path)
            seen = (found.st_ino, found.st_mtime_ns, found.st_size)
        except OSError:
            return False
        if seen != self._seen:
            self._states = read_states(self.models_dir, self.decision_point)
            self._seen = seen
        states = self._states
        return states is not None and states.is_for(self.version, self.trained_at) and states.answering(option)


def starts_in_shadow(live: LiveSettings, gate: bool) -> bool:
    """Return whether a new version's options start in shadow, by ``shadow_start``.

    Args:
        live: The decision point's live settings.
        gate: Whether the decision point is a gate, rather than a function's.

    Returns:
        Whether they start in shadow, which ``AUTO`` says for a gate.
    """
    return gate if live.shadow_start == AUTO else bool(live.shadow_start)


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
    at = now or datetime.now(UTC).isoformat()
    kept = {key: dict(value) for key, value in (returns or {}).items()}
    sent_back = kept.get(version.fingerprint, {})
    always = set(pinned)
    precision = _heldout_precision(version)
    acceptance = recipe.acceptance
    found: dict[str, OptionState] = {}
    for name in options:
        if name in always:
            found[name] = OptionState(SHADOW, at, "shadow: always", pinned=True, cause=PINNED)
        elif sent_back.get(name, 0) >= recipe.quality.max_returns_to_shadow:
            reason = f"sent back {sent_back[name]} times, so it stays in shadow"
            found[name] = OptionState(SHADOW, at, reason, cause=KEPT)
        elif resumed:
            found[name] = OptionState(SHADOW, at, "resumed after a stop", cause=RESUMED_CAUSE)
        elif shadow_start:
            found[name] = OptionState(SHADOW, at, "the version's shadow start", cause=START)
        else:
            right, taken = precision.get(name, (0, 0))
            low = wilson_interval(right / taken, taken, acceptance.z)[0] if taken else 0.0
            if taken >= acceptance.min_taken and low >= acceptance.target:
                reason = f"held-out precision {right} of {taken}, low end {low:.3f}"
                found[name] = OptionState(ANSWERING, at, reason, cause=EARNED)
            else:
                reason = f"held-out precision {right} of {taken} doesn't clear the floor (low end {low:.3f})"
                found[name] = OptionState(SHADOW, at, reason, cause=FLOOR)
    return OptionStates(version.id, version.created_at, version.fingerprint, found, kept)


def _heldout_precision(version: Version) -> dict[str, tuple[int, int]]:
    """Return each option's held-out precision, its right and its taken answers, from the acceptance check's numbers."""
    numbers = (version.acceptance or {}).get("numbers") or {}
    by_label = numbers.get("heldout_by_label") if isinstance(numbers, dict) else None
    if not isinstance(by_label, dict):
        return {}
    right: Counter[str] = Counter()
    taken: Counter[str] = Counter()
    for label, entry in cast("dict[str, Any]", by_label).items():
        for name, count in (entry.get("taken_as") or {}).items() if isinstance(entry, dict) else ():
            taken[base_option(name)] += int(count)
            if base_option(name) == base_option(label):
                right[base_option(name)] += int(count)
    return {name: (right[name], taken[name]) for name in taken}


def counted(picks: Iterable[tuple[str, bool]], per_session: int) -> tuple[int, int]:
    """Count picks toward the guard's judgment, at most ``per_session`` of each session, in their order.

    Args:
        picks: Each pick's session, and whether the LLM agreed with it, in the order they were recorded.
        per_session: The most picks of one session that count.

    Returns:
        The picks that count, and how many of them the LLM agreed with.
    """
    seen: Counter[str] = Counter()
    count = agreed = 0
    for session, agrees in picks:
        if seen[session] >= per_session:
            continue
        seen[session] += 1
        count += 1
        agreed += int(agrees)
    return count, agreed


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
    gate: bool = True
    pinned: frozenset[str] = frozenset()
    exclude_sessions: frozenset[str] = frozenset()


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
    lines: list[str] = []
    for point in points:
        try:
            lines += _guard_point(store, point, serving)
        except Exception as error:  # noqa: BLE001 -- a point that fails is reported, and the others go on
            _log.exception("the guard of %s failed", point.name)
            lines.append(
                Styled(
                    (point.name, "point"),
                    "  the quality guard ",
                    outcome("failed"),
                    f" ({type(error).__name__}: {error})",
                )
            )
    return lines


def _guard_point(store: Store, point: GuardPoint, serving: ServingManager | None) -> list[str]:
    """Judge one decision point's live version, as ``guard`` does."""
    models = store.models_dir
    live = Registry.load(models, point.name).active_version()
    if live is None or live.fingerprint != point.fingerprint:
        return []
    lines: list[str] = []
    states = read_states(models, point.name)
    if states is None or not states.is_for(live.id, live.created_at):
        start = starts_in_shadow(point.live, point.gate)
        states = write_states(
            models,
            point.name,
            starting_states(
                live, point.options, point.recipe, start, point.pinned, None if states is None else states.returns
            ),
        )
        answering = sorted(name for name, state in states.options.items() if state.state == ANSWERING)
        lines.append(
            f"{point.name}  {live.id} starts with "
            + ("every option in shadow" if not answering else f"{', '.join(answering)} answering, the others in shadow")
        )
    rows = [
        row
        for row in read_rows(store.data_dir, point.name, live.fingerprint, point.exclude_sessions)
        if row.get("version") == live.id
    ]
    now = datetime.now(UTC).isoformat()
    rules = point.recipe.compile
    target, cap, needed = rules.agreement_target, rules.max_picks_per_session, rules.min_audits
    window = _window(rows, rules.window_sessions)
    options = dict(states.options)
    returns = {key: dict(value) for key, value in states.returns.items()}
    sent_back = returns.setdefault(live.fingerprint, {})
    changed = False
    for name in point.options:
        state = options.get(name) or OptionState(SHADOW, now, "a new option")
        if name in point.pinned:
            if not state.pinned:
                options[name] = OptionState(SHADOW, now, "shadow: always", pinned=True, cause=PINNED)
                changed = True
            continue
        if state.pinned:
            reason = "shadow: always was removed, so it earns answering again"
            options[name] = OptionState(SHADOW, now, reason, cause=UNPINNED)
            changed = True
            continue
        if state.state == SHADOW:
            if sent_back.get(name, 0) >= point.recipe.quality.max_returns_to_shadow:
                continue
            picks = [
                (str(row.get("session")), row.get("label") == row.get("decision_model_answer"))
                for row in rows
                if row.get("held") == SHADOW
                and base_option(row.get("decision_model_answer")) == name
                and str(row.get("recorded_at", "")) >= state.since
            ]
            count, agreed = counted(picks, cap)
            low = wilson_interval(agreed / count, count, point.recipe.acceptance.z)[0] if count else 0.0
            if count >= needed and low >= target:
                reason = f"shadow precision {agreed} of {count} counted picks, low end {low:.3f}"
                options[name] = OptionState(ANSWERING, now, reason, cause=EARNED)
                changed = True
                store.log(ANSWERED, point=point.name, version=live.id, option=name, detail=reason)
                lines.append(
                    Styled(
                        (point.name, "point"),
                        "  ",
                        (live.id, "version"),
                        f": {name} ",
                        outcome("answering"),
                        f" ({reason})",
                    )
                )
        else:
            audits = [
                (str(row.get("session")), row.get("label") == row.get("decision_model_answer"))
                for row in window
                if row.get("source") == AUDIT
                and base_option(row.get("decision_model_answer")) == name
                and str(row.get("recorded_at", "")) >= state.since
            ]
            count, agreed = counted(audits, cap)
            high = wilson_interval(agreed / count, count, rules.agreement_z)[1] if count else 1.0
            if count >= needed and high < target:
                sent_back[name] = sent_back.get(name, 0) + 1
                stays = sent_back[name] >= point.recipe.quality.max_returns_to_shadow
                reason = f"audit agreement {agreed} of {count} counted audits, high end {high:.3f}" + (
                    f"; sent back {sent_back[name]} times, it stays in shadow until its question changes"
                    if stays
                    else ""
                )
                options[name] = OptionState(SHADOW, now, reason, cause=KEPT if stays else SENT_BACK_CAUSE)
                changed = True
                store.log(SENT_BACK, point=point.name, version=live.id, option=name, detail=reason)
                store.log(FLAGGED, point=point.name, version=live.id, option=name, detail=reason)
                lines.append(
                    Styled(
                        (point.name, "point"),
                        "  ",
                        (live.id, "version"),
                        f": {name} ",
                        ("back to shadow", "pending"),
                        f" ({reason}); ",
                        outcome("flagged"),
                        " for a revision",
                    )
                )
    if changed:
        write_states(models, point.name, replace(states, options=options, returns=returns))
    stopped = _reward_stop(store, point, live, rows, serving)
    if stopped:
        lines.append(stopped)
    return lines


def _window(rows: Sequence[Mapping[str, object]], sessions: int) -> list[Mapping[str, object]]:
    """Return the rows of the most recent ``sessions`` sessions, by when each session's first row was recorded."""
    order: dict[str, int] = {}
    for row in rows:
        order.setdefault(str(row.get("session")), len(order))
    recent = set(sorted(order, key=order.__getitem__)[-sessions:])
    return [row for row in rows if str(row.get("session")) in recent]


def _reward_stop(
    store: Store,
    point: GuardPoint,
    live: Version,
    window: Sequence[Mapping[str, object]],
    serving: ServingManager | None,
) -> str:
    """Stop the live version when its runs' reward falls below the explored sessions' by more than the margin.

    The rows are all of the live version's, since it went live, rather than the recent window's,
    since at a usual exploration rate the window holds too few explored sessions to judge.

    The groups are those of exploration's random draw, which picks whole sessions, so that their
    difference is the effect of having the version live. The version's group is every run of a
    session that wasn't explored, whether or not the version answered in it, since the runs it
    answered in are the ones it was confident about, which may be easier or harder than the rest.
    """
    explored_sessions = {str(row.get("session")) for row in window if row.get("source") == EXPLORATION}
    model_runs: set[str] = set()
    explored_runs: set[str] = set()
    for row in window:
        run = row.get("run")
        if run:
            (explored_runs if str(row.get("session")) in explored_sessions else model_runs).add(str(run))
    rewards = _rewards(store, model_runs | explored_runs)
    with_model = [rewards[run] for run in model_runs if run in rewards]
    llm_only = [rewards[run] for run in explored_runs if run in rewards]
    if len(with_model) < MIN_REWARD_RUNS or len(llm_only) < MIN_REWARD_RUNS:
        return ""
    quality = point.recipe.quality
    model_mean, llm_mean = _mean(with_model), _mean(llm_only)
    error = math.sqrt(_variance(with_model) / len(with_model) + _variance(llm_only) / len(llm_only))
    high = model_mean - llm_mean + quality.reward_z * error
    if high >= -quality.reward_margin:
        return ""
    reason = (
        f"the mean reward of its {len(with_model)} runs, {model_mean:.3f}, is below the {len(llm_only)} explored "
        f"runs' {llm_mean:.3f}, by at least {-high:.3f} at {quality.reward_z} standard errors, more than "
        f"{quality.reward_margin}"
    )
    if serving is None:
        stop_serving(store.models_dir, point.name)
    else:
        serving.stop(store.models_dir, point.name)
    store.log(STOPPED, point=point.name, version=live.id, detail=reason)
    store.log(FLAGGED, point=point.name, version=live.id, detail=reason)
    return Styled(
        (point.name, "point"),
        "  ",
        (live.id, "version"),
        " ",
        outcome("stopped"),
        f" ({reason}); ",
        outcome("flagged"),
        ", and `jit resume` serves it again in shadow",
    )


def _mean(values: Sequence[float]) -> float:
    """Return the mean of some values, of which there is at least one."""
    return sum(values) / len(values)


def _variance(values: Sequence[float]) -> float:
    """Return the sample variance of some values, of which there are at least two."""
    mean = _mean(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _rewards(store: Store, runs: Iterable[str]) -> dict[str, float]:
    """Return the reward each run's record holds, of the runs that reported one."""
    found: dict[str, float] = {}
    for run in runs:
        path = store.runs_dir / f"{run}.jsonl"
        try:
            reward = read_record(path).reward
        except (OSError, RecordError):
            continue
        if isinstance(reward, int | float) and not isinstance(reward, bool):
            found[run] = float(reward)
    return found


def option_names(options: Iterable[Any]) -> tuple[str, ...]:
    """Return the names of the options that answer, of a gate's options or a question's names.

    Args:
        options: A gate's options, each with ``id`` and ``fires``, or a function's option names.

    Returns:
        The names.
    """
    names: list[str] = []
    for option in options:
        if isinstance(option, str):
            names.append(option)
        elif getattr(option, "fires", False) or getattr(option, "expand", None) is not None:
            names.append(str(option.id))
    return tuple(names)
