"""The quality guard, which keeps each option of a live version to the LLM's decisions, and stops a version on reward.

Each test makes a version live in its registry and writes the label rows the guard reads by hand,
with the fields a run writes, so no test trains, serves, or runs an agent.
"""

import json
import random
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
import yaml
from decision_helpers import FIXTURES, recipe_settings

from ai_functions.experimental.jit import review
from ai_functions.experimental.jit.config import LiveSettings
from ai_functions.experimental.jit.decision.jobs import Recipe, RecipeError
from ai_functions.experimental.jit.decision.loop import newest_to_serve
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.registry import Registry, Version
from ai_functions.experimental.jit.decision.serving import read_serving
from ai_functions.experimental.jit.quality import (
    ANSWERING,
    SHADOW,
    GuardPoint,
    OptionState,
    OptionStates,
    StatesView,
    counted,
    guard,
    read_states,
    starting_states,
    starts_in_shadow,
    write_states,
)
from ai_functions.experimental.jit.store import Store

POINT = "triage"
QUESTION = question_for(Literal["billing", "technical", "sales"])
OPTIONS = ("billing", "technical", "sales")
START = datetime.now(UTC) + timedelta(days=1)
"""When the rows start, a day after the module is imported, so that they come after every pass of the guard.

The guard's states count only the picks since a state began, which a pass sets to the clock's time,
so rows stamped any nearer the import could fall before a pass of a test that a busy run starts
minutes later."""


def recipe(**sections: dict[str, object]) -> Recipe:
    settings = recipe_settings()
    for name, section in sections.items():
        settings[name] = {**settings.get(name, {}), **section}
    return Recipe.from_mapping(settings)


def point(pinned: frozenset[str] = frozenset(), gate: bool = True, **sections: dict[str, object]) -> GuardPoint:
    return GuardPoint(POINT, QUESTION.fingerprint, OPTIONS, recipe(**sections), LiveSettings(), gate, pinned)


def make_live(folder: Path, version: str = "v1", acceptance: dict[str, object] | None = None) -> Version:
    """Make a version of the question live in the registry, with the acceptance numbers given."""
    created = (START - timedelta(days=1)).isoformat()
    with Registry.edit(Store(folder).models_dir, POINT) as registry:
        registry.versions.append(
            Version(version, QUESTION.fingerprint, "base", "adapter", {}, None, 0, 0, created, True, acceptance)
        )
        registry.activate(version, QUESTION.fingerprint)
        return registry.version(version)


def write_rows(
    folder: Path, rows: list[dict[str, object]], start: datetime = START, step: timedelta = timedelta(seconds=1)
) -> None:
    """Append label rows to the question's data file, from ``start``, each recorded a second after the one before."""
    path = Store(folder).data_dir / POINT / f"{QUESTION.fingerprint}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    written = path.read_text().count("\n") if path.exists() else 0
    with path.open("a") as file:
        for number, row in enumerate(rows, written):
            at = (start + step * number).isoformat()
            file.write(json.dumps({"version": "v1", "recorded_at": at, **row}) + "\n")


def shadow_picks(
    sessions: int, per_session: int, pick: str = "billing", label: str = "billing"
) -> list[dict[str, object]]:
    return [
        {"type": "llm", "source": "fallback", "held": SHADOW, "decision_model_answer": pick, "label": label,
         "session": f"s{session}", "run": f"r{session}"}
        for session in range(sessions)
        for _ in range(per_session)
    ]  # fmt: skip


def audits(sessions: int, per_session: int, pick: str = "billing", label: str = "technical") -> list[dict[str, object]]:
    return [
        {"type": "llm", "source": "audit", "decision_model_answer": pick, "label": label,
         "session": f"a{session}", "run": f"ra{session}"}
        for session in range(sessions)
        for _ in range(per_session)
    ]  # fmt: skip


def answering(folder: Path, *names: str, version: Version) -> None:
    """Start the live version with the named options answering and the others in shadow, as from before the rows."""
    since = (START - timedelta(hours=1)).isoformat()
    options = {name: OptionState(ANSWERING if name in names else SHADOW, since, "set by the test") for name in OPTIONS}
    write_states(Store(folder).models_dir, POINT, OptionStates("v1", version.created_at, QUESTION.fingerprint, options))


def state_of(folder: Path, name: str) -> str:
    found = read_states(Store(folder).models_dir, POINT)
    assert found is not None
    return found.options[name].state


def test_view_sees_two_writes_of_same_size_in_quick_succession(tmp_path: Path) -> None:
    models = Store(tmp_path).models_dir
    view = StatesView(models, POINT, "v1", "t")
    assert not view.answering("billing"), "no file means no option answers"
    for state in [ANSWERING, SHADOW, ANSWERING, SHADOW]:
        options = {"billing": OptionState(state, "now", "x" * (12 - len(state)))}
        write_states(models, POINT, OptionStates("v1", "t", QUESTION.fingerprint, options))
        assert view.answering("billing") is (state == ANSWERING)
    assert read_states(models, POINT).counter == 4  # pyright: ignore[reportOptionalMemberAccess]
    options = {"billing": OptionState(ANSWERING, "now", "set by the test")}
    write_states(models, POINT, OptionStates("v1", "t", QUESTION.fingerprint, options))
    assert view.answering("billing") and not StatesView(models, POINT, "v1", "another time").answering("billing"), (
        "another training of v1 answers nothing"
    )


def test_counted_takes_at_most_cap_picks_of_each_session_in_their_order() -> None:
    picks = [("a", True)] * 6 + [("b", False)] * 2 + [("a", False)]
    assert counted(picks, 4) == (6, 4)


def test_shadow_start_auto_starts_gates_in_shadow_and_functions_without() -> None:
    assert starts_in_shadow(LiveSettings(), gate=True) and not starts_in_shadow(LiveSettings(), gate=False)
    assert starts_in_shadow(LiveSettings(shadow_start=True), gate=False)
    assert not starts_in_shadow(LiveSettings(shadow_start=False), gate=True)


def by_label(**taken_as: dict[str, int]) -> dict[str, object]:
    return {
        "numbers": {
            "heldout_by_label": {label: {"rows": 0, "taken": 0, "taken_as": found} for label, found in taken_as.items()}
        }
    }


def test_without_shadow_start_option_answers_only_where_held_out_precision_clears_floor(tmp_path: Path) -> None:
    acceptance = by_label(billing={"billing": 60}, technical={"technical": 23}, sales={"sales": 15, "technical": 2})
    version = make_live(tmp_path, acceptance=acceptance)
    found = starting_states(version, OPTIONS, recipe(), shadow_start=False)
    assert {name: state.state for name, state in found.options.items()} == {
        "billing": ANSWERING,
        "technical": SHADOW,
        "sales": SHADOW,
    }, "technical's 23 of 25 have a low end below 0.9, and sales's 15 of 15 are fewer than min_taken"
    assert {name: state.cause for name, state in found.options.items()} == {
        "billing": "earned",
        "technical": "floor",
        "sales": "floor",
    }
    started = starting_states(version, OPTIONS, recipe(), True, pinned={"sales"}).options
    assert [(started[name].state, started[name].cause) for name in OPTIONS] == [
        (SHADOW, "start"),
        (SHADOW, "start"),
        (SHADOW, "pinned"),
    ]


def test_guard_starts_new_live_version_and_logs_line(tmp_path: Path) -> None:
    make_live(tmp_path)
    [line] = guard(Store(tmp_path), [point()], None)
    assert line == f"{POINT}  v1 starts with every option in shadow"
    assert state_of(tmp_path, "billing") == SHADOW


def test_one_long_session_never_lets_option_answer_but_five_sessions_do(tmp_path: Path) -> None:
    make_live(tmp_path)
    guard(Store(tmp_path), [point()], None)
    write_rows(tmp_path, shadow_picks(sessions=1, per_session=40))
    assert guard(Store(tmp_path), [point()], None) == [] and state_of(tmp_path, "billing") == SHADOW
    write_rows(tmp_path, shadow_picks(sessions=3, per_session=4))
    assert guard(Store(tmp_path), [point()], None) == [], "12 counted picks are fewer than min_audits"
    write_rows(tmp_path, shadow_picks(sessions=5, per_session=4))
    [line] = guard(Store(tmp_path), [point()], None)
    assert line.startswith(f"{POINT}  v1: billing answering (shadow precision 20 of 20 counted picks")
    assert state_of(tmp_path, "billing") == ANSWERING and state_of(tmp_path, "technical") == SHADOW
    assert [entry["kind"] for entry in Store(tmp_path).entries()] == ["answering"]


def test_answering_option_goes_back_to_shadow_on_audits_of_five_sessions_not_one(tmp_path: Path) -> None:
    version = make_live(tmp_path)
    answering(tmp_path, "billing", version=version)
    write_rows(tmp_path, audits(sessions=1, per_session=40))
    assert guard(Store(tmp_path), [point()], None) == [] and state_of(tmp_path, "billing") == ANSWERING
    write_rows(tmp_path, audits(sessions=5, per_session=4))
    [line] = guard(Store(tmp_path), [point()], None)
    assert "billing back to shadow (audit agreement 0 of 20 counted audits" in line and "flagged" in line
    assert state_of(tmp_path, "billing") == SHADOW
    assert [entry["kind"] for entry in Store(tmp_path).entries()] == ["sent_back", "flagged"]
    found = read_states(Store(tmp_path).models_dir, POINT)
    assert found is not None and found.options["billing"].cause == "sent_back"


def test_option_sent_back_three_times_stays_in_shadow_for_later_versions_of_its_question(tmp_path: Path) -> None:
    version = make_live(tmp_path)
    answering(tmp_path, "billing", version=version)
    write_rows(tmp_path, audits(sessions=5, per_session=4))
    since = (START - timedelta(hours=1)).isoformat()
    for count in (1, 2):
        [line] = guard(Store(tmp_path), [point()], None)
        assert "stays in shadow" not in line, f"send-back {count} of 3 doesn't keep the option"
        states = read_states(Store(tmp_path).models_dir, POINT)
        assert states is not None and states.returns == {QUESTION.fingerprint: {"billing": count}}
        assert states.options["billing"].cause == "sent_back"
        again = {**states.options, "billing": OptionState(ANSWERING, since, "let answer again by the test")}
        write_states(Store(tmp_path).models_dir, POINT, replace(states, options=again))
    [third] = guard(Store(tmp_path), [point()], None)
    assert "sent back 3 times, it stays in shadow until its question changes" in third
    kept = read_states(Store(tmp_path).models_dir, POINT)
    assert kept is not None and kept.options["billing"].cause == "kept"
    write_rows(tmp_path, shadow_picks(sessions=10, per_session=4))
    assert guard(Store(tmp_path), [point()], None) == [] and state_of(tmp_path, "billing") == SHADOW
    states = read_states(Store(tmp_path).models_dir, POINT)
    assert states is not None
    later = make_live(tmp_path, "v2")
    started = starting_states(later, OPTIONS, recipe(), False, returns=states.returns)
    assert started.options["billing"].reason == "sent back 3 times, so it stays in shadow"
    assert started.options["billing"].cause == "kept"


def test_removing_shadow_always_returns_option_to_shadow_not_to_answering(tmp_path: Path) -> None:
    make_live(tmp_path)
    always = frozenset({"billing"})
    guard(Store(tmp_path), [point(always)], None)
    # Agreeing picks while the key is set, after the guard's first pass and before the key is removed.
    write_rows(
        tmp_path, shadow_picks(sessions=10, per_session=4), start=datetime.now(UTC), step=timedelta(microseconds=10)
    )
    assert guard(Store(tmp_path), [point(always)], None) == [], "a pinned option never answers"
    pinned = read_states(Store(tmp_path).models_dir, POINT)
    assert pinned is not None and pinned.options["billing"].cause == "pinned"
    time.sleep(0.01)
    guard(Store(tmp_path), [point()], None)
    assert guard(Store(tmp_path), [point()], None) == [] and state_of(tmp_path, "billing") == SHADOW, (
        "its picks from before the key was removed don't count"
    )
    found = read_states(Store(tmp_path).models_dir, POINT)
    assert found is not None and found.options["billing"].reason.startswith("shadow: always was removed")
    assert found.options["billing"].cause == "unpinned"
    write_rows(tmp_path, shadow_picks(sessions=5, per_session=4))
    guard(Store(tmp_path), [point()], None)
    assert state_of(tmp_path, "billing") == ANSWERING, "picks of its own let it answer"
    earned = read_states(Store(tmp_path).models_dir, POINT)
    assert earned is not None and earned.options["billing"].cause == "earned"


def test_option_pinned_after_its_version_went_live_goes_to_shadow_as_pinned(tmp_path: Path) -> None:
    version = make_live(tmp_path)
    answering(tmp_path, "billing", version=version)
    guard(Store(tmp_path), [point(frozenset({"billing"}))], None)
    found = read_states(Store(tmp_path).models_dir, POINT)
    assert found is not None and (found.options["billing"].state, found.options["billing"].cause) == (SHADOW, "pinned")


def write_reward(folder: Path, run: str, reward: float) -> None:
    lines = [
        {"kind": "run_started", "at": "now", "run": run, "session": run},
        {"kind": "reward", "at": "now", "value": reward},
    ]
    path = Store(folder).runs_dir / f"{run}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def reward_rows(folder: Path, model: float, explored: float, runs: int = 30) -> None:
    rows: list[dict[str, object]] = []
    for number in range(runs):
        rows.append({"type": "decision_model", "answer": "billing", "session": f"m{number}", "run": f"m{number}"})
        write_reward(folder, f"m{number}", model)
        rows.append(
            {"type": "llm", "source": "exploration", "label": "billing", "session": f"e{number}", "run": f"e{number}"}
        )
        write_reward(folder, f"e{number}", explored)
    write_rows(folder, rows)


@pytest.mark.parametrize(("model", "runs", "stops"), [(0.5, 30, True), (0.96, 30, False), (0.5, 29, False)])
def test_version_stops_when_its_reward_falls_below_explored_sessions_by_margin(
    tmp_path: Path, model: float, runs: int, stops: bool
) -> None:
    make_live(tmp_path)
    guard(Store(tmp_path), [point()], None)
    reward_rows(tmp_path, model, explored=1.0, runs=runs)
    lines = guard(Store(tmp_path), [point()], None)
    registry = Registry.load(Store(tmp_path).models_dir, POINT)
    assert (registry.active is None) is stops and registry.paused is stops, "29 runs a side aren't judged at all"
    if stops:
        assert lines[-1].startswith(f"{POINT}  v1 stopped (the mean reward of its 30 runs, 0.500")
        assert read_serving(Store(tmp_path).models_dir, POINT).version is None  # pyright: ignore[reportOptionalMemberAccess]
        assert [entry["kind"] for entry in Store(tmp_path).entries()][-2:] == ["stopped", "flagged"]


def drawn_rewards(folder: Path, model: float, explored: float, runs: int, start: int, seed: int) -> None:
    """Write ``runs`` runs a side whose rewards of 0 or 1 are drawn at the given rates, numbered from ``start``."""
    draw = random.Random(seed)
    rows: list[dict[str, object]] = []
    for number in range(start, start + runs):
        for side, rate in (("m", model), ("e", explored)):
            run = f"{side}{number}"
            row = {"type": "llm", "source": "exploration" if side == "e" else "deferred", "label": "billing"}
            rows.append({**row, "session": run, "run": run})
            write_reward(folder, run, float(draw.random() < rate))
    write_rows(folder, rows)


def test_harmless_noise_never_stops_version_over_many_passes_of_growing_rows(tmp_path: Path) -> None:
    make_live(tmp_path)
    guard(Store(tmp_path), [point()], None)
    for batch in range(20):
        drawn_rewards(tmp_path, model=0.7, explored=0.7, runs=10, start=batch * 10, seed=batch)
        assert not any(" stopped (" in line for line in guard(Store(tmp_path), [point()], None)), batch
    assert Registry.load(Store(tmp_path).models_dir, POINT).active == "v1", "200 runs a side and 20 checks"


def fixed_rewards(folder: Path, model: list[float], explored: list[float]) -> None:
    """Write runs a side with the given rewards, in order."""
    rows: list[dict[str, object]] = []
    for side, rewards in (("m", model), ("e", explored)):
        for number, reward in enumerate(rewards):
            run = f"{side}{number}"
            source = "exploration" if side == "e" else "deferred"
            rows.append({"type": "llm", "source": source, "label": "billing", "session": run, "run": run})
            write_reward(folder, run, reward)
    write_rows(folder, rows)


@pytest.mark.parametrize(("reward_z", "stops"), [(None, False), (1.0, True)])
def test_stop_takes_its_own_strict_bound_not_agreement_one(tmp_path: Path, reward_z: float | None, stops: bool) -> None:
    make_live(tmp_path)
    found = point() if reward_z is None else point(quality={"reward_z": reward_z})
    guard(Store(tmp_path), [found], None)
    # A drop of 0.27 with a standard error of 0.12, which clears one standard error but not two.
    fixed_rewards(tmp_path, [1.0] * 15 + [0.0] * 15, [1.0] * 23 + [0.0] * 7)
    lines = guard(Store(tmp_path), [found], None)
    assert any(" stopped (" in line for line in lines) is stops


def test_large_real_drop_stops_version_once_there_are_enough_runs(tmp_path: Path) -> None:
    make_live(tmp_path)
    guard(Store(tmp_path), [point()], None)
    drawn_rewards(tmp_path, model=0.3, explored=0.8, runs=29, start=0, seed=1)
    assert not any(" stopped (" in line for line in guard(Store(tmp_path), [point()], None)), "too few runs"
    drawn_rewards(tmp_path, model=0.3, explored=0.8, runs=1, start=29, seed=2)
    assert any(" stopped (" in line for line in guard(Store(tmp_path), [point()], None))
    assert Registry.load(Store(tmp_path).models_dir, POINT).active is None


def test_quality_settings_are_read_and_bad_ones_refused() -> None:
    assert recipe(quality={"reward_margin": 0.1}).quality.reward_margin == 0.1
    assert recipe().quality.reward_z == 2.0
    with pytest.raises(RecipeError, match="quality.reward_z must be a positive number"):
        recipe(quality={"reward_z": 0})
    assert recipe().compile.max_picks_per_session == 4
    with pytest.raises(RecipeError, match="quality.max_returns_to_shadow must be an integer of at least 1"):
        recipe(quality={"max_returns_to_shadow": 0})
    with pytest.raises(RecipeError, match="compile.max_picks_per_session must be an integer of at least 1"):
        recipe(compile={"max_picks_per_session": 0})


def gate_folder(tmp_path: Path) -> Path:
    """Write a JIT folder with one gate of the three options, applied, and a manual backend."""
    options = [{"id": name, "reply": f"{name} will look into it."} for name in OPTIONS]
    (tmp_path / "gates.yaml").write_text(
        yaml.safe_dump({"gates": {POINT: {"calls": "every_turn", "options": options}}})
    )
    (tmp_path / "decision_points.yaml").write_text(yaml.safe_dump({"points": {POINT: {"question": "Which team?"}}}))
    (tmp_path / "backend.yaml").write_text("kind: manual\njobs_dir: state/jobs\n")
    (tmp_path / "recipe.yaml").write_text((FIXTURES / "decision_jobs" / "recipe.yaml").read_text())
    review.check(tmp_path)
    return tmp_path


def test_stop_and_resume_serve_stopped_version_again_with_every_option_in_shadow(tmp_path: Path) -> None:
    folder = gate_folder(tmp_path)
    loaded_fingerprint = review._current_fingerprint(Store(folder), review.load_config(folder), POINT)  # pyright: ignore[reportPrivateUsage]
    with Registry.edit(Store(folder).models_dir, POINT) as registry:
        numbers = by_label(billing={"billing": 60})
        registry.versions.append(
            Version("v1", str(loaded_fingerprint), "base", "adapter", {}, None, 0, 0, "t", True, numbers)
        )
        registry.activate("v1", str(loaded_fingerprint))
    with pytest.raises(review.ReviewError, match="no failed jobs block it, so there is nothing to resume"):
        review.resume(folder, POINT)
    assert review.stop(folder, POINT)[0].startswith(f"{POINT}  v1 stopped, so the LLM answers every call until")
    with pytest.raises(review.ReviewError, match="has no live version to stop"):
        review.stop(folder, POINT)
    assert review.resume(folder, POINT) == [
        f"{POINT}  v1 waits to be served with `jit serve`, with every option in shadow"
    ]
    registry = Registry.load(Store(folder).models_dir, POINT)
    assert (registry.paused, registry.resumed) == (False, "v1")
    assert newest_to_serve(registry, str(loaded_fingerprint), 3).id == "v1"  # pyright: ignore[reportOptionalMemberAccess]
    states = read_states(Store(folder).models_dir, POINT)
    assert states is not None and states.is_for("v1", "t") and all(s.state == SHADOW for s in states.options.values())
    assert {state.cause for state in states.options.values()} == {"resumed"}, "distrusted until they earn answering"
    with Registry.edit(Store(folder).models_dir, POINT) as edited:
        edited.activate("v1", str(loaded_fingerprint))
    assert Registry.load(Store(folder).models_dir, POINT).resumed is None, "going live clears it"


def test_resume_of_version_whose_question_changed_compiles_again_instead(tmp_path: Path) -> None:
    folder = gate_folder(tmp_path)
    with Registry.edit(Store(folder).models_dir, POINT) as registry:
        registry.versions.append(Version("v1", "0" * 16, "base", "adapter", {}, None, 0, 0, "t", True))
        registry.activate("v1", "0" * 16)
    review.stop(folder, POINT)
    assert review.resume(folder, POINT) == [
        f"{POINT}  resumed with no version of its current question to serve, so it compiles again"
    ]
    registry = Registry.load(Store(folder).models_dir, POINT)
    assert (registry.paused, registry.resumed) == (False, None)


def test_reward_compares_unexplored_sessions_whether_or_not_model_answered_with_explored_ones(tmp_path: Path) -> None:
    make_live(tmp_path)
    guard(Store(tmp_path), [point()], None)
    rows: list[dict[str, object]] = []
    for number in range(10):
        # The model answers only in the sessions that went badly, and the LLM alone in those that went well.
        rows.append({"type": "decision_model", "answer": "billing", "session": f"m{number}", "run": f"m{number}"})
        write_reward(tmp_path, f"m{number}", 0.0)
        rows.append(
            {"type": "llm", "source": "deferred", "label": "billing", "session": f"d{number}", "run": f"d{number}"}
        )
        write_reward(tmp_path, f"d{number}", 1.0)
        rows.append(
            {"type": "llm", "source": "exploration", "label": "billing", "session": f"e{number}", "run": f"e{number}"}
        )
        write_reward(tmp_path, f"e{number}", 0.5)
    write_rows(tmp_path, rows)
    assert guard(Store(tmp_path), [point()], None) == [], "the unexplored sessions' 0.5 is the explored sessions' 0.5"
    assert Registry.load(Store(tmp_path).models_dir, POINT).active == "v1"
