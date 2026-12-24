"""``decision_points.yaml``, with each decision point's question, its live settings, and its recipe changes."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from ai_functions.experimental.jit.config import ConfigError, LiveSettings
from ai_functions.experimental.jit.decision.acceptance import AcceptanceRules
from ai_functions.experimental.jit.decision.jobs import Recipe
from ai_functions.experimental.jit.decision_points import DecisionPoints, load_decision_points, parse_decision_points


def write(folder: Path, points: object, live: dict[str, object] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "decision_points.yaml").write_text(yaml.safe_dump(points), encoding="utf-8")
    if live is not None:
        (folder / "config.yaml").write_text(yaml.safe_dump({"live": live}), encoding="utf-8")
    return folder


def test_entry_gives_question_and_live_settings_over_config_live_section(tmp_path: Path) -> None:
    points = {"points": {"route": {"question": "Which team?", "audit_rate": 0.3}, "urgent": None}}
    found = load_decision_points(write(tmp_path, points, {"threshold": 0.7, "audit_rate": 0.05, "explore_rate": 0.2}))
    route, urgent = found.point("route"), found.point("urgent")
    assert (route.question, route.live.threshold, route.live.audit_rate, route.live.explore_rate) == (
        "Which team?",
        0.7,
        0.3,
        0.2,
    )
    assert (urgent.question, urgent.live.audit_rate) == (None, 0.05)


def test_recipe_changes_are_kept_as_written_by_section() -> None:
    entry = {"acceptance": {"gate_target": 0.9}, "kl_weight": 0.2, "train": {"epochs": 2}}
    found = parse_decision_points({"points": {"route": entry}}, "decision_points.yaml").point("route")
    assert dict(found.recipe_changes) == {"acceptance": {"gate_target": 0.9}, "kl_weight": 0.2, "train": {"epochs": 2}}


def test_folder_without_file_and_empty_file_have_no_entries(tmp_path: Path) -> None:
    assert dict(load_decision_points(tmp_path).points) == {}
    (tmp_path / "decision_points.yaml").write_text("")
    assert dict(load_decision_points(tmp_path).points) == {}


def test_missing_entry_is_refused_with_names_file_has() -> None:
    found = parse_decision_points({"points": {"route": None}}, "decision_points.yaml")
    with pytest.raises(ConfigError, match=r"decision_points.yaml has no entry for 'urgent', only for \['route'\]"):
        found.point("urgent")


@pytest.mark.parametrize(
    ("points", "refused"),
    [
        ({"points": {}, "other": {}}, r"unknown key\(s\) other"),
        ({"points": {"route": {"color": "red"}}}, r"points.route: unknown key\(s\) color"),
        (
            {"points": {"route": {"measure_sessions": 0}}},
            r"points.route.measure_sessions must be a whole number of at least 1",
        ),
        ({"points": {"route": {"question": ""}}}, r"points.route.question: must not be empty"),
        ({"points": {"route": {"audit_rate": 2}}}, r"points.route.audit_rate must be a number from 0 to 1"),
        ({"points": {"route": {"threshold": "high"}}}, r"points.route.threshold must be 'model'"),
        ({"points": {"route": {"acceptance": 0.9}}}, r"points.route.acceptance: expected a mapping"),
        ({"points": {"../up": None}}, r"decision_point must be a name"),
        ({"points": {1: None}}, r"keys must be strings"),
        ({"points": ["route"]}, r"points: expected a mapping"),
    ],
)
def test_file_that_is_not_valid_is_refused_with_its_place(points: object, refused: str) -> None:
    with pytest.raises(ConfigError, match=refused):
        parse_decision_points(points, "decision_points.yaml")


def test_entry_live_settings_start_from_given_base() -> None:
    base = LiveSettings(threshold=0.8, audit_rate=0.1, shadow_start=False)
    found = parse_decision_points({"points": {"route": {"audit_rate": 0.0}}}, "d.yaml", base).point("route")
    assert (found.live.threshold, found.live.audit_rate, found.live.shadow_start) == (0.8, 0.0, False)


RECIPE = Path(__file__).parent / "fixtures" / "decision_jobs" / "recipe.yaml"

FILE = """
points:
  is_match:
    question: "The two records refer to the same real-world entity."
    audit_rate: 0.3
    acceptance: {measure: pipeline_f1, gate_target: 0.97}
  route:
"""


def points_of(text: str) -> DecisionPoints:
    return parse_decision_points(yaml.safe_load(text), "decision_points.yaml")


def test_point_without_recipe_changes_compiles_with_recipe_itself() -> None:
    recipe = Recipe.load(RECIPE)
    assert points_of(FILE).point("route").recipe(recipe) is recipe


def test_recipe_changes_replace_only_settings_they_name() -> None:
    recipe = Recipe.load(RECIPE)
    changed = points_of(FILE).point("is_match").recipe(recipe)
    assert changed.acceptance == AcceptanceRules(
        target=0.9, min_taken=20, z=1.0, min_threshold=0.5, measure="pipeline_f1", gate_target=0.97
    )
    assert changed.gate_rule == recipe.gate_rule
    assert (changed.base_model, changed.compile, changed.train) == (recipe.base_model, recipe.compile, recipe.train)
    assert changed.cost == recipe.cost
    assert recipe.acceptance.measure == "accuracy"


def test_recipe_changes_reach_every_section_they_may_change() -> None:
    text = """
points:
  route:
    base_model: {max_len: 4096}
    compile: {first_labels: 300}
    recompile: {mode: warm}
    kl_weight: 0
    train: {learning_rate: 0.0002}
"""
    recipe = Recipe.load(RECIPE)
    changed = points_of(text).point("route").recipe(recipe)
    assert (changed.base_model.max_len, changed.base_model.path) == (4096, recipe.base_model.path)
    assert (changed.compile.first_labels, changed.compile.min_split_labels) == (300, recipe.compile.min_split_labels)
    assert changed.recompile.mode == "warm"
    assert changed.kl_weight == 0
    assert changed.train == {**recipe.train, "learning_rate": 0.0002}


def test_changed_recipe_keeps_its_changes_in_its_text() -> None:
    recipe = Recipe.load(RECIPE)
    changed = points_of(FILE).point("is_match").recipe(recipe)
    assert changed.text.startswith("# The recipe with the changes of is_match's entry")
    assert changed.as_mapping()["acceptance"]["measure"] == "pipeline_f1"
    assert replace(Recipe.from_mapping(changed.as_mapping()), text="") == replace(changed, text="")


def test_recipe_change_that_is_not_valid_is_refused_and_names_point() -> None:
    points = points_of("points: {route: {acceptance: {target: 2}}}")
    with pytest.raises(ConfigError, match=r"points.route: the recipe with its changes isn't valid \(acceptance.target"):
        points.point("route").recipe(Recipe.load(RECIPE))


def test_check_finds_change_that_is_not_valid_before_any_compile() -> None:
    points = points_of("points: {route: {}, is_match: {acceptance: {measure: f1}}}")
    with pytest.raises(
        ConfigError, match=r"decision_points.yaml: points.is_match: .*acceptance.measure must be one of"
    ):
        points.check(Recipe.load(RECIPE))
    points_of(FILE).check(Recipe.load(RECIPE))


def test_hub_base_model_must_also_leave_out_recipe_path() -> None:
    recipe = Recipe.load(RECIPE)
    with pytest.raises(ConfigError, match="exactly one of path"):
        points_of("points: {route: {base_model: {hub: owner/name}}}").point("route").recipe(recipe)
    changed = points_of("points: {route: {base_model: {hub: owner/name, path: null}}}").point("route").recipe(recipe)
    assert (changed.base_model.hub, changed.base_model.path) == ("owner/name", None)
