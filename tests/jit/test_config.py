"""Reading a JIT folder's ``config.yaml``: defaults, every setting, and the settings that are refused."""

import re
from pathlib import Path

import pytest

from ai_functions.experimental.jit.config import (
    MODEL_THRESHOLD,
    Config,
    ConfigError,
    LiveSettings,
    OptimizeSettings,
    OptimizeTrigger,
    RunnerSettings,
    load_config,
    parse_config,
)

EVERY_SETTING = """
gates: my_gates.yaml
decision_points: my_points.yaml
recipe: my_recipe.yaml
backend: ../backend.yaml
runner:
  interval: 30s
live:
  threshold: 0.8
  audit_rate: 0.1
  audit_seed: 3
  explore_rate: 0.2
  explore_seed: 4
  shadow_start: false
optimize:
  trigger:
    new_runs: 10
    every: 2h
  auto_approve: true
  review_fixed_text: true
  allow_unreviewed_fixed_text: false
allowed_fixed_values: ["555-000-1000", "support@example.com"]
"""


def test_folder_without_config_file_gets_every_default(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    assert config == Config()
    assert (config.live.audit_rate, config.live.explore_rate, config.live.shadow_start) == (0.05, 0.1, "auto")
    assert config.live.threshold == MODEL_THRESHOLD
    assert (config.optimize.trigger.new_runs, config.optimize.trigger.every) == (48, 6 * 3600.0)
    assert config.runner.interval == 60.0


def test_empty_config_file_gets_every_default(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text("")
    assert load_config(tmp_path) == Config()


def test_every_setting_can_be_set(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(EVERY_SETTING)
    assert load_config(tmp_path) == Config(
        gates="my_gates.yaml",
        decision_points="my_points.yaml",
        recipe="my_recipe.yaml",
        backend="../backend.yaml",
        runner=RunnerSettings(interval=30.0),
        live=LiveSettings(
            threshold=0.8, audit_rate=0.1, audit_seed=3, explore_rate=0.2, explore_seed=4, shadow_start=False
        ),
        optimize=OptimizeSettings(
            trigger=OptimizeTrigger(new_runs=10, every=7200.0), auto_approve=True, review_fixed_text=True
        ),
        allowed_fixed_values=("555-000-1000", "support@example.com"),
    )


@pytest.mark.parametrize(
    ("value", "seconds"), [(90, 90.0), ("45s", 45.0), ("10m", 600.0), ("1.5h", 5400.0), ("1d", 86400.0)]
)
def test_durations_are_read_as_seconds(value: object, seconds: float) -> None:
    assert parse_config({"runner": {"interval": value}}).runner.interval == seconds


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"gate": "x.yaml"}, "has settings it doesn't know: gate"),
        ({"live": {"audit": 0.1}}, "live has settings it doesn't know: audit"),
        ({"live": "fast"}, "live must be a mapping"),
        ({"live": {"audit_rate": 1.5}}, "live.audit_rate must be a number from 0 to 1, got 1.5"),
        ({"live": {"explore_rate": True}}, "live.explore_rate must be a number from 0 to 1, got True"),
        ({"live": {"threshold": 1}}, "live.threshold must be 'model' or a number above 0 and below 1, got 1"),
        ({"live": {"audit_seed": -1}}, "live.audit_seed must be a whole number of at least 0, got -1"),
        ({"live": {"shadow_start": "yes"}}, "live.shadow_start must be true, false, or auto, got 'yes'"),
        ({"runner": {"interval": "soon"}}, "runner.interval must be a positive duration"),
        ({"runner": {"interval": 0}}, "runner.interval must be a positive duration"),
        ({"optimize": {"trigger": {"new_runs": 0}}}, "optimize.trigger.new_runs must be a whole number of at least 1"),
        ({"gates": ""}, "gates must be a file name"),
        ({"gates": "/etc/gates.yaml"}, "gates must be a file inside the JIT folder"),
        ({"recipe": "../recipe.yaml"}, "recipe must be a file inside the JIT folder"),
        ({"decision_points": "state/points.yaml"}, "decision_points can't be under state/"),
        ({"backend": "state/backend.yaml"}, "backend can't be under state/"),
        ({"allowed_fixed_values": "555-000-1000"}, "allowed_fixed_values must be a list of strings"),
        ({"allowed_fixed_values": [5550001000]}, "allowed_fixed_values must be a list of strings"),
    ],
)
def test_wrong_setting_is_refused_with_its_name(data: object, message: str) -> None:
    with pytest.raises(ConfigError, match=r"^config\.yaml.*" + re.escape(message)):
        parse_config(data)


def test_backend_file_may_be_outside_jit_folder() -> None:
    assert parse_config({"backend": "../backend.yaml"}).backend == "../backend.yaml"
    assert parse_config({"backend": "/secure/backend.yaml"}).backend == "/secure/backend.yaml"


def test_auto_approve_without_reviewer_agent_is_refused() -> None:
    with pytest.raises(ConfigError, match="optimize.auto_approve needs optimize.review_fixed_text"):
        parse_config({"optimize": {"auto_approve": True}})


def test_auto_approve_runs_without_reviewer_agent_only_when_allowed_out_loud() -> None:
    config = parse_config({"optimize": {"auto_approve": True, "allow_unreviewed_fixed_text": True}})
    assert config.optimize.auto_approve and not config.optimize.review_fixed_text


def test_unreadable_config_file_is_refused_with_its_path(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text("live: [unclosed")
    with pytest.raises(ConfigError, match="config.yaml: can't be read"):
        load_config(tmp_path)


def test_measure_sessions_is_live_setting_of_at_least_one(tmp_path: Path) -> None:
    assert load_config(tmp_path).live.measure_sessions == 12
    (tmp_path / "config.yaml").write_text("live: {measure_sessions: 4}\n")
    assert load_config(tmp_path).live.measure_sessions == 4
    (tmp_path / "config.yaml").write_text("live: {measure_sessions: 0}\n")
    with pytest.raises(ConfigError, match="live.measure_sessions must be a whole number of at least 1"):
        load_config(tmp_path)


@pytest.mark.parametrize("value", ["auto", True, False])
def test_shadow_start_is_auto_true_or_false(value: object) -> None:
    assert parse_config({"live": {"shadow_start": value}}).live.shadow_start == value
