"""The settings of a JIT folder, read from its ``config.yaml``, with a default for each one it leaves out.

``config.yaml`` sits at the top of the JIT folder, beside the files it names:

.. code-block:: yaml

    gates: gates.yaml                    # the gates file
    decision_points: decision_points.yaml
    recipe: recipe.yaml                  # how a decision point compiles and is accepted
    backend: backend.yaml                # where training and serving run
    runner:
      interval: 1m                       # how often `jit run` takes its steps
    live:
      threshold: model                   # a number, or `model` for the threshold calibration fitted
      audit_rate: 0.05                   # the share of confident answers also sent to the LLM
      audit_seed: null
      explore_rate: 0.1                  # the share of sessions left wholly to the LLM, the control group
      explore_seed: null
      shadow_start: auto                 # a new version's options start in shadow: auto, true, or false
      measure_sessions: 12               # sessions over which a new live version's share is first measured
    optimize:
      auto: true                         # the runner starts updates on its own, each a paid AutoHelix run
      trigger:
        new_runs: 48                     # runs ended since the last update
        every: 6h                        # time since the last update started
      auto_approve: false
      review_fixed_text: false           # a reviewer agent checks each new or changed fixed text
      allow_unreviewed_fixed_text: false
      max_tries: 5                       # an update's tries, its money, and its time
      max_dollars: 20
      max_time: 2h
      runs: 100                          # the newest runs an update uses, and the fewest it starts with
      min_runs: 30
      held_out_share: 0.3                # the share of their sessions only the score replays
      agent_cli: claude-code             # AutoHelix's agent: claude-code, codex, or opencode
      agent_model: us.anthropic.claude-opus-4-8-v1:0
      reviewer_question: null
      reviewer_cli: null                 # the reviewer agent: claude-code, codex, or null for agent_cli
      reviewer_model: null
      labeler:                           # the labeler a new gate with label: llm copies, or null
        provider: bedrock
        model: us.anthropic.claude-haiku-4-5-20251001-v1:0
        price: {input: 1.0, output: 5.0, cache_read: 0.1, cache_write: 1.25}
      horizon_runs: 200                  # how the score counts savings (see optimize.score)
      assumed_answer_rate: null
      expected_compiles: 2
      live_change_margin: 0.1
      min_gain_se: 1
      bootstrap_samples: 1000
      min_live_runs: 50                  # the runs before stats.json calls a live version judgeable
    allowed_fixed_values: []             # values a fixed text may hold though a recorded run holds them too

A file that leaves out a setting gets its default, and one with a setting this module doesn't know,
or a value of the wrong kind, is refused with a ``ConfigError`` that names the setting.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml

if TYPE_CHECKING:
    from .gates.file import Labeler

CONFIG_FILE = "config.yaml"
"""The settings file's name, at the top of the JIT folder."""

STATE = "state"
"""The folder inside the JIT folder that holds JIT's own state, which no setting may name a file in."""

AUTO = "auto"
"""The ``shadow_start`` that starts a gate's new version in shadow and a function's without, as each needs."""

MODEL_THRESHOLD = "model"
"""The threshold that leaves the choice to the decision model, for HMF's server the one its calibration fitted."""

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smhd]?)$")
_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


class ConfigError(ValueError):
    """A JIT folder's ``config.yaml`` can't be read, or one of its settings is wrong."""


@dataclass(frozen=True)
class RunnerSettings:
    """How ``jit run`` runs.

    Args:
        interval: The seconds between its steps.
    """

    interval: float = 60.0


@dataclass(frozen=True)
class LiveSettings:
    """How a live version answers, for every decision point that doesn't set its own.

    Args:
        threshold: The confidence a decision model's answer needs, or ``MODEL_THRESHOLD`` for the
            threshold calibration fitted.
        audit_rate: The share of confident answers that the LLM also answers, as audits.
        audit_seed: The seed that picks the audits, or ``None`` for a fresh pick each time. Audits pick
            single calls, so a call's pick needn't agree with any other's.
        explore_rate: The share of sessions left wholly to the LLM, as a control group.
        explore_seed: The seed that picks the explored sessions, or ``None`` for seed 0. Exploration picks
            whole sessions, by a hash of the session and the seed, so every call of a session, in any
            process, must get the same pick, and a missing seed is a fixed one.
        shadow_start: Whether each option of a new version starts in shadow, answering only once
            its shadow picks agree with the LLM, or ``AUTO``, which starts a gate's in shadow and a
            function's without. A gate's answers become part of the conversation, so its later
            steps read inputs that the held-out labels never showed, and only shadow picks show how
            it does on them. A function's answer seldom changes its next inputs, so held-out labels
            are a fair test of it, and each option starts answering when its held-out precision
            clears the floor (see ``quality``).
        measure_sessions: The sessions, evaluation sessions left out, after a version went live over
            which its share of answered calls is first measured, which the compile planner compares
            later windows against.
    """

    threshold: float | str = MODEL_THRESHOLD
    audit_rate: float = 0.05
    audit_seed: int | None = None
    explore_rate: float = 0.1
    explore_seed: int | None = None
    shadow_start: bool | str = AUTO
    measure_sessions: int = 12


@dataclass(frozen=True)
class OptimizeTrigger:
    """When the runner starts ``jit optimize``, which both settings must allow.

    Args:
        new_runs: The runs that must have ended since the last update.
        every: The seconds that must have passed since the last update started.
    """

    new_runs: int = 48
    every: float = 6 * 3600.0


AGENT_CLIS: tuple[str, ...] = ("claude-code", "codex", "opencode")
"""The coding agents AutoHelix runs as its agent: Claude Code, Codex, and OpenCode."""

REVIEWER_CLIS: tuple[str, ...] = ("claude-code", "codex")
"""The coding agents AutoHelix runs as a reviewer, since OpenCode has no read-only mode."""

DEFAULT_AGENT_MODEL = "us.anthropic.claude-opus-4-8-v1:0"
"""The default ``optimize.agent_model``, Claude Code's model on Bedrock."""


@dataclass(frozen=True)
class OptimizeSettings:
    """When ``jit optimize`` runs, and how its proposals are approved.

    Args:
        auto: Whether the runner starts an update on its own when its trigger is due. Each update is an
            AutoHelix run, which can cost about ``max_dollars``, so ``false`` leaves updates to
            ``jit optimize`` by hand.
        trigger: When the runner starts it.
        auto_approve: Whether a proposal is applied without a person.
        review_fixed_text: Whether a reviewer agent checks each new or changed fixed text.
        allow_unreviewed_fixed_text: Whether ``auto_approve`` may run without the reviewer agent,
            for a simulated user, such as a benchmark's.
        max_tries: The most tries of one update, each an edited gates file. Under Claude Code, each try
            gets ``max_dollars / max_tries``.
        max_dollars: About the most one update spends on AutoHelix, its agent's and its checks' calls,
            which AutoHelix checks between tries, and Claude Code holds each try to
            ``max_dollars / max_tries``.
        max_time: The seconds after which an update starts no new try.
        runs: The newest runs an update uses, read and scored together.
        min_runs: The fewest runs an update starts with.
        held_out_share: The share of the runs' sessions that only the score check replays.
        agent_cli: The coding agent AutoHelix runs, one of ``AGENT_CLIS``.
        agent_model: The model the agent runs on, as its CLI names it, such as a Bedrock model id for
            Claude Code on Bedrock.
        reviewer_question: The reviewer agent's own yes or no question, in place of the default
            question and its rubric, or ``None``.
        reviewer_cli: The coding agent the reviewer runs, one of ``REVIEWER_CLIS``, or ``None`` for
            ``agent_cli``.
        reviewer_model: The reviewer agent's model, or ``None`` for ``agent_model``.
        labeler: The labeler the agent copies into a gate with ``label: llm`` that the gates file had no
            labeler for, which an update tests with one call before it starts, or ``None`` for none, so
            that the agent writes no such gate.
        horizon_runs: The runs a gate's savings are counted over (see ``optimize.score``).
        assumed_answer_rate: The answer rate of an option with no rate of its own, or ``None`` for the
            mean of the live gates' measured rates, or 0.5 when there are none.
        expected_compiles: The compiles a gate with no history is expected to need.
        live_change_margin: The share by which a try that touches a live gate must beat the current file.
        min_gain_se: The standard errors a try's gain over the last kept try must exceed.
        bootstrap_samples: The resamples of the score's paired bootstrap.
        min_live_runs: The runs a live version needs before ``stats.json`` calls it judgeable.
    """

    auto: bool = True
    trigger: OptimizeTrigger = field(default_factory=OptimizeTrigger)
    auto_approve: bool = False
    review_fixed_text: bool = False
    allow_unreviewed_fixed_text: bool = False
    max_tries: int = 5
    max_dollars: float = 20.0
    max_time: float = 2 * 3600.0
    runs: int = 100
    min_runs: int = 30
    held_out_share: float = 0.3
    agent_cli: str = "claude-code"
    agent_model: str = DEFAULT_AGENT_MODEL
    reviewer_question: str | None = None
    reviewer_cli: str | None = None
    reviewer_model: str | None = None
    labeler: Labeler | None = field(default_factory=lambda: _default_labeler())

    @property
    def review_cli(self) -> str:
        """The coding agent the reviewer runs, ``reviewer_cli`` or else ``agent_cli``."""
        return self.reviewer_cli or self.agent_cli

    @property
    def review_model(self) -> str:
        """The reviewer agent's model, ``reviewer_model`` or else ``agent_model``."""
        return self.reviewer_model or self.agent_model

    horizon_runs: int = 200
    assumed_answer_rate: float | None = None
    expected_compiles: float = 2.0
    live_change_margin: float = 0.1
    min_gain_se: float = 1.0
    bootstrap_samples: int = 1000
    min_live_runs: int = 50


@dataclass(frozen=True)
class Config:
    """A JIT folder's settings.

    Args:
        gates: The gates file, relative to the JIT folder.
        decision_points: The decision points file, relative to the JIT folder.
        recipe: The recipe, relative to the JIT folder.
        backend: The backend file, relative to the JIT folder, which may also be outside it, since it
            names hosts.
        runner: How ``jit run`` runs.
        live: How live versions answer.
        optimize: When ``jit optimize`` runs, and how its proposals are approved.
        allowed_fixed_values: Values that a gate's fixed message or call input may hold even though the
            user messages or tool results of a recorded run hold them too, such as the support line's
            phone number, which every user may see (see ``gates.revise.run_data``).
    """

    gates: str = "gates.yaml"
    decision_points: str = "decision_points.yaml"
    recipe: str = "recipe.yaml"
    backend: str = "backend.yaml"
    runner: RunnerSettings = field(default_factory=RunnerSettings)
    live: LiveSettings = field(default_factory=LiveSettings)
    optimize: OptimizeSettings = field(default_factory=OptimizeSettings)
    allowed_fixed_values: tuple[str, ...] = ()


def load_config(folder: Path) -> Config:
    """Read a JIT folder's ``config.yaml``, or return the defaults when the folder has none.

    Args:
        folder: The JIT folder.

    Returns:
        The settings.

    Raises:
        ConfigError: The file can't be read, or a setting is unknown, of the wrong kind, or out of
            range, or ``auto_approve`` is on without the reviewer agent and without
            ``allow_unreviewed_fixed_text``.
    """
    path = folder / CONFIG_FILE
    if not path.exists():
        return Config()
    try:
        data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"{path}: can't be read ({error})") from error
    return parse_config({} if data is None else data, str(path))


def parse_config(data: object, where: str = CONFIG_FILE) -> Config:
    """Return the settings a parsed ``config.yaml`` gives, with the defaults for those it leaves out.

    Args:
        data: The file's content, as YAML parses it.
        where: The file's name, for error messages.

    Returns:
        The settings.

    Raises:
        ConfigError: A setting is unknown, of the wrong kind, or out of range, or ``auto_approve`` is
            on without the reviewer agent and without ``allow_unreviewed_fixed_text``.
    """
    keys = {"gates", "decision_points", "recipe", "backend", "runner", "live", "optimize", "allowed_fixed_values"}
    top = _mapping(data, where, keys)
    found: dict[str, object] = {}
    for key in ("gates", "decision_points", "recipe", "backend"):
        if key in top:
            found[key] = _file_name(top[key], f"{where}: {key}", may_leave=key == "backend")
    if "runner" in top:
        runner = _mapping(top["runner"], f"{where}: runner", {"interval"})
        found["runner"] = RunnerSettings(
            **({"interval": _duration(runner["interval"], f"{where}: runner.interval")} if "interval" in runner else {})
        )
    if "live" in top:
        found["live"] = parse_live(top["live"], f"{where}: live")
    if "optimize" in top:
        found["optimize"] = _optimize(top["optimize"], f"{where}: optimize")
    if "allowed_fixed_values" in top:
        found["allowed_fixed_values"] = _strings(top["allowed_fixed_values"], f"{where}: allowed_fixed_values")
    config = Config(**found)  # pyright: ignore[reportArgumentType]
    approving = config.optimize
    if approving.auto_approve and not approving.review_fixed_text and not approving.allow_unreviewed_fixed_text:
        raise ConfigError(
            f"{where}: optimize.auto_approve needs optimize.review_fixed_text, since no person reads the fixed "
            "text the agent's users get. Set optimize.allow_unreviewed_fixed_text to run without it, for a "
            "simulated user"
        )
    return config


LIVE_KEYS = (
    "threshold",
    "audit_rate",
    "audit_seed",
    "explore_rate",
    "explore_seed",
    "shadow_start",
    "measure_sessions",
)
"""The live settings, which ``config.yaml``'s ``live`` section and each decision point's entry may set."""


def parse_live(data: object, where: str, base: LiveSettings | None = None) -> LiveSettings:
    """Return the live settings a section gives, with those of ``base`` for the settings it leaves out.

    Args:
        data: The section, as YAML parses it.
        where: The section's place, for error messages.
        base: The settings it changes, or ``None`` for the defaults.

    Returns:
        The settings.

    Raises:
        ConfigError: The section isn't a mapping, or a setting is unknown, of the wrong kind, or out
            of range.
    """
    return replace(base or LiveSettings(), **_live_changes(data, where))


def _live_changes(data: object, where: str) -> dict[str, object]:
    """Return the live settings a section sets, each checked."""
    section = _mapping(data, where, set(LIVE_KEYS))
    found: dict[str, object] = {}
    if "threshold" in section:
        found["threshold"] = _threshold(section["threshold"], f"{where}.threshold")
    for key in ("audit_rate", "explore_rate"):
        if key in section:
            found[key] = _share(section[key], f"{where}.{key}")
    for key in ("audit_seed", "explore_seed"):
        if key in section:
            found[key] = None if section[key] is None else _integer(section[key], f"{where}.{key}", minimum=0)
    if "shadow_start" in section:
        value = section["shadow_start"]
        if value != AUTO and not isinstance(value, bool):
            raise ConfigError(f"{where}.shadow_start must be true, false, or {AUTO}, got {value!r}")
        found["shadow_start"] = value
    if "measure_sessions" in section:
        found["measure_sessions"] = _integer(section["measure_sessions"], f"{where}.measure_sessions", minimum=1)
    return found


_OPTIMIZE_INTEGERS = {
    "max_tries": 1,
    "runs": 2,
    "min_runs": 2,
    "horizon_runs": 1,
    "bootstrap_samples": 10,
    "min_live_runs": 1,
}
"""The optimize settings that are whole numbers, with the least each may be."""

_OPTIMIZE_NUMBERS = {"max_dollars": 0.0, "expected_compiles": 1.0, "live_change_margin": 0.0, "min_gain_se": 0.0}
"""The optimize settings that are numbers, with the least each may be."""


def _optimize(data: object, where: str) -> OptimizeSettings:
    """Return the optimize settings an ``optimize`` section gives."""
    keys = {
        "auto",
        "trigger",
        "auto_approve",
        "review_fixed_text",
        "allow_unreviewed_fixed_text",
        "max_time",
        "held_out_share",
        "agent_cli",
        "agent_model",
        "reviewer_question",
        "reviewer_cli",
        "reviewer_model",
        "labeler",
        "assumed_answer_rate",
        *_OPTIMIZE_INTEGERS,
        *_OPTIMIZE_NUMBERS,
    }
    section = _mapping(data, where, keys)
    found: dict[str, object] = {}
    if "trigger" in section:
        trigger = _mapping(section["trigger"], f"{where}.trigger", {"new_runs", "every"})
        settings: dict[str, object] = {}
        if "new_runs" in trigger:
            settings["new_runs"] = _integer(trigger["new_runs"], f"{where}.trigger.new_runs", minimum=1)
        if "every" in trigger:
            settings["every"] = _duration(trigger["every"], f"{where}.trigger.every")
        found["trigger"] = OptimizeTrigger(**settings)  # pyright: ignore[reportArgumentType]
    for key in ("auto", "auto_approve", "review_fixed_text", "allow_unreviewed_fixed_text"):
        if key in section:
            found[key] = _boolean(section[key], f"{where}.{key}")
    for key, least in _OPTIMIZE_INTEGERS.items():
        if key in section:
            found[key] = _integer(section[key], f"{where}.{key}", minimum=least)
    for key, least in _OPTIMIZE_NUMBERS.items():
        if key in section:
            found[key] = _number(section[key], f"{where}.{key}", minimum=least)
    if "max_time" in section:
        found["max_time"] = _duration(section["max_time"], f"{where}.max_time")
    for key in ("held_out_share", "assumed_answer_rate"):
        if key in section and (key != "assumed_answer_rate" or section[key] is not None):
            found[key] = _inner_share(section[key], f"{where}.{key}")
    for key in ("agent_cli", "agent_model", "reviewer_question", "reviewer_cli", "reviewer_model"):
        if key in section and (key in ("agent_cli", "agent_model") or section[key] is not None):
            found[key] = _text(section[key], f"{where}.{key}")
    if "labeler" in section:
        from .gates.file import labeler_setting  # gates.file reads this module's settings

        found["labeler"] = (
            None if section["labeler"] is None else labeler_setting(section["labeler"], f"{where}.labeler")
        )
    settings = OptimizeSettings(**found)  # pyright: ignore[reportArgumentType]
    if settings.min_runs > settings.runs:
        raise ConfigError(f"{where}.min_runs ({settings.min_runs}) must be at most runs ({settings.runs})")
    _check_agents(settings, where)
    return settings


def _default_labeler() -> Labeler:
    """Return the default ``optimize.labeler``, Claude Haiku 4.5 on Bedrock, at its price."""
    from .gates.file import Labeler, Price  # gates.file reads this module's settings

    return Labeler("us.anthropic.claude-haiku-4-5-20251001-v1:0", Price(1.0, 5.0, 0.1, 1.25))


def _check_agents(settings: OptimizeSettings, where: str) -> None:
    """Refuse agent settings that leave unclear which coding agent runs, or on which model."""
    if settings.agent_cli not in AGENT_CLIS:
        raise ConfigError(f"{where}.agent_cli must be one of {', '.join(AGENT_CLIS)}, got {settings.agent_cli!r}")
    if settings.agent_cli != "claude-code" and settings.agent_model == DEFAULT_AGENT_MODEL:
        raise ConfigError(
            f"{where}.agent_model is Claude Code's default model on Bedrock, so with agent_cli {settings.agent_cli} "
            f"it needs a model that {settings.agent_cli} runs on, as {settings.agent_cli} names it"
        )
    if not settings.review_fixed_text:
        if settings.reviewer_question or settings.reviewer_cli or settings.reviewer_model:
            raise ConfigError(
                f"{where}: reviewer_question, reviewer_cli, and reviewer_model take effect only with review_fixed_text"
            )
        return
    if settings.reviewer_cli is not None and settings.reviewer_cli not in REVIEWER_CLIS:
        raise ConfigError(
            f"{where}.reviewer_cli must be one of {', '.join(REVIEWER_CLIS)}, got {settings.reviewer_cli!r}, "
            "since a reviewer runs read-only, which OpenCode can't"
        )
    if settings.review_cli not in REVIEWER_CLIS:
        raise ConfigError(
            f"{where}: review_fixed_text with agent_cli {settings.agent_cli} needs reviewer_cli, one of "
            f"{', '.join(REVIEWER_CLIS)}, since a reviewer runs read-only, which OpenCode can't"
        )
    if settings.review_cli != settings.agent_cli and settings.reviewer_model is None:
        raise ConfigError(
            f"{where}: reviewer_cli {settings.review_cli} needs reviewer_model, since agent_model is a model of "
            f"{settings.agent_cli}"
        )


def _mapping(value: object, where: str, allowed: set[str]) -> Mapping[str, object]:
    """Return a section as a mapping, refusing one that isn't, or that has a key outside ``allowed``."""
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping, got {value!r}")
    section = cast("dict[str, object]", value)
    unknown = sorted(str(key) for key in section if key not in allowed)
    if unknown:
        raise ConfigError(
            f"{where} has settings it doesn't know: {', '.join(unknown)} (known: {', '.join(sorted(allowed))})"
        )
    return section


def _file_name(value: object, where: str, may_leave: bool) -> str:
    """Return a file's name, refusing one under ``state/``, and, unless ``may_leave``, one outside the folder."""
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where} must be a file name, got {value!r}")
    path = Path(value)
    if not may_leave and (path.is_absolute() or ".." in path.parts):
        raise ConfigError(f"{where} must be a file inside the JIT folder, got {value!r}")
    if not path.is_absolute() and path.parts and path.parts[0] == STATE:
        raise ConfigError(f"{where} can't be under state/, which only JIT writes, got {value!r}")
    return value


def _strings(value: object, where: str) -> tuple[str, ...]:
    """Return a list of strings as a tuple, refusing anything else, such as a number left unquoted."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in cast("list[object]", value)):
        raise ConfigError(f"{where} must be a list of strings, got {value!r}")
    return tuple(cast("list[str]", value))


def _boolean(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} must be true or false, got {value!r}")
    return value


def _integer(value: object, where: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{where} must be a whole number of at least {minimum}, got {value!r}")
    return value


def _share(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise ConfigError(f"{where} must be a number from 0 to 1, got {value!r}")
    return float(value)


def _inner_share(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < 1:
        raise ConfigError(f"{where} must be a number above 0 and below 1, got {value!r}")
    return float(value)


def _number(value: object, where: str, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or value < minimum:
        raise ConfigError(f"{where} must be a number of at least {minimum:g}, got {value!r}")
    return float(value)


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be text, got {value!r}")
    return value


def _threshold(value: object, where: str) -> float | str:
    if value == MODEL_THRESHOLD:
        return MODEL_THRESHOLD
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < 1:
        raise ConfigError(f"{where} must be {MODEL_THRESHOLD!r} or a number above 0 and below 1, got {value!r}")
    return float(value)


def _duration(value: object, where: str) -> float:
    """Return a duration in seconds, given as a number of seconds or as text, such as ``30s``, ``10m``, or ``6h``."""
    if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        return float(value)
    match = _DURATION.match(value) if isinstance(value, str) else None
    seconds = float(match.group(1)) * _SECONDS[match.group(2)] if match else 0.0
    if seconds <= 0:
        raise ConfigError(
            f"{where} must be a positive duration, such as 90, 30s, 10m, 6h, or 1d, got {cast('Any', value)!r}"
        )
    return seconds
