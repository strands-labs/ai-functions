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

from .gates.file import Labeler as Labeler
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_FILE: str
"""The settings file's name, at the top of the JIT folder."""
STATE: str
"""The folder inside the JIT folder that holds JIT's own state, which no setting may name a file in."""
AUTO: str
"""The ``shadow_start`` that starts a gate's new version in shadow and a function's without, as each needs."""
MODEL_THRESHOLD: str
"""The threshold that leaves the choice to the decision model, for HMF's server the one its calibration fitted."""

class ConfigError(ValueError):
    """A JIT folder's ``config.yaml`` can't be read, or one of its settings is wrong."""

@dataclass(frozen=True)
class RunnerSettings:
    """How ``jit run`` runs.

    Args:
        interval: The seconds between its steps.
    """

    interval: float = ...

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

    threshold: float | str = ...
    audit_rate: float = ...
    audit_seed: int | None = ...
    explore_rate: float = ...
    explore_seed: int | None = ...
    shadow_start: bool | str = ...
    measure_sessions: int = ...

@dataclass(frozen=True)
class OptimizeTrigger:
    """When the runner starts ``jit optimize``, which both settings must allow.

    Args:
        new_runs: The runs that must have ended since the last update.
        every: The seconds that must have passed since the last update started.
    """

    new_runs: int = ...
    every: float = ...

AGENT_CLIS: tuple[str, ...]
"""The coding agents AutoHelix runs as its agent: Claude Code, Codex, and OpenCode."""
REVIEWER_CLIS: tuple[str, ...]
"""The coding agents AutoHelix runs as a reviewer, since OpenCode has no read-only mode."""
DEFAULT_AGENT_MODEL: str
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

    auto: bool = ...
    trigger: OptimizeTrigger = field(default_factory=OptimizeTrigger)
    auto_approve: bool = ...
    review_fixed_text: bool = ...
    allow_unreviewed_fixed_text: bool = ...
    max_tries: int = ...
    max_dollars: float = ...
    max_time: float = ...
    runs: int = ...
    min_runs: int = ...
    held_out_share: float = ...
    agent_cli: str = ...
    agent_model: str = ...
    reviewer_question: str | None = ...
    reviewer_cli: str | None = ...
    reviewer_model: str | None = ...
    labeler: Labeler | None = ...
    @property
    def review_cli(self) -> str:
        """The coding agent the reviewer runs, ``reviewer_cli`` or else ``agent_cli``."""
    @property
    def review_model(self) -> str:
        """The reviewer agent's model, ``reviewer_model`` or else ``agent_model``."""
    horizon_runs: int = ...
    assumed_answer_rate: float | None = ...
    expected_compiles: float = ...
    live_change_margin: float = ...
    min_gain_se: float = ...
    bootstrap_samples: int = ...
    min_live_runs: int = ...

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

    gates: str = ...
    decision_points: str = ...
    recipe: str = ...
    backend: str = ...
    runner: RunnerSettings = field(default_factory=RunnerSettings)
    live: LiveSettings = field(default_factory=LiveSettings)
    optimize: OptimizeSettings = field(default_factory=OptimizeSettings)
    allowed_fixed_values: tuple[str, ...] = ...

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

def parse_config(data: object, where: str = ...) -> Config:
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

LIVE_KEYS: tuple[str, ...]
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
