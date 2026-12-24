"""The recipe a decision point compiles with, the job folder HMF runs for a compile, and the trainers that run it.

A compile starts when the compile planner says one is due, and follows the recipe, which names the
base decision model and the prompt settings it was trained with, the planner's rules, the weight of
the KL term, the gate and the acceptance check, and HMF's training settings. Every decision point
shares one recipe, whose settings a decision point's entry in a decision points file may change for
it (see ``ai_functions.experimental.jit.decision_points``), and that entry is also the only place that sets
how the decision point's live version answers. A ``CompileRequest`` names the decision point, its
question, the new version, the planner's plan, and the recipe. ``write_job`` turns a request into a
job folder with the decision point's labels in HMF's format, the HMF configs to tokenize and train
them, and ``commands.sh``, which trains, calibrates, and evaluates the new adapter and leaves in the
folder the reports that the acceptance check reads.

A trainer runs job folders. ``ManualTrainer`` writes them and waits for a person to run them and copy
the reports back. Trainers that run jobs themselves, ``LocalTrainer`` on this machine and
``SSHTrainer`` on a GPU machine over SSH, change only who runs the folder.
"""

from __future__ import annotations

import enum
import hashlib
import json
import logging
import math
import re
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml

from . import export
from .acceptance import (
    ADAPTER_ROWS_FILE,
    CALIBRATION_FILE,
    GATE_FLOOR_KEY,
    LIVE_REPORT_FILE,
    LIVE_ROWS_FILE,
    MEASURES,
    AcceptanceRules,
    job_report_paths,
    live_report_paths,
)
from .hub import HMF, STRANDS_V1, STRANDS_V2, HubModel, is_repo_id
from .hub import resolve as resolve_hub
from .labels import LABEL_POLICIES
from .planner import CompilePlan, CompileRules
from .questions import DecisionQuestion
from .registry import SHELL_SAFE, Registry, Version

GATE_FLOOR_FILE = "gate_floor.py"
"""The script, in a job folder, that raises a fitted threshold below ``acceptance.min_threshold`` to that value."""

RECIPE_SECTIONS = ("base_model", "compile", "kl_weight", "acceptance", "train")
"""The sections a recipe must have."""

OPTIONAL_SECTIONS = ("recompile", "cost", "quality")
"""The sections a recipe may have."""

RECOMPILE_MODES = ("full", "warm")
"""How a recompile that continues the live adapter trains, on every label (``full``) or on the new ones (``warm``)."""

PROMPT_FORMATS = ("strands", "strands_chat", "question_first", "read_twice")
"""The prompt formats of HMF's decision models."""

OPTION_LABELS = ("numbers", "letters")
"""How HMF's decision prompts label options."""

JOB_FILE = "job.json"
"""The name of the file that describes a job, in its folder."""

JOB_DEVICES_VARIABLE = "HMF_JOB_DEVICES"
"""The environment variable that names a job's GPUs when its trainer picks them as the job starts,
in place of the devices that the job's request gave."""

PREPARED_MARK = ".prepared"
"""The file that marks a Hub base model's folder as complete, on the machine that trains."""

MAX_FOLDER_NAME = 200
"""The longest name of a Hub base model's folder, below the 255 characters that most file systems allow,
which leaves room for the lock file named after the folder (its name with ``.lock`` added)."""

GATE_RULES = ("accuracy", "accuracy_lower_bound", "marginal_accuracy")
"""HMF's gate rules that fit the threshold to a target accuracy, the kind of gate that the acceptance check reads."""

JOB_SETTINGS = (
    "model_name_or_path",
    "stage",
    "dataset_dir",
    "dataset",
    "tokenized_path",
    "do_train",
    "gradient_accumulation_steps",
    "output_dir",
    "overwrite_output_dir",
    "report_to",
    "decision_prompt_format",
    "decision_option_labels",
    "decision_force_bos",
    "cutoff_len",
    "adapter_name_or_path",
    "decision_label_folder",
    "decision_teacher_model",
    "decision_teacher_adapter",
    "decision_teacher_kl_weight",
)
"""HMF settings that each job sets itself, from its folder and the rest of the recipe, so that the
tokenizing and training configs always agree, which is why a recipe's ``train`` section cannot set
them."""

logger = logging.getLogger(__name__)

_DEVICES = re.compile(r"\d+(,\d+)*")
"""The form of a job's devices, GPU numbers separated by commas, such as ``0,1``."""


class RecipeError(ValueError):
    """A recipe lacks a section or a setting, or has one that is not valid."""


@dataclass(frozen=True)
class BaseModelSettings:
    """The base decision model that every adapter is trained on, with the prompt settings it was trained with.

    Exactly one of ``path`` and ``hub`` names the model. Its prompt settings are read from its own
    ``decision_prompt.json`` on the machine that trains, when a job runs. The recipe may list them
    too, and the job then stops if the model's differ.

    Args:
        path: An HMF decision model's folder on the machine that trains, or ``None``.
        prompt_format: How its prompts are laid out, one of ``PROMPT_FORMATS``, or ``None`` for the
            model's own.
        option_labels: How options are labeled in its prompts, one of ``OPTION_LABELS``, or ``None``
            for the model's own.
        force_bos: Whether its prompts start with the BOS token, or ``None`` for the model's own.
        max_len: The longest prompt to train and answer on, in tokens, which long states are
            shortened to fit (see ``ai_functions.experimental.jit.decision.states``). A ``max_len`` longer than the
            model's own trains the version on longer prompts than the base model was trained on. A
            job allows this with a warning, since a version answers within the window it was trained
            with.
        hub: A model on the Hugging Face Hub, as owner/name, which is an HMF decision model or a
            Strands Decider v1 or v2 checkpoint (see ``ai_functions.experimental.jit.decision.hub``), or ``None``.
        revision: The Hub model's branch, tag, or commit, which a first compile resolves to its
            commit, while a recompile keeps the commit of the version it continues.
    """

    path: str | None = None
    prompt_format: str | None = None
    option_labels: str | None = None
    force_bos: bool | None = None
    max_len: int = 4096
    hub: str | None = None
    revision: str = "main"


@dataclass(frozen=True)
class CostSettings:
    """What compute and the LLM cost, so that a report can put dollars on GPU-hours and tokens.

    Each price is optional, and when a price is not set, a report gives the GPU-hours and the tokens alone.

    Args:
        gpu_hour: Dollars per GPU-hour, for training and serving.
        llm_input_per_million: Dollars per million input tokens of the LLM.
        llm_output_per_million: Dollars per million output tokens of the LLM.
        llm_cache_read_per_million: Dollars per million input tokens read from the LLM's cache.
        llm_cache_write_per_million: Dollars per million input tokens written to the LLM's cache.
    """

    gpu_hour: float | None = None
    llm_input_per_million: float | None = None
    llm_output_per_million: float | None = None
    llm_cache_read_per_million: float | None = None
    llm_cache_write_per_million: float | None = None


@dataclass(frozen=True)
class RecompileSettings:
    """How a recompile that continues the live adapter trains.

    Args:
        mode: ``full`` trains on every label for the recipe's ``num_train_epochs``, as a first
            compile does. ``warm`` trains on the labels recorded since the live adapter's compile,
            with ``replay`` times as many earlier training rows, so that the adapter does not forget
            them, for ``epochs``, which costs a fraction of a full compile.
        epochs: The epochs of a ``warm`` recompile.
        replay: The earlier training rows replayed per new one in a ``warm`` recompile.
        replay_seed: The seed that picks the replayed rows.
    """

    mode: str = "full"
    epochs: float = 1.0
    replay: float = 1.0
    replay_seed: int = 0


@dataclass(frozen=True)
class QualitySettings:
    """How the quality guard keeps a live version to the LLM's decisions, from the optional ``quality`` section.

    The guard's agreement settings are the ``compile`` section's (``agreement_target``,
    ``agreement_z``, ``min_audits``, ``max_picks_per_session``, and ``window_sessions``), which the
    recompile trigger reads too, so that no two sections set the same thing.

    Args:
        reward_margin: How much lower than the mean reward of the explored sessions' runs the mean
            reward of every other session's runs may be, since the live version went live, before
            the version is stopped.
        max_returns_to_shadow: How many times an option may be sent back to shadow before it stays
            there for good, until its question changes.
        reward_z: The width, in standard errors, of the interval of the difference of the two mean
            rewards, whose upper end must fall below ``-reward_margin`` for the version to be stopped,
            at the default of 2.0 a 95% interval, stricter than the agreement rules' one, since a
            stop waits for a person, while a move undoes itself.
    """

    reward_margin: float = 0.05
    max_returns_to_shadow: int = 3
    reward_z: float = 2.0


@dataclass(frozen=True)
class Recipe:
    """How a decision point compiles.

    Args:
        base_model: The base decision model.
        compile: The compile planner's rules.
        kl_weight: The weight of the KL term that keeps a new adapter close to its starting model,
            whose answers ``hmf preprocess`` computes for every training row, and a weight of 0
            turns off both the KL term and that labeling step.
        gate_rule: How calibration picks the gate's threshold (HMF's ``--gate`` rule).
        acceptance: The acceptance check's rules, whose ``gate_target`` (or ``target`` when it is
            null) is also the gate's target.
        train: HMF's training settings, which go into ``train.yaml`` as they are, except
            ``global_batch_size`` and ``per_device_train_batch_size`` (see ``batch_split``).
        text: The recipe as written, which each job folder keeps a copy of.
        recompile: How a recompile that continues the live adapter trains, from the optional
            ``recompile`` section.
        cost: What compute and the LLM cost, from the optional ``cost`` section, for reports.
        quality: How the quality guard judges a live version, from the optional ``quality`` section.
    """

    base_model: BaseModelSettings
    compile: CompileRules
    kl_weight: float
    gate_rule: str
    acceptance: AcceptanceRules
    train: dict[str, Any]
    text: str
    recompile: RecompileSettings = field(default_factory=RecompileSettings)
    cost: CostSettings = field(default_factory=CostSettings)
    quality: QualitySettings = field(default_factory=QualitySettings)

    @classmethod
    def from_mapping(cls, recipe: Mapping[str, Any], text: str | None = None) -> Recipe:
        """Read a recipe from its settings and check it.

        Args:
            recipe: The recipe's sections.
            text: The recipe as written, or ``None`` to write it from ``recipe``.

        Returns:
            The recipe.

        Raises:
            RecipeError: A section or a setting is missing or not valid, which the error names.
        """
        if not isinstance(recipe, Mapping):
            raise RecipeError("a recipe must be a mapping of its sections")
        missing = [section for section in RECIPE_SECTIONS if section not in recipe]
        if missing:
            raise RecipeError(f"the recipe has no {', '.join(missing)} section")
        unknown = sorted(set(recipe) - set(RECIPE_SECTIONS) - set(OPTIONAL_SECTIONS))
        if unknown:
            raise RecipeError(f"the recipe has unknown sections {unknown}")

        base_model = _section(recipe, "base_model", BaseModelSettings)
        if (base_model.path is None) == (base_model.hub is None):
            raise RecipeError(
                "base_model must name the model by exactly one of path (on the machine that trains) and hub"
            )
        if base_model.path is not None and not _is_absolute_path(base_model.path):
            raise RecipeError(
                f"base_model.path must be an absolute path of letters, digits, and ./:@+=,~_-, got {base_model.path!r}"
            )
        if base_model.hub is not None and not is_repo_id(base_model.hub):
            raise RecipeError(f"base_model.hub must name a model on the Hub as owner/name, got {base_model.hub!r}")
        revision = base_model.revision
        if not isinstance(revision, str) or not revision or not SHELL_SAFE.fullmatch(revision):
            raise RecipeError(f"base_model.revision must be a branch, a tag, or a commit, got {revision!r}")
        if base_model.force_bos is not None and not isinstance(base_model.force_bos, bool):
            raise RecipeError(f"base_model.force_bos must be true or false, got {base_model.force_bos!r}")
        if base_model.prompt_format is not None and base_model.prompt_format not in PROMPT_FORMATS:
            raise RecipeError(
                f"base_model.prompt_format must be one of {PROMPT_FORMATS}, got {base_model.prompt_format!r}"
            )
        if base_model.option_labels is not None and base_model.option_labels not in OPTION_LABELS:
            raise RecipeError(
                f"base_model.option_labels must be one of {OPTION_LABELS}, got {base_model.option_labels!r}"
            )
        if not _is_count(base_model.max_len):
            raise RecipeError(f"base_model.max_len must be an integer of at least 1, got {base_model.max_len!r}")

        try:
            rules = CompileRules.from_mapping(_mapping(recipe, "compile"))
        except (TypeError, ValueError) as error:
            raise RecipeError(f"compile has bad settings ({error})") from error
        # The counts of labels, audits, and sessions, and the ratios, are checked here, so that a typo (a
        # quoted number, say) is found when the recipe is read rather than at the first compile decision.
        for name in (
            "first_labels",
            "min_split_labels",
            "growth_before_live",
            "growth_after_rejected",
            "min_audits",
            "cooldown_sessions",
        ):
            count = getattr(rules, name)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise RecipeError(f"compile.{name} must be an integer of at least 0, got {count!r}")
        if not _is_count(rules.max_picks_per_session):
            raise RecipeError(
                f"compile.max_picks_per_session must be an integer of at least 1, got {rules.max_picks_per_session!r}"
            )
        if not _is_count(rules.window_sessions):
            raise RecipeError(
                f"compile.window_sessions must be an integer of at least 1, got {rules.window_sessions!r}"
            )
        if not _is_number(rules.growth_factor_live) or rules.growth_factor_live < 1:
            raise RecipeError(
                f"compile.growth_factor_live must be a number of at least 1, got {rules.growth_factor_live!r}"
            )
        for name in ("utilization_ratio", "agreement_target"):
            ratio = getattr(rules, name)
            if not _is_number(ratio) or not 0 <= ratio <= 1:
                raise RecipeError(f"compile.{name} must be a number in [0, 1], got {ratio!r}")
        if isinstance(rules.split_seed, bool) or not isinstance(rules.split_seed, int):
            raise RecipeError(f"compile.split_seed must be an integer, got {rules.split_seed!r}")
        if not _is_number(rules.max_failed_share) or not 0 <= rules.max_failed_share <= 1:
            raise RecipeError(f"compile.max_failed_share must be a number in [0, 1], got {rules.max_failed_share!r}")
        if not _is_number(rules.agreement_z) or rules.agreement_z < 0:
            raise RecipeError(f"compile.agreement_z must be a number of at least 0, got {rules.agreement_z!r}")
        if rules.label_policy not in LABEL_POLICIES:
            raise RecipeError(f"compile.label_policy must be one of {LABEL_POLICIES}, got {rules.label_policy!r}")

        kl_weight = recipe["kl_weight"]
        if not _is_number(kl_weight) or kl_weight < 0:
            raise RecipeError(f"kl_weight must be a number of at least 0, got {kl_weight!r}")

        acceptance = dict(_mapping(recipe, "acceptance"))
        gate_rule = acceptance.pop("rule", None)
        if gate_rule not in GATE_RULES:
            raise RecipeError(f"acceptance.rule must be one of {GATE_RULES}, got {gate_rule!r}")
        try:
            rules_of_acceptance = AcceptanceRules(**acceptance)
        except TypeError as error:
            raise RecipeError(f"acceptance has bad settings ({error})") from error
        if not _is_number(rules_of_acceptance.target) or not 0 < rules_of_acceptance.target <= 1:
            raise RecipeError(f"acceptance.target must be a number in (0, 1], got {rules_of_acceptance.target!r}")
        min_taken = rules_of_acceptance.min_taken
        if not _is_count(min_taken):
            raise RecipeError(f"acceptance.min_taken must be an integer of at least 1, got {min_taken!r}")
        if not _is_number(rules_of_acceptance.z) or rules_of_acceptance.z <= 0:
            raise RecipeError(f"acceptance.z must be a positive number, got {rules_of_acceptance.z!r}")
        if not _is_number(rules_of_acceptance.min_threshold) or not 0 <= rules_of_acceptance.min_threshold <= 1:
            raise RecipeError(
                f"acceptance.min_threshold must be a number in [0, 1], got {rules_of_acceptance.min_threshold!r}"
            )
        if rules_of_acceptance.measure not in MEASURES:
            raise RecipeError(f"acceptance.measure must be one of {MEASURES}, got {rules_of_acceptance.measure!r}")
        gate_target = rules_of_acceptance.gate_target
        if gate_target is not None and (not _is_number(gate_target) or not 0 < gate_target <= 1):
            raise RecipeError(f"acceptance.gate_target must be a number in (0, 1], or null, got {gate_target!r}")
        if not isinstance(rules_of_acceptance.compare_to_live, bool):
            raise RecipeError(
                f"acceptance.compare_to_live must be true or false, got {rules_of_acceptance.compare_to_live!r}"
            )
        margin = rules_of_acceptance.margin
        if not _is_number(margin) or not 0 <= margin < 1:
            raise RecipeError(f"acceptance.margin must be a number in [0, 1), got {margin!r}")

        train = dict(_mapping(recipe, "train"))
        for key in ("global_batch_size", "per_device_train_batch_size"):
            if not _is_count(train.get(key)):
                raise RecipeError(f"train.{key} must be an integer of at least 1, got {train.get(key)!r}")
        epochs = train.get("num_train_epochs", 1)
        if not _is_number(epochs) or epochs <= 0:
            raise RecipeError(f"train.num_train_epochs must be a positive number, got {epochs!r}")
        reserved = sorted(set(train) & set(JOB_SETTINGS))
        if reserved:
            raise RecipeError(
                f"train cannot set {reserved}, which each job sets from its folder and the rest of the recipe "
                "(the base model and its prompt settings go in base_model, and the KL term in kl_weight)"
            )

        recompile = _section(recipe, "recompile", RecompileSettings) if "recompile" in recipe else RecompileSettings()
        if recompile.mode not in RECOMPILE_MODES:
            raise RecipeError(f"recompile.mode must be one of {RECOMPILE_MODES}, got {recompile.mode!r}")
        if not _is_number(recompile.epochs) or recompile.epochs <= 0:
            raise RecipeError(f"recompile.epochs must be a positive number, got {recompile.epochs!r}")
        if not _is_number(recompile.replay) or recompile.replay < 0:
            raise RecipeError(f"recompile.replay must be a number of at least 0, got {recompile.replay!r}")
        if isinstance(recompile.replay_seed, bool) or not isinstance(recompile.replay_seed, int):
            raise RecipeError(f"recompile.replay_seed must be an integer, got {recompile.replay_seed!r}")
        cost = _section(recipe, "cost", CostSettings) if "cost" in recipe else CostSettings()
        for item in fields(CostSettings):
            price = getattr(cost, item.name)
            if price is not None and (not _is_number(price) or price < 0):
                raise RecipeError(f"cost.{item.name} must be a number of dollars of at least 0, got {price!r}")

        quality = _section(recipe, "quality", QualitySettings) if "quality" in recipe else QualitySettings()
        if not _is_number(quality.reward_margin) or quality.reward_margin < 0:
            raise RecipeError(f"quality.reward_margin must be a number of at least 0, got {quality.reward_margin!r}")
        if not _is_number(quality.reward_z) or quality.reward_z <= 0:
            raise RecipeError(f"quality.reward_z must be a positive number, got {quality.reward_z!r}")
        if not _is_count(quality.max_returns_to_shadow):
            raise RecipeError(
                f"quality.max_returns_to_shadow must be an integer of at least 1, got {quality.max_returns_to_shadow!r}"
            )

        return cls(
            recompile=recompile,
            cost=cost,
            quality=quality,
            base_model=base_model,
            compile=rules,
            kl_weight=float(kl_weight),
            gate_rule=gate_rule,
            acceptance=rules_of_acceptance,
            train=train,
            text=text if text is not None else yaml.safe_dump(dict(recipe), sort_keys=False),
        )

    @classmethod
    def load(cls, path: str | Path) -> Recipe:
        """Read a recipe from its YAML file and check it.

        Args:
            path: The recipe's YAML file.

        Returns:
            The recipe, which keeps the file's text as it is written.

        Raises:
            RecipeError: The file cannot be read, or the recipe is not valid.
        """
        try:
            text = Path(path).read_text(encoding="utf-8")
            recipe = yaml.safe_load(text)
        except (OSError, yaml.YAMLError) as error:
            raise RecipeError(f"{path} cannot be read ({error})") from error
        try:
            return cls.from_mapping(recipe, text)
        except RecipeError as error:
            raise RecipeError(f"{path} is not a valid recipe ({error})") from error

    def as_mapping(self) -> dict[str, Any]:
        """Return the recipe's settings as written.

        Returns:
            The recipe's sections, read again from its ``text``.
        """
        return yaml.safe_load(self.text)


@dataclass(frozen=True)
class BaseModel:
    """The base model a compile starts from, pinned.

    Args:
        reference: How the registry records the model, as the folder of a model named by ``path``
            or as ``<id>@<commit>`` for a model on the Hub.
        kind: What it is, one of ``ai_functions.experimental.jit.decision.hub.KINDS``.
        hub: The model's id on the Hub, or ``None`` for a ``path``.
        commit: The Hub commit, or ``None`` for a ``path``.
        revision: The Hub revision it was pinned from, such as ``main``, or ``None`` for a ``path``.
        pinned_by: How the model was chosen, either by the recipe (its path, or the commit that its
            Hub revision pointed to when the compile was submitted) or by keeping the base of the
            live version that a recompile continues.
        checkpoint_base: For a Strands Decider v1 checkpoint, the base model it is converted from,
            pinned as ``<id>@<commit>``, and ``None`` otherwise.
    """

    reference: str
    kind: str = HMF
    hub: str | None = None
    commit: str | None = None
    revision: str | None = None
    pinned_by: str = "the recipe's path"
    checkpoint_base: str | None = None

    @classmethod
    def from_hub(cls, model: HubModel) -> BaseModel:
        """Return the base model of a Hub model resolved from the recipe's revision.

        Args:
            model: The Hub model, as ``ai_functions.experimental.jit.decision.hub.resolve`` resolved it.

        Returns:
            The base model, pinned to the commit that the revision pointed to.
        """
        return cls(
            reference=model.pinned,
            kind=model.kind,
            hub=model.repo_id,
            commit=model.commit,
            revision=model.revision,
            pinned_by=f"the revision {model.revision}",
            checkpoint_base=model.base,
        )

    def folder(self, models_root: str) -> str:
        """Return the model's folder on the machine that trains, its ``path`` or its download in ``models_root``.

        A Hub model's folder is named after its commit, and a Strands Decider v1 checkpoint's also
        after the base model it is converted from, so that a conversion from another base commit
        never reuses one made from an older one. A name longer than ``MAX_FOLDER_NAME`` (possible
        only with ids near the Hub's limits) keeps its start and ends with a hash of the whole name,
        so that the name, and the lock file named after the folder, fit within the file system's
        limit of 255 characters.

        Args:
            models_root: The folder of the base models from the Hub, on the machine that trains.

        Returns:
            The folder.
        """
        if self.hub is None:
            return self.reference
        name = f"{self.hub.replace('/', '__')}@{self.commit}"
        if self.checkpoint_base is not None:
            name += "+" + self.checkpoint_base.replace("/", "__")
        if len(name) > MAX_FOLDER_NAME:
            digest = hashlib.sha256(name.encode()).hexdigest()[:16]
            name = f"{name[: MAX_FOLDER_NAME - len(digest) - 1]}-{digest}"
        return f"{models_root.rstrip('/')}/{name}"


@dataclass(frozen=True)
class CompileRequest:
    """One compile of a decision point, as the compile planner asked for it.

    Args:
        decision_point: The decision point's name.
        question: Its current question, which the new version is trained on.
        version_id: The new version's id in the decision point's registry.
        plan: The compile planner's plan, with the adapter a recompile continues from.
        recipe: How it compiles.
        data_dir: The data folder that the decision point records its calls in.
        gpus: The GPUs the job trains on.
        devices: The GPUs the job sees (``CUDA_VISIBLE_DEVICES``), or ``None`` for the first
            ``gpus`` of the machine.
        details: More about the compile, written to the job's description as it is.
        base: The base model it starts from, which ``submit_compile`` chooses with ``base_for``, or
            ``None`` for the recipe's ``path``.
        exclude_sessions: The sessions whose calls the job never trains on, such as those with an
            evaluation run.
    """

    decision_point: str
    question: DecisionQuestion
    version_id: str
    plan: CompilePlan
    recipe: Recipe
    data_dir: str | Path
    gpus: int = 1
    devices: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    base: BaseModel | None = None
    exclude_sessions: frozenset[str] = frozenset()

    @property
    def job_name(self) -> str:
        """The name of the job's folder."""
        return f"{self.decision_point}_{self.question.fingerprint}_{self.version_id}"


@dataclass(frozen=True)
class Job:
    """A job folder, written here, and run where ``location`` says.

    Args:
        name: The folder's name.
        folder: The folder on this machine.
        location: Where the folder is when it runs, which every path in its configs and commands
            points into (the same as ``folder`` when it runs on this machine).
        version_id: The version it trains.
    """

    name: str
    folder: Path
    location: str
    version_id: str

    @property
    def adapter(self) -> str:
        """The folder that the job writes its adapter to, on the machine where the job runs."""
        return f"{self.location}/adapter"

    @property
    def commands(self) -> Path:
        """The job's commands, on this machine."""
        return self.folder / "commands.sh"

    def report_paths(self) -> tuple[Path, Path, Path]:
        """Return the calibration file and the held-out evaluations of the adapter and the base, on this machine.

        Returns:
            The calibration file, the adapter's held-out evaluation, and the base model's (see
            ``job_report_paths``).
        """
        return job_report_paths(self.folder)

    def has_reports(self) -> bool:
        """Return whether the reports that the acceptance check needs are in the folder on this machine.

        Returns:
            Whether the calibration file and the adapter's held-out evaluation are both there.
        """
        calibration, heldout, _ = self.report_paths()
        return calibration.exists() and heldout.exists()

    def live_comparison_paths(self) -> tuple[Path, Path, Path] | None:
        """Return the files that compare a recompile with the live version (``live_report_paths``), or ``None``.

        A job that continued from no adapter, as its ``job.json`` says, is a first compile, with no
        version live to compare with.

        Returns:
            The files, or ``None`` for a first compile, or when the job's ``job.json`` cannot be read.
        """
        try:
            described = json.loads((self.folder / JOB_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(described, dict) or not described.get("continue_from"):
            return None
        return live_report_paths(self.folder)

    def base_folder(self) -> str | None:
        """Return the folder of the job's base model where it runs, as its ``job.json`` says, or ``None``.

        Returns:
            The folder, or ``None`` when the job's ``job.json`` cannot be read, or does not name it.
        """
        try:
            described = json.loads((self.folder / JOB_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        base = described.get("base_model") if isinstance(described, dict) else None
        folder = base.get("folder") if isinstance(base, dict) else None
        return folder if isinstance(folder, str) else None

    @classmethod
    def from_folder(cls, folder: str | Path) -> Job:
        """Read a job written earlier from its folder.

        Args:
            folder: The job's folder on this machine.

        Returns:
            The job.

        Raises:
            FileNotFoundError: The folder has no job description.
        """
        folder = Path(folder)
        details = json.loads((folder / JOB_FILE).read_text(encoding="utf-8"))
        return cls(name=folder.name, folder=folder, location=details["location"], version_id=details["version"])


def batch_split(global_batch: int, max_per_device: int, gpus: int) -> tuple[int, int]:
    """Split one optimizer step of ``global_batch`` rows into rows per GPU per pass and accumulation steps.

    Each GPU takes ``global_batch / gpus`` rows per step, in as few passes as its memory allows, that
    is, in passes of the largest number of rows, up to ``max_per_device``, that divides them evenly,
    so that the optimizer step is the same on any number of GPUs.

    Args:
        global_batch: The rows of one optimizer step (the recipe's ``train.global_batch_size``).
        max_per_device: The most rows a GPU takes in one pass (the recipe's
            ``train.per_device_train_batch_size``).
        gpus: The GPUs the job trains on.

    Returns:
        The rows per GPU per pass, and the passes (HMF's accumulation steps) per optimizer step.

    Raises:
        ValueError: A count is not positive, or ``global_batch`` is not a multiple of ``gpus``.
    """
    if min(global_batch, max_per_device, gpus) < 1:
        raise ValueError("the batch sizes and the number of GPUs must be positive")
    if global_batch % gpus:
        raise ValueError(f"global_batch_size {global_batch} is not a multiple of the {gpus} GPUs")
    rows_per_gpu = global_batch // gpus
    per_device = max(n for n in range(1, min(max_per_device, rows_per_gpu) + 1) if rows_per_gpu % n == 0)
    return per_device, rows_per_gpu // per_device


def write_job(
    request: CompileRequest, jobs_dir: str | Path, location_root: str | None = None, models_root: str | None = None
) -> Job:
    """Write the job folder of a compile, which HMF runs to train, calibrate, and evaluate the new adapter.

    Each job folder is written under a temporary name and renamed when it is complete, so that a
    failure leaves no folder behind, and the version can be written again.

    Args:
        request: The compile.
        jobs_dir: The folder on this machine to write the job folder in.
        location_root: Where the job folders are when they run, or ``None`` when they run here, in
            ``jobs_dir``.
        models_root: Where base models from the Hub are kept on the machine that trains, shared by
            every job there, or ``None`` for a ``models`` folder next to the folder that holds the
            job folders.

    Returns:
        The job.

    Raises:
        FileExistsError: The job folder exists already, since a version is trained only once.
        ValueError: The request's GPUs or devices are not valid, the recipe's batch does not divide
            among the GPUs, the job's location or models folder needs quoting in a shell, or the
            recipe names a Hub model and the request has no base pinned for it.
    """
    recipe = request.recipe
    base = request.base or _path_base(recipe)
    name = request.job_name
    folder = Path(jobs_dir) / name
    if folder.exists():
        raise FileExistsError(f"{folder} exists already, since a version is trained only once")
    if not _is_count(request.gpus):
        raise ValueError(f"a job's number of GPUs must be an integer of at least 1, got {request.gpus!r}")
    devices = request.devices or ",".join(str(n) for n in range(request.gpus))
    if not _DEVICES.fullmatch(devices) or len(devices.split(",")) != request.gpus:
        raise ValueError(f"devices must list the job's {request.gpus} GPUs by number, such as 0,1, got {devices!r}")
    root = str(Path(jobs_dir).resolve()) if location_root is None else location_root.rstrip("/")
    location = f"{root}/{name}"
    if not _is_absolute_path(location):
        raise ValueError(
            f"the job's location must be an absolute path of letters, digits, and ./:@+=,~_-, got {location!r}"
        )
    models = models_root.rstrip("/") if models_root is not None else f"{root.rsplit('/', 1)[0] or ''}/models"
    model_folder = base.folder(models)
    if not _is_absolute_path(model_folder):
        raise ValueError(
            f"the base model's folder must be an absolute path of letters, digits, and ./:@+=,~_-, got {model_folder!r}"
        )
    settings = dict(recipe.train)
    per_device, accumulation = batch_split(
        settings.pop("global_batch_size"), settings.pop("per_device_train_batch_size"), request.gpus
    )

    partial = Path(jobs_dir) / f".{name}.partial-{uuid.uuid4().hex[:8]}"
    try:
        _write_job_files(request, partial, location, devices, settings, per_device, accumulation, base, model_folder)
        try:
            partial.rename(folder)
        except OSError as error:
            raise FileExistsError(f"{folder} exists already, since a version is trained only once") from error
    finally:
        if partial.exists():
            shutil.rmtree(partial)
    return Job(name=name, folder=folder, location=location, version_id=request.version_id)


def _write_job_files(
    request: CompileRequest,
    folder: Path,
    location: str,
    devices: str,
    settings: dict[str, Any],
    per_device: int,
    accumulation: int,
    base_model: BaseModel,
    model_folder: str,
) -> export.ExportSummary:
    """Write a job's files into ``folder``, with every path pointing into ``location``."""
    recipe, question, plan = request.recipe, request.question, request.plan
    folder.mkdir(parents=True)
    # A warm recompile trains on the labels after the count that the live adapter's compile reached,
    # and that count only marks the same point now when the labels are counted under the same policy.
    same_policy = plan.continue_from_policy == recipe.compile.label_policy
    wanted = (
        recipe.recompile.mode == "warm" and plan.continue_from is not None and plan.continue_from_labels is not None
    )
    warm = wanted and same_policy
    summary = export.export(
        request.data_dir,
        folder / "data",
        decision_points=[request.decision_point],
        labels=recipe.compile.label_policy,
        seed=recipe.compile.split_seed,
        train_after=plan.continue_from_labels if warm else None,
        replay=recipe.recompile.replay,
        replay_seed=recipe.recompile.replay_seed,
        max_len=recipe.base_model.max_len,
        exclude_sessions=request.exclude_sessions,
    )
    train_name = f"{request.decision_point}_{question.fingerprint}_train"
    warm = warm and summary.new_training_rows.get(train_name, 0) > 0
    if warm:
        settings = {**settings, "num_train_epochs": recipe.recompile.epochs}
    epochs = settings.get("num_train_epochs", 1)
    data_dir = f"{location}/data/{request.decision_point}/{question.fingerprint}"
    base = recipe.base_model
    model = model_folder
    # Both configs get the prompt settings that the recipe lists. When the job runs, prompt_settings.py
    # fills in the others from the model's own decision_prompt.json and checks the listed ones against that file.
    listed = {
        "decision_prompt_format": base.prompt_format,
        "decision_option_labels": base.option_labels,
        "decision_force_bos": base.force_bos,
    }
    prompt = {**{key: value for key, value in listed.items() if value is not None}, "cutoff_len": base.max_len}
    dataset = {
        "model_name_or_path": model,
        "stage": "decision",
        "dataset_dir": f"{location}/data",
        "dataset": f"{request.decision_point}_{question.fingerprint}_train",
        "tokenized_path": f"{location}/tokenized",
    }
    tokenize = {
        **dataset,
        "seed": 0,
        "val_size": 0,
        "preprocessing_num_workers": 4,
        "packing": False,
        "streaming": False,
        # HMF trains each pass on one augmentation, so a fractional last epoch needs one more.
        "decision_num_augmentations": math.ceil(epochs),
        **prompt,
    }
    train = {
        **dataset,
        "do_train": True,
        **settings,
        "per_device_train_batch_size": per_device,
        "gradient_accumulation_steps": accumulation,
        "output_dir": f"{location}/adapter",
        "overwrite_output_dir": False,
        "report_to": "none",
        **prompt,
    }
    if plan.continue_from:
        # HMF continues training the live adapter, with that adapter's own LoRA settings.
        train["adapter_name_or_path"] = plan.continue_from
    if recipe.kl_weight > 0:
        # `hmf preprocess` labels each training row with the starting model's own answer right after
        # tokenizing, and the KL term keeps the new adapter close to those answers.
        tokenize["decision_label_folder"] = train["decision_label_folder"] = "starting-model"
        tokenize["decision_teacher_model"] = model
        if plan.continue_from:
            tokenize["decision_teacher_adapter"] = plan.continue_from
        train["decision_teacher_kl_weight"] = recipe.kl_weight
    gate_target = recipe.acceptance.target if recipe.acceptance.gate_target is None else recipe.acceptance.gate_target
    gate = "'{rule: " + recipe.gate_rule + ", target: " + str(gate_target) + "}'"
    commands = [
        "# Run from HMF's training/ folder, on the machine where this job lives, at " + location,
        # Every step, training and the base model's labeling and evaluations alike, sees only this
        # job's GPUs, for which its batch was set, so that jobs on other GPUs run at the same time.
        # A trainer that picks the GPUs when the job starts says which in HMF_JOB_DEVICES.
        f"export CUDA_VISIBLE_DEVICES=${{{JOB_DEVICES_VARIABLE}:-{devices}}}",
        "set -e  # a failed step stops the job, so that no report describes a broken adapter",
        *_prepare_commands(base_model, model, location),
        f"python {location}/prompt_settings.py   # fills in the base model's prompt settings, "
        "and checks the ones the recipe lists",
        f"hmf preprocess {location}/tokenize.yaml"
        + ("   # tokenizes, then labels each row with the starting model's answer" if recipe.kl_weight > 0 else ""),
        f"hmf train {location}/train.yaml",
        f"hmf decision-eval evaluate {model} --data {data_dir}/heldout.jsonl --split all --limit 0 "
        f"--out {location}/reports/base_heldout.json",
        f"hmf decision-eval calibrate {model} --adapter_name_or_path {location}/adapter "
        f"--data {data_dir}/calibration.jsonl --split all --limit 0 --gate {gate}",
        f"python {location}/{GATE_FLOOR_FILE}   # raises a threshold below acceptance.min_threshold to that minimum",
        f"hmf decision-eval evaluate {model} --adapter_name_or_path {location}/adapter "
        f"--data {data_dir}/heldout.jsonl --split all --limit 0 --out {location}/reports/adapter_heldout.json "
        f"--rows_out {location}/reports/{ADAPTER_ROWS_FILE}",
    ]
    if plan.continue_from:
        # The live version, which the recompile continues from, is evaluated on the same held-out rows
        # at its own gate, so that the acceptance check can compare the two answer by answer. This step
        # runs last, and a failure (the live version's folder removed from the machine, say) leaves the
        # job's own reports standing.
        commands.append(
            f"hmf decision-eval evaluate {model} --adapter_name_or_path {plan.continue_from} "
            f"--data {data_dir}/heldout.jsonl --split all --limit 0 --out {location}/reports/{LIVE_REPORT_FILE} "
            f"--rows_out {location}/reports/{LIVE_ROWS_FILE} "
            "|| echo 'the live version could not be evaluated, so the new one is judged without comparing them'"
        )
    (folder / "tokenize.yaml").write_text(_config(tokenize), encoding="utf-8")
    (folder / "train.yaml").write_text(_config(train), encoding="utf-8")
    (folder / "commands.sh").write_text("\n".join(commands) + "\n", encoding="utf-8")
    (folder / "prompt_settings.py").write_text(_prompt_settings_script(base, model, location), encoding="utf-8")
    (folder / GATE_FLOOR_FILE).write_text(
        _gate_floor_script(f"{location}/adapter/{CALIBRATION_FILE}", recipe.acceptance.min_threshold), encoding="utf-8"
    )
    if base_model.hub is not None:
        (folder / "prepare.sh").write_text(_prepare_script(base_model, model), encoding="utf-8")
    (folder / "recipe.yaml").write_text(recipe.text, encoding="utf-8")
    description = {
        "decision_point": request.decision_point,
        "fingerprint": question.fingerprint,
        "version": request.version_id,
        "question": question.text,
        "options": list(question.names),
        "created_at": datetime.now(UTC).isoformat(),
        "location": location,
        "base_model": {
            "reference": base_model.reference,
            "kind": base_model.kind,
            "hub": base_model.hub,
            "commit": base_model.commit,
            "revision": base_model.revision,
            "pinned_by": base_model.pinned_by,
            "checkpoint_base": base_model.checkpoint_base,
            "folder": model,
        },
        "trigger": plan.trigger,
        "reason": plan.reason,
        "labels": plan.labels,
        "rows": plan.split_labels,
        "continue_from": plan.continue_from,
        "recipe": recipe.as_mapping(),
        "gpus": request.gpus,
        "devices": devices,
        "files": summary.rows,
        "shortened_rows": summary.shortened_rows,
        "recompile": {
            "mode": "warm",
            "epochs": recipe.recompile.epochs,
            "new_training_rows": summary.new_training_rows[train_name],
            "replayed_rows": summary.replayed_rows.get(train_name, 0),
        }
        if warm
        else {"mode": "full", **({"why": _why_full(plan, recipe)} if wanted else {})},
        **request.details,
    }
    (folder / JOB_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    return summary


def _why_full(plan: CompilePlan, recipe: Recipe) -> str:
    """Return why a recompile that the recipe asked to be warm trains in full."""
    if plan.continue_from_policy is None:
        return "the label policy that the live adapter's labels were counted under is not known"
    if plan.continue_from_policy != recipe.compile.label_policy:
        return (
            f"the live adapter's labels were counted under the label policy {plan.continue_from_policy!r}, "
            f"not {recipe.compile.label_policy!r}"
        )
    return "no training row is newer than the live adapter's compile"


def _prepare_commands(base: BaseModel, folder: str, location: str) -> list[str]:
    """Return the commands that make a Hub base model ready in its folder once, under a lock where ``flock`` exists.

    Jobs of one run start at once and may share a base model, so the lock lets one of them prepare
    it while the others wait and then find it ready.
    """
    if base.hub is None:
        return []
    models = folder.rsplit("/", 1)[0]
    return [
        f"mkdir -p {models}",
        f"if command -v flock >/dev/null; then flock {folder}.lock bash {location}/prepare.sh; "
        f"else bash {location}/prepare.sh; fi   # downloads, or converts, the base model once",
    ]


def _prepare_script(base: BaseModel, folder: str) -> str:
    """Return a script that downloads a Hub base model into ``folder``, converting a Strands Decider checkpoint.

    A script downloads the model at its pinned commit, and does nothing when the model is ready
    already (its folder has the ``.prepared`` mark). Otherwise, it makes the model in a temporary
    folder of its own, which it removes on exit, even after a failure. It then marks the model
    complete and moves it into place with one rename, which fails rather than nesting the model when
    the folder already exists. The folder therefore only ever appears complete, so jobs that prepare
    the same model at once without ``flock`` cannot mix their files. The first job to finish wins,
    and nothing that another job may be using is deleted. A folder without the mark was left by
    something else, and stops the job. A v1 conversion also downloads the base model that the
    checkpoint was trained on, at the commit that ``ai_functions.experimental.jit.decision.hub.resolve`` checked when
    the job was written.
    """
    models = folder.rsplit("/", 1)[0]
    if base.kind == STRANDS_V1:
        make = (
            f"python scripts/strands_to_hmf_decision.py --checkpoint {base.hub} --revision {base.commit} "
            '--output_dir "$WORK/model" --merge'
        )
        if base.checkpoint_base is not None:
            # Download the base that the checkpoint was trained on, at the commit that was checked
            # when the job was written, into the Hub's cache, so that the conversion does not follow
            # a moved branch.
            name, _, commit = base.checkpoint_base.partition("@")
            download = (
                "from huggingface_hub import snapshot_download; "
                f"print(snapshot_download({json.dumps(name)}, revision={json.dumps(commit)}))"
            )
            make = f"BASE=$(python -c '{download}')\n{make} --base_model \"$BASE\""
    elif base.kind == STRANDS_V2:
        make = (
            f"python scripts/strands_v2_to_hmf_decision.py --checkpoint {base.hub} --revision {base.commit} "
            '--output_dir "$WORK/model"'
        )
    else:
        program = (
            "import sys; from huggingface_hub import snapshot_download; "
            f"snapshot_download({json.dumps(base.hub)}, revision={json.dumps(base.commit)}, local_dir=sys.argv[1])"
        )
        make = f"python -c '{program}' \"$WORK/model\""
    finish = f"""import os, sys
work, folder = sys.argv[1:]
mark = os.path.join(folder, {json.dumps(PREPARED_MARK)})
try:
    os.rename(work, folder)  # one step, which fails rather than nesting work inside an existing folder
except OSError:
    if not os.path.exists(mark):
        sys.exit(folder + " exists, but is not a prepared model, so remove it and run the job again")
"""
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            f"# Makes {base.reference} ({base.kind}) ready in {folder}, once, from HMF's training/ folder.",
            "set -e",
            f"if [ -f {folder}/{PREPARED_MARK} ]; then exit 0; fi",
            f"mkdir -p {models}",
            f"WORK=$(mktemp -d {models}/.preparing.XXXXXX)",
            "trap 'rm -rf \"$WORK\"' EXIT",
            make,
            f'touch "$WORK/model/{PREPARED_MARK}"',
            "# Moves the model into place, unless another job finished first.",
            f"python -c '{finish}' \"$WORK/model\" {folder}",
            "",
        ]
    )


def _prompt_settings_script(base: BaseModelSettings, model: str, location: str) -> str:
    """Return a script that fills in a job's prompt settings from its base model's ``decision_prompt.json``.

    Prompt settings that the recipe lists must equal the model's, a recipe's ``max_len`` larger than
    the model's is allowed with a warning, and settings that the recipe leaves out are taken from
    the model (with HMF's defaults for a model that does not say). They are written into the job's
    tokenizing and training configs, replacing any written before, so that a job can be run again.
    """
    listed = {"prompt_format": base.prompt_format, "option_labels": base.option_labels, "force_bos": base.force_bos}
    return f'''"""Fills in this job's prompt settings from its base model's decision_prompt.json, and checks them."""

import json
import sys

MODEL_SETTINGS = {json.dumps(model + "/decision_prompt.json")}
CONFIGS = [{json.dumps(location + "/tokenize.yaml")}, {json.dumps(location + "/train.yaml")}]
LISTED = {listed!r}
MAX_LEN = {base.max_len!r}
KEYS = {{
    "prompt_format": "decision_prompt_format",
    "option_labels": "decision_option_labels",
    "force_bos": "decision_force_bos",
}}
DEFAULTS = {{"option_labels": "numbers", "force_bos": False}}

try:
    with open(MODEL_SETTINGS, encoding="utf-8") as file:
        found = json.load(file)
except (OSError, ValueError) as error:
    sys.exit(f"cannot read the base model's prompt settings in {{MODEL_SETTINGS}} ({{error}})")
differs = {{
    name: (found[name], value)
    for name, value in LISTED.items()
    if value is not None and name in found and found[name] != value
}}
if differs:
    sys.exit(f"{{MODEL_SETTINGS}} differs from the recipe (model, recipe): {{differs}}")
if isinstance(found.get("max_len"), int) and MAX_LEN > found["max_len"]:
    # The version is trained, and then served, at the recipe's window, longer than the one the base
    # model was trained at.
    print(
        f"warning: the recipe's max_len {{MAX_LEN}} is larger than the model's {{found['max_len']}}, so the version "
        "trains on longer prompts than the base model was trained on",
        file=sys.stderr,
    )
settings = {{}}
for name, key in KEYS.items():
    value = LISTED[name] if LISTED[name] is not None else found.get(name, DEFAULTS.get(name))
    if value is None:
        sys.exit(f"{{MODEL_SETTINGS}} has no {{name}}, and the recipe does not list it")
    settings[key] = value
for path in CONFIGS:
    with open(path, encoding="utf-8") as file:
        lines = [line for line in file.read().splitlines() if line.split(":", 1)[0] not in settings]
    lines += [f"{{key}}: {{json.dumps(value)}}" for key, value in settings.items()]
    with open(path, "w", encoding="utf-8") as file:
        file.write("\\n".join(lines) + "\\n")
print("prompt settings:", ", ".join(f"{{key}}={{value}}" for key, value in settings.items()))
'''


def _gate_floor_script(calibration: str, floor: float) -> str:
    """Return a script that raises the gate's thresholds below ``floor`` to that floor, in a job's calibration file.

    HMF fits each threshold as low as the gate's target allows, and when every calibration answer
    together meets the target, the lowest is just the confidence of the least sure one, which may
    be below what the acceptance check accepts. Raising such a threshold to the floor, right after
    calibrating, keeps the model's answers when the model is at least that sure and sends the others
    to the LLM. The held-out evaluation that follows, and the server, then apply the raised threshold.
    The fitted threshold is kept in the file, under ``gate_floor``, so that the acceptance check can
    say what it was. The gate's ``fitted`` numbers (the calibration rows the threshold takes, and
    their accuracy) still describe the fitted threshold, since the script has no probabilities to
    count again. A null threshold, or one at or above the floor, is left as it is, and running the
    script again changes nothing.
    """
    return f'''"""Raises this job's gate thresholds below the acceptance check's lowest, {floor}, to that value."""

import json
import os
import sys

CALIBRATION = {json.dumps(calibration)}
FLOOR = {floor!r}
KEY = {json.dumps(GATE_FLOOR_KEY)}

try:
    with open(CALIBRATION, encoding="utf-8") as file:
        calibration = json.load(file)
    thresholds = calibration["gate"]["thresholds"]
except (OSError, ValueError, KeyError, TypeError) as error:
    sys.exit(f"cannot read the gate's thresholds in {{CALIBRATION}} ({{error!r}})")
record = calibration.get(KEY) or {{}}
fitted = dict(record.get("fitted") or {{}})
raised = False
for kind, threshold in thresholds.items():
    if isinstance(threshold, (int, float)) and not isinstance(threshold, bool) and threshold < FLOOR:
        fitted.setdefault(kind, threshold)
        thresholds[kind] = FLOOR
        raised = True
        print(f"gate: the {{kind}} threshold {{threshold:.3f}} is raised to {{FLOOR:.3f}}, the lowest accepted")
if raised:
    calibration[KEY] = {{"floor": FLOOR, "fitted": fitted}}
    with open(CALIBRATION + ".tmp", "w", encoding="utf-8") as file:
        json.dump(calibration, file, indent=2)
    os.replace(CALIBRATION + ".tmp", CALIBRATION)
else:
    print(f"gate: no threshold is below {{FLOOR:.3f}}, so none is raised")
'''


class JobStatus(enum.Enum):
    """Where a job is."""

    WAITING = "waiting"
    """Written, and waiting to be run."""

    RUNNING = "running"
    """Being run."""

    DONE = "done"
    """Finished, with the reports that the acceptance check reads."""

    FAILED = "failed"
    """Stopped without its reports."""


class Trainer(Protocol):
    """A trainer, which runs compiles as jobs and says where each one is."""

    def submit(self, request: CompileRequest) -> Job:
        """Start a compile, and return its job.

        Args:
            request: The compile.

        Returns:
            The compile's job.
        """
        ...

    def status(self, job: Job) -> JobStatus:
        """Return where a job is.

        Args:
            job: The job.

        Returns:
            The job's status.
        """
        ...


class ManualTrainer:
    """A trainer that writes job folders and leaves them for a person to run.

    A person copies a job folder to the machine that trains, runs its ``commands.sh`` from HMF's
    ``training/`` folder, and copies the reports back into the folder here, at which point the job
    is done.

    Args:
        jobs_dir: The folder on this machine to write job folders in.
        location_root: Where the job folders are when they run, or ``None`` when they run here.
    """

    def __init__(self, jobs_dir: str | Path, location_root: str | None = None) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.location_root = location_root

    def submit(self, request: CompileRequest) -> Job:
        """Write the compile's job folder.

        Args:
            request: The compile.

        Returns:
            The compile's job.

        Raises:
            FileExistsError: The job folder exists already (see ``write_job``).
            ValueError: The request or its recipe cannot make a job (see ``write_job``).
        """
        return write_job(request, self.jobs_dir, self.location_root)

    def status(self, job: Job) -> JobStatus:
        """Return ``DONE`` once the reports are back in the folder here, and ``WAITING`` until then.

        Args:
            job: The job.

        Returns:
            The job's status.
        """
        return JobStatus.DONE if job.has_reports() else JobStatus.WAITING

    def instructions(self, job: Job) -> list[str]:
        """Return the commands that run a job, from HMF's ``training/`` folder on the machine that trains.

        Args:
            job: The job.

        Returns:
            The commands, which write the job's output to ``commands.log`` in its folder.
        """
        return [f"bash {job.location}/commands.sh > {job.location}/commands.log 2>&1"]


def submit_compile(registry: Registry, trainer: Trainer, request: CompileRequest) -> tuple[Version, Job]:
    """Start a compile and record its version, in the order that leaves nothing behind when a check fails.

    First, the request is checked against the registry (its decision point, its version id, and the
    split seed its question keeps), and its base model is pinned (see ``base_for``). Then the
    trainer writes or starts the job, and only then is the version added, with the job's adapter and
    its pinned base model. Call this function inside ``Registry.edit`` and save the registry after
    it, so that no other process adds a version in between.

    Args:
        registry: The decision point's registry.
        trainer: The trainer that runs the job.
        request: The compile, whose ``version_id`` must be ``registry.next_version_id()``.

    Returns:
        The new version, which is not accepted yet, and its job.

    Raises:
        ValueError: The request is for another decision point, or for another version id, or a
            recompile's recipe names another base model than the live version's.
        RegistryError: The question's earlier versions split their labels with another seed.
        HubError: A base model on the Hub cannot be resolved.
    """
    if request.decision_point != registry.decision_point:
        raise ValueError(
            f"the request is for the decision point {request.decision_point!r}, not {registry.decision_point!r}"
        )
    if request.version_id != registry.next_version_id():
        raise ValueError(
            f"the request is for version {request.version_id}, but the next version of "
            f"{registry.decision_point!r} is {registry.next_version_id()}"
        )
    seed = request.recipe.compile.split_seed
    registry.check_split_seed(request.question.fingerprint, seed)
    base = request.base or base_for(request.recipe, registry, request.plan)
    request = replace(request, base=base)
    job = trainer.submit(request)
    version = registry.add_version(
        request.question.fingerprint,
        base.reference,
        job.adapter,
        request.recipe.as_mapping(),
        request.plan,
        seed,
        base_kind=base.kind,
        base_revision=base.revision,
        checkpoint_base=base.checkpoint_base,
        base_folder=job.base_folder(),
        job=str(job.folder),
    )
    return version, job


def base_for(recipe: Recipe, registry: Registry, plan: CompilePlan) -> BaseModel:
    """Pin the base model a compile starts from, so that every job of a version, and its recompiles, use the same.

    A recompile that continues the live adapter keeps the base that adapter was trained on, as the
    registry recorded it, with no request to the Hub, so that a Hub revision such as ``main`` that
    has moved since is not followed. When the recipe's revision differs from the one the live
    version was pinned from, a warning names both. Any other compile takes the recipe's model, which
    is its ``path`` or its Hub revision resolved to the commit that the revision points to now.

    Args:
        recipe: The compile's recipe.
        registry: The decision point's registry, which names the live version.
        plan: The compile planner's plan, which says whether the compile continues the live adapter.

    Returns:
        The pinned base model.

    Raises:
        ValueError: A recompile's recipe names another base model than the live version's, which
            the live adapter cannot continue on.
        HubError: The recipe's Hub model cannot be resolved.
    """
    settings = recipe.base_model
    live = registry.active_version()
    if plan.continue_from is not None and live is not None:
        trained_on = live.base_model
        kept = f"the live version {live.id}"
        if settings.hub is not None:
            name, _, commit = trained_on.partition("@")
            if name != settings.hub or not commit:
                raise ValueError(_changed_base(registry, live.id, trained_on, settings.hub))
            if live.base_revision is not None and live.base_revision != settings.revision:
                logger.warning(
                    "the recompile of %r keeps the base %s of the live version %s, pinned from the revision %r, "
                    "and the recipe's revision %r applies once no live version is continued",
                    registry.decision_point,
                    trained_on,
                    live.id,
                    live.base_revision,
                    settings.revision,
                )
            # The kind was recorded when the version was added, so that a recompile needs no Hub, and
            # a record without a kind asks the Hub once.
            kind = live.base_kind or resolve_hub(name, commit).kind
            if kind == STRANDS_V1 and live.checkpoint_base is None:
                # A record written without its checkpoint_base asks the Hub for it.
                checkpoint_base = resolve_hub(name, commit).base
            else:
                checkpoint_base = live.checkpoint_base
            return BaseModel(trained_on, kind, name, commit, live.base_revision, kept, checkpoint_base)
        if trained_on != settings.path:
            raise ValueError(_changed_base(registry, live.id, trained_on, str(settings.path)))
        return BaseModel(reference=trained_on, kind=live.base_kind or HMF, pinned_by=kept)
    if settings.hub is not None:
        return BaseModel.from_hub(resolve_hub(settings.hub, settings.revision))
    return _path_base(recipe)


def _changed_base(registry: Registry, version_id: str, trained_on: str, named: str) -> str:
    return (
        f"the live version {version_id} of {registry.decision_point!r} was trained on {trained_on}, but the recipe "
        f"names {named}, while a recompile continues the live adapter and so needs the same base model"
    )


def _path_base(recipe: Recipe) -> BaseModel:
    """Return the base model of a recipe that names it by ``path``."""
    if recipe.base_model.path is None:
        raise ValueError(
            f"the recipe names {recipe.base_model.hub} on the Hub, which must be pinned to a commit first "
            "(submit_compile does this with base_for)"
        )
    return BaseModel(reference=recipe.base_model.path)


def _section(recipe: Mapping[str, Any], name: str, kind: type) -> Any:
    """Read a recipe's section into its dataclass, with the dataclass's defaults, refusing settings it lacks."""
    settings = _mapping(recipe, name)
    known = {item.name for item in fields(kind)}
    unknown = sorted(set(settings) - known)
    if unknown:
        raise RecipeError(f"{name} has unknown settings {unknown}")
    try:
        return kind(**settings)
    except TypeError as error:
        raise RecipeError(f"{name} has bad settings ({error})") from error


def _mapping(recipe: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = recipe[name]
    if not isinstance(section, Mapping):
        raise RecipeError(f"{name} must be a mapping of settings")
    return section


def _is_absolute_path(value: Any) -> bool:
    """Return whether a path can go into ``commands.sh`` and HMF's configs as it is.

    A path must start with ``/``, since HMF reads ``~`` literally and a relative path would depend
    on the folder a job runs from, and it must need no quoting in a shell.
    """
    return isinstance(value, str) and value.startswith("/") and bool(SHELL_SAFE.fullmatch(value))


def _is_count(value: Any) -> bool:
    """Return whether a setting is a positive whole number (and not ``True``, which Python counts as 1)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _config(settings: dict[str, Any]) -> str:
    """Return an HMF config, one ``key: value`` line per setting, each value in JSON (which YAML reads)."""
    return "".join(f"{key}: {json.dumps(value)}\n" for key, value in settings.items())
