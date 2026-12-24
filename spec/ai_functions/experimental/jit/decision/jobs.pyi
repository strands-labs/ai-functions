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
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .acceptance import AcceptanceRules
from .hub import HMF, HubModel
from .planner import CompilePlan, CompileRules
from .questions import DecisionQuestion
from .registry import Registry, Version

GATE_FLOOR_FILE: str
"""The script, in a job folder, that raises a fitted threshold below ``acceptance.min_threshold`` to that value."""
RECIPE_SECTIONS: tuple[str, ...]
"""The sections a recipe must have."""
OPTIONAL_SECTIONS: tuple[str, ...]
"""The sections a recipe may have."""
RECOMPILE_MODES: tuple[str, ...]
"""How a recompile that continues the live adapter trains, on every label (``full``) or on the new ones (``warm``)."""
PROMPT_FORMATS: tuple[str, ...]
"""The prompt formats of HMF's decision models."""
OPTION_LABELS: tuple[str, ...]
"""How HMF's decision prompts label options."""
JOB_FILE: str
"""The name of the file that describes a job, in its folder."""
JOB_DEVICES_VARIABLE: str
"""The environment variable that names a job's GPUs when its trainer picks them as the job starts,
in place of the devices that the job's request gave."""
PREPARED_MARK: str
"""The file that marks a Hub base model's folder as complete, on the machine that trains."""
MAX_FOLDER_NAME: int
"""The longest name of a Hub base model's folder, below the 255 characters that most file systems allow,
which leaves room for the lock file named after the folder (its name with ``.lock`` added)."""
GATE_RULES: tuple[str, ...]
"""HMF's gate rules that fit the threshold to a target accuracy, the kind of gate that the acceptance check reads."""
JOB_SETTINGS: tuple[str, ...]
"""HMF settings that each job sets itself, from its folder and the rest of the recipe, so that the
tokenizing and training configs always agree, which is why a recipe's ``train`` section cannot set
them."""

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
        ...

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
        ...

    def as_mapping(self) -> dict[str, Any]:
        """Return the recipe's settings as written.

        Returns:
            The recipe's sections, read again from its ``text``.
        """
        ...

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
        ...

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
        ...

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
        ...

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
        ...

    @property
    def commands(self) -> Path:
        """The job's commands, on this machine."""
        ...

    def report_paths(self) -> tuple[Path, Path, Path]:
        """Return the calibration file and the held-out evaluations of the adapter and the base, on this machine.

        Returns:
            The calibration file, the adapter's held-out evaluation, and the base model's (see
            ``job_report_paths``).
        """
        ...

    def has_reports(self) -> bool:
        """Return whether the reports that the acceptance check needs are in the folder on this machine.

        Returns:
            Whether the calibration file and the adapter's held-out evaluation are both there.
        """
        ...

    def live_comparison_paths(self) -> tuple[Path, Path, Path] | None:
        """Return the files that compare a recompile with the live version (``live_report_paths``), or ``None``.

        A job that continued from no adapter, as its ``job.json`` says, is a first compile, with no
        version live to compare with.

        Returns:
            The files, or ``None`` for a first compile, or when the job's ``job.json`` cannot be read.
        """
        ...

    def base_folder(self) -> str | None:
        """Return the folder of the job's base model where it runs, as its ``job.json`` says, or ``None``.

        Returns:
            The folder, or ``None`` when the job's ``job.json`` cannot be read, or does not name it.
        """
        ...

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
        ...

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
    ...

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
    ...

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

    jobs_dir: Path
    location_root: str | None

    def __init__(self, jobs_dir: str | Path, location_root: str | None = None) -> None: ...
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
        ...

    def status(self, job: Job) -> JobStatus:
        """Return ``DONE`` once the reports are back in the folder here, and ``WAITING`` until then.

        Args:
            job: The job.

        Returns:
            The job's status.
        """
        ...

    def instructions(self, job: Job) -> list[str]:
        """Return the commands that run a job, from HMF's ``training/`` folder on the machine that trains.

        Args:
            job: The job.

        Returns:
            The commands, which write the job's output to ``commands.log`` in its folder.
        """
        ...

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
    ...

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
    ...
