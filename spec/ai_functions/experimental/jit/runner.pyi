"""The runner, ``jit run``, which takes a JIT folder's decision points from their labels to live decision models.

One runner works on a JIT folder at a time, holding its ``runner.lock``, beside the process that runs
the agent or the program. Every ``runner.interval`` (a minute by default), it ticks, and a tick:

1. reads ``config.yaml``, the recipe, ``decision_points.yaml``, whose entries' recipe changes it
   checks, and the gates file, which it checks and applies when it isn't the applied one, such as
   after a hand edit (see ``review.check``), compiling every gate but the held ones;
2. adds the decision points of the functions, one per folder of ``state/data/`` that no gate has,
   each with the question of its newest rows (see ``current_fingerprint``), rebuilt from the
   question file beside them, so that the runner never imports the program;
3. runs one round of the loop (``decision.loop.advance``), which follows the training jobs and
   judges the finished ones, serves the newest accepted version of each decision point's current
   question, or, after a rollback restored a question, its newest accepted or retired one, measures
   the live versions, and plans and submits the compiles that are due;
4. writes the caps that each submitted gate learned (see ``gates.caps``);
5. keeps each live version's server running, starting a server again that stopped, as long as it
   hasn't failed ``MAX_SERVE_FAILURES`` times. At its first tick, it reuses a server left running from
   before that serves its decision point's live version, and stops one that serves another;
6. follows a running update of the gates, ``jit optimize``, and starts one when it is due (see
   ``optimize.trigger``), as a child process in a process group of its own, whose output goes to
   ``state/optimize/runner.log``, unless ``optimize.auto`` is false, which leaves updates to ``jit
   optimize`` by hand. Before it starts one, it checks what would refuse it, that AutoHelix
   is installed, that the gates file is the applied one, and that no other update holds the folder,
   and says once why it starts none, checking again at each tick.

A manual backend has no serving manager, so a tick there writes and judges the jobs but serves
nothing, which it says once, and it writes a ``README.md`` in each job's folder with the commands
that train the version and serve it (see ``job_readme``), the last of which is ``jit serve``.

Each action is written to the log, with the GPU-hours of each finished job and their dollars when
the recipe prices a GPU-hour, and printed as one line. A decision point whose step fails is reported,
and the others go on. Sessions with any evaluation run are left out of every compile, measurement,
and caps. Stopping the runner stops the servers of its models folder, unless it keeps them
(``keep_serving``), and it stops a running update first, which then makes no proposal. It sends the
update's group SIGTERM, which the update turns into a cancellation that kills AutoHelix's group, and,
after ``STOP_WAIT`` seconds, SIGKILL to the update's group and to AutoHelix's, the latter only once its
start time or command line shows that the group is still the update's AutoHelix. Starting the runner
again picks up from the registries and the job folders, and starts a stopped update again, since an
update the runner stopped uses up no trigger.

A server's start runs within the tick, which waits for it, up to the backend's ``start_timeout``.
So the quality guard (see ``quality``) runs in a thread of its own, every ``runner.interval``, beside
the ticks, and gives each new live version its options' starting states, moves options between
shadow and answering, and stops a version whose runs' reward falls. A server's start holds no
registry's lock, so the guard never waits on it, and a version whose decision point was stopped
while its server started doesn't go live.
"""

from .config import (
    Config as Config,
    ConfigError as ConfigError,
    RunnerSettings as RunnerSettings,
    STATE as STATE,
    load_config as load_config,
)
from .decision.acceptance import CALIBRATION_FILE as CALIBRATION_FILE
from .decision.jobs import (
    Job as Job,
    ManualTrainer as ManualTrainer,
    Recipe as Recipe,
    RecipeError as RecipeError,
    Trainer as Trainer,
)
from .decision.loop import (
    DecisionPoint as DecisionPoint,
    MAX_JOB_FAILURES as MAX_JOB_FAILURES,
    MAX_SERVE_FAILURES as MAX_SERVE_FAILURES,
    Step as Step,
    advance as advance,
    failed_in_a_row as failed_in_a_row,
)
from .decision.planner import read_rows as read_rows
from .decision.questions import DecisionQuestion as DecisionQuestion, question_for as question_for
from .decision.registry import Registry as Registry
from .decision.report import job_gpu_hours as job_gpu_hours
from .decision.serving import (
    DEFAULT_PORTS as DEFAULT_PORTS,
    ServingError as ServingError,
    ServingManager as ServingManager,
    load_serving as load_serving,
    read_serving as read_serving,
    serve_command as serve_command,
    serving_path as serving_path,
)
from .decision.trainers import load_trainer as load_trainer
from .decision_points import DecisionPoints as DecisionPoints, load_decision_points as load_decision_points
from .gates.caps import (
    CAPS_FILE as CAPS_FILE,
    FireCaps as FireCaps,
    caps_path as caps_path,
    learned_caps as learned_caps,
    shown as shown,
    write_caps as write_caps,
)
from .gates.file import (
    Gate as Gate,
    LEARNED as LEARNED,
    gates_file as gates_file,
    load_gates as load_gates,
    parse_gates as parse_gates,
)
from .init import template as template
from .optimize.driver import (
    ENDED as ENDED,
    INSTALL as INSTALL,
    LOCK_FILE as LOCK_FILE,
    OPTIMIZE_DIR as OPTIMIZE_DIR,
    PID_FILE as PID_FILE,
    REPO_DIR as REPO_DIR,
    STARTED as STARTED,
    STOPPED_BY_RUNNER as STOPPED_BY_RUNNER,
    STOP_FILE as STOP_FILE,
    UPDATE_DIR as UPDATE_DIR,
    follow_command as follow_command,
    group_members as group_members,
    missing_agents as missing_agents,
    process_command as process_command,
    process_cwd as process_cwd,
    process_start as process_start,
)
from .optimize.trigger import due as due
from .quality import GuardPoint as GuardPoint, guard as guard, option_names as option_names
from .review import check as check
from .runs import evaluation_sessions as evaluation_sessions
from .store import Store as Store, StoreError as StoreError
from collections.abc import Callable as Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from rich.console import Console

MANUAL_SERVES_NOTHING: str
"""What the runner says once of a manual backend, whose jobs it writes and judges, while a person serves."""
JOB_README: str
"""The README in each manual job's folder, with the commands that train its version and serve it."""
JOB_README_TEMPLATE: str
"""The template of a manual job's README, in the package's templates."""
OPTIMIZE_LOG: str
"""The output of the update the runner started, in ``state/optimize/``."""
OPTIMIZE_PREVIOUS_LOG: str
"""What a new update renames the last one's output to, keeping only one."""
STOP_WAIT: float
"""The seconds the runner waits for an update to end after SIGTERM, before it sends SIGKILL."""
STOPPED_UPDATE: str
"""What the runner says when it stops a running update."""
NEWEST_ROWS: int
"""How many of a function's newest rows decide its current question, by the fingerprint most of them have."""
SUBMITTED: str
"""The action of a round's step that submitted a compile."""
FINISHED: tuple[str, ...]
"""The actions of a round's steps that a job ended with, whose GPU-hours count."""

@dataclass
class Tick:
    """What one tick of the runner did.

    Args:
        lines: One line for each thing it did, as the terminal shows it.
        training: The versions still in training, by decision point.
        points: The names of the decision points it worked on.
    """

    lines: list[str] = field(default_factory=list[str])
    training: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    points: list[str] = field(default_factory=list[str])

def step_line(step: Step, extra: str = "") -> str:
    """Return a round's step as the runner prints it, its decision point, version, and action marked by meaning.

    Args:
        step: The step.
        extra: What to add after its detail, such as the caps it learned.

    Returns:
        The line, ``Styled``, or plain when its parts don't make up the line's text.
    """

class Runner:
    """The runner of one JIT folder, whose ticks follow, judge, serve, and compile its decision points.

    Args:
        folder: The JIT folder.
        trainer: The trainer, in place of the one ``backend.yaml`` gives, for tests, or ``None``.
        serving: The serving manager, in place of the one ``backend.yaml`` gives, for tests, or ``None``.
        keep_serving: Whether stopping the runner leaves its servers running.
        console: Where the lines go, or ``None`` for the terminal.
    """

    folder: Path
    store: Store
    keep_serving: bool
    console: Console
    stop_wait: float
    optimize_command: list[str]
    def __init__(
        self,
        folder: str | Path,
        *,
        trainer: Trainer | None = None,
        serving: ServingManager | None = None,
        keep_serving: bool = False,
        console: Console | None = None,
    ) -> None: ...
    def tick(self) -> Tick:
        """Do one tick, as the module's docstring says, and return what it did.

        Returns:
            What the tick did. A tick that can't read the folder's files does nothing, and says why
            in its one line.
        """
    def run_forever(self, interval: float | None = None, ticks: int | None = None) -> None:
        """Tick every ``interval`` while holding the folder's runner lock, and stop the servers when stopped.

        Ctrl-C or SIGTERM stops the runner, which then stops the servers of its models folder, unless
        it keeps them.

        Args:
            interval: The seconds between ticks, or ``None`` for ``config.yaml``'s ``runner.interval``.
            ticks: How many ticks to run, or ``None`` to run until stopped.

        Raises:
            StoreError: Another runner holds the folder's lock.
        """
    def guard(self) -> list[str]:
        """Run the quality guard once on the folder's live versions (see ``quality.guard``), and return its lines.

        The runner runs it in a thread of its own, every ``runner.interval``, so that a tick that waits
        on a server's start never holds it up.

        Returns:
            One line for each thing it did. A guard that can't read the folder's files does nothing,
            and says why once.
        """
    def optimize(self, config: Config) -> list[str]:
        """Follow the running update, and start one when it is due and nothing would refuse it.

        Args:
            config: The folder's settings.

        Returns:
            One line for each thing it did, or a reason it starts none, given once until it clears.
        """
    def stop_update(self) -> list[str]:
        """Stop the running update, which then makes no proposal, and return the runner's line, or none.

        Returns:
            The lines, ``STOPPED_UPDATE`` among them, or none when no update runs.
        """
    def stop(self) -> None:
        """Stop the running update, and then the servers of the folder's models folder, unless the runner keeps them."""

def job_readme(folder: Path, point: str, job: Job) -> str:
    """Return the README of a manual job's folder, with the commands that train its version and serve it.

    Only the machine that trains and HMF's folder there are left as placeholders, since JIT can't
    know them. The ``jit serve`` line names the job's decision point and version, and leaves only
    the server's address to change, when its port isn't the first of ``DEFAULT_PORTS``.

    Args:
        folder: The JIT folder.
        point: The job's decision point.
        job: The job.

    Returns:
        The README's text.
    """

def save_caps(
    models_dir: Path, data_dir: Path, point: DecisionPoint, gate: Gate, version: str, excluded: frozenset[str]
) -> FireCaps:
    """Learn a submitted version's caps from the rows it trains on, and write them beside it and in its job's folder.

    Args:
        models_dir: The models folder.
        data_dir: The data folder.
        point: The gate's decision point, with its current question.
        gate: The gate, as its gates file gives it.
        version: The submitted version's id.
        excluded: The sessions whose rows are left out.

    Returns:
        The caps (see ``gates.caps.learned_caps``).
    """

def current_fingerprint(folder: Path, newest: int = ...) -> str | None:
    """Return the fingerprint of a function's current question, the one most of its newest rows have.

    A function's rows go to one file per fingerprint, and an edit of its question starts a new file.
    The newest ``newest`` rows across its files, by when they were recorded, decide, so that one
    stray writer, such as an old copy of the program, can't flip the question back, and an edit takes
    over once about half of them are the new question's. A tie goes to the fingerprint of the newest
    row.

    Args:
        folder: The decision point's data folder, ``state/data/<point>/``.
        newest: How many of the newest rows decide.

    Returns:
        The fingerprint, or ``None`` for a folder with no rows.
    """

def stored_question(path: Path) -> DecisionQuestion | None:
    """Rebuild a question from the question file beside its rows, or return ``None`` when it can't be.

    The rebuilt question must have the file's fingerprint, which covers everything the decision
    model is asked, so that a compile trains on the very question the function asks.

    Args:
        path: The question file, ``<fingerprint>.question.json``.

    Returns:
        The question, or ``None`` when the file can't be read, isn't a question of fixed options, or
        doesn't rebuild to its fingerprint.
    """

def main(argv: Sequence[str] | None = None, runner: Callable[..., Runner] = ...) -> int:
    """Run ``jit run``, which starts the runner of a JIT folder.

    Args:
        argv: The command's arguments, or ``None`` for the process's.
        runner: Makes the runner, for tests.

    Returns:
        The exit status, which is 1 when another runner holds the folder, with why on stderr.
    """
