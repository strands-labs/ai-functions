"""``jit optimize``, which has AutoHelix place and revise a JIT folder's gates from its recorded runs.

It is JIT's outer loop. From the folder's recorded runs, AutoHelix has a coding agent edit the gates
file, and the decision points file for a gate's question, and keeps each try that the score check
(``optimize.score``) judges better. The best try becomes a proposal, which a person reviews with
``jit diff`` and ``jit approve``, or which the update approves itself under ``optimize.auto_approve``,
with the reviewer agent. ``skill.md`` is the agent's instructions.

An update, ``optimize``, runs these steps:

1. takes ``state/optimize.lock``, so that two updates of a folder never run at once;
2. takes a snapshot of the gates file and the decision points file, whose hashes become the
   proposal's bases, so that a hand edit made while it runs makes the proposal stale;
3. chooses the runs (``choose_runs``), the newest that ended, evaluation sessions left out, split
   once, by session, into the runs the agent reads and those only the score check replays;
4. checks, before anything is spent, that each current gate's labeler answers (``preflight``);
5. makes the scratch repository AutoHelix runs in, and the files beside it that only its checks
   read (``prepare_scratch``);
6. runs ``autohelix run`` there, within ``max_tries``, ``max_dollars``, and ``max_time``, in a process
   group of its own, which a cancelled update kills (``run_autohelix``);
7. makes the last kept try a proposal, with the note a person reads, and the labels of its new and
   changed gates backfilled from the update's runs into the proposal's ``labels/``;
8. prints the commands that review it, or approves it.

Each update logs ``optimize_started``, with its trigger, its runs, and its limits, and
``optimize_ended``, with its outcome, its proposal, and what it spent.

The scratch repository holds, committed, the gates file and the decision points file as they were
when the update started (none on a first placement), which the agent may edit, ``transcripts/``, one
file per read run, ``stats.json``, ``SKILL.md``, ``agent_prompt.md`` when the runs recorded a system
prompt, ``labeler.yaml``, the folder's ``optimize.labeler`` for the agent to copy, when it is set,
``review.md`` for the reviewer agent, and ``autohelix/jit/config.yaml``, whose check is the
score command and whose observation is the coverage report on the read runs. Beside it, in a folder
the repository doesn't hold, are ``score.json``, ``current/``, the labeler's answers, and the score
check's details. The scored runs stay in the JIT folder, out of the agent's way but not out of its
reach.

Both are in ``state/optimize/update/``, and a new update renames the previous one's folder to
``update.previous/``, so that a failed update can still be looked into after the next one starts.
"""

from ..config import (
    Config as Config,
    ConfigError as ConfigError,
    OptimizeSettings as OptimizeSettings,
    STATE as STATE,
    load_config as load_config,
)
from ..gates.file import (
    Gate as Gate,
    Labeler as Labeler,
    LoadedGate as LoadedGate,
    gates_file as gates_file,
    labeler_entry as labeler_entry,
    parse_gates as parse_gates,
)
from ..gates.labels import ask_labeler as ask_labeler
from ..gates.revise import (
    ADDED as ADDED,
    CHANGED as CHANGED,
    FIXED as FIXED,
    GateChange as GateChange,
    REMOVED as REMOVED,
    gate_changes as gate_changes,
    redact_run_data as redact_run_data,
    run_text as run_text,
)
from ..records import RecordError as RecordError, RunRecord as RunRecord, read_record as read_record
from ..runs import evaluation_sessions as evaluation_sessions
from ..store import Store as Store, file_hashes as file_hashes
from .backfill import backfill as backfill
from .conversations import steps as steps, write_transcripts as write_transcripts
from .coverage import (
    Labelers as Labelers,
    default_labelers as default_labelers,
    kept_answers as kept_answers,
    labeler_dollars as labeler_dollars,
)
from .score import live_versions as live_versions
from .stats import gate_stats as gate_stats, write_stats as write_stats
from collections.abc import Callable as Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SPLIT_SEED: str
"""The seed of the split of sessions into read and scored runs, so that the same runs split the same way."""
OPTIMIZE_DIR: str
"""The folder in ``state/`` of the updates' files."""
LOCK_FILE: str
"""The lock in ``state/`` that an update holds, so that two updates of a folder never run at once."""
UPDATE_DIR: str
"""The folder in ``state/optimize/`` of the running or last update's scratch repository and files."""
PREVIOUS_DIR: str
"""What a new update renames the last update's folder to, keeping only one."""
REPO_DIR: str
"""The scratch repository's folder in an update's folder, where AutoHelix runs."""

def follow_command(repo: Path, autohelix: str = "autohelix") -> str:
    """Return the command that follows an update's tries live, in a terminal of its own.

    Args:
        repo: The update's scratch repository.
        autohelix: The ``autohelix`` command.

    Returns:
        The command, quoted for a shell.
    """

CACHE_FILE: str
"""The labeler's answers in ``state/optimize/``, kept from one update to the next."""
STARTED: str
"""The log entry of an update that started, with its trigger, runs, and limits."""
ENDED: str
"""The log entry of an update that ended, with its outcome, proposal, and what it spent."""
STOP_FILE: str
"""The file in ``state/optimize/`` that the runner writes before it stops an update, which then ends as stopped."""
PID_FILE: str
"""The file beside the scratch repository that names AutoHelix's process group and when it started."""
PROPOSED: str
"""The end of an update that made a proposal and left it for a person."""
APPROVED: str
"""The end of an update that made a proposal and approved it (``optimize.auto_approve``)."""
NO_UPDATE: str
"""The end of an update that proposed nothing, such as one whose AutoHelix kept no try."""
CANCELLED: str
"""The end of an update cancelled by something other than the runner's stop, such as Ctrl-C on a hand run."""
STOPPED_BY_RUNNER: str
"""The end of an update that the runner stopped when it stopped, the only end that doesn't use up a trigger."""
FAILED: str
"""The end of an update that failed with an error."""
INSTALL: str
"""How to install AutoHelix, which ``jit optimize`` needs on the ``PATH``."""
AGENT_PROGRAMS: dict[str, str]
"""The program each coding agent runs as, which AutoHelix looks up on the ``PATH``."""
EXPERIMENT: str
"""The AutoHelix experiment's name, whose config is ``autohelix/jit/config.yaml``."""
GOAL: str
"""The goal AutoHelix gives its agent."""
PROMPT_FILE: str
"""The agent's recorded system prompt in the scratch repository, which the placing agent and the reviewer read."""
RUBRIC_FILE: str
"""The reviewer's criteria in the scratch repository (``autohelix ask --rubric``)."""
REVIEW_QUESTION: str
"""The reviewer's question, by default, whose criteria are in ``RUBRIC_FILE``."""
REVIEW_YES: str
"""What a yes means (``autohelix ask --yes``)."""
REVIEW_NO: str
"""What a no means (``autohelix ask --no``)."""
NOTES_LIMIT: int
"""The most characters of the agent's notes a proposal's note holds."""
REVIEWER_SAID_NO: str
"""How the note gives a try the reviewer agent rejected."""
REVIEWER_COULDNT: str
"""How the note gives a try the reviewer agent gave no valid answer about."""
AGENT_FAILED: str
"""How the note gives a try whose agent call failed or timed out."""
REASON_KINDS: tuple[str, ...]
"""How the score check's reasons begin, by which the note counts the rejected tries, a reason of another kind whole."""
GUARD_NOTE: str
"""The note's last line, which says how far the scored runs were kept from the agent."""

@dataclass(frozen=True)
class Runs:
    """The runs an update uses.

    Args:
        read: The runs the agent reads, as transcripts.
        scored: The runs only the score check replays.
    """

    read: tuple[RunRecord, ...]
    scored: tuple[RunRecord, ...]
    @property
    def every(self) -> tuple[RunRecord, ...]:
        """Every run of the update, the read ones first."""

def choose_runs(folder: Path, settings: OptimizeSettings) -> Runs | str:
    """Take the newest runs that ended and split them by session into read and scored runs.

    A run counts when it ended, made at least one model call that answered, and its session has no
    evaluation run. Each session goes to one side, by a hash of its id, so that one conversation's
    runs never fall on both, and the same runs always split the same way. At least one session goes
    to each side.

    Args:
        folder: The JIT folder.
        settings: Its ``optimize`` settings.

    Returns:
        The runs, or why there are too few.
    """

PREFLIGHT_STEP: str
"""The step the preflight asks each labeler about, a message any gate can label."""
LABELER_FILE: str
"""The file of the scratch repository that holds the folder's ``optimize.labeler``, for the agent to copy."""
DEFAULT_LABELER_GATE: str
"""The name of the gate through which the preflight tests the folder's ``optimize.labeler``."""

def labeler_text(labeler: Labeler) -> str:
    """Return ``labeler.yaml``'s text, the folder's default labeler as a gate's ``labeler`` holds it.

    Args:
        labeler: The folder's ``optimize.labeler``.

    Returns:
        The text, with a comment that says what it is for.
    """

def default_labeler_gate(labeler: Labeler) -> Gate:
    """Return a gate whose labeler is the folder's ``optimize.labeler``, through which the preflight tests it.

    Args:
        labeler: The folder's ``optimize.labeler``.

    Returns:
        The gate, with an option for the preflight's step and one left to the LLM.
    """

async def preflight(
    gates: Sequence[Gate], labeler: Labelers = ..., default: Labeler | None = None
) -> tuple[list[str], float]:
    """Check that each gate's labeler answers one call, so that an outage ends the update before AutoHelix starts.

    The folder's default labeler, ``optimize.labeler``, is tested too, when it is set and no current
    gate's labeler is the same model on the same provider, since the agent copies it into new gates.

    Args:
        gates: The current gates, none on a first placement.
        labeler: Builds a gate's labeler.
        default: The folder's ``optimize.labeler``, or ``None``.

    Returns:
        Why the update can't judge its runs, one line each, or none, and what the calls cost.
    """

def agent_prompts(records: Iterable[RunRecord]) -> list[tuple[str, list[str]]]:
    """Return each distinct system prompt the runs recorded, with the runs that had it, in their order.

    Args:
        records: The runs' records.

    Returns:
        Each prompt and the ids of its runs, none when no run recorded one.
    """

def prompt_text(prompts: Sequence[tuple[str, list[str]]]) -> str:
    """Return ``agent_prompt.md``, the one prompt, or each prompt under a heading naming its runs.

    Args:
        prompts: What ``agent_prompts`` returned, which isn't empty.

    Returns:
        The file's text.
    """

def rubric_text(prompts: Sequence[tuple[str, list[str]]]) -> str:
    """Return ``review.md``, whose instructions item is left out when no run recorded its system prompt.

    Args:
        prompts: What ``agent_prompts`` returned.

    Returns:
        The file's text.
    """

@dataclass(frozen=True)
class Scratch:
    """Where an update's AutoHelix run happens.

    Args:
        repo: The scratch repository, which AutoHelix runs in.
        files: The folder beside it of what only the checks read.
    """

    repo: Path
    files: Path
    @property
    def cache(self) -> Path:
        """The labeler's answers, which the checks read and add to."""
    @property
    def details(self) -> Path:
        """The folder of each score check's per-gate lines and logging, ``<iteration>.txt``."""
    @property
    def current(self) -> Path:
        """The gates file and the decision points file as they were when the update started."""
    @property
    def config(self) -> Path:
        """The score check's ``score.json``."""
    @property
    def log(self) -> Path:
        """What ``autohelix run`` printed."""

def flags_of(stats: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the flagged gates of ``stats.json``, as ``score.json``'s ``flagged`` gives them.

    Args:
        stats: ``stats.json``'s content, whose ``flagged`` entries are each of a gate's live version.

    Returns:
        For each gate with a flag, its ``gate``, its live ``version``, and the ``options`` its flags
        name, none for a gate whose only flags are a stop's.
    """

def prepare_scratch(
    folder: Path,
    config: Config,
    runs: Runs,
    stats: Mapping[str, object],
    snapshot: Mapping[str, str],
    python: str = ...,
    autohelix: str = "autohelix",
) -> Scratch:
    """Make an update's scratch repository and the files beside it, after renaming the last update's folder.

    Args:
        folder: The JIT folder.
        config: Its settings.
        runs: The update's runs.
        stats: ``stats.json``'s content.
        snapshot: The gates file's and the decision points file's text when the update started, by
            their names, without a file the folder didn't have.
        python: The Python the checks run with, this one by default.
        autohelix: The ``autohelix`` command, which the reviewer's check runs.

    Returns:
        Where the repository and its files are.
    """

def skill_text() -> str:
    """Return the agent's instructions, this package's ``skill.md``, which the scratch repository holds as ``SKILL.md``.

    Returns:
        The text.
    """

def autohelix_config(scratch: Scratch, config: Config, python: str, autohelix: str = "autohelix") -> dict[str, object]:
    """Return the AutoHelix config of an update's run.

    Claude Code holds each try to its share of ``max_dollars`` (``try_dollars``) with its own
    ``--max-budget-usd``. Codex and OpenCode have no such flag, so AutoHelix stops each of their tries
    at ``max_time`` instead (``agent.timeout``), a bound on its time if not on its cost.

    Args:
        scratch: Where the run happens.
        config: The JIT folder's settings.
        python: The Python the checks run with.
        autohelix: The ``autohelix`` command, for the reviewer's check.

    Returns:
        The config, as ``autohelix/jit/config.yaml`` holds it.
    """

def try_dollars(settings: OptimizeSettings) -> float:
    """Return the dollars one try of Claude Code may spend, ``max_dollars / max_tries`` rounded down to the cent.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        The try's budget.
    """

def run_dollars(settings: OptimizeSettings) -> float:
    """Return AutoHelix's ``--cost``, the known spend after which it starts no new try.

    Under Claude Code, it is ``max_dollars`` less one try's budget, so that a try starts only while
    the known spend leaves room for a whole try, and the agent's total stays within ``max_dollars``.
    A single try gets the whole of ``max_dollars``. Under Codex and OpenCode, whose tries have no
    budget of their own, it is ``max_dollars``.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        The dollars.
    """

def agent_clis(settings: OptimizeSettings) -> list[str]:
    """Return the coding agents an update runs, its agent's and, under ``review_fixed_text``, the reviewer's.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        Each agent's CLI, once, the agent's first.
    """

def agent_command(cli: str) -> str:
    """Return what starts a coding agent, as AutoHelix finds it, ``$AUTOHELIX_<CLI>_CMD`` or else its program's name.

    Args:
        cli: The agent's CLI, one of ``AGENT_CLIS``.

    Returns:
        The command, a path or a name to look up on the ``PATH``.
    """

def agent_variable(cli: str) -> str:
    """Return the environment variable that names a coding agent's command, such as ``AUTOHELIX_CODEX_CMD``.

    Args:
        cli: The agent's CLI, one of ``AGENT_CLIS``.

    Returns:
        The variable's name.
    """

def missing_agents(settings: OptimizeSettings) -> list[str]:
    """Return why each coding agent an update runs can't be started, none when every one can.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        One reason per agent whose command isn't found, naming the command and its variable.
    """

def agent_environment(settings: OptimizeSettings) -> dict[str, str]:
    """Return the environment an update adds for its coding agents.

    Claude Code runs on Bedrock, with this process's AWS credentials, unless this process sets
    ``CLAUDE_CODE_USE_BEDROCK`` itself, such as to 0 for the Anthropic API. An update that runs no
    Claude Code adds nothing.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        The variables to add.
    """

def review_command(settings: OptimizeSettings, autohelix: str = "autohelix") -> str:
    """Return the reviewer's check, ``autohelix ask`` with the default question and its rubric, or the folder's own.

    The check names the reviewer's CLI and model, so that neither depends on how AutoHelix carries
    the agent's settings over to a reviewer.

    Args:
        settings: The JIT folder's ``optimize`` settings.
        autohelix: The ``autohelix`` command.

    Returns:
        The command, a check of the AutoHelix config.
    """

@dataclass(frozen=True)
class RunOutcome:
    """What an AutoHelix run did.

    Args:
        exit_code: ``autohelix run``'s exit code.
        run_id: The run's id, or ``None`` when no run was made.
        kept: The tries it kept.
        tries: The tries it made.
        dollars: What it cost, as far as AutoHelix knows.
        cost_incomplete: Whether some of its costs are unknown.
        model: The model its agent ran on, as the agent reported it, or ``None``.
        stop: Why it stopped, or ``None``.
        rejections: The reason each rejected try was given, the last line of the score check's output.
        output: The end of what ``autohelix run`` printed, for the note when it failed.
        kept_iteration: The last kept try's iteration, or ``None`` when it kept none.
    """

    exit_code: int
    run_id: str | None
    kept: int = ...
    tries: int = ...
    dollars: float = ...
    cost_incomplete: bool = ...
    model: str | None = ...
    stop: str | None = ...
    rejections: tuple[str, ...] = ...
    output: str = ...
    kept_iteration: int | None = ...

async def run_command(
    args: Sequence[str], cwd: Path, env: Mapping[str, str], output: Path, pid_file: Path | None = None
) -> int:
    """Run a command in a process group of its own, its output to a file, and kill the group if cancelled.

    Args:
        args: The command and its arguments.
        cwd: The folder it runs in.
        env: The environment variables it gets beside this process's.
        output: The file its standard output and error go to, appended.
        pid_file: A file to write the group's id and its leader's start time to, so that a runner
            that can't stop the update otherwise can kill the group, or ``None``.

    Returns:
        Its exit code.

    Raises:
        asyncio.CancelledError: The update was cancelled, after the group was killed.
    """

def process_start(pid: int) -> str | None:
    """Return when a process started, as ``ps`` gives it, or ``None`` when no process has the id.

    Args:
        pid: The process's id.

    Returns:
        Its start time, which tells it from a later process given the same id.
    """

def process_command(pid: int) -> str | None:
    """Return a process's command line, as ``ps`` gives it, or ``None`` when no process has the id.

    Args:
        pid: The process's id.

    Returns:
        The command line.
    """

def group_members(group: int) -> list[int]:
    """Return the ids of a process group's processes, as ``pgrep`` lists them.

    Args:
        group: The process group's id.

    Returns:
        Their ids.
    """

def process_cwd(pid: int) -> str | None:
    """Return a process's working directory, or ``None`` when it can't be read.

    Linux gives it in ``/proc``, and other systems, such as macOS, through ``lsof``.

    Args:
        pid: The process's id.

    Returns:
        The working directory.
    """

async def run_autohelix(scratch: Scratch, settings: OptimizeSettings, command: str = "autohelix") -> RunOutcome:
    """Run AutoHelix in the scratch repository, within the update's limits, and read what it did.

    The run's environment adds ``agent_environment``'s variables, and the run writes no summary
    (``--no-report``), which would cost an agent call.

    Args:
        scratch: Where the run happens.
        settings: The JIT folder's ``optimize`` settings, whose ``max_tries``, ``max_dollars``, and
            ``max_time`` bound the run.
        command: The ``autohelix`` command.

    Returns:
        What the run did.
    """

def scored_lines(scratch: Scratch, outcome: RunOutcome) -> list[str]:
    """Return the kept try's unit and per-gate lines, which its score check wrote beside the repository.

    Args:
        scratch: Where the run happened.
        outcome: What the run did.

    Returns:
        The lines, each marked as of the scored runs, or none when the try or its file is missing.
    """

def agent_notes(
    scratch: Scratch, outcome: RunOutcome, runs: Iterable[RunRecord], allowed: Iterable[str], gates: Iterable[Gate]
) -> str | None:
    """Return the notes the placing agent kept through the run, for the person reviewing, or ``None`` for none.

    The agent writes them while reading transcripts, so each id-like value a run holds is replaced
    (see ``gates.revise.redact_run_data``), and they are cut at ``NOTES_LIMIT`` characters, which the
    text then says.

    Args:
        scratch: Where the run happened.
        outcome: What the run did.
        runs: The update's runs, read and scored.
        allowed: Values the notes may hold (``allowed_fixed_values``).
        gates: The gates whose ``expand`` patterns find more values, the current file's and the kept try's.

    Returns:
        The notes, or ``None``.
    """

def kept_file(scratch: Scratch, outcome: RunOutcome, name: str) -> str | None:
    """Return a file as the run's last kept try has it, from its run's ref, or ``None`` when that try has none.

    Args:
        scratch: Where the run happened.
        outcome: What the run did.
        name: The file, a path in the repository.

    Returns:
        The file's text, or ``None``.
    """

def note_lines(
    outcome: RunOutcome, settings: OptimizeSettings, changes: Sequence[GateChange], diffs: Sequence[str]
) -> list[str]:
    """Return the lines of a proposal's note, for the person who reviews it.

    Args:
        outcome: What the run did.
        settings: The JIT folder's ``optimize`` settings.
        changes: How each gate of the kept try differs from the current file.
        diffs: Each changed fixed message or call input, old and new.

    Returns:
        The lines.
    """

def fixed_diffs(
    current: Sequence[LoadedGate], revised: Sequence[LoadedGate], changes: Sequence[GateChange]
) -> list[str]:
    """Return each fixed message or call input a revision changed in a gate whose question stays, old and new.

    Args:
        current: The current gates.
        revised: The kept try's gates.
        changes: How each gate differs.

    Returns:
        One line per changed option, marked for review, those of live gates first.
    """

@dataclass
class Update:
    """What one update did.

    Args:
        lines: What it says, one line each.
        outcome: How it ended, in a few words, as the log gives it.
        end: How it ended, as one of ``PROPOSED``, ``APPROVED``, ``NO_UPDATE``, ``CANCELLED``,
            ``STOPPED_BY_RUNNER``, and ``FAILED``.
        proposal: The proposal it made, or ``None``.
        dollars: What it spent, on AutoHelix, the preflight, and backfill.
        cost_incomplete: Whether AutoHelix could not price some of its calls, so ``dollars`` is what is known.
    """

    lines: list[str] = field(default_factory=list[str])
    outcome: str = ...
    end: str = ...
    proposal: str | None = ...
    dollars: dict[str, float] = ...
    cost_incomplete: bool = ...

class UpdateRefused(RuntimeError):
    """An update that couldn't start, such as one whose folder another update holds."""

async def optimize(
    folder: Path,
    trigger: str = "by hand",
    labeler: Labelers = ...,
    autohelix: str = "autohelix",
    say: Callable[[str], None] = ...,
) -> Update:
    """Run one update of a JIT folder's gates.

    Args:
        folder: The JIT folder.
        trigger: What started it, for the log.
        labeler: Builds a gate's labeler.
        autohelix: The ``autohelix`` command, which must be on the ``PATH``.
        say: Where it says how it is going as it goes, such as that AutoHelix started.

    Returns:
        What it did.

    Raises:
        UpdateRefused: ``autohelix`` or a coding agent it runs isn't installed, another update of the
            folder is running, or the gates file isn't the applied one.
        ConfigError: The folder's settings aren't valid.
    """

def main(argv: Sequence[str] | None = None) -> int:
    """Run ``jit optimize <folder>``, one update of a JIT folder's gates now.

    Args:
        argv: The command's arguments, ``sys.argv[1:]`` by default.

    Returns:
        0 when the update ran, whether or not it proposed anything, and 1 when it couldn't start or
        was cancelled.
    """
