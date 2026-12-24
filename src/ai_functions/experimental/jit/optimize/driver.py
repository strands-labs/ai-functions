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

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import cast

import filelock
import yaml
from strands.types.exceptions import StructuredOutputException

from ..config import STATE, Config, ConfigError, OptimizeSettings, load_config
from ..gates.file import Gate, Labeler, LoadedGate, gates_file, labeler_entry, parse_gates
from ..gates.labels import ask_labeler
from ..gates.revise import ADDED, CHANGED, FIXED, REMOVED, GateChange, gate_changes, redact_run_data, run_text
from ..records import RecordError, RunRecord, read_record
from ..runs import evaluation_sessions
from ..store import Store, file_hashes
from .backfill import backfill
from .conversations import steps, write_transcripts
from .coverage import Labelers, default_labelers, kept_answers, labeler_dollars
from .score import live_versions
from .stats import gate_stats, write_stats

SPLIT_SEED = "jit-optimize"
"""The seed of the split of sessions into read and scored runs, so that the same runs split the same way."""

OPTIMIZE_DIR = "optimize"
"""The folder in ``state/`` of the updates' files."""

LOCK_FILE = "optimize.lock"
"""The lock in ``state/`` that an update holds, so that two updates of a folder never run at once."""

UPDATE_DIR = "update"
"""The folder in ``state/optimize/`` of the running or last update's scratch repository and files."""

PREVIOUS_DIR = "update.previous"
"""What a new update renames the last update's folder to, keeping only one."""

REPO_DIR = "repo"
"""The scratch repository's folder in an update's folder, where AutoHelix runs."""


def follow_command(repo: Path, autohelix: str = "autohelix") -> str:
    """Return the command that follows an update's tries live, in a terminal of its own.

    Args:
        repo: The update's scratch repository.
        autohelix: The ``autohelix`` command.

    Returns:
        The command, quoted for a shell.
    """
    return f"{shlex.quote(autohelix)} view --terminal -p {shlex.quote(str(repo))}"


CACHE_FILE = "labels.json"
"""The labeler's answers in ``state/optimize/``, kept from one update to the next."""

STARTED = "optimize_started"
"""The log entry of an update that started, with its trigger, runs, and limits."""

ENDED = "optimize_ended"
"""The log entry of an update that ended, with its outcome, proposal, and what it spent."""

STOP_FILE = "stop_requested"
"""The file in ``state/optimize/`` that the runner writes before it stops an update, which then ends as stopped."""

PID_FILE = "autohelix.pid"
"""The file beside the scratch repository that names AutoHelix's process group and when it started."""

PROPOSED = "proposed"
"""The end of an update that made a proposal and left it for a person."""

APPROVED = "approved"
"""The end of an update that made a proposal and approved it (``optimize.auto_approve``)."""

NO_UPDATE = "no_update"
"""The end of an update that proposed nothing, such as one whose AutoHelix kept no try."""

CANCELLED = "cancelled"
"""The end of an update cancelled by something other than the runner's stop, such as Ctrl-C on a hand run."""

STOPPED_BY_RUNNER = "stopped_by_runner"
"""The end of an update that the runner stopped when it stopped, the only end that doesn't use up a trigger."""

FAILED = "failed"
"""The end of an update that failed with an error."""

INSTALL = "pip install 'strands-ai-functions[jit]'"
"""How to install AutoHelix, which ``jit optimize`` needs on the ``PATH``."""

AGENT_PROGRAMS: dict[str, str] = {"claude-code": "claude", "codex": "codex", "opencode": "opencode"}
"""The program each coding agent runs as, which AutoHelix looks up on the ``PATH``."""

EXPERIMENT = "jit"
"""The AutoHelix experiment's name, whose config is ``autohelix/jit/config.yaml``."""

GOAL = """Raise the estimated savings of the gates in gates.yaml.
Follow SKILL.md. The transcripts in transcripts/ are recorded runs of the agent, and stats.json
says how each current gate has done. Edit only gates.yaml, and decision_points.yaml for a gate's
question. A try is kept only when the score check, on other recorded runs, finds it saves more, and
it says why when it doesn't.
"""
"""The goal AutoHelix gives its agent."""

PROMPT_FILE = "agent_prompt.md"
"""The agent's recorded system prompt in the scratch repository, which the placing agent and the reviewer read."""

RUBRIC_FILE = "review.md"
"""The reviewer's criteria in the scratch repository (``autohelix ask --rubric``)."""

REVIEW_QUESTION = "Does every option with a fixed reply or tool call that this try added or changed pass review.md?"
"""The reviewer's question, by default, whose criteria are in ``RUBRIC_FILE``."""

REVIEW_YES = (
    "Every option with a fixed reply or tool call that this try added or changed passes every item of review.md."
)
"""What a yes means (``autohelix ask --yes``)."""

REVIEW_NO = "At least one such option fails an item of review.md; the reason names each as NO: <option id>: <reason>."
"""What a no means (``autohelix ask --no``)."""

_RUBRIC = """# Reviewing a try of gates.yaml

Look only at the options with a fixed reply or tool call that this try added or changed, as
.autohelix-iteration/candidate.diff shows them, the whole change against the last kept try. For each
one, check that:

{items}

Don't reject an option for its wording or style alone. A wrong fact, a missing condition, or a step
that breaks the instructions is a reason to reject it.

Answer yes if every changed option passes. Otherwise answer no, and give one line per failing
option, as NO: <option id>: <reason>.
"""

_RIGHT = "its reply or call is right in every situation its description covers;"
_INSTRUCTIONS = "it follows the agent's instructions in agent_prompt.md{which};"
_CHANGES = (
    "a call that changes something, such as a payment, a plan, or a record, is one the instructions call "
    "for at that step, and, for a templated call (`expand`), every argument comes from the conversation;"
)
_ONE_RUN = "it holds no name, number, id, or other detail from one particular run."

NOTES_LIMIT = 3000
"""The most characters of the agent's notes a proposal's note holds."""

REVIEWER_SAID_NO = "the reviewer said no"
"""How the note gives a try the reviewer agent rejected."""

REVIEWER_COULDNT = "the reviewer couldn't answer"
"""How the note gives a try the reviewer agent gave no valid answer about."""

AGENT_FAILED = "the agent's call failed"
"""How the note gives a try whose agent call failed or timed out."""

REASON_KINDS: tuple[str, ...] = (
    REVIEWER_SAID_NO,
    REVIEWER_COULDNT,
    AGENT_FAILED,
    "couldn't judge",
    "the gates file isn't valid",
    "the try doesn't resolve",
    "the gate",
    "the revision changes live gates",
    "the try changes only",
    "the gain over the last kept file",
)
"""How the score check's reasons begin, by which the note counts the rejected tries, a reason of another kind whole."""

GUARD_NOTE = (
    "The scored runs were kept out of the agent's repository, but not out of its reach, since it could read "
    "them from the filesystem, and the score check's refusal to run outside AutoHelix's checks is a speed "
    "bump, not a lock."
)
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
        return (*self.read, *self.scored)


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
    store = Store(folder)
    excluded = set(evaluation_sessions(folder))
    found: list[RunRecord] = []
    paths = sorted(store.runs_dir.glob("*.jsonl"), reverse=True) if store.runs_dir.is_dir() else []
    for path in paths:
        if len(found) >= settings.runs:
            break
        try:
            record = read_record(path)
        except (OSError, RecordError):
            continue
        if record.ended is None or record.evaluation or record.session in excluded or not steps(record):
            continue
        found.append(record)
    if len(found) < settings.min_runs:
        return f"too few runs: {len(found)} ended with a recorded model call, fewer than min_runs ({settings.min_runs})"
    sessions = sorted({record.session for record in found}, key=_split_key)
    if len(sessions) < 2:
        return f"the {len(found)} runs are of one session, which can't be both read and scored"
    count = min(max(round(settings.held_out_share * len(sessions)), 1), len(sessions) - 1)
    scored = set(sessions[:count])
    found.reverse()
    return Runs(
        read=tuple(record for record in found if record.session not in scored),
        scored=tuple(record for record in found if record.session in scored),
    )


def _split_key(session: str) -> str:
    """Return the key that orders sessions for the split, a hash of the session and ``SPLIT_SEED``."""
    return hashlib.sha256(f"{SPLIT_SEED}:{session}".encode()).hexdigest()


PREFLIGHT_STEP = "Thanks, that fixed it."
"""The step the preflight asks each labeler about, a message any gate can label."""

LABELER_FILE = "labeler.yaml"
"""The file of the scratch repository that holds the folder's ``optimize.labeler``, for the agent to copy."""

DEFAULT_LABELER_GATE = "optimize_labeler"
"""The name of the gate through which the preflight tests the folder's ``optimize.labeler``."""


def labeler_text(labeler: Labeler) -> str:
    """Return ``labeler.yaml``'s text, the folder's default labeler as a gate's ``labeler`` holds it.

    Args:
        labeler: The folder's ``optimize.labeler``.

    Returns:
        The text, with a comment that says what it is for.
    """
    head = (
        "# The labeler to copy, as it is, into a gate with label: llm that the gates file has no labeler for.\n"
        "# It is this folder's optimize.labeler, which an update tests before it starts.\n"
    )
    return head + yaml.safe_dump({"labeler": labeler_entry(labeler)}, sort_keys=False)


def default_labeler_gate(labeler: Labeler) -> Gate:
    """Return a gate whose labeler is the folder's ``optimize.labeler``, through which the preflight tests it.

    Args:
        labeler: The folder's ``optimize.labeler``.

    Returns:
        The gate, with an option for the preflight's step and one left to the LLM.
    """
    entry = {
        "calls": "every_call",
        "label": "llm",
        "labeler": labeler_entry(labeler),
        "options": [{"id": "thanks", "reply": "Glad it helped."}, {"id": "anything_else"}],
    }
    return parse_gates(yaml.safe_dump({"gates": {DEFAULT_LABELER_GATE: entry}}), LABELER_FILE)[0]


async def preflight(
    gates: Sequence[Gate], labeler: Labelers = default_labelers, default: Labeler | None = None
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
    reasons: list[str] = []
    dollars = 0.0
    tested = {(gate.labeler.provider, gate.labeler.model) for gate in gates if gate.labeler is not None}
    extra = [] if default is None or (default.provider, default.model) in tested else [default_labeler_gate(default)]
    for gate in [*gates, *extra]:
        if gate.labeler is None:
            continue
        try:
            answered = await ask_labeler(labeler(gate), gate, gate.options, PREFLIGHT_STEP, PREFLIGHT_STEP)
        except StructuredOutputException:
            # An answer in another shape shows the labeler is up, which is all the test call asks.
            continue
        except Exception as error:  # noqa: BLE001 -- any failure of the test call is the reason the update stops
            whose = (
                "the folder's labeler, optimize.labeler," if gate in extra else f"the labeler of the gate {gate.name}"
            )
            reasons.append(f"{whose} didn't answer a test call ({type(error).__name__}: {error})")
            continue
        dollars += labeler_dollars(gate.labeler, answered.tokens) or 0.0
    return reasons, dollars


def agent_prompts(records: Iterable[RunRecord]) -> list[tuple[str, list[str]]]:
    """Return each distinct system prompt the runs recorded, with the runs that had it, in their order.

    Args:
        records: The runs' records.

    Returns:
        Each prompt and the ids of its runs, none when no run recorded one.
    """
    found: dict[str, list[str]] = {}
    for record in records:
        prompt = next((call.system_prompt for call in record.calls if call.system_prompt), None)
        if prompt:
            found.setdefault(prompt, []).append(record.run)
    return list(found.items())


def prompt_text(prompts: Sequence[tuple[str, list[str]]]) -> str:
    """Return ``agent_prompt.md``, the one prompt, or each prompt under a heading naming its runs.

    Args:
        prompts: What ``agent_prompts`` returned, which isn't empty.

    Returns:
        The file's text.
    """
    if len(prompts) == 1:
        return f"# The agent's instructions\n\n{prompts[0][0].strip()}\n"
    sections = [f"## Runs {', '.join(runs)}\n\n{prompt.strip()}\n" for prompt, runs in prompts]
    header = (
        f"# The agent's instructions\n\nThe recorded runs had {len(prompts)} system prompts, each under its runs.\n\n"
    )
    return header + "\n".join(sections)


def rubric_text(prompts: Sequence[tuple[str, list[str]]]) -> str:
    """Return ``review.md``, whose instructions item is left out when no run recorded its system prompt.

    Args:
        prompts: What ``agent_prompts`` returned.

    Returns:
        The file's text.
    """
    items = [_RIGHT]
    if prompts:
        which = ", the section for the runs whose steps the option takes" if len(prompts) > 1 else ""
        items.append(_INSTRUCTIONS.format(which=which))
    items += [_CHANGES, _ONE_RUN]
    return _RUBRIC.format(items="\n".join(f"{number}. {item}" for number, item in enumerate(items, 1)))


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
        return self.files / CACHE_FILE

    @property
    def details(self) -> Path:
        """The folder of each score check's per-gate lines and logging, ``<iteration>.txt``."""
        return self.files / "score"

    @property
    def current(self) -> Path:
        """The gates file and the decision points file as they were when the update started."""
        return self.files / "current"

    @property
    def config(self) -> Path:
        """The score check's ``score.json``."""
        return self.files / "score.json"

    @property
    def log(self) -> Path:
        """What ``autohelix run`` printed."""
        return self.files / "autohelix.log"


def flags_of(stats: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the flagged gates of ``stats.json``, as ``score.json``'s ``flagged`` gives them.

    Args:
        stats: ``stats.json``'s content, whose ``flagged`` entries are each of a gate's live version.

    Returns:
        For each gate with a flag, its ``gate``, its live ``version``, and the ``options`` its flags
        name, none for a gate whose only flags are a stop's.
    """
    found: list[dict[str, object]] = []
    for name, entry in stats.items():
        if not isinstance(entry, Mapping):
            continue
        typed = cast("Mapping[str, object]", entry)
        flags = typed.get("flagged")
        version = typed.get("live_version")
        if not isinstance(flags, list) or not flags or not version:
            continue
        options = sorted(
            {
                str(cast("Mapping[str, object]", flag)["option"])
                for flag in cast("list[object]", flags)
                if isinstance(flag, Mapping) and cast("Mapping[str, object]", flag).get("option")
            }
        )
        found.append({"gate": name, "version": str(version), "options": options})
    return found


def prepare_scratch(
    folder: Path,
    config: Config,
    runs: Runs,
    stats: Mapping[str, object],
    snapshot: Mapping[str, str],
    python: str = sys.executable,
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
    settings = config.optimize
    base = Store(folder).folder / STATE / OPTIMIZE_DIR
    update, previous = base / UPDATE_DIR, base / PREVIOUS_DIR
    if update.exists():
        shutil.rmtree(previous, ignore_errors=True)
        update.rename(previous)
    scratch = Scratch(update / REPO_DIR, update / "files")
    scratch.repo.mkdir(parents=True)
    scratch.current.mkdir(parents=True)
    for name, text in snapshot.items():
        for root in (scratch.repo, scratch.current):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
    write_transcripts(runs.read, scratch.repo / "transcripts")
    write_stats(scratch.repo, stats)
    (scratch.repo / "SKILL.md").write_text(skill_text(), encoding="utf-8")
    if settings.labeler is not None:
        (scratch.repo / LABELER_FILE).write_text(labeler_text(settings.labeler), encoding="utf-8")
    prompts = agent_prompts(runs.read)
    if prompts:
        (scratch.repo / PROMPT_FILE).write_text(prompt_text(prompts), encoding="utf-8")
    if settings.review_fixed_text and settings.reviewer_question is None:
        (scratch.repo / RUBRIC_FILE).write_text(rubric_text(prompts), encoding="utf-8")
    kept = base / CACHE_FILE
    if kept.is_file():
        shutil.copyfile(kept, scratch.cache)
    score = {
        "folder": str(folder),
        "current": str(scratch.current),
        "read": [record.run for record in runs.read],
        "scored": [record.run for record in runs.scored],
        "stats": str(scratch.repo / "stats.json"),
        "cache": str(scratch.cache),
        "details": str(scratch.details),
        "settings": {
            "horizon_runs": settings.horizon_runs,
            "assumed_answer_rate": settings.assumed_answer_rate,
            "expected_compiles": settings.expected_compiles,
        },
        "live_change_margin": settings.live_change_margin,
        "min_gain_se": settings.min_gain_se,
        "bootstrap_samples": settings.bootstrap_samples,
        "flagged": flags_of(stats),
    }
    scratch.config.write_text(json.dumps(score, indent=1) + "\n", encoding="utf-8")
    experiment = scratch.repo / "autohelix" / EXPERIMENT
    experiment.mkdir(parents=True)
    found = autohelix_config(scratch, config, python, autohelix)
    (experiment / "config.yaml").write_text(yaml.safe_dump(found, sort_keys=False, width=1000), encoding="utf-8")
    _commit(scratch.repo)
    return scratch


def skill_text() -> str:
    """Return the agent's instructions, this package's ``skill.md``, which the scratch repository holds as ``SKILL.md``.

    Returns:
        The text.
    """
    return resources.files(__package__).joinpath("skill.md").read_text(encoding="utf-8")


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
    settings = config.optimize
    runner = shlex.quote(python)
    where = shlex.quote(str(scratch.config))
    score = f"{runner} -m ai_functions.experimental.jit.optimize.score --config {where}"
    report = f"{runner} -m ai_functions.experimental.jit.optimize.coverage --config {where}"
    checks: list[dict[str, object]] = [{"command": score, "timeout": "30m"}]
    if settings.review_fixed_text:
        checks.append({"command": review_command(settings, autohelix), "timeout": "20m"})
    return {
        "goal": GOAL,
        "scope": {"editable": [config.gates, config.decision_points]},
        "gates": checks,
        "observe": [{"name": "coverage", "command": report, "timeout": "30m"}],
        "agent": {"cli": settings.agent_cli, "model": settings.agent_model, **_agent_limits(settings)},
    }


def _agent_limits(settings: OptimizeSettings) -> dict[str, object]:
    """Return the AutoHelix agent settings that bound each try, its dollars for Claude Code, else its time."""
    if settings.agent_cli == "claude-code":
        return {"extra_args": ["--max-budget-usd", f"{try_dollars(settings):.2f}"]}
    return {"timeout": f"{max(int(settings.max_time), 60)}s"}


def try_dollars(settings: OptimizeSettings) -> float:
    """Return the dollars one try of Claude Code may spend, ``max_dollars / max_tries`` rounded down to the cent.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        The try's budget.
    """
    return math.floor(settings.max_dollars * 100 / settings.max_tries) / 100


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
    if settings.agent_cli != "claude-code" or settings.max_tries == 1:
        return settings.max_dollars
    return round(settings.max_dollars - try_dollars(settings), 2)


def agent_clis(settings: OptimizeSettings) -> list[str]:
    """Return the coding agents an update runs, its agent's and, under ``review_fixed_text``, the reviewer's.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        Each agent's CLI, once, the agent's first.
    """
    clis = [settings.agent_cli]
    if settings.review_fixed_text and settings.review_cli not in clis:
        clis.append(settings.review_cli)
    return clis


def agent_command(cli: str) -> str:
    """Return what starts a coding agent, as AutoHelix finds it, ``$AUTOHELIX_<CLI>_CMD`` or else its program's name.

    Args:
        cli: The agent's CLI, one of ``AGENT_CLIS``.

    Returns:
        The command, a path or a name to look up on the ``PATH``.
    """
    return os.environ.get(agent_variable(cli)) or AGENT_PROGRAMS[cli]


def agent_variable(cli: str) -> str:
    """Return the environment variable that names a coding agent's command, such as ``AUTOHELIX_CODEX_CMD``.

    Args:
        cli: The agent's CLI, one of ``AGENT_CLIS``.

    Returns:
        The variable's name.
    """
    return f"AUTOHELIX_{cli.upper().replace('-', '_')}_CMD"


def missing_agents(settings: OptimizeSettings) -> list[str]:
    """Return why each coding agent an update runs can't be started, none when every one can.

    Args:
        settings: The JIT folder's ``optimize`` settings.

    Returns:
        One reason per agent whose command isn't found, naming the command and its variable.
    """
    return [
        f"{cli} runs as {agent_command(cli)!r}, which isn't found (install it, or set {agent_variable(cli)})"
        for cli in agent_clis(settings)
        if shutil.which(agent_command(cli)) is None
    ]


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
    if "claude-code" not in agent_clis(settings):
        return {}
    return {"CLAUDE_CODE_USE_BEDROCK": os.environ.get("CLAUDE_CODE_USE_BEDROCK", "1")}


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
    args = [autohelix, "ask"]
    if settings.reviewer_question is None:
        args += ["--rubric", RUBRIC_FILE, "--yes", REVIEW_YES, "--no", REVIEW_NO]
    args += ["--cli", settings.review_cli, "--model", settings.review_model]
    args += ["--", settings.reviewer_question or REVIEW_QUESTION]
    return shlex.join(args)


def _commit(repo: Path) -> None:
    """Make ``repo`` a git repository with one commit of everything in it, as AutoHelix needs a clean checkout.

    The commit is never signed and runs no hooks, whatever the user's git config says, since a signing
    key that asks for a passphrase, or a global hook, would stop the update.
    """
    environment = {
        **os.environ,
        "GIT_AUTHOR_NAME": "jit optimize",
        "GIT_AUTHOR_EMAIL": "jit-optimize@localhost",
        "GIT_COMMITTER_NAME": "jit optimize",
        "GIT_COMMITTER_EMAIL": "jit-optimize@localhost",
    }
    quiet = ["-c", "commit.gpgsign=false", "-c", f"core.hooksPath={os.devnull}"]
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "The current gates"]):
        subprocess.run(["git", *quiet, *args], cwd=repo, check=True, capture_output=True, env=environment)  # noqa: S603, S607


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
    kept: int = 0
    tries: int = 0
    dollars: float = 0.0
    cost_incomplete: bool = False
    model: str | None = None
    stop: str | None = None
    rejections: tuple[str, ...] = ()
    output: str = ""
    kept_iteration: int | None = None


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
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("ab") as file:
        process = await asyncio.create_subprocess_exec(
            *args, cwd=cwd, env={**os.environ, **env}, stdout=file, stderr=subprocess.STDOUT, start_new_session=True
        )
        if pid_file is not None:
            record = {"pgid": process.pid, "started": process_start(process.pid), "cwd": str(cwd)}
            pid_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
        try:
            return await process.wait()
        except asyncio.CancelledError:
            # The agent AutoHelix started is in the group too, so killing the group stops its spending.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()
            raise


def process_start(pid: int) -> str | None:
    """Return when a process started, as ``ps`` gives it, or ``None`` when no process has the id.

    Args:
        pid: The process's id.

    Returns:
        Its start time, which tells it from a later process given the same id.
    """
    return _ps(pid, "lstart=")


def process_command(pid: int) -> str | None:
    """Return a process's command line, as ``ps`` gives it, or ``None`` when no process has the id.

    Args:
        pid: The process's id.

    Returns:
        The command line.
    """
    return _ps(pid, "command=")


def group_members(group: int) -> list[int]:
    """Return the ids of a process group's processes, as ``pgrep`` lists them.

    Args:
        group: The process group's id.

    Returns:
        Their ids.
    """
    listed = subprocess.run(  # noqa: S603 -- pgrep with fixed arguments and a group id
        ["pgrep", "-g", str(group)],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return [int(word) for word in listed.stdout.split() if word.isdigit()]


def process_cwd(pid: int) -> str | None:
    """Return a process's working directory, or ``None`` when it can't be read.

    Linux gives it in ``/proc``, and other systems, such as macOS, through ``lsof``.

    Args:
        pid: The process's id.

    Returns:
        The working directory.
    """
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        pass
    shown = subprocess.run(  # noqa: S603 -- lsof with fixed arguments and a process id
        ["lsof", "-a", "-d", "cwd", "-p", str(pid), "-Fn"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    names = [line[1:] for line in shown.stdout.splitlines() if line.startswith("n")]
    return names[0] if names else None


def _ps(pid: int, field_name: str) -> str | None:
    """Return one of ``ps``'s fields of a process, or ``None`` when it has none."""
    shown = subprocess.run(  # noqa: S603 -- ps with fixed arguments and a process id
        ["ps", "-o", field_name, "-p", str(pid)],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    text = shown.stdout.strip()
    return text if shown.returncode == 0 and text else None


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
    env = agent_environment(settings)
    args = [command, "run", EXPERIMENT, "-n", str(settings.max_tries), "--cost", f"{run_dollars(settings):g}"]
    args += ["--time", f"{max(int(settings.max_time), 60)}s", "--no-report", "--path", str(scratch.repo)]
    code = await run_command(args, scratch.repo, env, scratch.log, scratch.files / PID_FILE)
    output = scratch.log.read_text(encoding="utf-8", errors="replace")[-4000:] if scratch.log.is_file() else ""
    viewed = subprocess.run(  # noqa: S603 -- the autohelix command with fixed arguments
        [command, "view", "--json", "--path", str(scratch.repo)],
        cwd=scratch.repo,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **env},
    )
    try:
        listed = cast("Mapping[str, object]", json.loads(viewed.stdout))
        runs = cast("Sequence[object]", listed.get("runs") or [])
    except (ValueError, AttributeError):
        runs = []
    if not runs:
        return RunOutcome(code, None, output=output)
    run = cast("Mapping[str, object]", runs[0])
    progress = cast("Mapping[str, object]", run.get("progress") or {})
    agent = cast("Mapping[str, object]", run.get("agent") or {})
    status = cast("Mapping[str, object]", run.get("status") or {})
    stop = cast("Mapping[str, object]", status.get("stop_reason") or {})
    run_id = str(run.get("id"))
    history = scratch.repo / ".autohelix" / "runs" / run_id / "history.jsonl"
    return RunOutcome(
        exit_code=code,
        run_id=run_id,
        kept=int(cast("int", run.get("accepted") or 0)),
        tries=int(cast("int", progress.get("iterations") or 0)),
        dollars=float(cast("float", progress.get("cost_usd") or 0.0)),
        cost_incomplete=bool(progress.get("cost_incomplete")),
        model=None if agent.get("model") is None else str(agent.get("model")),
        stop=None if not stop else str(stop.get("detail") or stop.get("kind")),
        rejections=_rejections(history),
        output=output,
        kept_iteration=_kept_iteration(history),
    )


def _history(path: Path) -> list[Mapping[str, object]]:
    """Return the records of a run's ``history.jsonl``, passing over a line that isn't a JSON object."""
    found: list[Mapping[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        try:
            parsed: object = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, Mapping):
            found.append(cast("Mapping[str, object]", parsed))
    return found


def _kept_iteration(history: Path) -> int | None:
    """Return the last kept try's iteration, from the run's ``history.jsonl``, or ``None``."""
    kept: int | None = None
    for record in _history(history):
        number = record.get("iteration")
        if record.get("accepted") is True and isinstance(number, int) and number > 0:
            kept = number
    return kept


def _rejections(history: Path) -> tuple[str, ...]:
    """Return why each rejected try was rejected, from the run's ``history.jsonl``.

    A failed score check gives the last line of its output, a reviewer's no (exit 1) ``REVIEWER_SAID_NO``
    with its reason, a reviewer that gave no valid answer (exit 2) ``REVIEWER_COULDNT``, and a failed or
    timed out agent call ``AGENT_FAILED``.
    """
    found: list[str] = []
    for record in _history(history):
        if record.get("iteration") in (0, None) or record.get("accepted"):
            continue
        if record.get("agent_error"):
            found.append(AGENT_FAILED)
            continue
        checks = [cast("Mapping[str, object]", check) for check in cast("Sequence[object]", record.get("gates") or [])]
        failed = next(((index, check) for index, check in enumerate(checks) if check.get("passed") is False), None)
        if failed is None:
            continue
        index, check = failed
        said = [part for part in str(check.get("output") or "").splitlines() if part.strip()]
        if index == 0:
            found.append(said[-1] if said else "the score check failed")
        elif check.get("return_code") == 2:
            found.append(REVIEWER_COULDNT)
        else:
            found.append(f"{REVIEWER_SAID_NO}: {said[-1]}" if said else REVIEWER_SAID_NO)
    return tuple(found)


def scored_lines(scratch: Scratch, outcome: RunOutcome) -> list[str]:
    """Return the kept try's unit and per-gate lines, which its score check wrote beside the repository.

    Args:
        scratch: Where the run happened.
        outcome: What the run did.

    Returns:
        The lines, each marked as of the scored runs, or none when the try or its file is missing.
    """
    if outcome.kept_iteration is None:
        return []
    path = scratch.details / f"{outcome.kept_iteration}.txt"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return [f"on the scored runs, {line}" for line in lines if line.startswith("unit: ") or ": saves " in line]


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
    if outcome.run_id is None:
        return None
    folder = scratch.repo / ".autohelix" / "runs" / outcome.run_id / "notes"
    files = sorted(path for path in folder.rglob("*") if path.is_file()) if folder.is_dir() else []
    parts = [
        f"{path.relative_to(folder)}:\n{path.read_text(encoding='utf-8', errors='replace').strip()}" for path in files
    ]
    text = redact_run_data("\n\n".join(part for part in parts if part.strip()), run_text(runs), allowed, gates).strip()
    if not text:
        return None
    if len(text) > NOTES_LIMIT:
        text = text[:NOTES_LIMIT] + f"\n(cut here, at {NOTES_LIMIT} of {len(text)} characters)"
    return text


def kept_file(scratch: Scratch, outcome: RunOutcome, name: str) -> str | None:
    """Return a file as the run's last kept try has it, from its run's ref, or ``None`` when that try has none.

    Args:
        scratch: Where the run happened.
        outcome: What the run did.
        name: The file, a path in the repository.

    Returns:
        The file's text, or ``None``.
    """
    ref = f"refs/autohelix/{outcome.run_id}" if outcome.run_id else "HEAD"
    shown = subprocess.run(  # noqa: S603 -- git with fixed arguments and a ref and path of our own
        ["git", "show", f"{ref}:{name}"],  # noqa: S607
        cwd=scratch.repo,
        capture_output=True,
        text=True,
        check=False,
    )
    return shown.stdout if shown.returncode == 0 else None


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
    lines = [
        f"AutoHelix kept {outcome.kept} of {outcome.tries} tries (at most {settings.max_tries}), and spent "
        f"${outcome.dollars:.2f}{'+' if outcome.cost_incomplete else ''} of ${settings.max_dollars:.2f}"
        f"{' (some calls it could not price)' if outcome.cost_incomplete else ''}; "
        f"its agent ran on {outcome.model or 'a model it did not report'}",
    ]
    if settings.review_fixed_text:
        question = "its own question" if settings.reviewer_question else "the default question and review.md"
        lines.append(f"a reviewer, {settings.review_cli} on {settings.review_model}, checked each try, with {question}")
    if outcome.stop:
        lines.append(f"it stopped: {outcome.stop}")
    kinds: dict[str, int] = {}
    for reason in outcome.rejections:
        kind = next((prefix for prefix in REASON_KINDS if reason.startswith(prefix)), reason)
        kinds[kind] = kinds.get(kind, 0) + 1
    lines += [f"rejected {count} times: {kind}" for kind, count in kinds.items()]
    for change in changes:
        if change.kinds == ("unchanged",):
            continue
        live = (
            f" (live {change.live}, whose model will be retrained)"
            if change.live and (CHANGED in change.kinds or REMOVED in change.kinds)
            else (f" (live {change.live})" if change.live else "")
        )
        lines.append(f"{', '.join(change.kinds)}: {change.name}{live}")
    lines += diffs
    lines.append(GUARD_NOTE)
    return lines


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
    before = {loaded.gate.name: loaded.gate for loaded in current}
    after = {loaded.gate.name: loaded.gate for loaded in revised}
    found: list[tuple[bool, str]] = []
    for change in changes:
        if FIXED not in change.kinds:
            continue
        old = {option.id: option for option in before[change.name].options}
        new = {option.id: option for option in after[change.name].options}
        for option in change.fixed:
            line = f"REVIEW fixed text of {change.name}.{option}: {_effect(old[option])!r} -> {_effect(new[option])!r}"
            found.append((change.live is None, line))
    return [line for _, line in sorted(found, key=lambda item: item[0])]


def _effect(option: object) -> object:
    """Return an option's fixed reply, or its fixed call as its name and input."""
    reply = getattr(option, "reply", None)
    call = getattr(option, "tool_call", None)
    return reply if reply is not None else (None if call is None else {"name": call.name, "input": dict(call.input)})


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
    outcome: str = ""
    end: str = FAILED
    proposal: str | None = None
    dollars: dict[str, float] = field(default_factory=lambda: {"autohelix": 0.0, "preflight": 0.0, "backfill": 0.0})
    cost_incomplete: bool = False


class UpdateRefused(RuntimeError):
    """An update that couldn't start, such as one whose folder another update holds."""


async def optimize(
    folder: Path,
    trigger: str = "by hand",
    labeler: Labelers = default_labelers,
    autohelix: str = "autohelix",
    say: Callable[[str], None] = print,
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
    if shutil.which(autohelix) is None:
        raise UpdateRefused(f"jit optimize runs AutoHelix, which isn't installed here; {INSTALL} installs it")
    config = load_config(folder)
    if missing := missing_agents(config.optimize):
        raise UpdateRefused(f"jit optimize can't start its agents: {'; '.join(missing)}")
    store = Store(folder)
    lock = filelock.FileLock(str(store.folder / STATE / LOCK_FILE))
    try:
        lock.acquire(timeout=0)
    except filelock.Timeout as error:
        raise UpdateRefused(f"another update of {folder} is running, since it holds {LOCK_FILE}") from error
    try:
        return await _update(folder, config, store, trigger, labeler, autohelix, say)
    finally:
        lock.release()


async def _update(
    folder: Path,
    config: Config,
    store: Store,
    trigger: str,
    labeler: Labelers,
    autohelix: str,
    say: Callable[[str], None],
) -> Update:
    """Run the update that ``optimize`` holds the lock of, logging how it started and ended."""
    settings = config.optimize
    bases = file_hashes(folder)
    snapshot = {
        name: (folder / name).read_text(encoding="utf-8")
        for name in (config.gates, config.decision_points)
        if (folder / name).is_file()
    }
    gates_text = snapshot.get(config.gates)
    if gates_text is not None and not store.is_applied(gates_text):
        raise UpdateRefused(
            f"{config.gates} isn't the applied gates file, so its runs and stats don't match it; "
            f"`python -m ai_functions.experimental.jit check {shlex.quote(str(folder))}` checks and applies it"
        )
    chosen = choose_runs(folder, settings)
    counts = (
        {"read": 0, "scored": 0}
        if isinstance(chosen, str)
        else {"read": len(chosen.read), "scored": len(chosen.scored)}
    )
    limits = {"max_tries": settings.max_tries, "max_dollars": settings.max_dollars, "max_time": settings.max_time}
    stop_file = store.folder / STATE / OPTIMIZE_DIR / STOP_FILE
    # A request left from an update that ended before the runner's signal reached it is no request of this one.
    stop_file.unlink(missing_ok=True)
    update = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
    store.log(STARTED, update=update, trigger=trigger, runs=counts, limits=limits)
    found = Update()
    try:
        await _steps(folder, config, store, chosen, snapshot, bases, labeler, autohelix, say, found)
    except asyncio.CancelledError:
        by_runner = stop_file.is_file()
        stop_file.unlink(missing_ok=True)
        found.end = STOPPED_BY_RUNNER if by_runner else CANCELLED
        found.outcome = ("stopped by the runner" if by_runner else "cancelled") + ", with no proposal"
        found.proposal = None
        found.lines.append(f"no update: it was {found.outcome}")
        raise
    except Exception as error:
        found.end, found.outcome = FAILED, f"failed ({type(error).__name__}: {error}), with no proposal"
        raise
    finally:
        store.log(
            ENDED,
            update=update,
            end=found.end,
            outcome=found.outcome,
            proposal=found.proposal,
            dollars=dict(found.dollars),
            cost_incomplete=found.cost_incomplete,
        )
    return found


async def _steps(
    folder: Path,
    config: Config,
    store: Store,
    chosen: Runs | str,
    snapshot: Mapping[str, str],
    bases: Mapping[str, str | None],
    labeler: Labelers,
    autohelix: str,
    say: Callable[[str], None],
    found: Update,
) -> None:
    """Run an update's steps from its chosen runs on, filling in ``found``."""
    settings = config.optimize

    def stop(why: str) -> None:
        found.end = NO_UPDATE
        found.outcome = f"no update: {why}"
        found.lines.append(found.outcome)

    if isinstance(chosen, str):
        return stop(chosen)
    gates_text = snapshot.get(config.gates)
    before = gates_file(folder, gates_text, config).gates if gates_text is not None else ()
    reasons, found.dollars["preflight"] = await preflight(
        [loaded.gate for loaded in before], labeler, config.optimize.labeler
    )
    if reasons:
        return stop("it couldn't judge its runs, since " + "; ".join(reasons))
    stats = gate_stats(folder, config, settings.min_live_runs) if before else {}
    scratch = await asyncio.to_thread(
        prepare_scratch, folder, config, chosen, stats, snapshot, sys.executable, autohelix
    )
    say(
        f"jit optimize: AutoHelix is running on {len(chosen.read)} read and {len(chosen.scored)} scored runs, with up "
        f"to {settings.max_tries} tries and ${settings.max_dollars:.2f}. To follow it, run this in another terminal:\n"
        f"  {follow_command(scratch.repo, autohelix)}"
    )
    outcome = await run_autohelix(scratch, settings, autohelix)
    kept_cache = store.folder / STATE / OPTIMIZE_DIR / CACHE_FILE
    if scratch.cache.is_file():
        # The update's answers in another shape stay out, so that the next update asks again.
        answers = kept_answers(json.loads(scratch.cache.read_text(encoding="utf-8")))
        kept_cache.write_text(json.dumps(answers, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    found.dollars["autohelix"] = outcome.dollars
    found.cost_incomplete = outcome.cost_incomplete
    if outcome.run_id is None:
        return stop(f"AutoHelix made no run (exit {outcome.exit_code}): {outcome.output.strip()[-500:]}")
    kept = {
        name: text
        for name in (config.gates, config.decision_points)
        if (text := kept_file(scratch, outcome, name) if outcome.kept else None) is not None
    }
    patterned = [loaded.gate for loaded in before]
    revised: tuple[LoadedGate, ...] = ()
    if config.gates in kept:
        kept_folder = scratch.files / "kept"
        for name in (config.gates, config.decision_points):
            text = kept.get(name, snapshot.get(name))
            if text is not None:
                (kept_folder / name).parent.mkdir(parents=True, exist_ok=True)
                (kept_folder / name).write_text(text, encoding="utf-8")
        try:
            revised = gates_file(kept_folder, kept[config.gates], config).gates
            patterned += [loaded.gate for loaded in revised]
        except ConfigError:
            revised = ()
    notes = agent_notes(scratch, outcome, chosen.every, config.allowed_fixed_values, patterned)
    told = [f"the agent's notes, for the person reviewing:\n{notes}"] if notes else []
    if not outcome.kept or config.gates not in kept:
        found.lines += [*note_lines(outcome, settings, [], [])[:-1], *told]
        return stop("AutoHelix kept no try" if not outcome.kept else "the kept try has no gates file")
    # A file the kept try left as it was isn't part of the proposal.
    kept = {name: text for name, text in kept.items() if snapshot.get(name) != text}
    if not kept:
        found.lines += [*note_lines(outcome, settings, [], [])[:-1], *told]
        return stop("the kept try changes nothing")
    live = live_versions(stats, (loaded.gate.name for loaded in before))
    changes = gate_changes(before, revised, live)
    lines = note_lines(outcome, settings, changes, fixed_diffs(before, revised, changes))
    # The kept try's numbers on the scored runs go just before the closing sentence on how they were kept apart.
    lines[-1:-1] = [*scored_lines(scratch, outcome), *told]
    proposal = store.propose(kept, "\n".join(lines) + "\n", bases=bases)
    found.proposal = proposal.id
    found.lines += lines
    names = [change.name for change in changes if ADDED in change.kinds or CHANGED in change.kinds]
    if names:
        cache: dict[str, str | bool | None] = (
            json.loads(kept_cache.read_text(encoding="utf-8")) if kept_cache.is_file() else {}
        )
        parts = [*(("read", record) for record in chosen.read), *(("scored", record) for record in chosen.scored)]
        filled = await backfill(revised, names, parts, store.proposal_labels(proposal.id), labeler, cache)
        kept_cache.write_text(json.dumps(cache, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        found.dollars["backfill"] = filled.labeler_dollars
        counts = ", ".join(f"{filled.rows.get(name, 0)} for {name}" for name in names)
        found.lines.append(f"backfilled labels from the update's runs ({counts}), which train the gates once approved")
    found.end, found.outcome = PROPOSED, f"proposed {proposal.id}"
    if settings.auto_approve:
        from ..review import ReviewError, approve  # the review module reads the optimize package's backfill

        try:
            found.lines += approve(folder, proposal.id)
        except ReviewError as error:
            # A proposal that auto-approve refuses, such as one a hand edit made stale, waits for a person.
            found.outcome = f"proposed {proposal.id}, which auto-approve refused, so it waits for a person ({error})"
            found.lines.append(f"auto-approve refused the proposal {proposal.id}, so it waits for a person ({error})")
        else:
            found.end, found.outcome = APPROVED, f"proposed and approved {proposal.id}"
            return None
    where = shlex.quote(str(folder))
    found.lines += [
        "This update waits for your review. Run one of these:",
        f"  To see what it changes:    python -m ai_functions.experimental.jit diff {where} {proposal.id}",
        f"  To use the new gates:      python -m ai_functions.experimental.jit approve {where} {proposal.id}",
        f"  To keep the current gates: python -m ai_functions.experimental.jit reject {where} {proposal.id}",
    ]
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``jit optimize <folder>``, one update of a JIT folder's gates now.

    Args:
        argv: The command's arguments, ``sys.argv[1:]`` by default.

    Returns:
        0 when the update ran, whether or not it proposed anything, and 1 when it couldn't start or
        was cancelled.
    """
    parser = argparse.ArgumentParser(prog="python -m ai_functions.experimental.jit optimize", description=main.__doc__)
    parser.add_argument("folder", type=Path, help="the JIT folder")
    parser.add_argument("--trigger", default="by hand", help="what started the update, for the log")
    args = parser.parse_args(argv)
    previous = signal.getsignal(signal.SIGTERM)
    # A SIGTERM, as the runner sends when it stops, cancels the update, which then kills AutoHelix's group.
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        found = asyncio.run(optimize(args.folder, args.trigger))
    except (UpdateRefused, ConfigError) as error:
        print(f"jit optimize: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("jit optimize: stopped, so it makes no proposal", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    print("\n".join(found.lines))
    return 0


def _interrupt(signum: int, frame: object) -> None:
    """Turn a SIGTERM into the ``KeyboardInterrupt`` that cancels the update."""
    raise KeyboardInterrupt
