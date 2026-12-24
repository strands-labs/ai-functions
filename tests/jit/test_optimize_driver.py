"""``jit optimize``: its settings, the runs an update uses, its scratch repository, and an update end to end.

Runs are written as run records by hand, AutoHelix is a stand-in script on the ``PATH`` that follows
a plan, and the labeler is a stand-in, so no test calls a model.
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from decision_helpers import FIXTURES, PYTHON_SHEBANG
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult
from strands.types.exceptions import StructuredOutputException
from test_gates_runtime import OPTIONS, REBOOT, STEP, write_folder
from test_optimize_score import asks, call, record, result, user, write_record

from ai_functions.experimental.jit import review
from ai_functions.experimental.jit.config import DEFAULT_AGENT_MODEL, ConfigError, OptimizeSettings, load_config
from ai_functions.experimental.jit.decision.registry import Registry, Version
from ai_functions.experimental.jit.gates import load_gates, parse_gates
from ai_functions.experimental.jit.gates.labels import STEP_ID
from ai_functions.experimental.jit.optimize import driver
from ai_functions.experimental.jit.optimize import score as score_module
from ai_functions.experimental.jit.optimize.conversations import transcript
from ai_functions.experimental.jit.optimize.driver import (
    ENDED,
    GUARD_NOTE,
    INSTALL,
    REVIEW_QUESTION,
    STARTED,
    Runs,
    UpdateRefused,
    choose_runs,
    flags_of,
    optimize,
    preflight,
    prepare_scratch,
)
from ai_functions.experimental.jit.records import RunRecord
from ai_functions.experimental.jit.store import Store

FAKE_AUTOHELIX = """{shebang}
import json, os, subprocess, sys
from pathlib import Path

args = sys.argv[1:]
plan = json.loads(Path(os.environ["FAKE_AUTOHELIX_PLAN"]).read_text())
repo = Path(args[args.index("--path") + 1])
runs = repo / ".autohelix" / "runs"
names = {{"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}}
env = {{**os.environ, **names}}


def git(*more):
    subprocess.run(["git", *more], cwd=repo, check=True, capture_output=True, env=env)


if args[0] == "run":
    Path(os.environ["FAKE_AUTOHELIX_CALLS"]).write_text(
        json.dumps({{"args": args, "bedrock": os.environ.get("CLAUDE_CODE_USE_BEDROCK")}})
    )
    if plan.get("fail"):
        print("refused: the checkout isn't clean")
        sys.exit(1)
    if plan.get("hang"):
        # An agent of its own that keeps running, as Claude Code would.
        agent = subprocess.Popen(["sleep", "600"])
        Path(os.environ["FAKE_AUTOHELIX_PIDS"]).write_text(json.dumps([os.getpid(), agent.pid]))
        agent.wait()
    for name, text in plan.get("hand_edits", {{}}).items():
        Path(name).write_text(text)
    # The checks add the labeler's answers to the cache beside the repository.
    cache = repo.parent / "files" / "labels.json"
    answers = json.loads(cache.read_text()) if cache.exists() else {{}}
    cache.write_text(json.dumps({{**answers, "asked in this run": "other_message", **plan.get("cached", {{}})}}))
    run_id = "20261220-1200-jit-abcd"
    folder = runs / run_id
    folder.mkdir(parents=True)
    (repo / ".git" / "info" / "exclude").write_text(".autohelix/\\n")
    kept = 0
    history = [{{"iteration": 0, "accepted": True, "gates": []}}]
    for number, attempt in enumerate(plan["tries"], 1):
        if attempt.get("kept"):
            for name, text in attempt["files"].items():
                (repo / name).write_text(text)
            git("add", "-A")
            git("commit", "-q", "--allow-empty", "-m", f"try {{number}}")
            git("update-ref", f"refs/autohelix/{{run_id}}", "HEAD")
            kept += 1
            scored = repo.parent / "files" / "score"
            scored.mkdir(parents=True, exist_ok=True)
            detail = "unit: dollars (every step's model call recorded its tokens)\\nnext_step: saves 0.2 per run\\n"
            (scored / f"{{number}}.txt").write_text(detail)
            history.append({{"iteration": number, "accepted": True, "gates": [{{"passed": True}}]}})
        elif attempt.get("agent_error"):
            history.append({{"iteration": number, "accepted": False, "agent_error": "timed out", "gates": []}})
        elif attempt.get("reviewer"):
            code = 2 if attempt["reviewer"] == "none" else 1
            checks = [{{"passed": True}}, {{"passed": False, "return_code": code, "output": attempt.get("reason", "")}}]
            history.append({{"iteration": number, "accepted": False, "gates": checks}})
        else:
            output = "##autohelix[savings=0.1]\\n" + attempt["reason"] + "\\n"
            history.append({{"iteration": number, "accepted": False, "gates": [{{"passed": False, "output": output}}]}})
    (folder / "history.jsonl").write_text("".join(json.dumps(item) + "\\n" for item in history))
    found = {{
        "id": run_id,
        "accepted": kept,
        "progress": {{
            "iterations": len(plan["tries"]), "cost_usd": plan["cost"], "cost_incomplete": plan.get("incomplete", False)
        }},
        "agent": {{"model": "a-model"}},
        "status": {{"stop_reason": {{"kind": "budget", "detail": "the iterations ran out"}}}},
    }}
    (folder / "fake.json").write_text(json.dumps(found))
    if plan.get("notes"):
        (folder / "notes").mkdir()
        (folder / "notes" / "recommendations.md").write_text(plan["notes"])
elif args[0] == "view":
    found = [json.loads(path.read_text()) for path in runs.glob("*/fake.json")] if runs.is_dir() else []
    print(json.dumps({{"schema": 1, "runs": found}}))
"""


def gate(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


def gates_text(entry: dict[str, object]) -> str:
    return yaml.safe_dump({"gates": {STEP: entry}}, sort_keys=False)


def reboot_run(run: str, session: str | None = None, task: str = "no signal") -> RunRecord:
    """A run whose first step sends the reboot message, and whose second answers in its own words."""
    first = [user(f"No signal, run {run}.")]
    second = [*first, asks("send_message_to_user", {"message": REBOOT}, "t11"), result("Done.", "t11")]
    return replace_task(
        record(
            call(first, ("send_message_to_user", {"message": REBOOT}), tokens=30),
            call(second, text="All set.", number=2),
            run=run,
            session=session,
        ),
        task,
    )


def replace_task(found: RunRecord, task: str) -> RunRecord:
    from dataclasses import replace

    return replace(found, task=task)


def jit_folder(tmp_path: Path, runs: int = 4, entry: dict[str, object] | None = None, **optimize: object) -> Path:
    """Return a JIT folder whose gates file is applied, with ``runs`` ended runs of their own sessions."""
    folder = write_folder(tmp_path / "jit", {STEP: entry or gate()})
    config = {"live": {"threshold": 0.5}, "optimize": {"min_runs": 2, **optimize}}
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    (folder / "recipe.yaml").write_text((FIXTURES / "decision_jobs" / "recipe.yaml").read_text())
    for number in range(runs):
        write_record(folder, reboot_run(f"r{number}"))
    return folder


def fake_autohelix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the stand-in AutoHelix first on the ``PATH``, and return the file of its plan."""
    folder = tmp_path / "bin"
    folder.mkdir()
    fake = folder / "autohelix"
    fake.write_text(FAKE_AUTOHELIX.format(shebang=PYTHON_SHEBANG))
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_AUTOHELIX_PLAN", str(tmp_path / "plan.json"))
    monkeypatch.setenv("FAKE_AUTOHELIX_CALLS", str(tmp_path / "calls.json"))
    monkeypatch.setenv("FAKE_AUTOHELIX_PIDS", str(tmp_path / "pids.json"))
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    return tmp_path / "plan.json"


def plan(path: Path, *tries: dict[str, object], cost: float = 1.5, **more: object) -> None:
    path.write_text(json.dumps({"tries": list(tries), "cost": cost, **more}))


REWORDED = {**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Please restart it."}}}


def kept(entry: dict[str, object]) -> dict[str, object]:
    return {"kept": True, "files": {"gates.yaml": gates_text(entry)}}


class Labeling(DecisionModel):
    """A stand-in labeler that answers with a set label, fails, or answers in another shape than the question's."""

    def __init__(self, label: str | None = "other_message", fail: bool = False, malformed: bool = False) -> None:
        self.label, self.fail, self.malformed = label, fail, malformed

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        if self.fail:
            raise RuntimeError("the labeler is down")
        if self.malformed:
            raise StructuredOutputException("decision model returned an invalid answer set")
        return DecisionResult(answers={STEP_ID: self.label}, metadata=DecisionMetadata(latency_ms=1))


def run_optimize(folder: Path, **kwargs: Any) -> driver.Update:
    said: list[str] = []
    found = asyncio.run(optimize(folder, labeler=lambda _: Labeling(), say=said.append, **kwargs))
    found.lines[:0] = said
    return found


def test_optimize_settings_have_their_defaults_and_bad_ones_are_refused(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text("optimize: {}\n")
    assert load_config(tmp_path).optimize == OptimizeSettings()
    assert (OptimizeSettings().max_time, OptimizeSettings().runs, OptimizeSettings().held_out_share) == (
        7200.0,
        100,
        0.3,
    )
    for bad, message in [
        ({"min_runs": 200}, "min_runs (200) must be at most runs (100)"),
        ({"held_out_share": 1}, "held_out_share must be a number above 0 and below 1"),
        ({"reviewer_model": "m"}, "take effect only with review_fixed_text"),
        ({"reviewer_cli": "codex"}, "take effect only with review_fixed_text"),
        ({"labeler": {"model": "m", "provider": "azure"}}, "optimize.labeler.provider must be one of bedrock"),
        ({"labeler": {"model": "m", "price": {"input": 1}}}, "optimize.labeler.price must be a mapping of input"),
        ({"labeler": {"model": "m", "price": {"input": 1, "output": "5"}}}, "optimize.labeler.price.output must be"),
        ({"labeler": {"provider": "openai"}}, "optimize.labeler.model must be the model's id"),
        ({"labeler": {"model": "m", "region": "x"}}, "optimize.labeler has settings it doesn't know: region"),
        ({"labeler": "m"}, "optimize.labeler must be a mapping of provider, model, and price, or null"),
        ({"max_time": "soon"}, "max_time must be a positive duration"),
        ({"expected_compiles": 0.5}, "expected_compiles must be a number of at least 1"),
        ({"rates": 1}, "rates"),
    ]:
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({"optimize": bad}))
        with pytest.raises(ConfigError, match=re.escape(message)):
            load_config(tmp_path)


REVIEWED = {"review_fixed_text": True}
"""The optimize settings that turn the reviewer agent on."""


def test_agents_default_to_claude_code_and_unclear_agent_settings_are_refused(tmp_path: Path) -> None:
    defaults = OptimizeSettings()
    assert (defaults.agent_cli, defaults.agent_model, defaults.reviewer_cli) == (
        "claude-code",
        DEFAULT_AGENT_MODEL,
        None,
    )
    assert (defaults.review_cli, defaults.review_model) == ("claude-code", DEFAULT_AGENT_MODEL)
    for bad, message in [
        ({"agent_cli": "aider"}, "agent_cli must be one of claude-code, codex, opencode, got 'aider'"),
        ({"agent_cli": "codex"}, "agent_model is Claude Code's default model on Bedrock, so with agent_cli codex"),
        ({**REVIEWED, "reviewer_cli": "opencode"}, "reviewer_cli must be one of claude-code, codex, got 'opencode'"),
        ({**REVIEWED, "agent_cli": "opencode", "agent_model": "a/b"}, "with agent_cli opencode needs reviewer_cli"),
        ({**REVIEWED, "reviewer_cli": "codex"}, "reviewer_cli codex needs reviewer_model"),
    ]:
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({"optimize": bad}))
        with pytest.raises(ConfigError, match=re.escape(message)):
            load_config(tmp_path)
    for good in [
        {"agent_cli": "codex", "agent_model": "gpt-5.5"},
        {"agent_cli": "opencode", "agent_model": "a/b"},
        {**REVIEWED, "reviewer_cli": "claude-code"},
        {**REVIEWED, "agent_cli": "opencode", "agent_model": "a/b", "reviewer_cli": "codex", "reviewer_model": "m"},
    ]:
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({"optimize": good}))
        assert load_config(tmp_path).optimize == OptimizeSettings(**good)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("agent_cli", "limits"),
    [
        ("claude-code", {"extra_args": ["--max-budget-usd", "4.00"]}),
        ("codex", {"timeout": "7200s"}),
        ("opencode", {"timeout": "7200s"}),
    ],
)
def test_autohelix_config_runs_folder_agent_on_its_model_within_try_limit(
    tmp_path: Path, agent_cli: str, limits: dict[str, object]
) -> None:
    scratch = scratch_of(tmp_path, jit_folder(tmp_path), agent_cli=agent_cli, agent_model="a-model")
    found = yaml.safe_load((scratch.repo / "autohelix" / "jit" / "config.yaml").read_text())
    assert found["agent"] == {"cli": agent_cli, "model": "a-model", **limits}


def test_claude_code_try_gets_its_share_of_max_dollars_and_autohelix_cost_leaves_room_for_it() -> None:
    def limits(**more: object) -> tuple[float, float]:
        settings = OptimizeSettings(**more)  # type: ignore[arg-type]
        return driver.try_dollars(settings), driver.run_dollars(settings)

    assert limits() == (4.0, 16.0)
    assert limits(max_tries=20) == (1.0, 19.0), "more tries at the same dollars, each with less"
    assert limits(max_tries=3) == (6.66, 13.34), "rounded down to the cent, so the tries never add up past it"
    assert limits(max_tries=1) == (20.0, 20.0), "a single try gets all of it"
    assert limits(agent_cli="codex", agent_model="gpt-5.5")[1] == 20.0, "no budget of a try to leave room for"


def test_reviewer_check_names_its_cli_and_model() -> None:
    def ends(**more: object) -> str:
        command = driver.review_command(OptimizeSettings(**{**REVIEWED, **more}))  # type: ignore[arg-type]
        return command.split(" --cli ", 1)[1].split(" -- ", 1)[0]

    assert ends() == f"claude-code --model {DEFAULT_AGENT_MODEL}"
    assert ends(agent_cli="codex", agent_model="gpt-5.5") == "codex --model gpt-5.5"
    assert ends(reviewer_model="m") == "claude-code --model m"
    assert ends(agent_cli="opencode", agent_model="a/b", reviewer_cli="codex", reviewer_model="m") == "codex --model m"


def test_bedrock_variable_is_set_only_when_update_runs_claude_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    codex = {"agent_cli": "codex", "agent_model": "gpt-5.5"}
    opencode = {"agent_cli": "opencode", "agent_model": "a/b"}

    def environment(**more: object) -> dict[str, str]:
        return driver.agent_environment(OptimizeSettings(**more))  # type: ignore[arg-type]

    assert environment() == {"CLAUDE_CODE_USE_BEDROCK": "1"}
    assert environment(**codex) == {}
    assert environment(**codex, **REVIEWED, reviewer_cli="claude-code", reviewer_model="m") == {
        "CLAUDE_CODE_USE_BEDROCK": "1"
    }, "a Claude Code reviewer"
    assert environment(**opencode, **REVIEWED, reviewer_cli="codex", reviewer_model="m") == {}
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "0")
    assert environment() == {"CLAUDE_CODE_USE_BEDROCK": "0"}, "the user's own setting"


def test_missing_agents_are_found_as_autohelix_finds_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    settings = OptimizeSettings(
        agent_cli="opencode", agent_model="a/b", review_fixed_text=True, reviewer_cli="codex", reviewer_model="m"
    )
    assert driver.missing_agents(settings) == [
        "opencode runs as 'opencode', which isn't found (install it, or set AUTOHELIX_OPENCODE_CMD)",
        "codex runs as 'codex', which isn't found (install it, or set AUTOHELIX_CODEX_CMD)",
    ]
    program = tmp_path / "wrapper"
    program.write_text("#!/bin/sh\nexit 0\n")
    program.chmod(0o755)
    monkeypatch.setenv("AUTOHELIX_OPENCODE_CMD", str(program))
    monkeypatch.setenv("AUTOHELIX_CODEX_CMD", str(tmp_path / "gone"))
    assert driver.missing_agents(settings) == [
        f"codex runs as '{tmp_path / 'gone'}', which isn't found (install it, or set AUTOHELIX_CODEX_CMD)"
    ]
    assert (
        driver.missing_agents(replace(settings, review_fixed_text=False, reviewer_cli=None, reviewer_model=None)) == []
    )


def test_update_whose_agent_is_not_found_is_refused_before_anything_is_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path, agent_cli="codex", agent_model="gpt-5.5")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    with pytest.raises(UpdateRefused, match=re.escape("can't start its agents: codex runs as 'codex', which isn't")):
        run_optimize(folder)
    assert not (tmp_path / "calls.json").exists() and [entry["kind"] for entry in Store(folder).entries()] == []


def test_update_with_codex_runs_it_without_bedrock_variable_and_note_names_reviewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch), kept(gate()))
    agents = {"agent_cli": "codex", "agent_model": "gpt-5.5", "reviewer_cli": "claude-code", "reviewer_model": "m"}
    folder = jit_folder(tmp_path, **agents, **REVIEWED)
    found = run_optimize(folder)
    assert json.loads((tmp_path / "calls.json").read_text())["bedrock"] == "1", "the reviewer is Claude Code"
    assert any("a reviewer, claude-code on m, checked each try" in line for line in found.lines)
    config = yaml.safe_load((folder / "config.yaml").read_text())
    config["optimize"] = {"min_runs": 2, "agent_cli": "codex", "agent_model": "gpt-5.5"}
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    run_optimize(folder)
    assert json.loads((tmp_path / "calls.json").read_text())["bedrock"] is None


def test_newest_ended_runs_are_split_by_session_into_read_and_scored(tmp_path: Path) -> None:
    folder = jit_folder(tmp_path, runs=6)
    for number in range(8):
        write_record(folder, reboot_run(f"s1-{number}", session="s1"))
    chosen = choose_runs(folder, replace_settings(runs=20))
    assert isinstance(chosen, Runs)
    assert len(chosen.read) + len(chosen.scored) == 14 and chosen.read and chosen.scored
    sessions = {found.session for found in chosen.read}
    assert not sessions & {found.session for found in chosen.scored}, "a session goes to one side only"
    assert choose_runs(folder, replace_settings(runs=20)) == chosen, "the same runs split the same way"
    newest = jit_folder(tmp_path / "newest", runs=6)
    found = choose_runs(newest, replace_settings(runs=3))
    assert isinstance(found, Runs) and {record.run for record in found.every} == {"r5", "r4", "r3"}


def replace_settings(**changes: Any) -> OptimizeSettings:
    from dataclasses import replace

    return replace(OptimizeSettings(min_runs=2), **changes)


def test_runs_that_did_not_end_or_are_of_evaluation_session_are_left_out(tmp_path: Path) -> None:
    from dataclasses import replace

    folder = jit_folder(tmp_path, runs=3)
    write_record(folder, replace(reboot_run("r7"), evaluation=True))
    write_record(folder, reboot_run("r8", session="r7"))
    path = Store(folder).runs_dir / "r6.jsonl"
    write_record(folder, reboot_run("r6"))
    path.write_text("".join(line + "\n" for line in path.read_text().splitlines()[:-1]))
    chosen = choose_runs(folder, replace_settings())
    assert isinstance(chosen, Runs) and {found.run for found in chosen.every} == {"r0", "r1", "r2"}


def test_too_few_runs_or_one_session_is_reason_not_to_start(tmp_path: Path) -> None:
    folder = jit_folder(tmp_path, runs=1)
    assert choose_runs(folder, replace_settings()) == (
        "too few runs: 1 ended with a recorded model call, fewer than min_runs (2)"
    )
    write_record(folder, reboot_run("r5", session="r0"))
    assert (
        choose_runs(folder, replace_settings()) == "the 2 runs are of one session, which can't be both read and scored"
    )


async def test_preflight_passes_when_each_labeler_answers_and_names_one_that_does_not(tmp_path: Path) -> None:
    folder = jit_folder(tmp_path, entry=gate(label="llm", labeler={"model": "m", "price": {"input": 1, "output": 1}}))
    loaded = load_gates(folder)
    assert loaded is not None
    gates = [item.gate for item in loaded.gates]
    assert (await preflight(gates, lambda _: Labeling()))[0] == []
    [reason] = (await preflight(gates, lambda _: Labeling(fail=True)))[0]
    assert reason.startswith(f"the labeler of the gate {STEP} didn't answer a test call (RuntimeError")
    assert (await preflight(gates, lambda _: Labeling(malformed=True)))[0] == [], "another shape, but it is up"


def test_update_keeps_its_labeler_answers_but_not_those_in_another_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch), cached={"a step answered in another shape": False})
    folder = jit_folder(tmp_path)
    run_optimize(folder)
    kept = json.loads((folder / "state" / "optimize" / "labels.json").read_text())
    assert kept == {"asked in this run": "other_message"}, "the next update asks about the other step again"


OPENAI_LABELER = {"provider": "openai", "model": "gpt-5-mini", "price": {"input": 0.25, "output": 2.0}}
"""A folder's own ``optimize.labeler``, off Bedrock."""


def test_scratch_repository_holds_folder_labeler_for_agent_to_copy_or_none_when_null(tmp_path: Path) -> None:
    default = scratch_of(tmp_path / "default", jit_folder(tmp_path / "default"))
    [copied] = parse_gates(
        yaml.safe_dump(
            {"gates": {STEP: {**gate(label="llm"), **yaml.safe_load((default.repo / "labeler.yaml").read_text())}}}
        ),
        "gates.yaml",
    )
    assert copied.labeler == OptimizeSettings().labeler, "Claude Haiku on Bedrock, at its price"
    own = scratch_of(tmp_path / "own", jit_folder(tmp_path / "own", labeler=OPENAI_LABELER))
    assert yaml.safe_load((own.repo / "labeler.yaml").read_text()) == {"labeler": OPENAI_LABELER}
    none = scratch_of(tmp_path / "none", jit_folder(tmp_path / "none", labeler=None))
    assert not (none.repo / "labeler.yaml").exists(), "no labeler, so the agent writes no label: llm gate"


async def test_preflight_tests_folder_labeler_once_and_names_it_when_it_fails() -> None:
    default = OptimizeSettings().labeler
    asked: list[str] = []

    def counting(fail: bool = False):
        def build(found: Any) -> DecisionModel:
            asked.append(found.name)
            return Labeling(fail=fail)

        return build

    assert (await preflight([], counting(), default))[0] == [] and asked == ["optimize_labeler"]
    [reason] = (await preflight([], counting(fail=True), default))[0]
    assert reason.startswith("the folder's labeler, optimize.labeler, didn't answer a test call (RuntimeError")
    asked.clear()
    assert (await preflight([], counting(fail=True), None))[0] == [] and asked == [], "null tests nothing"
    [same] = parse_gates(
        yaml.safe_dump({"gates": {STEP: gate(label="llm", labeler={"model": default.model})}}), "g.yaml"
    )  # type: ignore[union-attr]
    await preflight([same], counting(), default)
    assert asked == [STEP], "a gate on the same model and provider already tests it"


def test_first_placement_whose_folder_labeler_fails_is_refused_before_autohelix_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch))
    folder = jit_folder(tmp_path)
    (folder / "gates.yaml").unlink()
    found = asyncio.run(optimize(folder, labeler=lambda _: Labeling(fail=True), say=lambda _: None))
    assert found.lines[-1].startswith(
        "no update: it couldn't judge its runs, since the folder's labeler, optimize.labeler,"
    )
    assert not (tmp_path / "calls.json").exists(), "AutoHelix never ran"


def test_update_whose_labeler_package_is_missing_is_refused_before_autohelix_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan(fake_autohelix(tmp_path, monkeypatch))
    monkeypatch.setitem(sys.modules, "strands.models.openai", None)
    folder = jit_folder(
        tmp_path, entry=gate(label="llm", labeler={"model": "gpt-5-mini", "provider": "openai"}), labeler=None
    )
    found = asyncio.run(optimize(folder, say=lambda _: None))
    assert found.lines[-1].startswith("no update: it couldn't judge its runs, since the labeler of the gate")
    assert "pip install 'strands-agents[openai]' installs" in found.lines[-1]
    assert not (tmp_path / "calls.json").exists(), "AutoHelix never ran"


def scratch_of(tmp_path: Path, folder: Path, **optimize: object) -> driver.Scratch:
    config = load_config(folder)
    from dataclasses import replace

    config = replace(config, optimize=replace(config.optimize, **optimize))
    chosen = choose_runs(folder, config.optimize)
    assert isinstance(chosen, Runs)
    snapshot = {name: (folder / name).read_text() for name in ("gates.yaml", "decision_points.yaml")}
    return prepare_scratch(folder, config, chosen, {}, snapshot)


def test_scratch_repository_holds_what_agent_reads_committed_and_clean(tmp_path: Path) -> None:
    folder = jit_folder(tmp_path)
    scratch = scratch_of(tmp_path, folder)
    names = {path.relative_to(scratch.repo).as_posix() for path in scratch.repo.rglob("*") if ".git" not in path.parts}
    assert {"gates.yaml", "decision_points.yaml", "stats.json", "SKILL.md", "agent_prompt.md"} <= names
    assert "autohelix/jit/config.yaml" in names and any(name.startswith("transcripts/") for name in names)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=scratch.repo, capture_output=True, text=True)
    assert status.stdout == "", "AutoHelix needs a clean checkout"
    assert "review.md" not in names, "no reviewer without review_fixed_text"
    assert (scratch.current / "gates.yaml").read_text() == (folder / "gates.yaml").read_text()


def test_checks_files_are_beside_repository_and_name_read_and_scored_runs(tmp_path: Path) -> None:
    folder = jit_folder(tmp_path)
    scratch = scratch_of(tmp_path, folder)
    config = score_module.read_check_config(scratch.config)
    assert config.folder == folder and config.current == scratch.current and config.cache == scratch.cache
    assert config.details == scratch.details and set(config.read) | set(config.scored) == {f"r{n}" for n in range(4)}
    assert not scratch.config.is_relative_to(scratch.repo)


def test_new_update_renames_last_update_folder_and_keeps_only_one(tmp_path: Path) -> None:
    folder = jit_folder(tmp_path)
    first = scratch_of(tmp_path, folder)
    (first.files / "first.txt").write_text("1")
    second = scratch_of(tmp_path, folder)
    (second.files / "second.txt").write_text("2")
    scratch_of(tmp_path, folder)
    previous = first.files.parent.parent / "update.previous"
    assert (previous / "files" / "second.txt").exists() and not (previous / "files" / "first.txt").exists()
    assert sorted(path.name for path in previous.parent.iterdir()) == ["update", "update.previous"]


def test_scratch_repository_is_committed_whatever_user_git_config_signs_or_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "pre-commit").write_text("#!/bin/sh\nexit 1\n")
    (hooks / "pre-commit").chmod(0o755)
    (tmp_path / "gitconfig").write_text(f"[commit]\n\tgpgsign = true\n[core]\n\thooksPath = {hooks}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    scratch = scratch_of(tmp_path, jit_folder(tmp_path))
    shown = subprocess.run(["git", "log", "--oneline"], cwd=scratch.repo, capture_output=True, text=True)
    assert "The current gates" in shown.stdout


def test_autohelix_config_checks_each_try_with_score_and_reports_coverage_on_read_runs(tmp_path: Path) -> None:
    scratch = scratch_of(tmp_path, jit_folder(tmp_path))
    found = yaml.safe_load((scratch.repo / "autohelix" / "jit" / "config.yaml").read_text())
    [check] = found["gates"]
    assert "-m ai_functions.experimental.jit.optimize.score --config" in check["command"]
    assert "-m ai_functions.experimental.jit.optimize.coverage --config" in found["observe"][0]["command"]
    assert found["scope"] == {"editable": ["gates.yaml", "decision_points.yaml"]}
    assert found["agent"] == {
        "cli": "claude-code",
        "model": DEFAULT_AGENT_MODEL,
        "extra_args": ["--max-budget-usd", "4.00"],
    }


def test_score_check_and_coverage_report_run_in_scratch_repository_with_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ai_functions.experimental.jit.optimize import coverage as coverage_module

    scratch = scratch_of(tmp_path, jit_folder(tmp_path))
    checked = asyncio.run(
        score_module.check(scratch.repo, score_module.read_check_config(scratch.config), labeler=None)
    )
    assert checked.reasons == [], "the baseline, the current gates themselves, is judged without a gain"
    monkeypatch.chdir(scratch.repo)
    assert coverage_module.main(["--config", str(scratch.config)]) == 0
    out = capsys.readouterr().out
    read = score_module.read_check_config(scratch.config).read
    assert out.startswith(f"{len(read)} runs, ") and len(read) < 4, "only the runs the agent reads"
    assert f"{STEP}: " in out and "##autohelix[coverage=" in out


def test_coverage_report_refuses_try_whose_labeler_folder_did_not_choose_before_asking_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ai_functions.experimental.jit.optimize import coverage as coverage_module

    scratch = scratch_of(tmp_path, jit_folder(tmp_path))
    (scratch.repo / "gates.yaml").write_text(gates_text(gate(label="llm", labeler=OPENAI_LABELER)))
    asked: list[object] = []
    monkeypatch.setattr(coverage_module, "default_labelers", lambda labeler: asked.append(labeler))
    monkeypatch.chdir(scratch.repo)
    assert coverage_module.main(["--config", str(scratch.config)]) == 1
    assert "the gates file isn't valid: " in capsys.readouterr().err and asked == [], "refused before any is asked"


def test_transcript_gives_task_then_each_conversation_under_its_agent_with_last_reply() -> None:
    helper = call([user("Find the plan.")], text="Plan B.", agent="helper", conversation=2)
    found = transcript(replace_task(record(*reboot_run("r1").calls, helper, run="r1"), "no signal"))
    assert found == (
        "# task: no signal\n"
        "## agent main\n"
        "user: No signal, run r1.\n"
        f'assistant calls send_message_to_user: {{"message": "{REBOOT}"}}\n'
        "tool result: Done.\n"
        "assistant: All set.\n"
        "## agent helper\n"
        "user: Find the plan.\n"
        "assistant: Plan B.\n"
    )


def test_flagged_entries_of_stats_become_score_check_flags() -> None:
    stats: dict[str, object] = {
        STEP: {
            "live_version": "v3",
            "flagged": [{"option": "lookup_line"}, {"option": "ask_reboot"}, {"option": "lookup_line"}, {}],
        },
        "route": {"live_version": "v1", "flagged": [{"detail": "a stop"}]},
        "quiet": {"live_version": "v2", "flagged": []},
    }
    assert flags_of(stats) == [
        {"gate": STEP, "version": "v3", "options": ["ask_reboot", "lookup_line"]},
        {"gate": "route", "version": "v1", "options": []},
    ]


def test_kept_try_becomes_proposal_with_note_cost_and_review_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    plan(
        plan_file,
        {"reason": "the gain over the last kept file, 0 dollars"},
        kept(gate(options=[REWORDED, *OPTIONS[1:]])),
    )
    found = run_optimize(folder)
    assert found.proposal is not None and found.outcome == f"proposed {found.proposal}"
    proposal = Store(folder).proposal(found.proposal)
    assert proposal.files == {"gates.yaml": gates_text(gate(options=[REWORDED, *OPTIONS[1:]]))}
    assert "AutoHelix kept 1 of 2 tries (at most 5), and spent $1.50 of $20.00" in proposal.notes
    assert "rejected 1 times: the gain over the last kept file" in proposal.notes
    assert f"REVIEW fixed text of {STEP}.ask_reboot" in proposal.notes and GUARD_NOTE in proposal.notes
    assert "on the scored runs, next_step: saves 0.2 per run" in proposal.notes
    assert any(line.startswith("jit optimize: AutoHelix is running on") for line in found.lines)
    assert found.lines[-1].endswith(f"reject {folder} {found.proposal}")
    args = json.loads((tmp_path / "calls.json").read_text())
    assert args["args"][:6] == ["run", "jit", "-n", "5", "--cost", "16"] and "7200s" in args["args"], (
        "20 less a try's 4"
    )
    assert args["bedrock"] == "1"
    entries = [entry for entry in Store(folder).entries() if entry["kind"] in (STARTED, ENDED)]
    assert [entry["kind"] for entry in entries] == [STARTED, ENDED]
    assert entries[0]["trigger"] == "by hand" and entries[0]["runs"]["read"] + entries[0]["runs"]["scored"] == 4  # type: ignore[index]
    assert entries[1]["proposal"] == found.proposal and entries[1]["dollars"]["autohelix"] == 1.5  # type: ignore[index]
    assert json.loads((folder / "state" / "optimize" / "labels.json").read_text())["asked in this run"]


def test_hand_edit_during_update_makes_its_proposal_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    edited = (folder / "gates.yaml").read_text() + "# a hand edit\n"
    plan(plan_file, kept(gate(options=[REWORDED, *OPTIONS[1:]])), hand_edits={str(folder / "gates.yaml"): edited})
    found = run_optimize(folder)
    assert found.proposal is not None and Store(folder).proposal(found.proposal).stale(folder) == ["gates.yaml"]
    with pytest.raises(review.ReviewError, match="stale|changed"):
        review.approve(folder, found.proposal)


@pytest.mark.parametrize(
    ("tries", "why"),
    [
        ([{"reason": "the gain over the last kept file, 0 dollars"}], "AutoHelix kept no try"),
        ([kept(gate())], "the kept try changes nothing"),
    ],
    ids=["no kept try", "kept try changes nothing"],
)
def test_update_that_keeps_no_change_proposes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tries: list[dict[str, object]], why: str
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    plan(plan_file, *tries, notes="Leave the gate as it is.")
    found = run_optimize(folder)
    assert found.proposal is None and found.lines[-1] == f"no update: {why}" and Store(folder).proposals() == []
    assert any("Leave the gate as it is." in line for line in found.lines), "the agent's notes still reach the person"


def test_autohelix_that_makes_no_run_is_no_update_with_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    plan(plan_file, fail=True)
    found = run_optimize(folder)
    assert found.lines[-1].startswith("no update: AutoHelix made no run (exit 1): refused: the checkout isn't clean")


def test_kept_try_that_changes_question_backfills_its_labels_into_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    worded = [{**OPTIONS[0], "description": "ask for a reboot"}, *OPTIONS[1:]]
    plan(plan_file, kept(gate(options=worded)))
    found = run_optimize(folder)
    assert found.proposal is not None
    rows = list(Store(folder).proposal_labels(found.proposal).rglob("*.jsonl"))
    assert rows
    assert any(line.startswith("backfilled labels from the update's runs (") for line in found.lines)
    plan(plan_file, kept(gate(options=[REWORDED, *OPTIONS[1:]])))
    fixed = run_optimize(jit_folder(tmp_path / "fixed"))
    assert fixed.proposal is not None and not Store(tmp_path / "fixed" / "jit").proposal_labels(fixed.proposal).exists()


def test_auto_approve_applies_proposal_with_reviewer_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path, auto_approve=True, review_fixed_text=True)
    plan(plan_file, kept(gate(options=[REWORDED, *OPTIONS[1:]])))
    found = run_optimize(folder)
    assert found.outcome == f"proposed and approved {found.proposal}"
    assert (folder / "gates.yaml").read_text() == gates_text(gate(options=[REWORDED, *OPTIONS[1:]]))
    config = yaml.safe_load(
        (folder / "state" / "optimize" / "update" / "repo" / "autohelix" / "jit" / "config.yaml").read_text()
    )
    assert len(config["gates"]) == 2 and REVIEW_QUESTION in config["gates"][1]["command"]


def test_proposal_auto_approve_refuses_waits_for_person_and_update_ends_as_proposed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path, auto_approve=True, review_fixed_text=True)
    plan(plan_file, kept(gate(options=[REWORDED, *OPTIONS[1:]])))
    before = (folder / "gates.yaml").read_text()

    def stale(folder: Path, proposal_id: str, force: bool = False) -> list[str]:
        raise review.ReviewError(f"the proposal {proposal_id} was made before gates.yaml changed")

    monkeypatch.setattr(review, "approve", stale)
    found = run_optimize(folder)
    assert found.proposal is not None and found.end == "proposed"
    assert found.outcome.startswith(f"proposed {found.proposal}, which auto-approve refused, so it waits for a person")
    assert any(line.endswith(f"approve {folder} {found.proposal}") for line in found.lines), "the review commands"
    assert (folder / "gates.yaml").read_text() == before
    [ended] = [entry for entry in Store(folder).entries() if entry["kind"] == "optimize_ended"]
    assert (ended["end"], ended["proposal"]) == ("proposed", found.proposal)
    assert Store(folder).proposal(found.proposal).status == "pending"


def test_install_hint_names_package_as_pyproject_does() -> None:
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]["name"]
    assert INSTALL == f"pip install '{project}[jit]'"


def test_update_without_autohelix_installed_is_refused_with_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = jit_folder(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    with pytest.raises(UpdateRefused, match=INSTALL.replace("[", r"\[").replace("]", r"\]")):
        asyncio.run(optimize(folder))
    assert driver.main([str(folder)]) == 1 and INSTALL in capsys.readouterr().err


def test_update_of_folder_another_update_holds_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import filelock

    fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    with (
        filelock.FileLock(str(folder / "state" / "optimize.lock")),
        pytest.raises(UpdateRefused, match="another update"),
    ):
        asyncio.run(optimize(folder))


def test_update_whose_gates_file_is_not_applied_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    (folder / "gates.yaml").write_text((folder / "gates.yaml").read_text() + "# unchecked\n")
    with pytest.raises(UpdateRefused, match="isn't the applied gates file"):
        asyncio.run(optimize(folder))


def test_too_few_runs_or_down_labeler_stop_update_before_autohelix_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    plan(plan_file)
    few = run_optimize(jit_folder(tmp_path / "few", runs=1))
    assert few.lines == ["no update: too few runs: 1 ended with a recorded model call, fewer than min_runs (2)"]
    folder = jit_folder(tmp_path / "down", entry=gate(label="llm", labeler={"model": "m"}))
    down = asyncio.run(optimize(folder, labeler=lambda _: Labeling(fail=True), say=lambda _: None))
    assert down.lines[-1].startswith("no update: it couldn't judge its runs, since the labeler of the gate")
    assert not (tmp_path / "calls.json").exists(), "AutoHelix never ran"
    assert [entry["kind"] for entry in Store(folder).entries()][-2:] == [STARTED, ENDED]


def test_cancelled_update_kills_autohelix_and_agent_it_started_and_proposes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    plan(plan_file, hang=True)
    # A stop request left by a runner whose update ended first is no request of this update.
    (folder / "state" / "optimize").mkdir(parents=True)
    (folder / "state" / "optimize" / "stop_requested").write_text("the runner stopped\n")

    async def cancel_once_running() -> None:
        task = asyncio.create_task(optimize(folder, labeler=lambda _: Labeling(), say=lambda _: None))
        pids = tmp_path / "pids.json"
        for _ in range(200):
            if pids.exists():
                break
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_once_running())
    for pid in json.loads((tmp_path / "pids.json").read_text()):
        with pytest.raises(ProcessLookupError):
            for _ in range(100):
                os.kill(pid, 0)
                time.sleep(0.05)
    ended = [entry for entry in Store(folder).entries() if entry["kind"] == ENDED]
    assert ended[-1]["outcome"] == "cancelled, with no proposal" and ended[-1]["proposal"] is None


def test_default_reviewer_asks_its_question_with_rubric_and_agent_instructions(tmp_path: Path) -> None:
    folder = jit_folder(tmp_path)
    scratch = scratch_of(tmp_path, folder, review_fixed_text=True)
    rubric = (scratch.repo / "review.md").read_text()
    assert "agent_prompt.md" in rubric and (scratch.repo / "agent_prompt.md").read_text().endswith("prompt\n")
    own = scratch_of(tmp_path, folder, review_fixed_text=True, reviewer_question="Is it polite?", reviewer_model="m")
    command = yaml.safe_load((own.repo / "autohelix" / "jit" / "config.yaml").read_text())["gates"][1]["command"]
    assert command.endswith("--model m -- 'Is it polite?'") and not (own.repo / "review.md").exists()


def test_rubric_leaves_out_instructions_without_recorded_prompt_and_names_runs_of_several() -> None:
    assert "agent_prompt.md" not in driver.rubric_text([])
    assert "the section for the runs" in driver.rubric_text([("a", ["r1"]), ("b", ["r2"])])
    text = driver.prompt_text([("Be brief.", ["r1"]), ("Be kind.", ["r2", "r3"])])
    assert "## Runs r1\n\nBe brief." in text and "## Runs r2, r3\n\nBe kind." in text


def test_note_counts_rejections_by_kind_and_agent_notes_lose_run_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    write_record(folder, record(call([user("Call me at 555-777-1234.")], text="Noted."), run="r9"))
    plan(
        plan_file,
        {"reviewer": "no", "reason": "NO: ask_reboot: wrong"},
        {"reviewer": "none"},
        {"agent_error": True},
        kept(gate(options=[REWORDED, *OPTIONS[1:]])),
        notes="The customer at 555-777-1234 asked twice.",
    )
    found = run_optimize(folder)
    notes = Store(folder).proposal(str(found.proposal)).notes
    assert "rejected 1 times: the reviewer said no" in notes and "rejected 1 times: the agent's call failed" in notes
    assert "rejected 1 times: the reviewer couldn't answer" in notes
    assert "555-777-1234" not in notes and "The customer at <redacted> asked twice." in notes


def test_long_agent_notes_are_cut_and_say_where(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    plan(plan_file, kept(gate(options=[REWORDED, *OPTIONS[1:]])), notes="word " * 1000)
    notes = Store(folder).proposal(str(run_optimize(folder).proposal)).notes
    assert f"(cut here, at {driver.NOTES_LIMIT} of" in notes


def test_score_check_gets_flags_of_live_version_from_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan_file = fake_autohelix(tmp_path, monkeypatch)
    folder = jit_folder(tmp_path)
    loaded = load_gates(folder)
    assert loaded is not None
    fingerprint = loaded.gates[0].question.fingerprint
    with Registry.edit(Store(folder).models_dir, STEP) as registry:
        registry.versions.append(Version("v1", fingerprint, "base", "adapter", {}, None, 0, 0, "t", True))
        registry.activate("v1", fingerprint)
    Store(folder).log("flagged", point=STEP, version="v1", option="lookup_line", detail="its audits disagree")
    plan(plan_file)
    run_optimize(folder)
    config = json.loads((folder / "state" / "optimize" / "update" / "files" / "score.json").read_text())
    assert config["flagged"] == [{"gate": STEP, "version": "v1", "options": ["lookup_line"]}]


def test_skill_example_is_valid_gates_file_with_each_kind_of_option(tmp_path: Path) -> None:
    text = driver.skill_text()
    example = text.split("```yaml\n", 1)[1].split("```", 1)[0]
    # The agent copies the labeler block of labeler.yaml in, as the example says.
    [line] = [line for line in example.splitlines() if line.strip().startswith("labeler: ...")]
    indent = line[: len(line) - len(line.lstrip())]
    copied = driver.labeler_text(OptimizeSettings().labeler).split("labeler:\n", 1)[1]  # type: ignore[arg-type]
    example = example.replace(line, f"{indent}labeler:\n" + "".join(f"{indent}{row}\n" for row in copied.splitlines()))
    folder = tmp_path / "jit"
    folder.mkdir()
    (folder / "gates.yaml").write_text(example)
    names = list(yaml.safe_load(example)["gates"])
    points = {"points": {name: {"question": "What next?"} for name in names}}
    (folder / "decision_points.yaml").write_text(yaml.safe_dump(points))
    loaded = load_gates(folder)
    assert loaded is not None
    assert loaded.gates[0].gate.labeler == OptimizeSettings().labeler
    options = loaded.gates[0].gate.options
    assert any(option.tool_call for option in options) and any(option.expand for option in options)
    assert {option.labels for option in options} >= {"other_tool_calls", "other_answers"}


def test_skill_names_every_file_agent_gets() -> None:
    text = driver.skill_text()
    for name in ("transcripts/", "stats.json", "agent_prompt.md", "review.md", "gates.yaml", "decision_points.yaml"):
        assert name in text, name
    assert "`labeler.yaml`" in text and "us.anthropic" not in text, "the folder's labeler, and none of its own"
    assert "riskiest step to leave to a pass-through" in text and "left to the pass-throughs" in text, (
        "why a step the LLM repeats in its own words needs an option, and where the report lists them"
    )
    assert "`replies`" in text and "`messages` only" in text, "both kinds of user tool, and how to tell them apart"
    assert "renaming it" in text and "shadow: always" in text and "flagged" in text


def test_optimize_command_runs_update_and_prints_its_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ai_functions.experimental.jit.__main__ import main

    plan_file = fake_autohelix(tmp_path, monkeypatch)
    # The command runs the real preflight, so the folder has no labeler for it to ask.
    folder = jit_folder(tmp_path, labeler=None)
    plan(plan_file)
    assert main(["optimize", str(folder)]) == 0
    assert capsys.readouterr().out.strip().endswith("no update: AutoHelix kept no try")
