"""JIT's whole loop on one folder, offline: placement, labels, a compile, shadow, answers, a send-back, a revision.

The test drives the loop as a user's program and ``jit run`` would. It runs a support agent in
``jit.run`` with ``JITModel``, and ticks the runner, which starts ``jit optimize`` as its own child.
Everything around them is a stand-in:

- the LLM is ``RuleModel``, which answers from the conversation's words, as an LLM following the
  agent's instructions would. A customer without signal is asked to reboot, and then their line is
  looked up, but a customer who just landed may be roaming, so their lines are listed first;
- the decision server is ``DecisionServer``, a real HTTP server on 127.0.0.1 that speaks HMF's
  ``/v1/systemone``, so runs reach it through the serving file and ``HMFDecisionModel``. It picks by
  the same words, but picks the lookup for a customer who just landed, a mistake its audits catch;
- training is the loop tests' ``FakeTrainer``, which writes a passing job's reports when told, and
  serving is ``Serving``, which makes a version live on the decision server;
- AutoHelix is ``AUTOHELIX``, a script on the ``PATH`` that writes each try its plan gives and runs
  the AutoHelix config's real checks on it, the score check included, keeping a try only when they
  pass. A try the plan gives an ``agent_error`` is rejected unchecked, as AutoHelix rejects a try whose
  agent call failed, such as one Claude Code ended at its budget. It looks for the config's coding
  agent as AutoHelix does, and records the agent and the Bedrock variable it was given. The loop runs
  once with Claude Code, the default, and once with Codex, whose stand-in program the tests'
  ``conftest.py`` puts on the ``PATH``.

The gate labels by exact match (``reply_or_id``), and the folder has no ``optimize.labeler``, so no labeler is
called anywhere in the loop.
"""

import asyncio
import json
import os
import sys
import threading
import time
from collections.abc import AsyncIterable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from decision_helpers import FIXTURES, PYTHON_SHEBANG
from strands.models import Model
from test_decision_loop import FakeTrainer
from test_gates_runtime import OPTIONS, REBOOT, STEP, support
from test_runner import StandInServing

from ai_functions.experimental import jit
from ai_functions.experimental.jit import review
from ai_functions.experimental.jit.attach import JITModel
from ai_functions.experimental.jit.config import DEFAULT_AGENT_MODEL
from ai_functions.experimental.jit.decision.registry import Registry
from ai_functions.experimental.jit.decision.serving import Serving as ServingRecord
from ai_functions.experimental.jit.optimize.driver import optimize
from ai_functions.experimental.jit.optimize.score import DISTRUSTED_BASIS, option_rate
from ai_functions.experimental.jit.optimize.stats import gate_stats
from ai_functions.experimental.jit.quality import read_states
from ai_functions.experimental.jit.records import read_record
from ai_functions.experimental.jit.runner import Runner
from ai_functions.experimental.jit.store import Store
from ai_functions.testing import RuntimeHarness, Turn
from ai_functions.testing.scripted_model import _stream_turn  # pyright: ignore[reportPrivateUsage]

LANDED = "landed"
"""The word in a customer's message that tells the LLM, and the stand-in server, that they just landed."""


def tool_uses(messages: Any) -> list[dict[str, Any]]:
    """Return the conversation's tool calls, in order."""
    return [
        cast("dict[str, Any]", block["toolUse"])
        for message in messages
        for block in message.get("content", [])
        if isinstance(block, dict) and "toolUse" in block
    ]


def llm_step(messages: Any) -> Turn:
    """Return the LLM's next step in a support conversation, by the agent's instructions."""
    uses = tool_uses(messages)
    first = str(messages[0]["content"][0].get("text", "")) if messages else ""
    if not uses:
        if LANDED in first:
            # A customer who just landed may be roaming, so the LLM lists their lines first, a step no option takes.
            return Turn(tool_calls=(("find_lines", {}),), input_tokens=40, output_tokens=5)
        return Turn(tool_calls=(("send_message_to_user", {"message": REBOOT}),), input_tokens=30, output_tokens=5)
    last = uses[-1]
    if last["name"] == "send_message_to_user" and last["input"].get("message") == REBOOT:
        return Turn(tool_calls=(("lookup", {"id": "L1"}),), input_tokens=50, output_tokens=5)
    return Turn(text="All set.", input_tokens=10, output_tokens=3)


class RuleModel(Model):
    """A stand-in LLM that answers each call by ``llm_step``, from the conversation so far."""

    def __init__(self) -> None:
        super().__init__()

    def update_config(self, **model_config: Any) -> None:
        del model_config

    def get_config(self) -> dict[str, object]:
        return {}

    def stream(
        self, messages: Any, tool_specs: Any = None, system_prompt: Any = None, **kwargs: Any
    ) -> AsyncIterable[Any]:
        return _stream_turn(llm_step(messages))

    def structured_output(self, output_model: Any, prompt: Any, system_prompt: Any = None, **kwargs: Any) -> Any:
        raise NotImplementedError


def server_pick(state: str) -> str:
    """Return the stand-in decision server's pick for a state, which wrongly looks up a landed customer's line."""
    if "calls lookup" in state or "calls find_lines" in state:
        return "other_message"
    if REBOOT in state:
        return "lookup_line"
    return "lookup_line" if LANDED in state else "ask_reboot"


class DecisionServer:
    """A stand-in decision server on 127.0.0.1, at a free port, that answers by ``server_pick`` at confidence 0.9."""

    def __init__(self) -> None:
        self.asked = 0
        found = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                found.asked += 1
                answers = {}
                for name, question in request["questions"].items():
                    choices = list(question["criteria"])
                    pick = server_pick(str(request["state"]))
                    pick = pick if pick in choices else choices[-1]
                    rest = 0.1 / max(len(choices) - 1, 1)
                    probabilities = {choice: 0.9 if choice == pick else rest for choice in choices}
                    answers[name] = {
                        "type": "choice",
                        "choice": pick,
                        "probabilities": probabilities,
                        "confidence": 0.9,
                    }
                payload = json.dumps({"model": "stand-in", "answers": answers, "usage": {}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def decision_server() -> Iterator[DecisionServer]:
    found = DecisionServer()
    try:
        yield found
    finally:
        found.close()


class Serving(StandInServing):
    """The runner tests' stand-in serving manager, whose servers are the stand-in decision server."""

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url

    def serve(self, models_dir: Path, decision_point: str, version_id: str, fingerprint: str) -> ServingRecord:
        from dataclasses import replace

        from ai_functions.experimental.jit.decision.serving import _write_serving  # pyright: ignore[reportPrivateUsage]

        record = replace(super().serve(models_dir, decision_point, version_id, fingerprint), url=self.url)
        _write_serving(models_dir, record)
        return record


AUTOHELIX = """{shebang}
import json, os, shutil, subprocess, sys
from pathlib import Path

import yaml

AGENT_ERROR = "agent_error"
args = sys.argv[1:]
plan = json.loads(Path(os.environ["E2E_AUTOHELIX_PLAN"]).read_text())
repo = Path(args[args.index("--path") + 1])
runs = repo / ".autohelix" / "runs"
names = {{"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}}
env = {{**os.environ, **names}}


def git(*more):
    subprocess.run(["git", *more], cwd=repo, check=True, capture_output=True, env=env)


if args[0] == "run":
    config = yaml.safe_load((repo / "autohelix" / "jit" / "config.yaml").read_text())
    cli = config["agent"]["cli"]
    program = {{"claude-code": "claude", "codex": "codex", "opencode": "opencode"}}[cli]
    if shutil.which(os.environ.get(f"AUTOHELIX_{{cli.upper().replace('-', '_')}}_CMD") or program) is None:
        print(f"{{cli}} not found")
        sys.exit(1)
    calls = Path(os.environ["E2E_AUTOHELIX_CALLS"])
    seen = json.loads(calls.read_text()) if calls.exists() else []
    seen.append({{"agent": config["agent"], "bedrock": os.environ.get("CLAUDE_CODE_USE_BEDROCK")}})
    calls.write_text(json.dumps(seen))
    checks = [entry["command"] for entry in config["gates"]]
    run_id = "20261220-1300-jit-e2e" + str(len(list(runs.glob("*"))) if runs.is_dir() else 0)
    folder = runs / run_id
    folder.mkdir(parents=True)
    (repo / ".git" / "info" / "exclude").write_text(".autohelix/\\n")
    kept = 0
    history = [{{"iteration": 0, "accepted": True, "gates": []}}]
    for number, files in enumerate(plan["tries"], 1):
        for name, text in files.items():
            if name != AGENT_ERROR:
                (repo / name).write_text(text)
        git("add", "-A")
        git("commit", "-q", "--allow-empty", "-m", f"try {{number}}")
        if AGENT_ERROR in files:
            # As AutoHelix's harness does: a try whose agent call failed is rejected, never checked.
            git("reset", "-q", "--hard", "HEAD~1")
            history.append({{"iteration": number, "accepted": False, "agent_error": files[AGENT_ERROR], "gates": []}})
            continue
        checked = Path(os.environ.get("E2E_AUTOHELIX_CHECKED", os.devnull))
        if checked != Path(os.devnull):
            checked.write_text(json.dumps([*(json.loads(checked.read_text()) if checked.exists() else []), number]))
        results = []
        for command in checks:
            more = {{"AUTOHELIX_CALL": f"gates/{{number}}", "AUTOHELIX_ITERATION": str(number)}}
            done = subprocess.run(command, shell=True, cwd=repo, env={{**env, **more}}, capture_output=True, text=True)
            results.append({{"passed": done.returncode == 0, "return_code": done.returncode, "output": done.stdout}})
            if done.returncode != 0:
                break
        if all(result["passed"] for result in results):
            git("update-ref", f"refs/autohelix/{{run_id}}", "HEAD")
            kept += 1
            history.append({{"iteration": number, "accepted": True, "gates": results}})
        else:
            git("reset", "-q", "--hard", "HEAD~1")
            history.append({{"iteration": number, "accepted": False, "gates": results}})
    (folder / "history.jsonl").write_text("".join(json.dumps(item) + "\\n" for item in history))
    found = {{
        "id": run_id,
        "accepted": kept,
        "progress": {{"iterations": len(plan["tries"]), "cost_usd": 0.5, "cost_incomplete": False}},
        "agent": {{"model": "a-model"}},
        "status": {{"stop_reason": {{"kind": "budget", "detail": "the iterations ran out"}}}},
    }}
    (folder / "fake.json").write_text(json.dumps(found))
elif args[0] == "view":
    found = [json.loads(path.read_text()) for path in runs.glob("*/fake.json")] if runs.is_dir() else []
    print(json.dumps({{"schema": 1, "runs": sorted(found, key=lambda item: item["id"], reverse=True)}}))
"""


def gates_text(options: list[dict[str, object]]) -> str:
    return yaml.safe_dump({"gates": {STEP: {"calls": "every_call", "options": options}}}, sort_keys=False)


POINTS = yaml.safe_dump({"points": {STEP: {"question": "What does the support agent do next?"}}})

PINNED = [OPTIONS[0], {**OPTIONS[1], "shadow": "always"}, *OPTIONS[2:]]
"""The placed gate's options, with the lookup that the audits caught set to ``shadow: always``."""

REWORDED = [OPTIONS[0], {**OPTIONS[1], "description": "look up the line, unless the customer is abroad"}, *OPTIONS[2:]]
"""The placed gate's options, with the lookup only reworded, which resolves none of its disagreements."""


AGENTS = {"claude-code": DEFAULT_AGENT_MODEL, "codex": "gpt-5.5"}
"""The coding agents the loop runs with, each with its model."""


def write_folder(folder: Path, agent_cli: str = "claude-code") -> Path:
    """Write a JIT folder with no gates yet, and settings small enough that the loop runs in seconds."""
    folder.mkdir(parents=True)
    # No folder labeler, so that each update's preflight asks no model.
    optimize = {"trigger": {"new_runs": 6, "every": "6h"}, "min_runs": 4, "max_tries": 2, "labeler": None}
    if agent_cli != "claude-code":
        optimize |= {"agent_cli": agent_cli, "agent_model": AGENTS[agent_cli]}
    config = {
        "live": {"threshold": 0.5, "audit_rate": 0.5, "audit_seed": 7, "explore_rate": 0.0},
        "optimize": optimize,
    }
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    recipe = yaml.safe_load((FIXTURES / "decision_jobs" / "recipe.yaml").read_text())
    recipe["compile"] = {
        "first_labels": 40,
        "min_split_labels": 1,
        "cooldown_sessions": 0,
        "min_audits": 6,
        "max_picks_per_session": 2,
        "growth_factor_live": 1000.0,
        "utilization_ratio": 0.0,
    }
    (folder / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    # The runner gets the stand-in trainer and serving, and the review commands read a manual backend.
    (folder / "backend.yaml").write_text("kind: manual\n")
    return folder


def stand_in_autohelix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put ``AUTOHELIX`` first on the ``PATH``, and return the file of its plan."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "autohelix").write_text(AUTOHELIX.format(shebang=PYTHON_SHEBANG))
    (bin_dir / "autohelix").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("E2E_AUTOHELIX_PLAN", str(tmp_path / "plan.json"))
    monkeypatch.setenv("E2E_AUTOHELIX_CALLS", str(tmp_path / "calls.json"))
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    return tmp_path / "plan.json"


def run(folder: Path, number: int, landed: bool = False, evaluation: bool = False, session: str | None = None) -> Path:
    """Run the support agent once on a customer's message, and return the run's record."""
    where = "since I landed in city " if landed else "on ticket "
    message = f"My phone has no signal {where}{number}."
    found = session or f"{'b' if landed else 'a'}{number}"

    async def go() -> Path:
        with jit.run(folder, task=message, session=found, evaluation=evaluation) as current:
            async with RuntimeHarness() as harness:
                handle = await harness.spawn(support.replace(model=JITModel(RuleModel())))
                await handle.run(message)
        return current.path

    return asyncio.run(go())


def wait_for(found: Runner, seconds: float = 120) -> None:
    deadline = time.time() + seconds
    while found._update is not None and found._update.poll() is None:  # pyright: ignore[reportPrivateUsage]
        assert time.time() < deadline, "the optimize update didn't end"
        time.sleep(0.2)


def lines_of(found: Runner, prefix: str) -> list[str]:
    return [line for line in found.tick().lines if line.startswith(prefix)]


def states(folder: Path) -> dict[str, tuple[str, str]]:
    found = read_states(Store(folder).models_dir, STEP)
    assert found is not None
    return {name: (state.state, state.cause) for name, state in found.options.items()}


@pytest.mark.parametrize("agent_cli", sorted(AGENTS))
def test_whole_loop_places_compiles_serves_audits_sends_back_revises_and_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision_server: DecisionServer, agent_cli: str
) -> None:
    plan = stand_in_autohelix(tmp_path, monkeypatch)
    folder = write_folder(tmp_path / "jit", agent_cli)
    store = Store(folder)
    trainer, serving = FakeTrainer(folder / "jobs"), Serving(decision_server.url)
    runner = Runner(folder, trainer=trainer, serving=serving)

    # With no gates yet, six runs make the runner start jit optimize, whose kept try places the gate.
    for number in range(6):
        run(folder, number)
    plan.write_text(json.dumps({"tries": [{"gates.yaml": gates_text(OPTIONS), "decision_points.yaml": POINTS}]}))
    started = lines_of(runner, "optimize:")
    assert started and started[0].startswith("optimize: started (6 new runs)"), f"placement: {started}"
    wait_for(runner)
    ended = lines_of(runner, "optimize:")
    assert ended and ended[0].startswith("optimize: proposed "), f"placement: {ended}"
    proposal = ended[0].split("optimize: proposed ", 1)[1].split(" ", 1)[0]
    review.approve(folder, proposal)
    applied = store.applied()
    assert applied is not None, "placement: approving applies the gates file"
    placed = applied.hash
    backfilled = list((store.data_dir / STEP).glob("*.jsonl"))
    assert backfilled, "placement: approving moves the backfilled labels in"

    # Runs through the gate label each step the LLM takes, while an evaluation run labels nothing.
    for number in range(6, 14):
        run(folder, number)
    run(folder, 99, evaluation=True, session="eval")
    rows = [json.loads(line) for path in backfilled for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) >= 40, f"collecting: {len(rows)} labels"
    assert not any(row.get("session") == "eval" for row in rows), "collecting: an evaluation run writes no rows"

    # The runner submits a job once there are enough labels, and accepts and serves the version once it ends.
    runner.tick()
    assert trainer.submitted == ["v1"], f"compiling: {trainer.submitted}"
    trainer.finish("v1")
    runner.tick()
    runner.tick()
    registry = Registry.load(store.models_dir, STEP)
    assert registry.active == "v1", f"accepting and serving: {registry.active}"
    trained = [
        json.loads(line)
        for path in (folder / "jobs").rglob("*.jsonl")
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    assert trained and not any("eval" == row.get("session") for row in trained), "compiling: no evaluation row trains"

    # Every option of the new version starts in shadow, where the LLM still answers each step.
    runner.guard()
    assert states(folder) == {"ask_reboot": ("shadow", "start"), "lookup_line": ("shadow", "start")}, "shadow"
    serving_file = json.loads((store.models_dir / f"{STEP}.serving.json").read_text())
    assert serving_file["url"] == decision_server.url, "shadow: the version is served by the decision server"
    for number in range(20, 26):
        run(folder, number)
    assert decision_server.asked > 0, "shadow: runs ask the served version through the serving file"
    moved = [line for line in runner.guard() if "answering" in line]
    assert len(moved) == 2, f"shadow: the options whose picks agree start answering ({moved})"

    # A confident pick of an answering option is then the agent's step, with no LLM call.
    answered = [
        call
        for number in range(26, 28)
        for call in read_record(run(folder, number)).calls
        if call.answered_by == "decision_model"
    ]
    assert answered, "answering: the decision model takes some steps in the LLM's place"

    # A stopped version serves nothing, and a resumed one starts again with every option in shadow, distrusted.
    review.stop(folder, STEP)
    assert Registry.load(store.models_dir, STEP).active is None, "stopping: the version is taken down"
    review.resume(folder, STEP)
    assert set(states(folder).values()) == {("shadow", "resumed")}, "resuming: every option is in shadow"
    runner.tick()
    assert Registry.load(store.models_dir, STEP).active == "v1", "resuming: the runner serves the version again"
    entry = cast("dict[str, Any]", gate_stats(folder)[STEP])["options"]["ask_reboot"]
    assert option_rate(entry, 0.5) == (0.0, DISTRUSTED_BASIS), "resuming: a resumed option saves nothing in the score"
    for number in range(30, 36):
        run(folder, number)
    runner.guard()
    assert states(folder)["lookup_line"][0] == "answering", "resuming: options earn answering again on their picks"

    # Audits of the lookup for customers who just landed disagree with the LLM, so the lookup goes back to shadow.
    for number in range(40, 56):
        run(folder, number, landed=True)
    sent = runner.guard()
    assert any("lookup_line back to shadow" in line and "flagged" in line for line in sent), f"send-back: {sent}"
    assert states(folder)["lookup_line"] == ("shadow", "sent_back"), "send-back"
    assert states(folder)["ask_reboot"][0] == "answering", "send-back: the gate's other options keep answering"

    # The flag starts an update at once, whose check rejects a rewording of the lookup and keeps shadow: always.
    tries = [{"gates.yaml": gates_text(REWORDED)}, {"gates.yaml": gates_text(PINNED)}]
    plan.write_text(json.dumps({"tries": tries}))
    started = lines_of(runner, "optimize:")
    assert started and started[0].startswith(f"optimize: started (flagged {STEP})"), f"revision: {started}"
    wait_for(runner)
    ended = lines_of(runner, "optimize:")
    assert ended and ended[0].startswith("optimize: proposed "), f"revision: {ended}"
    history = next((folder / "state" / "optimize" / "update" / "repo" / ".autohelix" / "runs").glob("*/history.jsonl"))
    rejected = [json.loads(line) for line in history.read_text().splitlines()][1]
    assert not rejected["accepted"], "revision: the rewording is rejected"
    assert "the try doesn't resolve enough disagreements" in rejected["gates"][0]["output"], "revision: by the check"
    score = json.loads((folder / "state" / "optimize" / "update" / "files" / "score.json").read_text())
    assert score["flagged"] == [{"gate": STEP, "version": "v1", "options": ["lookup_line"]}], "revision: the flag"
    runs = [*score["read"], *score["scored"]]
    assert runs and read_record(store.runs_dir / f"{runs[0]}.jsonl").session != "eval", "revision"
    assert not any(read_record(store.runs_dir / f"{name}.jsonl").session == "eval" for name in runs), (
        "revision: an evaluation run is neither read nor scored"
    )
    review.approve(folder, ended[0].split("optimize: proposed ", 1)[1].split(" ", 1)[0])
    runner.guard()
    assert states(folder)["lookup_line"] == ("shadow", "pinned"), "revision: shadow: always keeps the lookup in shadow"
    assert states(folder)["ask_reboot"][0] == "answering", "revision: the question stays, so the version stays"

    # Rolling back to the placed gates file removes the pin, so the lookup earns answering on picks of its own.
    review.rollback(folder, placed)
    runner.tick()
    runner.guard()
    assert states(folder)["lookup_line"] == ("shadow", "unpinned"), "rollback: the lookup is in ordinary shadow"
    assert Registry.load(store.models_dir, STEP).active == "v1", "rollback: the version stays live"

    # Every update ran the folder's coding agent within a try's limit, with the Bedrock variable only for Claude Code.
    calls = json.loads((tmp_path / "calls.json").read_text())
    bedrock = "1" if agent_cli == "claude-code" else None
    limits = {"extra_args": ["--max-budget-usd", "10.00"]} if agent_cli == "claude-code" else {"timeout": "7200s"}
    agent = {"cli": agent_cli, "model": AGENTS[agent_cli], **limits}
    assert calls and calls == [{"agent": agent, "bedrock": bedrock}] * len(calls)


def test_try_claude_code_ended_at_its_budget_is_rejected_unchecked_and_next_try_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = stand_in_autohelix(tmp_path, monkeypatch)
    monkeypatch.setenv("E2E_AUTOHELIX_CHECKED", str(tmp_path / "checked.json"))
    folder = write_folder(tmp_path / "jit")
    for number in range(6):
        run(folder, number)
    # Claude Code reports reaching --max-budget-usd as an error (subtype error_max_budget_usd), so AutoHelix
    # rejects the try, here one that had written a gates file that would load, without checking it.
    whole = gates_text(OPTIONS)
    partial = whole[: whole.index("    - id: lookup_line") + len("    - id: l")]
    budget = "Reached maximum budget ($10.00)"
    tries = [
        {"gates.yaml": partial, "decision_points.yaml": POINTS, "agent_error": budget},
        {"gates.yaml": whole, "decision_points.yaml": POINTS},
    ]
    plan.write_text(json.dumps({"tries": tries}))
    found = asyncio.run(optimize(folder))
    assert found.proposal is not None, found.lines
    proposal = Store(folder).proposal(found.proposal)
    assert proposal.files["gates.yaml"] == whole, "the whole gates file, never the one cut off"
    assert "AutoHelix kept 1 of 2 tries" in proposal.notes
    assert "rejected 1 times: the agent's call failed" in proposal.notes
    assert json.loads((tmp_path / "checked.json").read_text()) == [2], "the cut-off try is never checked"


def test_score_check_judges_whatever_gates_file_it_is_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = stand_in_autohelix(tmp_path, monkeypatch)
    folder = write_folder(tmp_path / "jit")
    for number in range(6):
        run(folder, number)
    # A gates file cut off in the middle of a key doesn't load, while one cut off in the middle of the second
    # option's id loads, as a gate of the first option and a step left to the LLM, and saves.
    whole = gates_text(OPTIONS)
    broken = whole[: whole.index("        input:") + len("        inp")]
    partial = whole[: whole.index("    - id: lookup_line") + len("    - id: l")]
    tries = [
        {"gates.yaml": broken, "decision_points.yaml": POINTS},
        {"gates.yaml": partial, "decision_points.yaml": POINTS},
    ]
    plan.write_text(json.dumps({"tries": tries}))
    found = asyncio.run(optimize(folder))
    assert found.proposal is not None, found.lines
    proposal = Store(folder).proposal(found.proposal)
    assert "AutoHelix kept 1 of 2 tries" in proposal.notes
    assert "rejected 1 times: the gates file isn't valid\n" in proposal.notes, "the broken file's reason, from one line"
    assert proposal.files["gates.yaml"] == partial, "the file that loads is judged on what it saves"
