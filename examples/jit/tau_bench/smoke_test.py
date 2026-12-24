"""The offline smoke test of the tau-bench example: its setup, episodes, batches, gates, labels, and report.

tau-bench's telecom environment, orchestrator, and evaluator are real, and so are the folder that
``setup.py`` makes and JIT itself. The agent's model (``ScriptedModel``), the user simulator's LLM, the
gate's labeler, and the decision model's server are stand-ins, and the backend is a manual one, so
the test calls no model, reaches no network, and trains nothing.

    uv run pytest -q smoke_test.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import report
import run_batches
import tau_demo.episode as episodes
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult
from tau2.data_model.message import AssistantMessage
from tau_demo.agent import EpisodeResult, run_episode

from ai_functions.experimental.jit import review
from ai_functions.experimental.jit.decision.ask import QUESTION_ID
from ai_functions.experimental.jit.decision.hmf_decision_model import HMFDecisionModel
from ai_functions.experimental.jit.decision.registry import Registry, Version
from ai_functions.experimental.jit.decision.serving import Serving, _write_serving
from ai_functions.experimental.jit.gates import labels as gate_labels
from ai_functions.experimental.jit.gates import load_gates
from ai_functions.experimental.jit.gates.caps import FireCaps, caps_path, write_caps
from ai_functions.experimental.jit.gates.labels import STEP_ID
from ai_functions.experimental.jit.quality import ANSWERING, OptionState, OptionStates, option_names, write_states
from ai_functions.experimental.jit.records import read_record, read_records
from ai_functions.experimental.jit.store import Store
from ai_functions.testing import ScriptedModel, Turn

HERE = Path(__file__).resolve().parent
STEP = "next_step"
STATUS_BAR = (
    "Could you please look at the status bar at the top of your phone's screen and tell me which icons you see?"
)
"""The fixed message of the written gate's ``check_status_bar`` option."""

EPISODE = [
    Turn(tool_calls=(("get_customer_by_phone", {"phone_number": "555-123-2002"}),)),
    Turn(tool_calls=(("send_message_to_user", {"message": STATUS_BAR}),)),
    Turn(tool_calls=(("send_message_to_user", {"message": "Thanks! Is there anything else I can help with?"}),)),
    Turn(tool_calls=(("done", {}),)),
    Turn(text="The customer's phone was checked."),
]
"""The scripted agent's episode: a lookup, the status-bar question, a message in its own words, and done."""

STOPS_EARLY = [Turn(tool_calls=(("get_customer_by_phone", {"phone_number": "555-123-2002"}),))]
"""A scripted agent whose run fails after one lookup, before it calls done, since its script runs out."""

ASKS_IN_TEXT = [
    Turn(text="Could you tell me which line has the problem?"),
    Turn(tool_calls=(("done", {}),)),
    Turn(text="The customer was helped."),
]
"""A scripted agent that asks the customer in plain text, and then calls done and answers."""

LOOKUP_CUSTOMER = 'lookup_customer:get_customer_by_phone(phone_number="555-123-2002")'
"""The candidate call that looks up the customer by the number in their first message."""


def customer_reply(messages: list[Any]) -> str:
    """Return the stand-in customer's reply to the agent's newest message, which the user simulator's view flips."""
    said = [str(m.content or "") for m in messages if getattr(m, "role", "") == "user" and m.content]
    newest = said[-1] if said else ""
    if not [m for m in messages if getattr(m, "role", "") == "assistant"]:
        return "Hi, my phone can't send picture messages. My number is 555-123-2002."
    if "status bar" in newest:
        return "I see full signal bars and an LTE icon."
    return "No, thanks."


def fake_generate(model: str, messages: list[Any], **kwargs: Any) -> AssistantMessage:
    """The user simulator's LLM call, answered by ``customer_reply``, at no cost."""
    return AssistantMessage(role="assistant", content=customer_reply(messages), cost=0.0)


class Labeler(DecisionModel):
    """A stand-in labeler that labels each step it is asked about ``other_message``."""

    def __init__(self) -> None:
        super().__init__()
        self.asked = 0

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        self.asked += 1
        return DecisionResult(answers={STEP_ID: "other_message"}, metadata=DecisionMetadata(latency_ms=1))


def set_up(root: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Run ``setup.py`` for an example's folder at ``root``, with ``options``."""
    command = [sys.executable, str(HERE / "setup.py"), "--root", str(root), "--count", "6", *options]
    return subprocess.run(command, capture_output=True, text=True, cwd=HERE)


@pytest.fixture
def labeler(monkeypatch: pytest.MonkeyPatch) -> Labeler:
    found = Labeler()
    monkeypatch.setattr(gate_labels, "build_labeler", lambda settings: found)
    return found


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, labeler: Labeler) -> Path:
    """Return a folder that ``setup.py`` made with the written gate and no audits, with a stand-in customer."""
    found = tmp_path / "tau"
    result = set_up(found, "--manual", "--gates", "written", "--audit-rate", "0", "--explore-rate", "0")
    assert result.returncode == 0, result.stderr
    monkeypatch.setattr("tau2.user.user_simulator.generate", fake_generate)
    return found


def tasks(root: Path, name: str = "train_0-5.json") -> list[str]:
    return json.loads((root / "tasks" / name).read_text())


def prompt(root: Path) -> str:
    return (root / "prompt.md").read_text()


async def episode(root: Path, task: str, script: list[Turn], evaluation: bool = False) -> EpisodeResult:
    return await run_episode(root / "jit", task, ScriptedModel(list(script)), prompt(root), evaluation)


def tool_calls(found: EpisodeResult, root: Path) -> list[str]:
    record = read_record(Store(root / "jit").runs_dir / f"{found.run}.jsonl")
    return [str(call["name"]) for model_call in record.calls for call in model_call.reply.get("tool_calls") or []]


def decided(found: EpisodeResult, root: Path) -> list[dict[str, Any]]:
    record = read_record(Store(root / "jit").runs_dir / f"{found.run}.jsonl")
    return [dict(line) for line in record.decisions if "answered_by" in line]


def rows(root: Path) -> list[dict[str, Any]]:
    data = Store(root / "jit").data_dir / STEP
    return [json.loads(line) for path in data.glob("*.jsonl") for line in path.read_text().splitlines() if line.strip()]


def episode_threads() -> list[str]:
    """Return the names of tau-bench's orchestrator threads still alive, after giving finished ones a moment."""
    time.sleep(0.2)
    return [thread.name for thread in threading.enumerate() if "_run_orchestrator" in thread.name]


def test_setup_writes_folder_with_evaluation_and_shuffled_training_tasks(root: Path) -> None:
    import setup

    test = tasks(root, "test.json")
    assert len(test) == 30 and test == setup.evaluation_tasks(30, 0), "chosen at random with the evaluation seed"
    assert setup.evaluation_tasks(30, 1) != test, "another seed chooses others"
    train = tasks(root)
    assert len(train) == 6 and not set(train) & set(test)
    assert tasks(root, "remaining.json") == train
    assert "<policy>" in prompt(root)
    recipe = (root / "jit" / "recipe.yaml").read_text()
    assert "  max_len: 16384" in recipe and "  label_policy: unbiased" in recipe and "  mode: warm" in recipe
    assert "  llm_input_per_million: 5.0" in recipe, "the score is in dollars"
    assert Store(root / "jit").applied() is not None, "the written gate is applied"


def test_setup_with_placed_gates_starts_with_none_and_sets_trigger_and_rates(tmp_path: Path) -> None:
    root = tmp_path / "placed"
    result = set_up(root, "--manual", "--place-after", "5", "--audit-rate", "0.2", "--explore-rate", "0")
    assert result.returncode == 0, result.stderr
    assert not (root / "jit" / "gates.yaml").exists() and Store(root / "jit").applied() is None
    config = (root / "jit" / "config.yaml").read_text()
    for line in ("    new_runs: 5", "  min_runs: 5", "  audit_rate: 0.2", "  explore_rate: 0"):
        assert line in config.split("\n"), line
    assert "  auto: true" in config.split("\n"), "the runner places the gates on its own"
    written = set_up(tmp_path / "written", "--manual", "--gates", "written", "--no-optimize")
    assert written.returncode == 0, written.stderr
    assert "  auto: false" in (tmp_path / "written" / "jit" / "config.yaml").read_text().split("\n")
    assert set_up(tmp_path / "none", "--no-optimize").returncode != 0, "only jit optimize places gates"
    refused = set_up(tmp_path / "other", "--explore-rate", "1.5")
    assert refused.returncode != 0 and "--audit-rate and --explore-rate must be from 0 to 1" in refused.stderr


def test_fresh_setup_deletes_only_folder_this_script_made(tmp_path: Path) -> None:
    other = tmp_path / "projects"
    other.mkdir()
    (other / "notes.txt").write_text("mine")
    refused = set_up(other, "--manual", "--fresh")
    assert refused.returncode != 0 and "isn't a folder made by this script, so --fresh doesn't" in refused.stderr
    assert (other / "notes.txt").read_text() == "mine", "the folder is left as it was"
    plain = set_up(other, "--manual")
    assert plain.returncode != 0 and "--fresh" not in plain.stderr, "no hint to delete it"
    made = tmp_path / "made"
    assert set_up(made, "--manual").returncode == 0
    (made / "stray.txt").write_text("old")
    again = set_up(made, "--manual", "--fresh")
    assert again.returncode == 0, again.stderr
    assert not (made / "stray.txt").exists() and (made / "jit" / "config.yaml").is_file(), "made again"


def test_setup_takes_backend_file_of_ones_own(tmp_path: Path) -> None:
    mine = tmp_path / "mine.yaml"
    mine.write_text(f"kind: manual\njobs_dir: {tmp_path / 'jobs'}\n")
    result = set_up(tmp_path / "mine", "--backend-file", str(mine))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "mine" / "jit" / "backend.yaml").read_text() == mine.read_text(), "copied as it is"


async def test_episode_before_gates_are_placed_goes_to_llm_and_records_its_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "placed"
    assert set_up(root, "--manual").returncode == 0
    monkeypatch.setattr("tau2.user.user_simulator.generate", fake_generate)
    found = await episode(root, tasks(root)[0], EPISODE)
    assert found.status == "ok" and isinstance(found.reward, float)
    assert decided(found, root) == [], "no gate decides a call yet"
    record = read_record(Store(root / "jit").runs_dir / f"{found.run}.jsonl")
    assert record.reward == found.reward and len(record.calls) == len(EPISODE), "every call is recorded"


async def test_episode_runs_end_to_end_and_each_step_is_labeled(root: Path, labeler: Labeler) -> None:
    found = await episode(root, tasks(root)[0], EPISODE)
    assert found.status == "ok", found
    assert tool_calls(found, root) == ["get_customer_by_phone", "send_message_to_user", "send_message_to_user", "done"]
    assert (found.termination, found.stopped_early) == ("agent_stop", False) and isinstance(found.reward, float)
    assert episode_threads() == []
    labels = [(entry["label"], entry["labeled_by"]) for entry in decided(found, root)]
    # The lookup is a candidate of lookup_customer, from the number in the customer's first message, the
    # status-bar question is its option's, the thanks is in the agent's own words, and done is end_conversation's
    # call. The final answer is asked about too.
    assert labels == [
        (LOOKUP_CUSTOMER, "tool_call"),
        ("check_status_bar", "tool_call"),
        ("other_message", "llm"),
        ("end_conversation", "tool_call"),
        ("other_message", "llm"),
    ]
    assert labeler.asked == 2 and len(rows(root)) == 5


async def test_written_gate_keeps_every_rule_against_episodes_runs(root: Path) -> None:
    for task in tasks(root)[:2]:
        assert (await episode(root, task, EPISODE)).status == "ok"
    folder = root / "jit"
    (folder / "gates.yaml").write_text((folder / "gates.yaml").read_text() + "# checked again\n")
    checked = review.check(folder)
    assert (checked.error, dict(checked.held), checked.runs) == (None, {}, 2), "no run's values in its fixed text"


async def test_evaluation_episode_writes_no_rows_and_is_recorded_as_evaluation(root: Path) -> None:
    found = await episode(root, tasks(root, "test.json")[0], EPISODE, evaluation=True)
    assert found.status == "ok" and found.evaluation
    assert rows(root) == [], "JIT never trains on an evaluation run"
    assert read_record(Store(root / "jit").runs_dir / f"{found.run}.jsonl").evaluation


async def test_setup_of_existing_folder_lists_only_episodes_still_to_run(root: Path) -> None:
    train = tasks(root)
    assert (await episode(root, train[0], EPISODE)).status == "ok"
    result = subprocess.run(
        [sys.executable, str(HERE / "setup.py"), "--root", str(root)], capture_output=True, text=True, cwd=HERE
    )
    assert result.returncode == 0, result.stderr
    assert tasks(root, "remaining.json") == train[1:]
    assert "1 of 6 training episodes have run" in result.stdout
    # An episode whose agent failed, which tau-bench still scored as it stood, is still to run.
    assert (await episode(root, train[1], [])).status != "ok"
    again = subprocess.run(
        [sys.executable, str(HERE / "setup.py"), "--root", str(root)], capture_output=True, text=True, cwd=HERE
    )
    assert again.returncode == 0, again.stderr
    assert tasks(root, "remaining.json") == train[1:]


async def test_batch_runs_its_episodes_at_once_each_scored_with_its_own_labels(root: Path) -> None:
    chosen = tasks(root, "remaining.json")[:3]
    lines: list[str] = []
    status = await run_batches.run_batches(
        root, chosen, batch=3, concurrency=3, models=lambda: ScriptedModel(list(EPISODE)), out=lines.append
    )
    assert status == 0, lines
    records = read_records(Store(root / "jit").runs_dir)
    assert sorted(str(record.task) for record in records) == sorted(chosen)
    # The three ran at the same time: each started before any ended.
    assert max(record.started_at for record in records) < min(
        str(record.ended["at"]) for record in records if record.ended
    )
    assert all(record.reward is not None for record in records) and episode_threads() == []
    assert len(rows(root)) == 15 and len({row["session"] for row in rows(root)}) == 3
    assert sum(line.startswith("---- ") for line in lines) == 3 and "3 episode(s): 3 ok, 0 failed" in lines[-1]


async def test_batches_stop_after_one_whose_every_episode_failed(root: Path) -> None:
    chosen = tasks(root, "remaining.json")[:4]
    lines: list[str] = []
    # An agent with no turns fails at its first call, as one whose credentials expired does.
    status = await run_batches.run_batches(
        root, chosen, batch=2, concurrency=2, models=lambda: ScriptedModel([]), out=lines.append
    )
    assert status == 1 and "every episode of this batch failed, so the 2 after it don't run" in lines
    assert len(read_records(Store(root / "jit").runs_dir)) == 2


async def test_batches_wait_while_version_is_on_its_way_and_at_most_longest_pause(root: Path) -> None:
    chosen = tasks(root, "remaining.json")[:2]
    reasons = iter(["next_step v1 is training", "next_step v1 is training", "next_step v1 was accepted", None, None])
    lines: list[str] = []
    status = await run_batches.run_batches(
        root,
        chosen,
        batch=1,
        concurrency=1,
        models=lambda: ScriptedModel(list(EPISODE)),
        out=lines.append,
        pause=lambda: next(reasons),
        poll=0,
    )
    assert status == 0
    assert [line for line in lines if not line.startswith("---- ")][:4] == [
        "waiting before the next batch, since next_step v1 is training",
        "waiting before the next batch, since next_step v1 was accepted",
        "done waiting, after 0.0 minutes",
        "== batch of episodes 1-1 of 2",
    ]
    stuck: list[str] = []
    await run_batches.run_batches(
        root,
        chosen[:1],
        batch=1,
        concurrency=1,
        models=lambda: ScriptedModel(list(EPISODE)),
        out=stuck.append,
        pause=lambda: "v9 is training",
        max_pause=0,
    )
    assert stuck[0].startswith("waited 0 minutes, the most one pause lasts, while v9 is training")


def test_version_in_flight_comes_from_jit_status(root: Path) -> None:
    folder = root / "jit"
    assert run_batches.version_in_flight(folder) is None
    loaded = load_gates(folder)
    assert loaded is not None
    fingerprint = loaded.gates[0].question.fingerprint
    with Registry.edit(Store(folder).models_dir, STEP) as registry:
        registry.versions.append(Version("v1", fingerprint, "b", "a", {}, None, 0, 0, "t", None, stage="training"))
    assert run_batches.version_in_flight(folder) == "next_step v1 is training"
    with Registry.edit(Store(folder).models_dir, STEP) as registry:
        registry.versions[-1] = Version("v1", fingerprint, "b", "a", {}, None, 0, 0, "t", True, stage="accepted")
    assert run_batches.version_in_flight(folder) == "next_step v1 was accepted and isn't live yet"


async def test_step_with_two_tool_calls_keeps_their_order_so_episode_is_scored(root: Path) -> None:
    # Strands runs a step's tool calls at once, and tau-bench orders messages by when they were made, so a
    # message made before the other call's result would break the replay that scores the episode.
    lookups = (
        ("get_customer_by_phone", {"phone_number": "555-123-2002"}),
        ("get_customer_by_id", {"customer_id": "C1001"}),
    )
    found = await episode(
        root, tasks(root)[4], [Turn(tool_calls=lookups), Turn(tool_calls=(("done", {}),)), Turn(text="ok")]
    )
    assert (found.reward_error, found.termination) == (None, "agent_stop") and isinstance(found.reward, float)


async def test_episode_whose_scoring_fails_is_unscored_and_run_goes_on(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(self: episodes.TelecomGymEnv) -> Any:
        raise ValueError("the replay failed")

    monkeypatch.setattr(episodes.TelecomGymEnv, "_get_reward", fails)
    found = await episode(root, tasks(root)[5], EPISODE)
    assert found.status == "ok" and tool_calls(found, root)[-1] == "done"
    assert (found.reward, found.reward_error) == (None, "ValueError: the replay failed")


def blank_starts(monkeypatch: pytest.MonkeyPatch, blanks: int) -> list[int]:
    """Make the first ``blanks`` starts of an episode end with no first message, and return the starts made."""
    starts: list[int] = []
    reset = episodes.TelecomGymEnv.reset

    def blank_then_real(self: episodes.TelecomGymEnv, *args: Any, **kwargs: Any) -> Any:
        starts.append(len(starts) + 1)
        return ("", {}) if len(starts) <= blanks else reset(self, *args, **kwargs)

    monkeypatch.setattr(episodes.TelecomGymEnv, "reset", blank_then_real)
    monkeypatch.setattr(episodes, "START_WAIT_SECONDS", 0.0)
    return starts


async def test_episode_whose_start_has_no_first_message_is_started_again(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts = blank_starts(monkeypatch, blanks=episodes.START_TRIES - 1)
    found = await episode(root, tasks(root)[5], EPISODE)
    assert starts == list(range(1, episodes.START_TRIES + 1))
    assert found.status == "ok" and tool_calls(found, root)[-1] == "done"


async def test_episode_that_never_gets_first_message_fails_without_run_or_agent(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts = blank_starts(monkeypatch, blanks=episodes.START_TRIES)
    agent = ScriptedModel(list(EPISODE))
    with pytest.raises(episodes.EpisodeStartError, match="gave no first message"):
        await run_episode(root / "jit", tasks(root)[5], agent, prompt(root))
    assert len(starts) == episodes.START_TRIES and agent.remaining_turns == len(EPISODE), "the agent is never asked"
    assert read_records(Store(root / "jit").runs_dir) == [], "no run is recorded"


async def test_plain_text_answer_goes_to_customer_while_episode_goes_on(root: Path) -> None:
    found = await episode(root, tasks(root)[0], ASKS_IN_TEXT)
    # The question became a message to the customer, the agent went on, and its final answer, after done, ended
    # its run.
    assert tool_calls(found, root) == ["send_message_to_user", "done"]
    assert (found.status, found.termination, found.stopped_early) == ("ok", "agent_stop", False)
    assert [(entry["label"], entry["labeled_by"]) for entry in decided(found, root)][0] == ("other_message", "llm")


async def test_agent_that_stops_early_has_its_episode_ended_and_scored(root: Path) -> None:
    found = await episode(root, tasks(root)[1], STOPS_EARLY)
    assert (found.termination, found.stopped_early) == ("agent_stop", True)
    assert found.status != "ok" and episode_threads() == []


async def test_stuck_episode_is_given_up_so_run_ends(
    root: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(episodes, "STOP_TIMEOUT_SECONDS", 0.5)
    original = episodes.Episode._locked_send

    def stuck_on_done(self: episodes.Episode, build: Any) -> Any:
        message = build()
        if message.tool_calls and message.tool_calls[0].name == "done":
            time.sleep(3)
        return original(self, lambda: message)

    monkeypatch.setattr(episodes.Episode, "_locked_send", stuck_on_done)
    started = time.perf_counter()
    with caplog.at_level(logging.WARNING, logger="tau_demo.agent"):
        found = await episode(root, tasks(root)[2], STOPS_EARLY)
    # The run ends within the limit, though its agent failed, rather than wait for the stuck stop.
    assert time.perf_counter() - started < 3 and found.termination is None
    assert "didn't end within 0.5 seconds" in caplog.text


def serve_version(root: Path, monkeypatch: pytest.MonkeyPatch, pick: Any) -> list[tuple[str, list[str]]]:
    """Make a version of next_step live, every option answering, whose stand-in server answers with ``pick``.

    Returns the states it is asked about, each with the options it is asked with, in their order.
    """
    folder = root / "jit"
    store = Store(folder)
    loaded = load_gates(folder)
    assert loaded is not None
    gate = loaded.gates[0]
    fingerprint = gate.question.fingerprint
    with Registry.edit(store.models_dir, STEP) as registry:
        registry.versions.append(Version("v1", fingerprint, "b", "a", {}, None, 0, 0, "t", True))
        registry.activate("v1", fingerprint)
    now = datetime.now(UTC).isoformat()
    _write_serving(store.models_dir, Serving(STEP, "v1", fingerprint, "http://decision-model.invalid", 16384, now, "t"))
    since = "2000-01-01T00:00:00+00:00"
    states = {
        name: OptionState(ANSWERING, since, "set by the test", cause="earned")
        for name in option_names(gate.gate.options)
    }
    write_states(store.models_dir, STEP, OptionStates("v1", "t", fingerprint, states))
    # The caps the runner would have learned for v1: each option once, and the gate 20 times.
    write_caps(caps_path(store.models_dir, STEP, "v1"), FireCaps({}, 20, 0, "t"))
    asked: list[tuple[str, list[str]]] = []

    async def reply(self: HMFDecisionModel, state: object, questions: object, **kwargs: object) -> DecisionResult:
        options = [str(choice) for choice in questions[QUESTION_ID]["choices"]]  # type: ignore[index]
        asked.append((str(state), options))
        answer = pick(str(state), options)
        metadata = DecisionMetadata(
            latency_ms=1, probabilities={QUESTION_ID: {answer: 0.95}}, confidence={QUESTION_ID: 0.95}
        )
        return DecisionResult(answers={QUESTION_ID: answer}, metadata=metadata)

    monkeypatch.setattr(HMFDecisionModel, "_ask", reply)
    return asked


def status_bar_once(state: str, options: list[str]) -> str:
    """The stand-in server's answer: the status-bar question, until the customer was asked it, and then a hand-off."""
    return "agent_tool" if "status bar" in state else "check_status_bar"


async def test_live_version_sends_its_options_message_and_llm_takes_steps_it_hands_off(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = serve_version(root, monkeypatch, status_bar_once)
    found = await episode(root, tasks(root)[3], [Turn(tool_calls=(("done", {}),)), Turn(text="Checked.")])
    # The first step is the version's status-bar question, sent without the LLM, and the next two, which it
    # hands off, are the LLM's: done, and the final answer.
    assert tool_calls(found, root) == ["send_message_to_user", "done"] and len(asked) == 3
    steps = decided(found, root)
    assert (steps[0]["answered_by"], steps[0]["answer"]) == ("decision_model", "check_status_bar")
    assert [entry.get("fallback_reason") for entry in steps[1:]] == ["handed_off", "handed_off"]


LOOKUP_LINE = 'lookup_line:get_details_by_id(id="L1002")'
"""The candidate call that looks up the customer's line L1002, one of the ids their account lists."""


def lookups_then_hand_off(state: str, options: list[str]) -> str:
    """Look up the customer, then their line L1002, then hand off, each a candidate of the step's own options."""
    for option in (LOOKUP_CUSTOMER, LOOKUP_LINE):
        if option in options:
            return option
    return "agent_tool"


async def test_live_version_makes_candidate_calls_from_values_of_real_tool_results(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = serve_version(root, monkeypatch, lookups_then_hand_off)
    found = await episode(root, tasks(root)[3], [Turn(tool_calls=(("done", {}),)), Turn(text="Checked.")])
    assert tool_calls(found, root) == ["get_customer_by_phone", "get_details_by_id", "done"]
    # The customer's account, a telecom tool's JSON without its prefix, gives the lookups of its lines and bills.
    first, second, *_ = [options for _, options in asked]
    assert [option for option in first if ":" in option] == [LOOKUP_CUSTOMER]
    lookups = [option for option in second if option.startswith("lookup_line:")]
    assert LOOKUP_LINE in lookups and len(lookups) >= 3
    assert '"customer_id": "C1001"' in asked[1][0] and "tool result: tool:" not in asked[1][0]
    assert [entry.get("answer") for entry in decided(found, root)[:2]] == [LOOKUP_CUSTOMER, LOOKUP_LINE]


async def test_report_gives_each_episode_and_totals(root: Path) -> None:
    await episode(root, tasks(root)[0], EPISODE)
    await episode(root, tasks(root, "test.json")[0], EPISODE, evaluation=True)
    lines = report.report(root)
    assert lines[0].startswith("run   ok") and "5 steps, 0 by a decision model" in lines[0]
    assert lines[1].startswith("eval  ok"), "an evaluation run is reported apart, though its steps are decided too"
    assert lines[2].startswith("\n2 episodes (2 scored): mean tau-bench reward")
    assert "evaluation runs: 1" in lines[-1], "the package's lines by version follow"


def test_stand_in_labeler_and_customer_need_no_network(root: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert gate_labels.build_labeler(None).__class__ is Labeler  # type: ignore[arg-type]


def test_agent_runs_on_bedrock_by_default_or_on_any_model_litellm_names() -> None:
    from strands.models.bedrock import BedrockModel
    from strands.models.litellm import LiteLLMModel

    on_litellm = run_batches.agent_model("litellm", "openai/gpt-5.5")
    assert isinstance(on_litellm, LiteLLMModel) and on_litellm.get_config()["model_id"] == "openai/gpt-5.5"
    on_bedrock = run_batches.agent_model("bedrock", "us.anthropic.claude-opus-4-8")
    assert (
        isinstance(on_bedrock, BedrockModel) and on_bedrock.get_config()["model_id"] == "us.anthropic.claude-opus-4-8"
    )
