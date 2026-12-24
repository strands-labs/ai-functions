"""Gates at run time, which decide an agent's model calls in ``JITModel`` and label the steps the LLM takes.

The agent is scripted (``ScriptedModel``), its tools note their calls, and each gate's live version
is a stand-in decision model that gives one answer per call, so no test calls a model or a server.
"""

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult, LLMDecisionModel, Uncertain
from strands.tools import tool

from ai_functions import ai_function
from ai_functions.experimental import jit
from ai_functions.experimental.jit.attach import JITModel, Reply
from ai_functions.experimental.jit.decision.ask import QUESTION_ID
from ai_functions.experimental.jit.decision.calls import CallRecord, CallSettings
from ai_functions.experimental.jit.gates import labels as gate_labels
from ai_functions.experimental.jit.gates import load_gates, parse_gates, runtime
from ai_functions.experimental.jit.gates.caps import FireCaps
from ai_functions.experimental.jit.gates.expand import candidate_name
from ai_functions.experimental.jit.gates.file import gate_question
from ai_functions.experimental.jit.gates.runtime import SHADOW, ActiveGate, AgentGates
from ai_functions.experimental.jit.records import read_record
from ai_functions.experimental.jit.runs import LiveVersion
from ai_functions.experimental.jit.store import Store
from ai_functions.testing import RuntimeHarness, ScriptedModel, Turn

STEP = "next_step"
ROUTE = "route"
TASK = "My phone has no signal"
REBOOT = "Could you reboot your phone and let me know once it's done?"
CUSTOMER = "The customer says: done, it restarted."

CALLS: list[tuple[str, dict[str, object]]] = []
"""Each tool call the agent made, in order."""


@tool
def send_message_to_user(message: str) -> str:
    """Send the customer a message, and get their reply."""
    CALLS.append(("send_message_to_user", {"message": message}))
    return CUSTOMER


@tool
def lookup(id: str) -> str:  # noqa: A002 -- the tool's argument is the line's id
    """Look up a line."""
    CALLS.append(("lookup", {"id": id}))
    return f"line {id} is active"


@tool
def find_lines() -> str:
    """Find the customer's lines."""
    CALLS.append(("find_lines", {}))
    return json.dumps({"customer": "C1", "line_ids": ["L1", "L2"]})


@tool
def post_message(message: str) -> str:
    """Post a message to the customer."""
    CALLS.append(("post_message", {"message": message}))
    return '{"sent": true}'


@ai_function[str](structured_output=False, tools=[send_message_to_user, lookup, find_lines])
def support(message: str) -> str:
    """Help the customer: {message}"""


OPTIONS: list[dict[str, object]] = [
    {"id": "ask_reboot", "tool_call": {"name": "send_message_to_user", "input": {"message": REBOOT}}},
    {"id": "lookup_line", "tool_call": {"name": "lookup", "input": {"id": "L1"}}},
    {"id": "agent_tool", "labels": "other_tool_calls"},
    {"id": "other_message", "labels": "other_answers"},
]
"""The options of a gate at every step of a support agent, two tool calls and two that hand the step to the LLM."""

ROUTE_GATE: dict[str, object] = {
    "calls": "every_turn",
    "options": [
        {"id": "billing", "reply": "Billing will look into it today.", "description": "billing questions"},
        {"id": "technical", "reply": "Technical support will look into it today."},
        {"id": "sales", "reply": "Sales will get back to you."},
    ],
}
"""A gate that routes each turn's message to a team."""


@pytest.fixture(autouse=True)
def no_calls() -> None:
    CALLS.clear()


class Server(DecisionModel):
    """A decision model that gives each answer in turn, and the last one from then on, uncertain below the minimum."""

    def __init__(self, *answers: tuple[str, float]) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[str, dict[str, Any]]] = []
        """Each call's state and question."""

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        answer, confidence = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        question = questions[QUESTION_ID]
        self.asked.append((str(state), dict(question)))
        uncertainty = question.get("uncertainty")
        minimum = uncertainty.get("min_confidence") if isinstance(uncertainty, dict) else None
        found = Uncertain() if minimum is not None and confidence < minimum else answer
        metadata = DecisionMetadata(
            latency_ms=1, probabilities={QUESTION_ID: {answer: confidence}}, confidence={QUESTION_ID: confidence}
        )
        return DecisionResult(answers={QUESTION_ID: found}, metadata=metadata)


def write_folder(
    tmp_path: Path,
    gates: dict[str, object],
    user_tools: dict[str, object] | None = None,
    checked: bool = True,
    **live: object,
) -> Path:
    """Write a JIT folder with ``gates`` and a decision points file for them, its gates file checked if ``checked``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    settings = {"threshold": 0.5, "audit_rate": 0.0, "explore_rate": 0.0, **live}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"live": settings}), encoding="utf-8")
    data: dict[str, object] = {"gates": gates} if user_tools is None else {"user_tools": user_tools, "gates": gates}
    text = yaml.safe_dump(data, sort_keys=False)
    (tmp_path / "gates.yaml").write_text(text, encoding="utf-8")
    points = {"points": {name: {"question": "What does the agent do next?"} for name in gates}}
    (tmp_path / "decision_points.yaml").write_text(yaml.safe_dump(points), encoding="utf-8")
    if checked:
        Store(tmp_path).apply_gates(text)
    return tmp_path


def live(folder: Path, point: str, server: DecisionModel, caps: FireCaps | None = None) -> dict[str, LiveVersion]:
    """Return a live version of a gate of the folder, trained on its question."""
    loaded = load_gates(folder)
    assert loaded is not None
    [found] = [item for item in loaded.gates if item.gate.name == point]
    return {point: LiveVersion(server, "v1", found.question.fingerprint, caps)}


def gate(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


async def run_agent(
    folder: Path,
    turns: list[Turn],
    versions: dict[str, LiveVersion] | None = None,
    message: str = TASK,
    **run: Any,
) -> tuple[Any, Path, ScriptedModel]:
    """Run the support agent once in a run of ``folder``, and return its result, its record, and its LLM."""
    inner = ScriptedModel(turns)
    with jit.run(folder, live=versions, **run) as current:
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(support.replace(model=JITModel(inner)))
            try:
                result: Any = await handle.run(message)
            except Exception as error:  # noqa: BLE001 -- a failed run is checked by its record
                result = error
    return result, current.path, inner


def decisions(path: Path) -> list[dict[str, Any]]:
    """Return the run's answered calls and labels, in order."""
    return [dict(line) for line in read_record(path).decisions if "answered_by" in line]


def rows(folder: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for found in sorted((folder / "state" / "data").rglob("*.jsonl"))
        for line in found.read_text().splitlines()
        if line.strip()
    ]


async def test_without_version_llm_answers_and_its_answer_is_label_of_turn(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})
    result, path, _ = await run_agent(folder, [Turn(text="Billing will look into it today.")])
    assert result.strip() == "Billing will look into it today."
    [row] = rows(folder)
    assert (row["label"], row["source"], row["labeled_by"], row["decision_model_confidence"]) == (
        "billing",
        "collecting",
        "reply",
        None,
    )
    loaded = load_gates(folder)
    assert loaded is not None and (row["gates"], row["version"], row["run"]) == (
        loaded.hash,
        None,
        read_record(path).run,
    )


async def test_confident_decision_model_answers_turn_with_reply_and_llm_is_not_called(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})
    server = Server(("sales", 0.9))
    result, path, inner = await run_agent(folder, [], live(folder, ROUTE, server))
    assert result.strip() == "Sales will get back to you." and inner.remaining_turns == 0
    [row] = rows(folder)
    assert (row["type"], row["answer"], row["version"]) == ("decision_model", "sales", "v1")
    [call] = read_record(path).calls
    assert call.answered_by == "decision_model"
    # The decision model reads each option's description beside its id.
    assert server.asked[0][1]["descriptions"] == {"billing": "billing questions", "technical": None, "sales": None}


async def test_deferred_turn_is_labeled_by_final_answer_after_tool_call_with_tokens_of_both_calls(
    tmp_path: Path,
) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE}, threshold=0.9)
    turns = [
        Turn(tool_calls=(("lookup", {"id": "L1"}),), input_tokens=100, output_tokens=7),
        Turn(text="Billing will look into it today.", input_tokens=150, output_tokens=9),
    ]
    _, path, _ = await run_agent(folder, turns, live(folder, ROUTE, Server(("sales", 0.3))))
    [row] = rows(folder)
    assert (row["label"], row["source"], row["decision_model_answer"], row["decision_model_confidence"]) == (
        "billing",
        "deferred",
        "sales",
        0.3,
    )
    assert (row["cost"]["llm_input_tokens"], row["cost"]["llm_output_tokens"]) == (250, 16)
    assert "state" not in decisions(path)[0], "a gate's decision lines leave out the conversation"


@pytest.mark.parametrize("answer", ["I can't tell.", "Technical and sales both apply."])
async def test_answer_naming_no_option_or_several_gets_no_label(tmp_path: Path, answer: str) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})
    await run_agent(folder, [Turn(text=answer)])
    assert rows(folder) == []


async def test_llm_that_fails_after_deferral_records_no_label(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE}, threshold=0.9)
    result, path, _ = await run_agent(folder, [], live(folder, ROUTE, Server(("sales", 0.3))))
    assert isinstance(result, Exception) and rows(folder) == []
    assert read_record(path).calls[0].error is not None


async def test_last_user_message_state_gives_decision_model_newest_message_only(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {ROUTE: {**ROUTE_GATE, "state": "last_user_message"}})
    server = Server(("sales", 0.9))
    await run_agent(folder, [], live(folder, ROUTE, server))
    assert server.asked[0][0].startswith(f"Help the customer: {TASK}")


async def test_label_reply_setting_leaves_answer_naming_option_unlabeled(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {ROUTE: {**ROUTE_GATE, "label": "reply"}})
    await run_agent(folder, [Turn(text="I can't help with sales, but someone will call you.")])
    assert rows(folder) == []


async def test_unchecked_gates_file_gives_run_no_gates_and_says_how_to_check_it(tmp_path: Path, caplog) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE}, checked=False)
    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.runs"):
        for _ in range(2):
            result, path, _ = await run_agent(folder, [Turn(text="Billing will look into it today.")])
            assert result.strip() == "Billing will look into it today."
    assert rows(folder) == []
    assert (
        caplog.text.count("isn't checked yet, so run") == 1
        and "run `jit run`, or `jit check`, to check it" in caplog.text
    )
    assert [entry["kind"] for entry in Store(folder).entries()] == ["unchecked_gates"]
    started = json.loads(path.read_text().splitlines()[0])
    assert started["gates"] is not None and started["gated"] is False
    Store(folder).apply_gates((folder / "gates.yaml").read_text())
    await run_agent(folder, [Turn(text="Billing will look into it today.")])
    assert [row["label"] for row in rows(folder)] == ["billing"]


async def test_live_version_of_another_question_answers_nothing(tmp_path: Path, caplog) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})
    stale = {ROUTE: LiveVersion(Server(("sales", 0.9)), "v1", "0000000000000000")}
    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.runs"):
        result, _, _ = await run_agent(folder, [Turn(text="Billing will look into it today.")], stale)
    assert result.strip() == "Billing will look into it today."
    [row] = rows(folder)
    assert (row["source"], row["version"]) == ("collecting", None)
    assert "was trained on the question 0000000000000000, but the gate now asks" in caplog.text


async def test_fired_tool_call_runs_as_call_of_agent_and_next_call_is_decided_again(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: gate()})
    server = Server(("lookup_line", 0.9), ("other_message", 0.9))
    result, path, inner = await run_agent(folder, [Turn(text="Your line is active.")], live(folder, STEP, server))
    assert result.strip() == "Your line is active." and CALLS == [("lookup", {"id": "L1"})]
    # The fired call's result is in the state of the next call, which the gate decides too.
    assert len(server.asked) == 2 and "tool result: line L1 is active" in server.asked[1][0]
    fired, labeled = decisions(path)
    assert (fired["answered_by"], fired["answer"]) == ("decision_model", "lookup_line")
    assert (labeled["answered_by"], labeled["label"]) == ("llm", "other_message")
    assert inner.remaining_turns == 0


async def test_option_fired_last_is_not_fired_again_until_llm_takes_step(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: gate()})
    _, path, _ = await run_agent(
        folder, [Turn(text="Thanks for waiting.")], live(folder, STEP, Server(("ask_reboot", 0.9)))
    )
    assert [name for name, _ in CALLS] == ["send_message_to_user"]
    fired, labeled = decisions(path)
    assert fired["answer"] == "ask_reboot" and labeled["label"] == "other_message"
    assert (labeled["fallback_reason"], labeled["held"]) == ("blocked", "repeat")


async def test_option_that_may_repeat_fires_until_its_max_fires(tmp_path: Path) -> None:
    options = [{**OPTIONS[0], "repeat": True, "max_fires": 2}, *OPTIONS[1:]]
    folder = write_folder(tmp_path, {STEP: gate(options=options)})
    _, path, _ = await run_agent(
        folder, [Turn(text="Thanks for waiting.")], live(folder, STEP, Server(("ask_reboot", 0.9)))
    )
    assert [name for name, _ in CALLS] == ["send_message_to_user", "send_message_to_user"]
    assert [line.get("answer", line.get("label")) for line in decisions(path)] == [
        "ask_reboot",
        "ask_reboot",
        "other_message",
    ]
    assert decisions(path)[-1]["held"] == "cap", "the option's own max_fires"


async def test_option_fires_again_once_llm_took_step(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: gate()})
    turns = [Turn(tool_calls=(("lookup", {"id": "L2"}),)), Turn(text="Thanks for waiting.")]
    server = Server(("ask_reboot", 0.9), ("ask_reboot", 0.9), ("ask_reboot", 0.9), ("other_message", 0.9))
    await run_agent(folder, turns, live(folder, STEP, server))
    assert [name for name, _ in CALLS] == ["send_message_to_user", "lookup", "send_message_to_user"]


async def test_fires_are_counted_per_run(tmp_path: Path) -> None:
    options = [{"id": "billing", "reply": "Billing will look into it.", "max_fires": 1}, OPTIONS[3]]
    folder = write_folder(tmp_path, {STEP: gate(options=options)})
    versions = live(folder, STEP, Server(("billing", 0.9)))
    for _ in range(2):
        result, _, inner = await run_agent(folder, [], versions)
        assert result.strip() == "Billing will look into it." and inner.remaining_turns == 0


async def test_gate_fires_at_most_its_max_fires_in_run(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: gate(max_fires=1)})
    server = Server(("lookup_line", 0.9), ("ask_reboot", 0.9))
    _, path, _ = await run_agent(folder, [Turn(text="Thanks for waiting.")], live(folder, STEP, server))
    assert [name for name, _ in CALLS] == ["lookup"]
    [labeled] = [line for line in decisions(path) if line["answered_by"] == "llm"]
    assert (labeled["fallback_reason"], labeled["held"]) == ("blocked", "cap"), "the gate's max_fires"


@pytest.mark.parametrize(
    ("answer", "reason", "held"), [("agent_tool", "handed_off", None), ("transfer", "blocked", "tool_not_offered")]
)
async def test_confident_hand_over_or_tool_call_not_offered_goes_to_llm(
    tmp_path: Path, answer: str, reason: str, held: str | None
) -> None:
    options = [*OPTIONS, {"id": "transfer", "tool_call": {"name": "transfer_to_human"}}]
    folder = write_folder(tmp_path, {STEP: gate(options=options)})
    _, path, inner = await run_agent(folder, [Turn(text="Let me check.")], live(folder, STEP, Server((answer, 0.9))))
    assert CALLS == [] and inner.remaining_turns == 0
    [labeled] = decisions(path)
    assert (labeled["answered_by"], labeled["label"], labeled["source"]) == ("llm", "other_message", "fallback")
    assert (labeled["fallback_reason"], labeled.get("held")) == (reason, held)
    assert labeled["decision_model_confidence"] == 0.9


async def test_shadow_option_is_held_after_guards_and_llm_answers_with_pick_compared(tmp_path: Path) -> None:
    options = [{**OPTIONS[0], "shadow": "always"}, *OPTIONS[1:]]
    folder = write_folder(tmp_path, {STEP: gate(options=options)})
    turns = [Turn(tool_calls=(("send_message_to_user", {"message": REBOOT}),)), Turn(text="All set.")]
    _, path, _ = await run_agent(folder, turns, live(folder, STEP, Server(("ask_reboot", 0.9), ("other_message", 0.9))))
    first = decisions(path)[0]
    assert (first["label"], first["decision_model_answer"], first["fallback_reason"], first["held"]) == (
        "ask_reboot",
        "ask_reboot",
        "blocked",
        "shadow",
    )
    assert CALLS == [("send_message_to_user", {"message": REBOOT})], "the LLM made the call, not the gate"


async def test_each_llm_step_is_labeled_by_what_it_does(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: gate()})
    turns = [
        Turn(tool_calls=(("lookup", {"id": "L1"}),)),
        Turn(tool_calls=(("send_message_to_user", {"message": REBOOT}),)),
        Turn(tool_calls=(("send_message_to_user", {"message": "Please toggle Airplane Mode."}),)),
        Turn(text="All set."),
    ]
    _, path, _ = await run_agent(folder, turns)
    # The message in the LLM's own words calls a tool that an option calls, but with other words, so it gets
    # no label.
    assert [line["label"] for line in decisions(path)] == ["lookup_line", "ask_reboot", "other_message"]
    assert [line["labeled_by"] for line in decisions(path)] == ["tool_call", "tool_call", "other"]


def agent_gates(
    gate_entry: dict[str, object],
    settings: CallSettings,
    server: DecisionModel | None,
    events: list[Any] | None = None,
) -> AgentGates:
    """Return one gate's run-time state, whose calls' events go to ``events`` and which writes no rows."""
    [found] = parse_gates(yaml.safe_dump({"gates": {STEP: gate_entry}}, sort_keys=False), "gates.yaml")
    active = ActiveGate(found, gate_question(found), settings, server, "v1")
    sink = (events if events is not None else []).append
    return AgentGates([active], lambda _, __: CallRecord(STEP, STEP, "s", sink, None, write_rows=False), None)


async def test_audited_and_shadow_picks_are_not_fires() -> None:
    message = [{"role": "user", "content": [{"text": TASK}]}]
    offered = [{"name": "send_message_to_user"}, {"name": "lookup"}]
    options = [{**OPTIONS[0], "repeat": True}, {**OPTIONS[1], "shadow": "always"}, *OPTIONS[2:]]
    audited = agent_gates(gate(options=options, max_fires=1), CallSettings(audit_rate=1.0), Server(("ask_reboot", 0.9)))
    assert (await audited.before(message, offered)).option is None, "an audit sends the call to the LLM"
    audited.gates = (replace(audited.gates[0], settings=CallSettings()),)
    assert (await audited.before(message, offered)).option is not None, "the audit was no fire, so the cap allows one"
    assert (await audited.before(message, offered)).option is None, "and the cap of 1 stops the next"
    shadowed = agent_gates(
        gate(options=options, max_fires=1), CallSettings(), Server(("lookup_line", 0.9), ("ask_reboot", 0.9))
    )
    assert (await shadowed.before(message, offered)).option is None, "a shadow pick sends the call to the LLM"
    assert (await shadowed.before(message, offered)).option is not None, "the shadow pick was no fire either"


LOOKUP_GATE = gate(
    options=[
        OPTIONS[0],
        {
            "id": "lookup_line",
            "description": "Look up the line",
            "expand": {"tool": "lookup", "arguments": {"id": {"keys": ["line_ids"]}}},
        },
        *OPTIONS[2:],
    ]
)
L1 = candidate_name("lookup_line", "lookup", {"id": "L1"})
L2 = candidate_name("lookup_line", "lookup", {"id": "L2"})


async def test_confident_pick_of_candidate_makes_its_call(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: LOOKUP_GATE})
    turns = [Turn(tool_calls=(("find_lines", {}),)), Turn(text="Line L2 is active.")]
    server = Server(("agent_tool", 0.9), (L2, 0.9), ("other_message", 0.9))
    _, path, _ = await run_agent(folder, turns, live(folder, STEP, server))
    assert CALLS == [("find_lines", {}), ("lookup", {"id": "L2"})]
    # The call after find_lines is asked with its own options, the candidates in place of the option that expands.
    assert server.asked[1][1]["choices"] == ["ask_reboot", L2, L1, "agent_tool", "other_message"]
    assert [line.get("answer") for line in decisions(path) if line["answered_by"] == "decision_model"] == [L2]


async def test_each_llm_step_is_labeled_with_call_options_and_coverage(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: LOOKUP_GATE})
    turns = [
        Turn(tool_calls=(("find_lines", {}),)),
        Turn(tool_calls=(("lookup", {"id": "L1"}),)),
        Turn(tool_calls=(("lookup", {"id": "L9"}),)),
        Turn(text="Done."),
    ]
    _, path, _ = await run_agent(folder, turns)
    labeled = decisions(path)
    assert [line["label"] for line in labeled] == ["agent_tool", L1, "agent_tool", "other_message"]
    assert [line["candidates_cover_call"] for line in labeled] == [None, True, False, None]


async def test_call_left_with_fewer_than_two_options_is_not_decided(tmp_path: Path, caplog) -> None:
    options = [
        {"id": "lookup_line", "expand": {"tool": "lookup", "arguments": {"id": {"keys": ["line_ids"]}}}},
        OPTIONS[3],
    ]
    folder = write_folder(tmp_path, {STEP: gate(options=options)})
    server = Server(("other_message", 0.9))
    with caplog.at_level(logging.WARNING):
        _, path, _ = await run_agent(folder, [Turn(text="Hi.")], live(folder, STEP, server))
    assert server.asked == [] and decisions(path) == []
    assert "could not decide" not in caplog.text, "the call is passed over, not failed"


async def test_candidates_are_guarded_as_option_that_made_them(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {STEP: LOOKUP_GATE})
    turns = [Turn(tool_calls=(("find_lines", {}),)), Turn(text="Done.")]
    server = Server(("agent_tool", 0.9), (L1, 0.9), (L2, 0.9), ("other_message", 0.9))
    _, path, _ = await run_agent(folder, turns, live(folder, STEP, server))
    assert [name for name, _ in CALLS] == ["find_lines", "lookup"], "L2 right after L1 is a repeat of the option"
    held = [line for line in decisions(path) if line.get("held")]
    assert [line["held"] for line in held] == ["repeat"]


async def test_live_version_without_caps_fires_each_learned_option_once_and_with_caps_keeps_to_them(
    tmp_path: Path,
) -> None:
    options = [{**OPTIONS[0], "max_fires": "learned", "repeat": True}, *OPTIONS[1:]]
    folder = write_folder(tmp_path, {STEP: gate(options=options)})
    await run_agent(folder, [Turn(text="Done.")], live(folder, STEP, Server(("ask_reboot", 0.9))))
    assert len(CALLS) == 1
    CALLS.clear()
    caps = FireCaps({"ask_reboot": 3}, 9, 10, "t")
    await run_agent(folder, [Turn(text="Done.")], live(folder, STEP, Server(("ask_reboot", 0.9)), caps))
    assert len(CALLS) == 3


async def test_evaluation_run_answers_as_system_serves_and_writes_no_rows(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE}, audit_rate=1.0, explore_rate=1.0)
    result, _, inner = await run_agent(folder, [], live(folder, ROUTE, Server(("sales", 0.9))), evaluation=True)
    assert result.strip() == "Sales will get back to you." and rows(folder) == []


async def test_gate_of_turns_decides_call_after_each_reply_labeled_by_message_call(tmp_path: Path) -> None:
    both = {"replies": ["send_message_to_user"], "messages": ["send_message_to_user"]}
    folder = write_folder(tmp_path, {STEP: gate(calls="every_turn")}, user_tools=both)
    turns = [
        Turn(tool_calls=(("lookup", {"id": "L1"}),), input_tokens=100),
        Turn(tool_calls=(("send_message_to_user", {"message": REBOOT}),), input_tokens=120),
        Turn(text="All set.", input_tokens=150),
    ]
    await run_agent(folder, turns)
    first, second = rows(folder)
    # The first turn's answer is the message, and the customer's reply starts the next, which the text answers.
    assert (first["label"], first["cost"]["llm_input_tokens"]) == ("ask_reboot", 220)
    assert (second["label"], second["cost"]["llm_input_tokens"]) == ("other_message", 150)


async def test_turn_ends_at_acknowledged_message_tool_call(tmp_path: Path) -> None:
    @ai_function[str](structured_output=False, tools=[post_message, lookup])
    def chat(message: str) -> str:
        """Help the customer: {message}"""

    options = [{"id": "ask_reboot", "tool_call": {"name": "post_message", "input": {"message": REBOOT}}}, *OPTIONS[1:]]
    folder = write_folder(
        tmp_path, {STEP: gate(calls="every_turn", options=options)}, user_tools={"messages": ["post_message"]}
    )
    inner = ScriptedModel([Turn(tool_calls=(("post_message", {"message": REBOOT}),)), Turn(text="Done.")])
    with jit.run(folder):
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(chat.replace(model=JITModel(inner)))
            await handle.run(TASK)
    # The acknowledgment continues the turn the message ended, so the text after it starts no turn of its own.
    assert [row["label"] for row in rows(folder)] == ["ask_reboot"]


async def test_named_tool_the_call_does_not_offer_is_warned_of_once_per_run(tmp_path: Path, caplog) -> None:
    folder = write_folder(tmp_path, {STEP: gate()}, user_tools={"replies": ["ask_human"]})
    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.gates.runtime"):
        await run_agent(folder, [Turn(tool_calls=(("lookup", {"id": "L1"}),)), Turn(text="Done.")])
    assert caplog.text.count("names the tool ask_human, which the agent's call doesn't offer") == 1


async def test_open_turn_belongs_to_its_agent_so_sub_agent_never_closes_it(tmp_path: Path) -> None:
    helper_gate = {**ROUTE_GATE, "agent": "helper"}
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE, "triage": helper_gate})

    @ai_function[str](
        structured_output=False,
        model=JITModel(ScriptedModel([Turn(text="Sales will get back to you.")]), agent="helper"),
    )
    def helper(question: str) -> str:
        """Answer: {question}"""

    @tool
    async def ask_helper(question: str) -> str:
        """Ask the helper agent."""
        return await helper(question)

    @ai_function[str](structured_output=False, tools=[ask_helper])
    def main(message: str) -> str:
        """Help the customer: {message}"""

    inner = ScriptedModel(
        [Turn(tool_calls=(("ask_helper", {"question": "who?"}),)), Turn(text="Billing will look into it today.")]
    )
    with jit.run(folder):
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(main.replace(model=JITModel(inner)))
            await handle.run(TASK)
    labels = {row["decision_point"]: row["label"] for row in rows(folder)}
    assert labels == {"triage": "sales", ROUTE: "billing"}, "the helper's answer labels its own turn only"


async def test_two_models_naming_one_agent_are_warned_about_once(tmp_path: Path, caplog) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})
    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.runs"), jit.run(folder):
        async with RuntimeHarness() as harness:
            for _ in range(3):
                handle = await harness.spawn(support.replace(model=JITModel(ScriptedModel([Turn(text="Hi.")]))))
                await handle.run(TASK)
    assert caplog.text.count("name the agent 'main', so they share its gates") == 1


async def test_gate_that_fails_to_decide_leaves_call_to_llm(tmp_path: Path, caplog, monkeypatch) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})

    async def broken(self, messages, tool_specs, call=None):
        raise RuntimeError("gate broke")

    monkeypatch.setattr(AgentGates, "before", broken)
    with caplog.at_level(logging.WARNING):
        result, _, _ = await run_agent(folder, [Turn(text="Billing will look into it today.")])
    assert result.strip() == "Billing will look into it today." and rows(folder) == []
    assert "the gates could not decide the call, so the wrapped model answers (RuntimeError: gate broke)" in caplog.text


async def test_step_that_fails_to_be_labeled_gets_no_label_and_call_goes_on(
    tmp_path: Path, caplog, monkeypatch
) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})

    async def broken(*args: object) -> None:
        raise RuntimeError("labeling broke")

    monkeypatch.setattr(runtime, "step_label", broken)
    with caplog.at_level(logging.WARNING):
        result, _, _ = await run_agent(folder, [Turn(text="Billing will look into it today.")])
    assert result.strip() == "Billing will look into it today." and rows(folder) == []
    assert "the step could not be labeled, so it gets no label (RuntimeError: labeling broke)" in caplog.text


async def test_answer_callback_takes_place_of_gates_and_calls_are_still_recorded(tmp_path: Path) -> None:
    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})

    async def answer(messages, tool_specs, system_prompt) -> Reply | None:
        return Reply(text="Fixed by the callback.")

    with jit.run(folder, live=live(folder, ROUTE, Server(("sales", 0.9)))) as current:
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(support.replace(model=JITModel(ScriptedModel([]), answer)))
            assert (await handle.run(TASK)).strip() == "Fixed by the callback."
    assert rows(folder) == [] and len(read_record(current.path).calls) == 1


async def test_labeler_call_is_recorded_with_its_tokens_apart_from_agent(tmp_path: Path, monkeypatch) -> None:
    from test_gates_labels import StandInLabeler as Labeler

    folder = write_folder(tmp_path, {STEP: gate(label="llm", labeler={"model": "labeler-model"})})
    built: list[str] = []

    def build(labeler: Any) -> DecisionModel:
        built.append(labeler.model)
        return LLMDecisionModel(model=Labeler("other_message"))

    monkeypatch.setattr(gate_labels, "build_labeler", build)
    turns = [
        Turn(tool_calls=(("send_message_to_user", {"message": "Please restart it."}),), input_tokens=50),
        Turn(text="All set.", input_tokens=60),
    ]
    _, path, _ = await run_agent(folder, turns)
    record = read_record(path)
    assert [line["label"] for line in record.labeler_calls] == ["other_message", "other_message"]
    assert built == ["labeler-model"], "the labeler is built once a run"
    assert record.ended is not None
    assert (record.ended["tokens"]["input_tokens"], record.ended["labeler_tokens"]["input_tokens"]) == (110, 400)
    assert [line["labeled_by"] for line in decisions(path)] == ["llm", "llm"]


async def test_one_model_name_on_two_providers_is_two_labelers_in_run(tmp_path: Path, monkeypatch) -> None:
    from test_gates_labels import StandInLabeler as Labeler

    folder = write_folder(tmp_path, {STEP: gate(label="llm", labeler={"model": "labeler-model"})})
    built: list[tuple[str, str]] = []

    def build(labeler: Any) -> DecisionModel:
        built.append((labeler.provider, labeler.model))
        return LLMDecisionModel(model=Labeler("other_message"))

    monkeypatch.setattr(gate_labels, "build_labeler", build)
    on_bedrock, on_openai = (
        parse_gates(
            yaml.safe_dump({"gates": {STEP: gate(label="llm", labeler={"model": "labeler-model", **more})}}),
            "gates.yaml",
        )[0]
        for more in ({}, {"provider": "openai"})
    )
    with jit.run(folder) as current:
        for found in (on_bedrock, on_openai, on_bedrock, on_openai):
            assert await current._ask_labeler(found, found.to_label("Hi"), "Hi", "Hi") == "other_message"  # pyright: ignore[reportPrivateUsage]
    assert built == [("bedrock", "labeler-model"), ("openai", "labeler-model")], "each built once, apart"


async def test_failed_labeler_gives_no_label_and_run_goes_on(tmp_path: Path, monkeypatch, caplog) -> None:
    from test_gates_labels import StandInLabeler as Labeler

    folder = write_folder(tmp_path, {STEP: gate(label="llm", labeler={"model": "labeler-model"})})
    monkeypatch.setattr(
        gate_labels, "build_labeler", lambda labeler: LLMDecisionModel(model=Labeler(error=RuntimeError("throttled")))
    )
    with caplog.at_level(logging.WARNING):
        result, path, _ = await run_agent(folder, [Turn(text="Let me check.")])
    assert result.strip() == "Let me check." and decisions(path) == [] and read_record(path).labeler_calls == ()
    assert "the labeler of the gate next_step failed, so the step gets no label (throttled)" in caplog.text


async def test_labeler_answer_in_another_shape_gives_no_label_and_run_goes_on(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    from test_gates_labels import StandInLabeler as Labeler

    labeler = {"model": "labeler-model", "provider": "openai"}
    folder = write_folder(tmp_path, {STEP: gate(label="llm", labeler=labeler)})
    # "other" is no option of the gate, an answer a provider without strict mode can give.
    monkeypatch.setattr(gate_labels, "build_labeler", lambda labeler: LLMDecisionModel(model=Labeler("other")))
    with caplog.at_level(logging.WARNING):
        result, path, _ = await run_agent(folder, [Turn(text="Let me check.")])
    assert result.strip() == "Let me check." and decisions(path) == [] and read_record(path).labeler_calls == ()
    assert "the labeler of the gate next_step failed, so the step gets no label" in caplog.text


async def test_shadow_hold_comes_after_guard_holds() -> None:
    message = [{"role": "user", "content": [{"text": TASK}]}]
    options = [{**OPTIONS[0], "shadow": "always"}, *OPTIONS[1:]]
    recorded: list[Any] = []
    gates = agent_gates(gate(options=options), CallSettings(), Server(("ask_reboot", 0.9)), recorded)
    await gates.before(message, [{"name": "lookup"}])
    await gates.before(message, [{"name": "send_message_to_user"}])
    assert [event.payload["held"] for event in recorded] == [
        "the call doesn't offer the tool send_message_to_user",
        "the option ask_reboot is in shadow, so it never answers",
    ]


async def test_model_call_that_fails_forgets_open_turn() -> None:
    message = [{"role": "user", "content": [{"text": TASK}]}]
    labeled: list[Any] = []
    options = [*OPTIONS, {"id": "billing", "reply": "Billing."}]
    gates = agent_gates(gate(calls="every_turn", options=options), CallSettings(), None, labeled)
    decision = await gates.before(message, [])
    assert gates.turn is not None
    gates.failed()
    await gates.after(decision, [{"contentBlockDelta": {"delta": {"text": "Billing."}}}], 5)  # pyright: ignore[reportArgumentType]
    assert labeled == [], "the turn whose call failed gets no label"


async def test_turn_that_starts_forgets_open_turn_even_when_no_gate_decides_it(tmp_path: Path) -> None:
    charged = {**ROUTE_GATE, "calls": {"user_message": "charged"}}
    folder = write_folder(tmp_path, {ROUTE: charged}, user_tools={"replies": ["send_message_to_user"]})
    turns = [
        Turn(tool_calls=(("send_message_to_user", {"message": "Which card?"}),)),
        Turn(text="Billing will look into it today."),
    ]
    await run_agent(folder, turns, message="I was charged twice")
    # The customer's reply starts a turn the gate doesn't decide, so the first turn ends with no label.
    assert rows(folder) == []


async def test_option_in_shadow_by_its_states_is_held_and_move_takes_effect_at_next_call(tmp_path: Path) -> None:
    from ai_functions.experimental.jit.quality import ANSWERING, OptionState, OptionStates, StatesView, write_states

    folder = write_folder(tmp_path, {STEP: gate()})
    models = Store(folder).models_dir
    [version] = live(folder, STEP, Server(("lookup_line", 0.9))).values()

    class Promoting(Server):
        """A server that lets lookup_line answer, through the options file, as it is asked the second time."""

        async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
            if len(self.asked) == 1:
                options = {"lookup_line": OptionState(ANSWERING, "now", "set by the test")}
                write_states(models, STEP, OptionStates("v1", "t", version.fingerprint, options))
            return await super()._ask(state, questions, **kwargs)

    server = Promoting(("lookup_line", 0.9))
    versions = {STEP: replace(version, decision_model=server, states=StatesView(models, STEP, "v1", "t"))}
    turns = [Turn(tool_calls=(("lookup", {"id": "L1"}),)), Turn(text="Your line is active.")]
    _, path, inner = await run_agent(folder, turns, versions)
    held, fired, labeled = decisions(path)
    assert (held["answered_by"], held["held"], held["decision_model_answer"]) == ("llm", SHADOW, "lookup_line")
    assert (fired["answered_by"], fired["answer"]) == ("decision_model", "lookup_line"), "the move takes effect at once"
    assert labeled["held"] == "repeat" and inner.remaining_turns == 0
    assert [row["version"] for row in rows(folder)] == ["v1", "v1", "v1"]


async def test_explored_and_unexplored_runs_rows_carry_live_version_so_guard_stops_on_their_rewards(
    tmp_path: Path,
) -> None:
    from decision_helpers import recipe_settings

    from ai_functions.experimental.jit.config import LiveSettings
    from ai_functions.experimental.jit.decision.jobs import Recipe
    from ai_functions.experimental.jit.decision.registry import Registry, Version
    from ai_functions.experimental.jit.decision.serving import Serving, _write_serving  # pyright: ignore[reportPrivateUsage]
    from ai_functions.experimental.jit.quality import GuardPoint, guard

    folder = write_folder(tmp_path, {ROUTE: ROUTE_GATE})
    [fingerprint] = [loaded.question.fingerprint for loaded in load_gates(folder).gates]  # type: ignore[union-attr]
    models = Store(folder).models_dir
    with Registry.edit(models, ROUTE) as registry:
        registry.versions.append(Version("v1", fingerprint, "base", "adapter", {}, None, 0, 0, "t", True))
        registry.activate("v1", fingerprint)
    # The serving file names v1 at an address nothing listens on, so an unexplored run's calls fall back.
    _write_serving(models, Serving(ROUTE, "v1", fingerprint, "http://127.0.0.1:9", 2048, "now", "t"))
    for explore_rate, reward in ((1.0, 1.0), (0.0, 0.0)):
        settings = {"threshold": 0.5, "audit_rate": 0.0, "explore_rate": explore_rate}
        (folder / "config.yaml").write_text(yaml.safe_dump({"live": settings}), encoding="utf-8")
        for _ in range(30):
            with jit.run(folder) as current:
                async with RuntimeHarness() as harness:
                    inner = ScriptedModel([Turn(text="Billing will look into it today.")])
                    handle = await harness.spawn(support.replace(model=JITModel(inner)))
                    await handle.run(TASK)
                current.reward(reward)
    found = rows(folder)
    assert len(found) == 60 and all(row["version"] == "v1" for row in found)
    assert sum(row["source"] == "exploration" for row in found) == 30, "the explored runs' rows carry the version too"
    point = GuardPoint(
        ROUTE, fingerprint, ("billing", "technical", "sales"), Recipe.from_mapping(recipe_settings()), LiveSettings()
    )
    lines = guard(Store(folder), [point], None)
    assert any("v1 stopped (the mean reward of its 30 runs, 0.000" in line for line in lines)
