"""How a new gates file differs from the applied one, and the rules every new gates file must keep.

Each gate is loaded as a JIT folder loads it, so a change to its question is a change to its real
fingerprint. The runs the run-data rule reads are run records built by hand.
"""

from pathlib import Path

import pytest
import yaml

from ai_functions.experimental.jit.gates import LoadedGate, load_gates, parse_gates
from ai_functions.experimental.jit.gates.revise import (
    ADDED,
    CHANGED,
    FIXED,
    MOVED,
    REDACTED,
    REMOVED,
    UNCHANGED,
    decision_points_changes,
    gate_changes,
    moved_live_gates,
    redact_run_data,
    run_data,
    run_text,
)
from ai_functions.experimental.jit.records import ModelCall, RunRecord

STEP = "next_step"
REBOOT = "Could you reboot your phone and let me know once it's done?"
LIVE: dict[str, str | None] = {STEP: "v3"}

OPTIONS: list[dict[str, object]] = [
    {"id": "ask_reboot", "tool_call": {"name": "send_message_to_user", "input": {"message": REBOOT}}},
    {"id": "lookup_line", "tool_call": {"name": "lookup", "input": {"id": "L1"}}},
    {"id": "agent_tool", "labels": "other_tool_calls"},
    {"id": "other_message", "labels": "other_answers"},
]
"""The options of a gate at every step of a support agent, two tool calls and two that hand the step to the LLM."""


def gate(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


def load(
    tmp_path: Path, name: str, gates: dict[str, object], user_tools: dict[str, object] | None = None
) -> tuple[LoadedGate, ...]:
    """Write a JIT folder with ``gates`` and a decision points entry for each, and return its loaded gates."""
    folder = tmp_path / name
    folder.mkdir()
    data: dict[str, object] = {"gates": gates} if user_tools is None else {"user_tools": user_tools, "gates": gates}
    (folder / "gates.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    points = {"points": {point: {"question": f"What does the agent do next ({point})?"} for point in gates}}
    (folder / "decision_points.yaml").write_text(yaml.safe_dump(points), encoding="utf-8")
    loaded = load_gates(folder)
    assert loaded is not None
    return loaded.gates


def changes_after(tmp_path: Path, **edit: object) -> tuple[str, ...]:
    """Return how the gate changed when its entry gets ``edit``, by loading both files."""
    current = load(tmp_path, "current", {STEP: gate()})
    revised = load(tmp_path, "revised", {STEP: gate(**edit)})
    [change] = gate_changes(current, revised, LIVE)
    assert change.live == "v3"
    return change.kinds


REWORDED = [{**OPTIONS[0], "description": "ask the customer to reboot"}, *OPTIONS[1:]]
NEW_TEXT = [
    {**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Please restart it."}}},
    *OPTIONS[1:],
]
MORE = [*OPTIONS, {"id": "billing", "tool_call": {"name": "send_message_to_user", "input": {"message": "Billing."}}}]
SHADOWED = [{**OPTIONS[1], "shadow": "always"} if option is OPTIONS[1] else option for option in OPTIONS]


@pytest.mark.parametrize(
    ("edit", "kinds"),
    [
        ({}, (UNCHANGED,)),
        ({"options": REWORDED}, (CHANGED,)),
        ({"options": MORE}, (CHANGED,)),
        ({"options": NEW_TEXT}, (FIXED,)),
        ({"calls": "every_turn"}, (MOVED,)),
        ({"state": "last_user_message"}, (MOVED,)),
        ({"agent": "billing_agent"}, (MOVED,)),
        ({"max_fires": 3}, (UNCHANGED,)),
        ({"options": SHADOWED}, (UNCHANGED,)),
        ({"options": [*NEW_TEXT[:1], *MORE[1:]]}, (CHANGED, FIXED)),
    ],
    ids=[
        "nothing",
        "description",
        "an option",
        "fixed text",
        "calls",
        "state",
        "agent",
        "max_fires",
        "shadow always",
        "an option and text",
    ],
)
def test_gate_changed_exactly_when_its_real_fingerprint_did(
    tmp_path: Path, edit: dict[str, object], kinds: tuple[str, ...]
) -> None:
    assert changes_after(tmp_path, **edit) == kinds


def test_removing_shadow_always_keeps_question_and_live_version(tmp_path: Path) -> None:
    shadowed = load(tmp_path, "shadowed", {STEP: gate(options=SHADOWED)})
    plain = load(tmp_path, "plain", {STEP: gate()})
    [change] = gate_changes(shadowed, plain, LIVE)
    assert (change.kinds, change.live) == ((UNCHANGED,), "v3")
    assert moved_live_gates([change]) == []


def test_fixed_change_names_its_options_and_move_what_moved(tmp_path: Path) -> None:
    current = load(tmp_path, "current", {STEP: gate()})
    revised = load(tmp_path, "revised", {STEP: gate(options=NEW_TEXT, calls="every_turn", agent="billing_agent")})
    [change] = gate_changes(current, revised, LIVE)
    assert (change.kinds, change.fixed, change.moved) == ((FIXED, MOVED), ("ask_reboot",), ("calls", "agent"))


def test_added_and_removed_gates_are_named_and_removed_one_keeps_its_live_version(tmp_path: Path) -> None:
    current = load(tmp_path, "current", {STEP: gate()})
    both = load(tmp_path, "both", {"billing_step": gate(calls={"user_message": "bill"}), STEP: gate()})
    assert [(change.name, change.kinds) for change in gate_changes(current, both, LIVE)] == [
        ("billing_step", (ADDED,)),
        (STEP, (UNCHANGED,)),
    ]
    only_new = load(tmp_path, "only_new", {"billing_step": gate()})
    removed = gate_changes(current, only_new, LIVE)[-1]
    assert (removed.name, removed.kinds, removed.live) == (STEP, (REMOVED,), "v3")


def test_live_gate_may_not_move_under_its_name_but_one_without_live_version_may(tmp_path: Path) -> None:
    current = load(tmp_path, "current", {STEP: gate()})
    revised = load(tmp_path, "revised", {STEP: gate(calls="every_turn")})
    [reason] = moved_live_gates(gate_changes(current, revised, LIVE))
    assert reason.startswith(f"the gate {STEP} moved under its own name (calls changed) while v3 is live")
    assert "give the moved gate a new name" in reason
    assert moved_live_gates(gate_changes(current, revised, {STEP: None})) == []
    fixed = load(tmp_path, "fixed", {STEP: gate(options=NEW_TEXT)})
    assert moved_live_gates(gate_changes(current, fixed, LIVE)) == [], "a fix isn't a move"


@pytest.mark.parametrize(
    ("entry", "changed", "moved"),
    [
        ({"calls": "every_turn"}, "replies", ("user_tools.replies",)),
        ({"calls": "every_turn"}, "messages", ("user_tools.messages",)),
        ({"calls": "every_call", "state": "last_user_message"}, "replies", ("user_tools.replies",)),
        ({"calls": "every_call", "state": "last_user_message"}, "messages", ()),
        ({"calls": "every_call"}, "replies", ()),
        ({"calls": "every_call"}, "messages", ()),
    ],
)
def test_user_tools_change_moves_live_gates_whose_words_turns_or_labels_it_changes(
    tmp_path: Path, entry: dict[str, object], changed: str, moved: tuple[str, ...]
) -> None:
    current = load(tmp_path, "current", {STEP: {**gate(), **entry}})
    revised = load(tmp_path, "revised", {STEP: {**gate(), **entry}}, {changed: ["send_message_to_user"]})
    [change] = gate_changes(current, revised, {STEP: "v1"})
    assert change.moved == moved and (MOVED in change.kinds) == bool(moved)
    reasons = moved_live_gates([change])
    assert len(reasons) == bool(moved) and all(f"user_tools.{changed} changed" in reason for reason in reasons)


CURRENT_POINTS = """
points:
  next_step: {question: "What does the agent do next?", threshold: 0.5}
  old_step: {question: "Is it old?"}
"""
NEXT = '{question: "What does the agent do next?", threshold: 0.5}'
OLD = '  old_step: {question: "Is it old?"}\n'


@pytest.mark.parametrize(
    ("revised", "reasons"),
    [
        (CURRENT_POINTS, []),
        (CURRENT_POINTS.replace("What does the agent do next?", "What is the agent's next step?"), []),
        (CURRENT_POINTS + '  new_step: {question: "Is it new?"}\n', []),
        (CURRENT_POINTS.replace(OLD, ""), []),
        (CURRENT_POINTS.replace("threshold: 0.5", "threshold: 0.9"), ["points.next_step.threshold changed"]),
        (
            CURRENT_POINTS + '  new_step: {question: "Is it new?", audit_rate: 0.5}\n',
            ["points.new_step.audit_rate added"],
        ),
        (
            CURRENT_POINTS.replace(NEXT, '{question: "Next?", threshold: 0.5, recipe: {acceptance: {target: 0.5}}}'),
            ["points.next_step.recipe changed"],
        ),
        ("defaults: {threshold: 0.6}\n" + CURRENT_POINTS, ["defaults changed"]),
        (
            CURRENT_POINTS.replace(f"  next_step: {NEXT}\n", ""),
            ["the entry of the gate next_step was removed, though the gate stays"],
        ),
    ],
    ids=[
        "nothing",
        "a question",
        "a new gate's question",
        "a removed gate's entry",
        "a threshold",
        "a new gate's setting",
        "a recipe's acceptance",
        "a section beside points",
        "a kept gate's entry",
    ],
)
def test_proposal_may_add_gate_entry_and_change_questions_and_nothing_else(revised: str, reasons: list[str]) -> None:
    found = decision_points_changes(CURRENT_POINTS, revised, [STEP, "new_step"], "decision_points.yaml")
    assert [reason.removeprefix("decision_points.yaml: ").split(";")[0] for reason in found] == reasons
    assert all(reason.endswith("only a gate's question may change") for reason in found if "removed" not in reason)


def test_decision_points_file_that_is_not_yaml_is_refused() -> None:
    [reason] = decision_points_changes(CURRENT_POINTS, "points: {next_step: [", [STEP], "decision_points.yaml")
    assert reason.startswith("decision_points.yaml: not valid YAML")


def fixed_gate(message: str) -> str:
    return f"""
gates:
  next_step:
    calls: every_call
    options:
      - id: ask_restart
        tool_call: {{name: send_message_to_user, input: {{message: "{message}"}}}}
      - id: lookup_line
        expand:
          tool: get_details_by_id
          arguments:
            id: {{keys: [line_ids], pattern: 'L\\d+', type: string}}
      - id: other_message
        labels: other_answers
"""


def call(number: int, messages: list[dict[str, object]], system_prompt: str | None = None) -> ModelCall:
    return ModelCall(
        1, number, tuple(messages), system_prompt, None if system_prompt is None else (), {}, "llm", None, {}, "now"
    )


def customer_run(system_prompt: str | None = None) -> RunRecord:
    """Return a run whose customer gave their phone number, and whose tool found their id and line."""
    first = [{"role": "user", "content": [{"text": "Hi, it's 555-123-2002."}]}]
    result = {"toolUseId": "t1", "content": [{"text": '{"customer_id": "C1001", "line_ids": ["L7"]}'}]}
    second = [
        *first,
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "get_customer_by_phone"}}]},
        {"role": "user", "content": [{"toolResult": result}]},
    ]
    calls = (call(1, first, system_prompt), call(2, second, system_prompt))
    return RunRecord("r1", "s1", None, False, False, "now", calls, (), None, None)


@pytest.mark.parametrize(
    ("message", "flagged"),
    [
        ("Please restart your phone.", []),
        ("Customer C1001, please restart your phone.", ["C1001"]),
        ("I see the number 555-123-2002 on file.", ["555-123-2002"]),
        ("Your line L7 is down.", ["L7"]),
        ("Reply yes to restart.", []),
        ("Call us at 555-000-9999.", []),
    ],
    ids=["nothing", "a customer id", "a phone number", "an expand pattern", "a short word", "a value no run holds"],
)
def test_fixed_text_may_hold_no_value_that_users_or_tools_gave(message: str, flagged: list[str]) -> None:
    gates = parse_gates(fixed_gate(message), "gates.yaml")
    found = run_data(gates, run_text([customer_run(), customer_run()]))
    assert [reason.split(" holds ")[1].split(",")[0].strip("'") for reason in found] == flagged
    assert all("2 recorded runs" in reason for reason in found), "runs share customers, so two runs count too"


def test_values_agent_is_always_given_or_config_allows_are_exempt_and_reasons_say_what_was_recorded() -> None:
    gates = parse_gates(fixed_gate("Our support line is 555-123-2002."), "gates.yaml")
    [unrecorded] = run_data(gates, run_text([customer_run()]))
    assert "the runs didn't record the agent's system prompt and tools" in unrecorded
    assert "allowed_fixed_values" in unrecorded
    in_prompt = customer_run(system_prompt="Our support line is 555-123-2002.")
    assert run_data(gates, run_text([in_prompt])) == []
    elsewhere = customer_run(system_prompt="You help customers.")
    [recorded] = run_data(gates, run_text([elsewhere]))
    assert "the runs recorded the agent's system prompt and tools, which don't hold it" in recorded
    assert run_data(gates, run_text([customer_run()]), allowed=["555-123-2002"]) == []


def test_notes_lose_each_value_that_users_or_tools_gave_and_keep_the_rest() -> None:
    notes = "The customer at 555-123-2002 asked twice; C1001 too. Wait 1000 ms. Line L7 was down; L9 wasn't seen."
    runs = run_text([customer_run(), customer_run()])
    found = redact_run_data(notes, runs)
    assert (
        found
        == f"The customer at {REDACTED} asked twice; {REDACTED} too. Wait 1000 ms. Line L7 was down; L9 wasn't seen."
    )
    # A gate whose expand pattern ('L\\d+') finds line ids finds L7, which a run holds, but not L9, which none does.
    patterned = parse_gates(fixed_gate("Please restart."), "gates.yaml")
    assert "Line <redacted> was down; L9 wasn't seen." in redact_run_data(notes, runs, gates=patterned)
    in_prompt = run_text([customer_run(system_prompt="Our support line is 555-123-2002.")])
    assert "555-123-2002" in redact_run_data(notes, in_prompt), "what the agent is always given stays"
    assert "C1001" in redact_run_data(notes, runs, allowed=["C1001"])
