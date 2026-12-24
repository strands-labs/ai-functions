"""The gates file: reading and checking it, each gate's question and its fingerprint, and the label rules."""

import shutil
from pathlib import Path

import pytest
import yaml

from ai_functions.experimental.jit.config import ConfigError
from ai_functions.experimental.jit.gates import Gate, GateOption, ToolCall, gate_question, load_gates, parse_gates
from ai_functions.experimental.jit.gates.user_tools import UserTools
from ai_functions.experimental.jit.store import gates_hash

FIXTURES = Path(__file__).parent / "fixtures"

SUPPORT_FINGERPRINT = "b07f43f67fe704bc"
"""The fingerprint of the question that the support agent's ``next_step`` gate in ``fixtures/tau_gates`` asks.

It pins how a gates file's question is fingerprinted, so that a change to it, which would start every
gate's labels over, fails here.
"""

ROUTE = "route"

ROUTE_GATE: dict[str, object] = {
    "calls": "every_turn",
    "options": [
        {"id": "billing", "reply": "Billing will look into it today."},
        {"id": "technical", "reply": "Technical support will look into it today."},
        {"id": "sales", "reply": "Sales will get back to you."},
    ],
}
"""A gate that routes each turn's message to a team."""

STEP = "next_step"

REBOOT = "Could you reboot your phone and let me know once it's done?"

LOOKUP = {"tool": "lookup", "arguments": {"id": {"keys": ["line_ids"]}}}
"""How the lookup option expands, into a call of lookup per line id that the conversation holds."""

OPTIONS: list[dict[str, object]] = [
    {"id": "ask_reboot", "tool_call": {"name": "send_message_to_user", "input": {"message": REBOOT}}},
    {"id": "lookup_line", "tool_call": {"name": "lookup", "input": {"id": "L1"}}},
    {"id": "agent_tool", "labels": "other_tool_calls"},
    {"id": "other_message", "labels": "other_answers"},
]
"""The options of a gate at every step of a support agent, two tool calls and two that hand the step to the LLM."""

EXPANDING = [OPTIONS[0], {"id": "lookup_line", "description": "Look up the line", "expand": LOOKUP}, *OPTIONS[2:]]
"""The same options, with one that looks up each line the conversation has seen."""

LABELER = {"model": "labeler-model", "price": {"input": 1.0, "output": 5.0}}


def gate(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


def text_of(gates: dict[str, object], user_tools: dict[str, object] | None = None) -> str:
    data: dict[str, object] = {"gates": gates} if user_tools is None else {"user_tools": user_tools, "gates": gates}
    return yaml.safe_dump(data, sort_keys=False)


def folder(tmp_path: Path, gates: dict[str, object], points: dict[str, object] | None = None) -> Path:
    """Write a JIT folder with a gates file and a decision points file with an entry for each gate."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "gates.yaml").write_text(text_of(gates), encoding="utf-8")
    entries = points if points is not None else {"points": {name: {"question": "What next?"} for name in gates}}
    (tmp_path / "decision_points.yaml").write_text(yaml.safe_dump(entries), encoding="utf-8")
    return tmp_path


def fingerprint(tmp_path: Path, entry: dict[str, object]) -> str:
    loaded = load_gates(folder(tmp_path, {STEP: entry}))
    assert loaded is not None
    return loaded.gates[0].question.fingerprint


def test_support_agent_gates_fixture_keeps_its_question_fingerprint(tmp_path: Path) -> None:
    shutil.copytree(FIXTURES / "tau_gates", tmp_path / "jit")
    loaded = load_gates(tmp_path / "jit")
    assert loaded is not None
    [found] = loaded.gates
    assert (found.gate.name, len(found.gate.options)) == (STEP, 33)
    assert found.question.text == "What will the telecom support agent do in its next step?"
    assert found.question.fingerprint == SUPPORT_FINGERPRINT


def test_gates_file_is_loaded_with_its_hash_and_question_and_live_settings_of_each_gate(tmp_path: Path) -> None:
    root = folder(tmp_path, {ROUTE: ROUTE_GATE}, {"points": {ROUTE: {"question": "Which team?", "audit_rate": 0.2}}})
    (root / "config.yaml").write_text(yaml.safe_dump({"live": {"threshold": 0.7, "audit_rate": 0.05}}))
    loaded = load_gates(root)
    assert loaded is not None and loaded.hash == gates_hash((root / "gates.yaml").read_text())
    [found] = loaded.gates
    assert found.question.text == "Which team?" and found.question.names == ("billing", "technical", "sales")
    assert (found.live.threshold, found.live.audit_rate) == (0.7, 0.2)


def test_folder_without_gates_file_has_no_gates(tmp_path: Path) -> None:
    assert load_gates(tmp_path) is None


def test_gate_without_entry_in_decision_points_file_is_refused(tmp_path: Path) -> None:
    root = folder(tmp_path, {ROUTE: ROUTE_GATE}, {"points": {"other": None}})
    with pytest.raises(ConfigError, match=r"has no entry for 'route'.*so the gate route has no entry there"):
        load_gates(root)


@pytest.mark.parametrize(
    ("gates", "refused"),
    [
        ({ROUTE: {"options": ROUTE_GATE["options"]}}, r"missing key\(s\) calls"),
        ({ROUTE: {"calls": "sometimes", "options": []}}, r"calls: must be every_turn"),
        ({ROUTE: {"calls": {"user_message": "("}, "options": []}}, r"not a valid regular expression"),
        ({ROUTE: {"calls": "every_turn", "options": [{"id": "billing", "reply": "Billing."}]}}, r"at least 2 options"),
        (
            {
                ROUTE: {
                    "calls": "every_turn",
                    "options": [{"id": "billing", "reply": "A."}, {"id": "billing", "reply": "B."}],
                }
            },
            r"distinct ids",
        ),
        ({ROUTE: {"calls": "every_turn", "options": [], "color": "red"}}, r"color"),
        ({ROUTE: {**ROUTE_GATE, "label": "id"}}, r"label: must be one of \['reply_or_id', 'reply', 'llm'\], got 'id'"),
        ({ROUTE: {**ROUTE_GATE, "state": "everything"}}, r"state: must be one of"),
        ({"not-an-identifier": ROUTE_GATE}, r"a gate's name must be a decision point's name"),
        ({}, r"at least one gate"),
    ],
)
def test_gates_file_that_is_not_valid_is_refused_with_its_place(gates: dict[str, object], refused: str) -> None:
    with pytest.raises(ConfigError, match=refused):
        parse_gates(text_of(gates), "gates.yaml")


def test_gate_named_twice_is_refused() -> None:
    text = "gates:\n  route: {calls: every_turn, options: []}\n  route: {calls: every_turn, options: []}\n"
    with pytest.raises(ConfigError, match=r"repeats the key 'route'"):
        parse_gates(text, "gates.yaml")


@pytest.mark.parametrize("tag", ["!!python/name:os.getcwd", "!!python/object/apply:os.getcwd []"])
def test_gates_file_with_python_tag_is_refused_as_not_yaml(tag: str) -> None:
    text = f"gates:\n  route:\n    calls: every_turn\n    options: []\n    note: {tag}\n"
    with pytest.raises(ConfigError, match=r"gates.yaml: not valid YAML"):
        parse_gates(text, "gates.yaml")


def test_gates_file_whose_key_is_list_is_refused_as_not_yaml() -> None:
    text = "gates:\n  ? [route, triage]\n  : {calls: every_turn, options: []}\n"
    with pytest.raises(ConfigError, match=r"gates.yaml: not valid YAML .*has a key that is a list or a mapping"):
        parse_gates(text, "gates.yaml")


def test_yes_and_no_options_stay_strings_and_label_answers() -> None:
    text = (
        "gates:\n  urgent:\n    calls: every_turn\n    options:\n"
        "      - {id: yes, reply: Urgent.}\n      - {id: no, reply: Not urgent.}\n"
    )
    [found] = parse_gates(text, "gates.yaml")
    assert [option.id for option in found.options] == ["yes", "no"]
    assert found.label("Yes, this one is urgent.") == "yes"


def test_option_id_that_is_not_string_is_refused_with_hint_to_quote_it() -> None:
    text = "gates:\n  level:\n    calls: every_turn\n    options: [{id: 1, reply: Low.}, {id: 2, reply: High.}]\n"
    with pytest.raises(ConfigError, match=r"must be a string, got 1 \(quote it"):
        parse_gates(text, "gates.yaml")


def test_gate_decides_calls_of_main_agent_unless_it_names_another() -> None:
    first, second = parse_gates(text_of({ROUTE: ROUTE_GATE, "triage": {**ROUTE_GATE, "agent": "triage"}}), "g.yaml")
    assert (first.agent, second.agent) == ("main", "triage")


def test_unknown_gate_key_is_refused_with_keys_gate_takes() -> None:
    with pytest.raises(ConfigError, match=r"gates.route: unknown key\(s\) color; expected some of agent, calls"):
        parse_gates(text_of({ROUTE: {**ROUTE_GATE, "color": "red"}}), "gates.yaml")


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        (
            {"options": [{"id": "a", "reply": "A.", "tool_call": {"name": "t"}}, OPTIONS[1]]},
            r"a reply or a tool call, not both",
        ),
        ({"options": [{"id": "a", "tool_call": {"input": {}}}, OPTIONS[1]]}, r"name"),
        (
            {"options": [{"id": "a", "tool_call": {"name": "t", "input": [1]}}, OPTIONS[1]]},
            r"mapping of the call's arguments",
        ),
        (
            {"options": [*OPTIONS, {"id": "more", "labels": "other_answers"}]},
            r"more than one option labels other_answers",
        ),
        ({"options": [{"id": "a", "reply": "A.", "labels": "other_answers"}, OPTIONS[1]]}, r"only an option without"),
        ({"options": [{"id": "a", "labels": "everything"}, OPTIONS[1]]}, r"must be one of \['other_tool_calls'"),
        ({"max_fires": 0}, r"max_fires: must be a positive integer or learned, got 0"),
        ({"max_fires": True}, r"max_fires: must be a positive integer or learned, got True"),
        (
            {"options": [{**OPTIONS[0], "max_fires": "2"}, OPTIONS[1]]},
            r"must be a positive integer or learned, got '2'",
        ),
        ({"repeat": "yes"}, r"repeat: must be true or false, got 'yes'"),
        ({"options": [{**OPTIONS[0], "shadow": "sometimes"}, OPTIONS[1]]}, r"shadow: must be always"),
        ({"options": [{**OPTIONS[0], "shadow": True}, OPTIONS[1]]}, r"shadow: must be always"),
    ],
)
def test_gate_settings_that_are_not_valid_are_refused(change: dict[str, object], refused: str) -> None:
    with pytest.raises(ConfigError, match=refused):
        parse_gates(text_of({STEP: gate(**change)}), "gates.yaml")


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({"label": "llm"}, r"label: llm needs a labeler, and a labeler needs label: llm"),
        ({"labeler": LABELER}, r"label: llm needs a labeler, and a labeler needs label: llm"),
        ({"label": "llm", "labeler": {"price": {"input": 1, "output": 5}}}, r"model"),
        ({"label": "llm", "labeler": {"model": "m", "price": {"input": "1"}}}, r"output"),
        ({"label": "llm", "labeler": {"model": "m", "price": {"input": "1", "output": 5}}}, r"must be a number"),
        (
            {"label": "llm", "labeler": {**LABELER, "provider": "azure"}},
            r"must be one of bedrock, anthropic, openai, litellm, got 'azure'",
        ),
        (
            {"label": "llm", "labeler": LABELER, "options": [{"id": "uncertain", "reply": "U."}, OPTIONS[1]]},
            r"an option's id can't be 'uncertain' with label: llm",
        ),
    ],
)
def test_labeler_settings_that_are_not_valid_are_refused(change: dict[str, object], refused: str) -> None:
    with pytest.raises(ConfigError, match=refused):
        parse_gates(text_of({STEP: gate(**change)}), "gates.yaml")


def test_gates_file_with_labeler_reads_its_model_and_price() -> None:
    [found] = parse_gates(text_of({ROUTE: {**ROUTE_GATE, "label": "llm", "labeler": LABELER}}), "gates.yaml")
    assert found.labeler is not None and found.labeler.price is not None
    assert (found.labeler.model, found.labeler.price.input, found.labeler.price.output) == ("labeler-model", 1.0, 5.0)
    assert found.labeler.price.cache_read is None


@pytest.mark.parametrize("provider", ["bedrock", "anthropic", "openai", "litellm"])
def test_labeler_provider_defaults_to_bedrock_and_each_accepted_one_is_read(provider: str) -> None:
    [default] = parse_gates(text_of({ROUTE: {**ROUTE_GATE, "label": "llm", "labeler": {"model": "m"}}}), "gates.yaml")
    assert default.labeler is not None and default.labeler.provider == "bedrock"
    labeler = {**LABELER, "provider": provider}
    [found] = parse_gates(text_of({ROUTE: {**ROUTE_GATE, "label": "llm", "labeler": labeler}}), "gates.yaml")
    assert found.labeler is not None and (found.labeler.provider, found.labeler.model) == (provider, "labeler-model")
    assert found.labeler.price is not None and found.labeler.price.input == 1.0


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({"options": [{"id": "a", "reply": "A.", "expand": LOOKUP}, OPTIONS[2]]}, r"no reply, tool call, or labels"),
        ({"options": [{"id": "a", "labels": "other_answers", "expand": LOOKUP}, OPTIONS[2]]}, r"no reply, tool call"),
        ({"options": [{"id": "a", "expand": {"arguments": {"id": None}}}, OPTIONS[2]]}, r"missing key\(s\) tool"),
        ({"options": [{"id": "a", "expand": {"tool": "t", "arguments": {}}}, OPTIONS[2]]}, r"1 to 3 arguments, got 0"),
        (
            {"options": [{"id": "a", "expand": {"tool": "t", "arguments": dict.fromkeys("abcd")}}, OPTIONS[2]]},
            r"1 to 3 arguments, got 4",
        ),
        ({"options": [{"id": "a", "expand": {"tool": "t", "arguments": {"id": "x"}}}, OPTIONS[2]]}, r"mapping"),
        (
            {"options": [{"id": "a", "expand": {"tool": "t", "arguments": {"id": {"from": "x"}}}}, OPTIONS[2]]},
            r"unknown key\(s\) from",
        ),
        (
            {"options": [{"id": "a", "expand": {"tool": "t", "arguments": {"id": {"type": "date"}}}}, OPTIONS[2]]},
            r"expected one of string, integer, number, boolean",
        ),
        (
            {"options": [{"id": "a", "expand": {"tool": "t", "arguments": {"id": {"pattern": "("}}}}, OPTIONS[2]]},
            r"not a valid regular expression",
        ),
        (
            {"options": [{"id": "a", "expand": {"tool": "t", "arguments": {"id": {"keys": [1]}}}}, OPTIONS[2]]},
            r"expected a string",
        ),
        ({"options": [*EXPANDING, {"id": "a:b", "reply": "A."}]}, r"can't have ':' in a gate whose options expand"),
        ({"options": EXPANDING, "calls": "every_turn"}, r"an option that expands needs calls: every_call"),
        ({"max_candidates": 0}, r"max_candidates: must be a positive integer, got 0"),
    ],
)
def test_expand_settings_that_are_not_valid_are_refused(change: dict[str, object], refused: str) -> None:
    with pytest.raises(ConfigError, match=refused):
        parse_gates(text_of({STEP: gate(**change)}), "gates.yaml")


def test_option_id_with_separator_is_allowed_in_gate_whose_options_do_not_expand() -> None:
    [found] = parse_gates(
        text_of({STEP: gate(options=[{"id": "a:b", "reply": "A."}, {"id": "c", "reply": "C."}])}), "g"
    )
    assert [option.id for option in found.options] == ["a:b", "c"]


@pytest.mark.parametrize(
    "changed",
    [
        gate(
            options=[
                OPTIONS[0],
                {**EXPANDING[1], "expand": {**LOOKUP, "arguments": {"id": {"keys": ["lines"]}}}},
                *OPTIONS[2:],
            ]
        ),
        gate(
            options=[
                OPTIONS[0],
                {**EXPANDING[1], "expand": {**LOOKUP, "arguments": {"id": {"type": "integer"}}}},
                *OPTIONS[2:],
            ]
        ),
        gate(options=[OPTIONS[0], {**EXPANDING[1], "description": "Check the line"}, *OPTIONS[2:]]),
        gate(options=EXPANDING, max_candidates=4),
    ],
)
def test_fingerprint_covers_how_options_expand(tmp_path: Path, changed: dict[str, object]) -> None:
    assert fingerprint(tmp_path / "changed", changed) != fingerprint(tmp_path / "base", gate(options=EXPANDING))


@pytest.mark.parametrize("options", [OPTIONS, EXPANDING], ids=["fixed", "expanding"])
def test_shadow_always_keeps_fingerprint_and_removing_it_leaves_ordinary_option(
    tmp_path: Path, options: list[dict[str, object]]
) -> None:
    shadowed = [OPTIONS[0], {**options[1], "shadow": "always"}, *options[2:]]
    [plain] = parse_gates(text_of({STEP: gate(options=options)}), "g")
    [always] = parse_gates(text_of({STEP: gate(options=shadowed)}), "g")
    assert (always.options[1].shadow, plain.options[1].shadow) == (True, False)
    assert fingerprint(tmp_path / "always", gate(options=shadowed)) == fingerprint(
        tmp_path / "plain", gate(options=options)
    )


def test_reply_tool_call_repeat_and_max_fires_keep_fingerprint_and_description_changes_it(tmp_path: Path) -> None:
    base = fingerprint(tmp_path / "base", gate())
    kept = [
        {
            **OPTIONS[0],
            "tool_call": {"name": "send_message_to_user", "input": {"message": "Reboot?"}},
            "repeat": True,
            "max_fires": 2,
        },
        *OPTIONS[1:],
    ]
    assert fingerprint(tmp_path / "kept", gate(options=kept)) == base
    described = [{**OPTIONS[0], "description": "ask for a reboot"}, *OPTIONS[1:]]
    assert fingerprint(tmp_path / "described", gate(options=described)) != base


def test_question_text_changes_fingerprint() -> None:
    [found] = parse_gates(text_of({ROUTE: ROUTE_GATE}), "g")
    assert gate_question(found, "Which team?").fingerprint != gate_question(found).fingerprint
    assert gate_question(found, "Which team?").fingerprint == gate_question(found, "Which team?").fingerprint


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("[send_message_to_user]", "expected a mapping"),
        ("{replies: [a], other: [b]}", "other"),
        ("{replies: a}", "list"),
        ("{replies: ['']}", "must not be empty"),
        ("{replies: [' ']}", "must not be empty"),
        ("{messages: [a, a]}", "must list distinct tool names"),
    ],
)
def test_malformed_user_tools_is_refused(setting: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_gates(f"user_tools: {setting}\n" + text_of({STEP: gate()}), "gates.yaml")


def test_every_gate_of_file_shares_its_user_tools() -> None:
    both = {"replies": ["send_message_to_user"], "messages": ["send_message_to_user"]}
    gates = parse_gates(text_of({STEP: gate(), "other": gate()}, both), "gates.yaml")
    assert {found.user_tools for found in gates} == {UserTools(frozenset(both["replies"]), frozenset(both["messages"]))}
    assert parse_gates(text_of({STEP: gate()}), "gates.yaml")[0].user_tools == UserTools()


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("Our payments team will look into it.", "billing"),
        ("  Our payments team will look into it.  ", "billing"),
        ("This goes to TECHNICAL support.", "technical"),
        ("Technical and sales both apply.", None),
        ("Our wholesales desk will look into it.", None),
        ("I can't tell.", None),
    ],
)
def test_answer_is_labeled_by_its_reply_or_else_one_option_it_names_as_word(answer: str, label: str | None) -> None:
    found = Gate(
        ROUTE,
        (
            GateOption("billing", "Our payments team will look into it."),
            GateOption("technical", "Technical support will look into it today."),
            GateOption("sales", "Sales will get back to you."),
        ),
    )
    assert found.label(answer) == label


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("Sales will get back to you.", "sales"),
        ("  Sales will get back to you.  ", "sales"),
        ("I can't help with sales, but someone will call you.", None),
    ],
)
def test_gate_that_labels_by_reply_labels_only_answers_equal_to_reply(answer: str, label: str | None) -> None:
    options = (
        GateOption("billing", "Billing will look into it today."),
        GateOption("sales", "Sales will get back to you."),
    )
    assert Gate(ROUTE, options, labeling="reply").label(answer) == label


def labeled_gate() -> Gate:
    return Gate(
        STEP,
        (
            GateOption("lookup_line", tool_call=ToolCall("lookup", {"id": "L1"})),
            GateOption("lookup_any", tool_call=ToolCall("lookup")),
            GateOption("billing", "Billing will look into it."),
            GateOption("agent_tool", labels="other_tool_calls"),
            GateOption("other_message", labels="other_answers"),
        ),
        every_call=True,
    )


@pytest.mark.parametrize(
    ("name", "arguments", "label"),
    [
        ("lookup", {"id": "L1"}, "lookup_line"),
        ("lookup", {"id": "L1", "verbose": True}, "lookup_line"),
        ("lookup", {"id": "L2"}, "lookup_any"),
        ("refuel", {"gb": 2}, "agent_tool"),
    ],
)
def test_tool_call_is_option_that_fixes_most_of_its_arguments(
    name: str, arguments: dict[str, object], label: str
) -> None:
    assert labeled_gate().label_tool_call(name, arguments) == label


def test_tool_call_of_option_tool_with_other_arguments_gets_no_label() -> None:
    assert labeled_gate().label_tool_call("send", {"message": "Hi"}) == "agent_tool"
    found = Gate(STEP, (GateOption("hi", tool_call=ToolCall("send", {"message": "Hi"})), GateOption("x", "X.")))
    assert found.label_tool_call("send", {"message": "Hello"}) is None


@pytest.mark.parametrize(
    ("answer", "label"),
    [("Billing will look into it.", "billing"), ("Something else.", "other_message"), ("billing or agent_tool", None)],
)
def test_answer_that_names_no_option_is_option_that_labels_other_answers(answer: str, label: str | None) -> None:
    assert labeled_gate().label(answer) == label


def test_step_is_labeled_by_reply_tool_call_other_or_id() -> None:
    found = labeled_gate()
    assert found.labeled_by("Billing will look into it.", "billing") == "reply"
    assert found.labeled_by("Billing, I think.", "billing") == "id"
    assert found.labeled_by(("lookup", {"id": "L1"}), "lookup_line") == "tool_call"
    assert found.labeled_by(("refuel", {}), "agent_tool") == "other"
