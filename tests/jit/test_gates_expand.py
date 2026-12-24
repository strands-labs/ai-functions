"""Options that expand into candidate tool calls at each model call, from the values the conversation holds."""

import json
import re

import pytest
import yaml

from ai_functions.experimental.jit.gates import Gate, parse_gates
from ai_functions.experimental.jit.gates.expand import (
    MAX_VALUE_LENGTH,
    MAX_VALUES,
    Argument,
    Expansion,
    candidate_name,
    convert,
)

STEP = "next_step"
REBOOT = "Could you reboot your phone and let me know once it's done?"

LOOKUP = {"tool": "lookup", "arguments": {"id": {"keys": ["line_ids"]}}}
"""How the lookup option expands, into a call of lookup per line id that the conversation holds."""

OPTIONS: list[dict[str, object]] = [
    {"id": "ask_reboot", "tool_call": {"name": "send_message_to_user", "input": {"message": REBOOT}}},
    {"id": "lookup_line", "description": "Look up the line", "expand": LOOKUP},
    {"id": "agent_tool", "labels": "other_tool_calls"},
    {"id": "other_message", "labels": "other_answers"},
]
"""The options of a gate at every step of a support agent, one of which looks up each line it has seen."""


def gate(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


def read(entry: dict[str, object]) -> Gate:
    [found] = parse_gates(yaml.safe_dump({"gates": {STEP: entry}}, sort_keys=False), "gates.yaml")
    return found


def use(name: str, arguments: dict[str, object]) -> dict[str, object]:
    return {"role": "assistant", "content": [{"toolUse": {"toolUseId": name, "name": name, "input": arguments}}]}


def result(text: str) -> dict[str, object]:
    return {"role": "user", "content": [{"toolResult": {"toolUseId": "t", "content": [{"text": text}]}}]}


def said(role: str, text: str) -> dict[str, object]:
    return {"role": role, "content": [{"text": text}]}


CONVERSATION: list[dict[str, object]] = [
    said("user", "My line L7 has no signal"),
    use("find_lines", {}),
    result(json.dumps({"customer": "C1", "line_ids": ["L1", "L2"]})),
    use("lookup", {"id": "L1"}),
    result("line L1 is active"),
]
"""A conversation in which the customer names a line, a tool finds two, and the agent looked one of them up."""


def test_values_come_from_earlier_calls_and_tool_results_under_argument_keys_most_recent_first() -> None:
    expansion = Expansion("lookup", (Argument("id", keys=("line_ids",)),))
    keyed = [("line_ids", "L1"), ("line_ids", "L2"), ("customer", "C1"), ("id", "L1")]
    assert expansion.arguments[0].values(keyed) == ["L1", "L2"]
    # The call already made, lookup of L1, is no candidate.
    assert expansion.candidates(CONVERSATION, 16) == [{"id": "L2"}]


def test_call_of_another_tool_with_same_arguments_leaves_candidate() -> None:
    expansion = Expansion("lookup", (Argument("id", keys=("line_ids",)),))
    conversation = [*CONVERSATION[:3], use("check", {"id": "L2"})]
    assert expansion.candidates(conversation, 16) == [{"id": "L2"}, {"id": "L1"}]


def test_labeler_is_never_asked_which_candidate_call_is() -> None:
    labeler = {"model": "labeler-model"}
    entry = gate(options=[OPTIONS[0], OPTIONS[1], OPTIONS[3]], label="llm", labeler=labeler)
    found = read(entry)
    at_call = found.at_call(CONVERSATION[:3], {"lookup", "send_message_to_user"})
    # A lookup that is none of the candidates is another tool call, which only an option for those can label.
    assert at_call.label_tool_call("lookup", {"id": "L9"}) is None
    assert at_call.to_label(("lookup", {"id": "L9"})) == ()
    assert [option.id for option in at_call.to_label(("send_message_to_user", {"message": "Hi"}))] == [
        "ask_reboot",
        "other_message",
    ]


def test_argument_takes_its_own_name_and_its_keys_only() -> None:
    assert Argument("customer").values([("customer", "C1"), ("id", "L1")]) == ["C1"]
    assert Argument("line").values([("line_ids", "L1")]) == []


def test_pattern_matches_text_of_every_message_and_gives_its_first_group() -> None:
    texts: list[tuple[str | None, object]] = [
        (None, "user said line L7"),
        (None, "agent asks about line L8"),
        (None, "tool result: line L9 is active"),
    ]
    whole = Argument("id", pattern=re.compile(r"\bL\d\b"))
    grouped = Argument("id", pattern=re.compile(r"line (L\d)"))
    assert whole.values(texts) == ["L9", "L8", "L7"]
    assert grouped.values(texts) == ["L9", "L8", "L7"]
    assert whole.values([(None, "L1 then L2")]) == ["L2", "L1"]


def test_values_are_most_recent_first_whether_under_key_or_matched() -> None:
    pattern = re.compile(r"\bL\d\b")
    lines = [("line_ids", f"L{n}") for n in range(1, MAX_VALUES + 1)]
    # The customer names a line after a tool listed six, so it comes first, and the oldest listed one
    # loses its place.
    found: list[tuple[str | None, object]] = [*lines, (None, "user: what about L7?")]
    expected = ["L7", *[f"L{n}" for n in range(MAX_VALUES, 1, -1)]]
    assert Argument("id", keys=("line_ids",), pattern=pattern).values(found) == expected
    # A value under a key after a matched one comes before it, and a repeat keeps its newest place.
    assert Argument("id", pattern=pattern).values([(None, "L8"), ("id", "L9"), (None, "L9 again")]) == ["L9", "L8"]


def test_pattern_reads_texts_of_user_agent_and_tools_in_conversation() -> None:
    conversation = [
        said("user", "line L7"),
        said("assistant", "line L8?"),
        result("line L9"),
        use("lookup", {"id": "L9"}),
    ]
    expansion = Expansion("lookup", (Argument("id", pattern=re.compile(r"L\d")),))
    assert expansion.candidates(conversation, 16) == [{"id": "L8"}, {"id": "L7"}]


@pytest.mark.parametrize(
    ("kind", "value", "converted"),
    [
        ("string", "L1", "L1"),
        ("string", 1002, "1002"),
        ("string", True, None),
        ("string", "", None),
        ("string", "x" * (MAX_VALUE_LENGTH + 1), None),
        ("integer", 42, 42),
        ("integer", " 42 ", 42),
        ("integer", 42.0, 42),
        ("integer", 4.5, None),
        ("integer", "L1002", None),
        ("integer", True, None),
        ("number", "2.5", 2.5),
        ("number", "3", 3),
        ("number", 7, 7),
        ("number", "5.0", 5),
        ("number", 5.0, 5),
        ("number", "5e0", 5),
        ("number", "1e400", None),
        ("number", "nan", None),
        ("number", float("inf"), None),
        ("boolean", "True", True),
        ("boolean", False, False),
        ("boolean", "yes", None),
    ],
)
def test_values_are_converted_to_argument_type_or_left_out(kind: str, value: object, converted: object) -> None:
    assert convert(value, kind) == converted
    assert type(convert(value, kind)) is type(converted)


def test_values_equal_once_converted_are_one_value() -> None:
    assert Argument("count", type="integer").values([("count", "3"), ("count", 3), ("count", "4")]) == [4, 3]
    assert Argument("count", type="number").values([("count", 5), ("count", "5.0"), ("count", 2.5)]) == [2.5, 5]


@pytest.mark.parametrize("called", [5, 5.0, "5.0"])
def test_whole_number_in_any_form_is_one_candidate_that_labels_call(called: object) -> None:
    expand = {"tool": "lookup", "arguments": {"count": {"type": "number"}}}
    options = [OPTIONS[0], {**OPTIONS[1], "expand": expand}, *OPTIONS[2:]]
    loaded = read(gate(options=options))
    at_call = loaded.at_call([result(json.dumps({"count": 5})), result('{"count": "5.0"}')], {"lookup"})
    [candidate] = [option for option in at_call.options if option.made_from is not None]
    assert candidate.id == candidate_name("lookup_line", "lookup", {"count": 5})
    assert at_call.label_tool_call("lookup", {"count": called}) == candidate.id


def test_each_argument_takes_its_most_recent_values_up_to_max_values() -> None:
    keyed = [("id", f"L{n}") for n in range(MAX_VALUES + 3)]
    assert Argument("id").values(keyed) == [f"L{n}" for n in reversed(range(3, MAX_VALUES + 3))]


def test_candidates_are_every_combination_of_values_up_to_limit() -> None:
    expansion = Expansion("move", (Argument("line"), Argument("plan")))
    conversation = [result(json.dumps({"line": ["L1", "L2"], "plan": ["P1", "P2"]}))]
    every = expansion.candidates(conversation, 16)
    assert every == [
        {"line": "L2", "plan": "P2"},
        {"line": "L2", "plan": "P1"},
        {"line": "L1", "plan": "P2"},
        {"line": "L1", "plan": "P1"},
    ]
    assert expansion.candidates(conversation, 3) == every[:3]
    assert expansion.candidates(conversation, 0) == []


def test_argument_without_value_makes_no_candidates() -> None:
    expansion = Expansion("move", (Argument("line"), Argument("plan")))
    assert expansion.candidates([result(json.dumps({"line": "L1"}))], 16) == []


def test_values_come_from_json_lines_and_json_blocks_of_tool_results() -> None:
    lines = result('first line\n{"id": "L3"}\nnot json')
    block = {"role": "user", "content": [{"toolResult": {"toolUseId": "t", "content": [{"json": {"id": "L4"}}]}}]}
    assert Expansion("lookup", (Argument("id"),)).candidates([lines, block], 16) == [{"id": "L4"}, {"id": "L3"}]


@pytest.mark.parametrize(
    ("kind", "found", "called"),
    [("string", 5, "5"), ("string", "5", 5), ("integer", "42", 42), ("integer", 42, "42"), ("number", "2.5", 2.5)],
)
def test_call_with_value_of_other_form_matches_candidate_once_converted(
    kind: str, found: object, called: object
) -> None:
    expand = {"tool": "lookup", "arguments": {"id": {"type": kind}}}
    options = [OPTIONS[0], {**OPTIONS[1], "expand": expand}, *OPTIONS[2:]]
    loaded = read(gate(options=options))
    at_call = loaded.at_call([result(json.dumps({"id": found}))], {"lookup"})
    [candidate] = [option for option in at_call.options if option.made_from is not None]
    assert at_call.label_tool_call("lookup", {"id": called}) == candidate.id
    assert at_call.label_tool_call("lookup", {"id": "L9"}) == "agent_tool"
    # A call already made with the value in another form leaves no candidate either.
    made = loaded.at_call([result(json.dumps({"id": found})), use("lookup", {"id": called})], {"lookup"})
    assert [option.made_from for option in made.options] == [None, None, None]


def test_candidate_name_shows_each_value_as_json() -> None:
    assert candidate_name("lookup_line", "lookup", {"id": "L1"}) == 'lookup_line:lookup(id="L1")'
    assert candidate_name("move", "move", {"line": "a, b", "count": 2}) == 'move:move(line="a, b", count=2)'
    assert candidate_name("x", "t", {"id": "1"}) != candidate_name("x", "t", {"id": 1})


def test_call_options_put_candidates_in_place_of_option_that_expands_up_to_max_candidates() -> None:
    second = {"id": "lookup_again", "expand": {"tool": "lookup", "arguments": {"id": {"pattern": r"L\d"}}}}
    options = [*OPTIONS[:2], second, *OPTIONS[2:]]
    loaded = read(gate(options=options, max_candidates=2))
    conversation = CONVERSATION[:3]
    at_call = loaded.at_call(conversation, {"lookup", "send_message_to_user"})
    lookups = [candidate_name("lookup_line", "lookup", {"id": line}) for line in ("L2", "L1")]
    assert [option.id for option in at_call.options] == ["ask_reboot", *lookups, "agent_tool", "other_message"]
    assert [option.made_from for option in at_call.options[1:3]] == ["lookup_line", "lookup_line"]
    assert at_call.options[1].description == "Look up the line"
    # A call that doesn't offer the tool gets none of its candidates.
    assert [option.id for option in loaded.at_call(conversation, set()).options] == [
        "ask_reboot",
        "agent_tool",
        "other_message",
    ]
    fixed = read(gate(options=[OPTIONS[0], *OPTIONS[2:]]))
    assert fixed.at_call(conversation, {"lookup"}) is fixed
