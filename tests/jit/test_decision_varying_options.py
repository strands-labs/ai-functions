"""Questions whose options vary from call to call, as a gate's whose options expand, and the rows of their calls.

The cases of exports and reports of such calls come with the export of training rows.
"""

import dataclasses
import json
from typing import Literal

import pytest

from ai_functions.experimental.jit.decision import data, labels
from ai_functions.experimental.jit.decision.questions import DESCRIPTIONS_KEY, question_for

# The question a gate asks: two fixed options, and a lookup option made at each call from the state.
OPTIONS_FROM = json.dumps(
    {"fixed": ["reply", "hand_off"], "made": {"lookup": {"tool": "get_line", "arguments": ["id"]}}}
)
BASE = dataclasses.replace(question_for(Literal["reply", "hand_off"]), options_from=OPTIONS_FROM)


def call(*lines, described=False):
    """The question of one call, asked with the fixed options and a lookup per line id."""
    names = ["reply", "hand_off", *(f"lookup:get_line(id={line})" for line in lines)]
    descriptions = (None, None, *(f"look up line {line}" for line in lines)) if described else ()
    return BASE.with_options(names, names, descriptions)


def write_label(data_dir, question, session, label, state="Customer: my phone has no signal"):
    payload = labels.label_payload("gate", "gate", question, state, session, label, None)
    data.write_row(data_dir, question, data.LLM_ROW, payload)


def test_calls_with_different_options_share_question_fingerprint():
    assert call("L1").fingerprint == call("L1", "L2").fingerprint == BASE.fingerprint
    assert call("L1", described=True).fingerprint == BASE.fingerprint
    assert call("L1").names != call("L1", "L2").names


def test_fingerprint_covers_how_options_are_made_instead_of_options():
    other = dataclasses.replace(BASE, options_from=OPTIONS_FROM.replace("get_line", "get_device"))
    assert other.fingerprint != BASE.fingerprint
    assert BASE.fingerprint != question_for(Literal["reply", "hand_off"]).fingerprint
    assert BASE.varies and not question_for(Literal["reply", "hand_off"]).varies


def test_call_asks_parses_and_labels_with_its_own_options():
    question = call("L1", "L2", described=True)
    asked = question.to_question()
    assert asked["choices"] == ["reply", "hand_off", "lookup:get_line(id=L1)", "lookup:get_line(id=L2)"]
    assert asked[DESCRIPTIONS_KEY]["lookup:get_line(id=L2)"] == "look up line L2"
    assert question.parse("lookup:get_line(id=L2)") == "lookup:get_line(id=L2)"
    assert question.label("lookup:get_line(id=L1)") == "lookup:get_line(id=L1)"


@pytest.mark.parametrize(
    ("values", "names", "problem"),
    [
        (["a", "b"], ["a"], "one name per value"),
        (["a", ""], ["a", ""], "non-empty strings"),
        (["a", "uncertain"], ["a", "uncertain"], "other than 'uncertain'"),
        (["a", 2], ["a", 2], "non-empty strings"),
        (["a", "a"], ["a", "a"], "distinct"),
        (["a"], ["a"], "2 to 255 options"),
    ],
)
def test_call_options_that_do_not_fit_are_refused(values, names, problem):
    with pytest.raises(ValueError, match=problem):
        BASE.with_options(values, names)


def test_call_descriptions_that_do_not_fit_are_refused():
    with pytest.raises(ValueError, match="one description per option"):
        BASE.with_options(["a", "b"], ["a", "b"], ["about a"])


def test_question_whose_options_do_not_vary_takes_no_call_options():
    with pytest.raises(ValueError, match="only a question whose options vary"):
        question_for(Literal["reply", "hand_off"]).with_options(["a", "b"], ["a", "b"])


@pytest.mark.parametrize(
    ("question", "options_from", "problem"),
    [
        (question_for(bool), "{}", "only a choice question's options may vary"),
        (question_for(Literal["reply", "hand_off"]), "", "non-empty string"),
        (question_for(Literal["reply", "hand_off"]), 3, "non-empty string"),
    ],
)
def test_options_from_that_does_not_fit_question_is_refused(question, options_from, problem):
    with pytest.raises(ValueError, match=problem):
        dataclasses.replace(question, options_from=options_from)


def test_question_file_says_how_options_are_made_and_rows_record_options_of_each_call(tmp_path):
    write_label(tmp_path, call("L1"), "s-1", "reply")
    write_label(tmp_path, call("L1", "L2", described=True), "s-2", "lookup:get_line(id=L2)")
    folder = tmp_path / "gate"
    stored = json.loads((folder / f"{BASE.fingerprint}.question.json").read_text())
    assert stored["options_from"] == OPTIONS_FROM
    assert "options" not in stored and "question" not in stored and "descriptions" not in stored
    first, second = data.read_rows_file(folder / f"{BASE.fingerprint}.jsonl")
    assert data.call_options(first) == (["reply", "hand_off", "lookup:get_line(id=L1)"], None)
    assert data.call_options(second) == (
        ["reply", "hand_off", "lookup:get_line(id=L1)", "lookup:get_line(id=L2)"],
        [None, None, "look up line L1", "look up line L2"],
    )


@pytest.mark.parametrize("question", [None, {"question": "Which?"}, {"choices": "boolean"}, {"choices": ["a", 2]}])
def test_row_without_list_of_options_has_no_call_options(question):
    with pytest.raises(ValueError, match="no question with a list of options"):
        data.call_options({"question": question})
