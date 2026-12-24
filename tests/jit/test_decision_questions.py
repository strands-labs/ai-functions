"""Questions built from return types, and the values their answers stand for."""

import dataclasses
import enum
import os
import subprocess
import sys
from typing import Annotated, Literal

import pytest
from strands.decisions import LLMDecisionModel, Uncertain
from strands.types.exceptions import StructuredOutputException

from ai_functions.experimental.jit.decision import Score, question_for
from ai_functions.experimental.jit.decision.questions import (
    CHOICE_INSTRUCTIONS,
    DESCRIPTIONS_KEY,
    NOUL_STATEMENT,
    is_score_question,
    option_descriptions,
)
from ai_functions.testing import ScriptedModel


class Mood(enum.Enum):
    HAPPY = "happy"
    ANGRY = "angry"


class Priority(enum.IntEnum):
    LOW = 1
    HIGH = 2


def test_literal_of_strings_is_choice():
    question = question_for(Literal["happy", "angry", "neutral"])
    assert question.to_question() == {
        "question": CHOICE_INSTRUCTIONS,
        "choices": ["happy", "angry", "neutral"],
        "uncertainty": False,
    }
    assert question.parse("angry") == "angry"


def test_yes_and_no_strings_stay_choice():
    assert question_for(Literal["yes", "no"]).kind == "choice"


def test_literal_of_ints_is_sent_as_strings_and_answered_as_ints():
    question = question_for(Literal[1, 0])
    assert question.to_question()["choices"] == ["1", "0"]
    answer = question.parse("0")
    assert answer == 0
    assert isinstance(answer, int)


def test_enum_is_choice_over_its_values_and_answered_as_members():
    question = question_for(Mood)
    assert question.to_question()["choices"] == ["happy", "angry"]
    assert question.parse("angry") is Mood.ANGRY


def test_int_enum_is_answered_as_members():
    question = question_for(Priority)
    assert question.names == ("1", "2")
    assert question.parse("2") is Priority.HIGH


def test_bool_is_boolean_question_with_statement():
    question = question_for(bool)
    assert question.to_question() == {"question": NOUL_STATEMENT, "choices": "boolean", "uncertainty": False}
    assert question.parse(True) is True
    assert question.parse(False) is False


def test_marked_literal_is_choice_over_its_levels_marked_as_score():
    question = question_for(Annotated[Literal[1, 2, 3, 4, 5], Score])
    request = question.to_question()
    assert request["choices"] == ["1", "2", "3", "4", "5"]
    assert is_score_question(request)
    assert question.parse("4") == 4


def test_unmarked_questions_are_not_scores():
    assert not is_score_question(question_for(Literal[1, 2, 3]).to_question())
    assert not is_score_question(question_for(bool).to_question())


def test_unmarked_annotated_literal_is_choice():
    assert question_for(Annotated[Literal["a", "b"], "a note"]).kind == "choice"


@pytest.mark.parametrize(
    "output_type",
    [
        str,
        int,
        list[str],
        Literal["only"],
        Literal[1, "1"],
        Literal[True, False],
        Literal[1.5, 2.5],
        Literal["uncertain", "sure"],
        Literal["", "a"],
        Annotated[str, Score],
        Annotated[Literal[tuple(range(11))], Score],
    ],
)
def test_unsupported_return_types_are_refused(output_type):
    with pytest.raises(TypeError):
        question_for(output_type)


def test_literal_of_bools_suggests_bool():
    with pytest.raises(TypeError, match="use bool"):
        question_for(Literal[True, False])


@pytest.mark.parametrize("answer", [Uncertain(), "maybe", True])
def test_answers_that_do_not_fit_choice_are_refused(answer):
    with pytest.raises(StructuredOutputException):
        question_for(Literal["happy", "angry"]).parse(answer)


@pytest.mark.parametrize("answer", [Uncertain(), "true"])
def test_answers_that_do_not_fit_boolean_are_refused(answer):
    with pytest.raises(StructuredOutputException):
        question_for(bool).parse(answer)


def mood_question(template="Classify: {review}"):
    return dataclasses.replace(question_for(Literal["happy", "angry"]), template=template)


def test_fingerprint_is_fixed_hash_of_question():
    assert mood_question().fingerprint == "8854d71de4f5014b"


def test_fingerprint_is_same_in_another_process():
    code = (
        "import dataclasses; from typing import Literal; "
        "from ai_functions.experimental.jit.decision import question_for; "
        "print(dataclasses.replace(question_for(Literal['happy', 'angry']), template='Classify: {review}').fingerprint)"
    )
    env = {**os.environ, "PYTHONHASHSEED": "123"}
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert output.stdout.strip() == mood_question().fingerprint


@pytest.mark.parametrize(
    "changed",
    [
        dataclasses.replace(mood_question(), template="Classify the review: {review}"),
        dataclasses.replace(mood_question(), text="Which mood does the review show?"),
        dataclasses.replace(question_for(Literal["angry", "happy"]), template="Classify: {review}"),
        dataclasses.replace(question_for(Literal["happy", "sad"]), template="Classify: {review}"),
        dataclasses.replace(question_for(Annotated[Literal["happy", "angry"], Score]), template="Classify: {review}"),
        dataclasses.replace(mood_question(), descriptions=("pleased with the order", None)),
        dataclasses.replace(mood_question(), descriptions=(None, "pleased with the order")),
    ],
)
def test_fingerprint_changes_with_any_part_of_question(changed):
    assert changed.fingerprint != mood_question().fingerprint


def test_question_text_is_what_decision_model_is_asked():
    question = dataclasses.replace(mood_question(), text="Which mood does the review show?")
    assert question.to_question()["question"] == "Which mood does the review show?"


@pytest.mark.parametrize(
    ("output_type", "value", "label"),
    [
        (Literal["happy", "angry"], "angry", "angry"),
        (Literal[1, 0], 0, "0"),
        (Mood, Mood.ANGRY, "angry"),
        (Priority, Priority.HIGH, "2"),
        (bool, True, "true"),
        (bool, False, "false"),
        (Annotated[Literal[1, 2, 3], Score], 3, "3"),
    ],
)
def test_label_is_name_of_option_that_value_stands_for(output_type, value, label):
    question = question_for(output_type)
    assert question.label(value) == label
    assert question.parse(label if question.kind != "noul" else value) == value


@pytest.mark.parametrize(
    ("output_type", "value"),
    [
        (Literal["happy", "angry"], "sad"),
        (Literal[1, 0], True),
        (Literal[1, 0], "1"),
        (Mood, "angry"),
        (bool, 1),
    ],
)
def test_value_that_is_none_of_options_has_no_label(output_type, value):
    with pytest.raises(ValueError):
        question_for(output_type).label(value)


@pytest.mark.parametrize("uncertainty", [False, True, {"min_confidence": 0.8}])
def test_to_question_carries_uncertainty_allowed_by_gate(uncertainty):
    assert question_for(Literal["happy", "angry"]).to_question(uncertainty)["uncertainty"] == uncertainty
    assert question_for(bool).to_question(uncertainty)["uncertainty"] == uncertainty


def test_gate_does_not_change_question_text():
    question = mood_question()
    assert question.to_question(True)["question"] == question.to_question()["question"]


@pytest.mark.parametrize(
    ("policy", "weights"),
    [
        ("all", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        ("unbiased", [1.0, 1.0, None, None, 1.0, 1.0]),
        ("all_weighted", [1.0, 20.0, 1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_label_weight_follows_label_policy(policy, weights):
    from ai_functions.experimental.jit.decision.labels import label_weight

    sources = ("collecting", "audit", "deferred", "fallback")
    rows = [{"source": s, "audit_rate": 0.05} for s in sources] + [{}, {"source": "backfilled"}]
    assert [label_weight(row, policy) for row in rows] == pytest.approx(weights)


def test_audit_without_its_rate_keeps_weight_of_one():
    from ai_functions.experimental.jit.decision.labels import label_weight

    assert label_weight({"source": "audit"}, "all_weighted") == 1.0
    assert label_weight({"source": "audit", "audit_rate": 0.0}, "all_weighted") == 1.0


def test_unknown_label_policy_is_refused():
    from ai_functions.experimental.jit.decision.labels import label_weight

    with pytest.raises(ValueError, match="label policy"):
        label_weight({"source": "audit"}, "some")


def test_options_without_descriptions_leave_question_and_fingerprint_unchanged():
    undescribed = dataclasses.replace(mood_question(), descriptions=(None, None))
    assert undescribed.fingerprint == mood_question().fingerprint == "8854d71de4f5014b"
    assert DESCRIPTIONS_KEY not in undescribed.to_question() and undescribed.described is None


def test_descriptions_are_sent_by_option_name():
    question = dataclasses.replace(mood_question(), descriptions=("pleased with the order", None))
    sent = question.to_question()
    assert sent["choices"] == ["happy", "angry"]
    assert sent[DESCRIPTIONS_KEY] == {"happy": "pleased with the order", "angry": None}
    assert option_descriptions(sent) == {"happy": "pleased with the order", "angry": None}


def test_question_without_descriptions_gives_none_for_each_option():
    assert option_descriptions(mood_question().to_question()) == {"happy": None, "angry": None}


@pytest.mark.parametrize(
    ("question", "descriptions", "problem"),
    [
        (question_for(bool), ("no", "yes"), "only a choice question"),
        (question_for(Annotated[Literal[1, 2], Score]), ("low", "high"), "only a choice question"),
        (question_for(Literal["happy", "angry"]), ("pleased",), "one description per option"),
        (question_for(Literal["happy", "angry"]), ("pleased", ""), "non-empty string"),
        (question_for(Literal["happy", "angry"]), ("pleased", 3), "non-empty string"),
    ],
)
def test_descriptions_that_do_not_fit_question_are_refused(question, descriptions, problem):
    with pytest.raises(ValueError, match=problem):
        dataclasses.replace(question, descriptions=descriptions)


class RecordingModel(ScriptedModel):
    """A model that records what it is asked for structured output (the schema, the prompt, and the system prompt).

    It answers each request with ``answer``, validated against the requested schema.
    """

    def __init__(self, answer):
        super().__init__([])
        self.answer = answer
        self.requests = []

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        self.requests.append((output_model.model_json_schema(), prompt, system_prompt))
        yield {"output": output_model.model_validate(self.answer)}


async def test_llm_decision_model_asks_and_answers_described_question_as_undescribed_one():
    described = dataclasses.replace(mood_question(), descriptions=("pleased with the order", None))
    results, requests = [], []
    for question in (mood_question(), described):
        model = RecordingModel({"mood": {"answer": "angry"}})
        results.append(await LLMDecisionModel(model).ask("It broke.", {"mood": question.to_question()}))
        requests.append(model.requests)
    assert [result.answers for result in results] == [{"mood": "angry"}, {"mood": "angry"}]
    assert requests[0] == requests[1] and len(requests[0]) == 1
