"""Labeling the LLM's steps at a gate, by its rules and its labeler, and the user's words and a call's state.

The labeler is a stand-in Strands model that answers through structured output, as
``LLMDecisionModel`` asks it to, so no test calls a model.
"""

import re
import sys
import types
from collections.abc import AsyncIterator
from typing import Any

import pytest
import yaml
from pydantic import BaseModel
from strands.decisions import LLMDecisionModel
from strands.models import Model
from strands.types.exceptions import StructuredOutputException

from ai_functions.experimental.jit.gates import Gate, parse_gates
from ai_functions.experimental.jit.gates.file import Labeler
from ai_functions.experimental.jit.gates.labels import (
    COVERAGE_FIELD,
    ask_labeler,
    build_labeler,
    step_label,
    usage_tokens,
)
from ai_functions.experimental.jit.gates.state import gate_state, rendered
from ai_functions.experimental.jit.gates.user_tools import UserTools, answers_turn, starts_turn, user_words

STEP = "next_step"
REBOOT = "Could you reboot your phone and let me know once it's done?"
REPLY = "The customer says: done, it restarted."

OPTIONS: list[dict[str, object]] = [
    {"id": "ask_reboot", "tool_call": {"name": "send_message_to_user", "input": {"message": REBOOT}}},
    {"id": "lookup_line", "tool_call": {"name": "lookup", "input": {"id": "L1"}}},
    {"id": "agent_tool", "labels": "other_tool_calls"},
    {"id": "other_message", "labels": "other_answers"},
]

LABELER = {"model": "labeler-model", "price": {"input": 1.0, "output": 5.0}}


class StandInLabeler(Model):
    """A labeler that answers each question with ``answer``, or ``uncertain`` for ``None``, or fails with ``error``."""

    def __init__(
        self, answer: str | None = None, error: Exception | None = None, cache: int = 0, cache_in_input: bool = False
    ) -> None:
        super().__init__()
        self.answer, self.error, self.cache, self.cache_in_input = answer, error, cache, cache_in_input
        self.asked: list[tuple[str, str]] = []
        """Each call's state and the question's text, with the options and their descriptions."""

    def update_config(self, **model_config: Any) -> None:
        pass

    def get_config(self) -> dict[str, object]:
        return {}

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def structured_output(self, *args: Any, **kwargs: Any) -> Any:
        return self._answer(*args)

    async def _answer(self, output_model: type[BaseModel], prompt: Any, *rest: Any) -> AsyncIterator[dict[str, Any]]:
        schema = output_model.model_json_schema()
        # The question is the docstring of its answer's model, the schema's one definition.
        question = next(iter(schema["$defs"].values()))["description"]
        self.asked.append((prompt[-1]["content"][0]["text"], question))
        if self.error is not None:
            raise self.error
        usage = {"inputTokens": 200, "outputTokens": 10, "totalTokens": 210}
        if self.cache:
            usage |= {"cacheReadInputTokens": self.cache, "cacheWriteInputTokens": self.cache // 2}
            # A provider that counts the cache's tokens in the input, or one that counts them apart, whose
            # total counts them either way.
            cached = self.cache + self.cache // 2
            if self.cache_in_input:
                usage |= {"inputTokens": 200 + cached, "totalTokens": 210 + cached}
            else:
                usage |= {"totalTokens": 210 + cached}
        yield {"event": {"metadata": {"usage": usage, "metrics": {"latencyMs": 300}}}}
        yield {"output": output_model.model_validate({"step": {"answer": self.answer or "uncertain"}})}


def read(entry: dict[str, object]) -> Gate:
    [found] = parse_gates(yaml.safe_dump({"gates": {STEP: entry}}, sort_keys=False), "gates.yaml")
    return found


def labeling_gate(**changes: object) -> Gate:
    return read({"calls": "every_call", "options": OPTIONS, "label": "llm", "labeler": LABELER, **changes})


def asker(labeler: StandInLabeler):
    decision_model = LLMDecisionModel(model=labeler)

    async def ask(gate: Gate, options, step, newest: str) -> str | None:
        return (await ask_labeler(decision_model, gate, options, step, newest)).label

    return ask


async def test_steps_that_replies_or_tool_calls_label_never_ask_labeler() -> None:
    labeler = StandInLabeler("other_message")
    found, ask = labeling_gate(), asker(labeler)
    steps = [("lookup", {"id": "L1"}), ("send_message_to_user", {"message": REBOOT}), ("refuel", {"gb": 2}), "done"]
    labeled = [await step_label(found, found, step, "My phone", ask) for step in steps]
    assert [item and item[0] for item in labeled] == ["lookup_line", "ask_reboot", "agent_tool", "other_message"]
    assert [item and item[1]["labeled_by"] for item in labeled] == ["tool_call", "tool_call", "other", "llm"]
    assert len(labeler.asked) == 1, "only the answer that equals no reply is asked about"


async def test_message_in_words_of_agent_is_labeled_by_labeler_with_its_model_and_tokens() -> None:
    labeler = StandInLabeler("ask_reboot")
    options = [{**OPTIONS[0], "description": "the agent asks the customer to reboot the phone"}, *OPTIONS[1:]]
    found = labeling_gate(options=options)
    step = ("send_message_to_user", {"message": "Please restart your phone."})
    assert await step_label(found, found, step, "My phone has no signal", asker(labeler)) == (
        "ask_reboot",
        {"labeled_by": "llm"},
    )
    state, question = labeler.asked[0]
    assert "Please restart your phone." in state and "My phone has no signal" in state
    # The labeler picks from the options that call the same tool and those without an effect, each with its
    # description, or else its effect.
    assert "- ask_reboot: the agent asks the customer to reboot the phone" in question
    assert "- lookup_line" not in question and "- other_message: other_message" in question
    call = await ask_labeler(LLMDecisionModel(model=labeler), found, found.to_label(step), step, "Hi")
    assert (call.label, call.model, call.latency_ms) == ("ask_reboot", "labeler-model", 300)
    assert (call.tokens["input_tokens"], call.tokens["output_tokens"]) == (200, 10)


async def test_call_of_tool_no_option_calls_is_never_asked_about() -> None:
    labeler = StandInLabeler("other_message")
    found = labeling_gate(options=[option for option in OPTIONS if option["id"] != "agent_tool"])
    assert await step_label(found, found, ("refuel", {"gb": 2}), "Hi", asker(labeler)) is None
    assert labeler.asked == []


async def test_answer_that_names_option_is_labeled_by_labeler_not_by_id() -> None:
    options = [
        {"id": "billing", "reply": "Billing will look into it today."},
        {"id": "technical", "reply": "Technical support will look into it today."},
    ]
    labeler = StandInLabeler("technical")
    found = read({"calls": "every_turn", "options": options, "label": "llm", "labeler": LABELER})
    answer = "Our billing folks can't fix a crash, so I sent it on."
    assert await step_label(found, found, answer, "The app crashes", asker(labeler)) == (
        "technical",
        {"labeled_by": "llm"},
    )
    assert "- billing: the answer 'Billing will look into it today.'" in labeler.asked[0][1]


async def test_uncertain_labeler_gives_no_label() -> None:
    found = labeling_gate()
    assert await step_label(found, found, "Let me think about it.", "Hi", asker(StandInLabeler(None))) is None


async def test_failed_labeler_raises_for_caller_to_decide() -> None:
    found = labeling_gate()
    labeler = LLMDecisionModel(model=StandInLabeler(error=RuntimeError("throttled")))
    with pytest.raises(RuntimeError, match="throttled"):
        await ask_labeler(labeler, found, found.to_label("Hi"), "Hi", "Hi")


async def test_without_asker_steps_are_labeled_by_rules_alone() -> None:
    found = labeling_gate()
    assert await step_label(found, found, ("lookup", {"id": "L1"}), "Hi", None) == (
        "lookup_line",
        {"labeled_by": "tool_call"},
    )
    assert await step_label(found, found, "Something else.", "Hi", None) is None


async def test_gate_without_labeler_is_refused_by_ask_labeler() -> None:
    found = read({"calls": "every_call", "options": OPTIONS})
    with pytest.raises(ValueError, match="has no labeler"):
        await ask_labeler(LLMDecisionModel(model=StandInLabeler("x")), found, found.options, "Hi", "Hi")


@pytest.mark.parametrize("cache_in_input", [False, True])
async def test_labeler_tokens_count_cache_tokens_once(cache_in_input: bool) -> None:
    found = labeling_gate()
    labeler = LLMDecisionModel(model=StandInLabeler("other_message", cache=1000, cache_in_input=cache_in_input))
    call = await ask_labeler(labeler, found, found.to_label("Sent on."), "Sent on.", "Hi")
    assert call.tokens == {
        "input_tokens": 200,
        "output_tokens": 10,
        "cache_read_tokens": 1000,
        "cache_write_tokens": 500,
    }


def test_usage_without_tokens_counts_none() -> None:
    assert usage_tokens({}) == {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}


@pytest.mark.parametrize(
    ("provider", "module", "name"),
    [
        ("anthropic", "strands.models.anthropic", "AnthropicModel"),
        ("openai", "strands.models.openai", "OpenAIModel"),
        ("litellm", "strands.models.litellm", "LiteLLMModel"),
    ],
)
def test_labeler_of_each_other_provider_is_its_strands_model_without_strict_mode(
    monkeypatch: pytest.MonkeyPatch, provider: str, module: str, name: str
) -> None:
    built: list[dict[str, object]] = []

    class Provided(StandInLabeler):
        def __init__(self, **config: object) -> None:
            super().__init__()
            built.append(config)

    # The provider's package isn't installed here, so its Strands module is a stand-in.
    stand_in = types.ModuleType(module)
    setattr(stand_in, name, Provided)
    monkeypatch.setitem(sys.modules, module, stand_in)
    assert isinstance(build_labeler(Labeler("a-model", provider=provider)), LLMDecisionModel)
    assert built == [{"model_id": "a-model"}], "the model, as the provider names it, and no strict mode"


def test_labeler_whose_provider_package_is_missing_names_its_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "strands.models.openai", None)
    with pytest.raises(ImportError, match=re.escape("pip install 'strands-agents[openai]' installs")):
        build_labeler(Labeler("gpt-5-mini", provider="openai"))


async def test_labeler_answer_in_another_shape_raises_structured_output_error() -> None:
    found = labeling_gate()
    labeler = LLMDecisionModel(model=StandInLabeler("other"))
    with pytest.raises(StructuredOutputException):
        await ask_labeler(labeler, found, found.to_label("Let me think about it."), "Let me think about it.", "Hi")


def test_labeler_is_bedrock_model_of_its_id_in_strict_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    import strands.models

    built: list[dict[str, object]] = []

    class Bedrock(StandInLabeler):
        def __init__(self, **config: object) -> None:
            super().__init__()
            built.append(config)

    monkeypatch.setattr(strands.models, "BedrockModel", Bedrock)
    assert isinstance(build_labeler(Labeler("us.anthropic.claude-haiku-4-5-20251001-v1:0")), LLMDecisionModel)
    assert built == [{"model_id": "us.anthropic.claude-haiku-4-5-20251001-v1:0", "strict_tools": True}]


async def test_call_of_expanded_tool_records_whether_candidates_covered_it() -> None:
    lookup = {"tool": "lookup", "arguments": {"id": {"keys": ["line_ids"]}}}
    declared = read(
        {"calls": "every_call", "options": [OPTIONS[0], {"id": "lookup_line", "expand": lookup}, *OPTIONS[2:]]}
    )
    conversation = [
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t", "content": [{"text": '{"line_ids": ["L1"]}'}]}}]}
    ]
    at_call = declared.at_call(conversation, {"lookup", "send_message_to_user"})
    covered = await step_label(at_call, declared, ("lookup", {"id": "L1"}), "", None)
    missed = await step_label(at_call, declared, ("lookup", {"id": "L9"}), "", None)
    answer = await step_label(at_call, declared, "Hello.", "", None)
    assert covered is not None and covered[1][COVERAGE_FIELD] is True
    assert missed == ("agent_tool", {"labeled_by": "other", COVERAGE_FIELD: False})
    assert answer == ("other_message", {"labeled_by": "other", COVERAGE_FIELD: None})


def use(use_id: str, name: str) -> dict[str, object]:
    return {"role": "assistant", "content": [{"toolUse": {"toolUseId": use_id, "name": name, "input": {}}}]}


def result(*pairs: tuple[str, str]) -> dict[str, object]:
    return {"role": "user", "content": [{"toolResult": {"toolUseId": i, "content": [{"text": t}]}} for i, t in pairs]}


OPENING = {"role": "user", "content": [{"text": "My phone has no signal"}]}


def test_without_user_tools_user_words_are_newest_user_text_and_tool_results_continue_turn() -> None:
    messages = [OPENING, use("a", "send_message_to_user"), result(("a", REPLY))]
    assert user_words(messages) == "My phone has no signal"
    assert starts_turn([OPENING]) and not starts_turn(messages)


def test_result_of_replies_tool_is_user_words_and_starts_turn_by_its_call_id() -> None:
    tools = UserTools(replies=frozenset({"send_message_to_user"}))
    asked = [OPENING, use("a", "send_message_to_user"), result(("a", REPLY))]
    assert user_words(asked, tools) == REPLY and starts_turn(asked, tools)
    looked_up = [*asked, use("b", "lookup"), result(("b", "line L1 is active"))]
    assert user_words(looked_up, tools) == REPLY, "a lookup's result isn't the user's words"
    assert not starts_turn(looked_up, tools), "and continues the turn"
    later = [*looked_up, {"role": "user", "content": [{"text": "Still nothing."}]}]
    assert user_words(later, tools) == "Still nothing." and starts_turn(later, tools)


def test_acknowledgment_is_not_user_words_and_parallel_results_are_matched_by_id() -> None:
    ack = UserTools(messages=frozenset({"post_message"}))
    posted = [OPENING, use("a", "post_message"), result(("a", '{"sent": true}'))]
    assert user_words(posted, ack) == "My phone has no signal" and not starts_turn(posted, ack)
    tools = UserTools(replies=frozenset({"ask_human"}))
    both = {"role": "assistant", "content": [*use("a", "ask_human")["content"], *use("b", "lookup")["content"]]}  # pyright: ignore[reportGeneralTypeIssues]
    parallel = [OPENING, both, result(("a", "Yes, please."), ("b", "line L1 is active"))]
    assert user_words(parallel, tools) == "Yes, please." and starts_turn(parallel, tools)
    swapped = [OPENING, both, result(("b", "line L1 is active"), ("a", "Yes, please."))]
    assert user_words(swapped, tools) == "Yes, please.", "the reply is found by its id, wherever it is"


def test_turn_answer_is_text_or_call_of_messages_tool() -> None:
    tools = UserTools(messages=frozenset({"post_message"}))
    assert answers_turn("All set.", tools) and answers_turn(("post_message", {}), tools)
    assert not answers_turn(("lookup", {}), tools) and not answers_turn(("post_message", {}))


def test_state_is_every_message_as_text_or_newest_words_of_user() -> None:
    messages = [
        OPENING,
        {
            "role": "assistant",
            "content": [
                {"text": "Let me check."},
                {"toolUse": {"toolUseId": "a", "name": "lookup", "input": {"id": "L1"}}},
            ],
        },
        result(("a", "line L1 is active")),
    ]
    text = "\n".join(
        [
            "user: My phone has no signal",
            "assistant: Let me check.",
            'assistant calls lookup: {"id": "L1"}',
            "tool result: line L1 is active",
        ]
    )
    assert rendered(messages) == text
    assert gate_state(read({"calls": "every_call", "options": OPTIONS}), messages) == text
    newest = read({"calls": "every_call", "options": OPTIONS, "state": "last_user_message"})
    assert gate_state(newest, messages) == "My phone has no signal"
