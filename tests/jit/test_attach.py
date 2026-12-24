"""JIT attached from outside ai-functions, with ``JITModel`` inside a real agent, within a run.

The agents run on ``ScriptedModel``, which streams the same events as a Bedrock model, so each test
checks what the agent does with a reply that ``JITModel`` sends in place of the model's. The tests of
``function`` are in ``test_function.py``.
"""

import asyncio
import datetime
import logging
from pathlib import Path

import pytest
from pydantic import BaseModel, Field
from strands.tools import tool

from ai_functions import ai_function
from ai_functions.ai_thread.reconstruction import reconstruct_messages
from ai_functions.experimental import jit
from ai_functions.experimental.jit.attach import REPLY_ID_PREFIX, JITModel, Reply, reply_events
from ai_functions.testing import AwaitBarrier, RuntimeHarness, ScriptedModel, Turn
from ai_functions.types import EventKind

LOOKUPS: list[str] = []


@tool
def lookup_line(line_id: str) -> str:
    """Look up a phone line by its id."""
    LOOKUPS.append(line_id)
    return f"line {line_id}: roaming off"


@ai_function[str](structured_output=False, tools=[lookup_line])
def support(message: str) -> str:
    """Help the customer: {message}"""


class Seen:
    """A reply callback that gives its set replies in order, ``None`` to pass a call on, and keeps the messages."""

    def __init__(self, *replies: Reply | None) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, object]]] = []

    async def __call__(self, messages, tool_specs, system_prompt) -> Reply | None:
        self.calls.append([dict(message) for message in messages])
        return self.replies.pop(0) if self.replies else None


@pytest.fixture(autouse=True)
def no_lookups() -> None:
    LOOKUPS.clear()


async def run_agent(folder: Path, fn, model, *args: object):
    with jit.run(folder):
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(fn.replace(model=model))
            result = await handle.run(*args)
            return result, await harness.events(handle.id)


async def test_call_without_reply_streams_wrapped_model_unchanged(tmp_path: Path) -> None:
    inner = ScriptedModel([Turn(text="Let me check that for you.")])
    result, _ = await run_agent(tmp_path, support, JITModel(inner, Seen(None)), "my MMS fails")
    assert result.strip() == "Let me check that for you." and inner.remaining_turns == 0


async def test_tool_call_reply_runs_tool_and_agent_continues_on_wrapped_model(tmp_path: Path) -> None:
    inner = ScriptedModel([Turn(text="Roaming was off on L1002.")])
    answer = Seen(Reply(tool_calls=(("lookup_line", {"line_id": "L1002"}),)))
    result, events = await run_agent(tmp_path, support, JITModel(inner, answer), "my MMS fails")
    assert LOOKUPS == ["L1002"], "the agent ran the tool call the reply made"
    assert result.strip() == "Roaming was off on L1002." and inner.remaining_turns == 0
    # The second model call saw the reply's tool call and its result, under the reply's own id.
    tool_uses = [block["toolUse"] for block in answer.calls[1][-2]["content"] if "toolUse" in block]
    results = [block["toolResult"] for block in answer.calls[1][-1]["content"] if "toolResult" in block]
    assert [use["toolUseId"].startswith(REPLY_ID_PREFIX) for use in tool_uses] == [True]
    assert [item["toolUseId"] for item in results] == [tool_uses[0]["toolUseId"]]
    # The thread's events rebuild the same conversation, with no tool call left without its result.
    messages = reconstruct_messages(events)
    used = {block["toolUse"]["toolUseId"] for message in messages for block in message["content"] if "toolUse" in block}
    answered = {
        block["toolResult"]["toolUseId"]
        for message in messages
        for block in message["content"]
        if "toolResult" in block
    }
    assert used == answered == {tool_uses[0]["toolUseId"]}


async def test_message_reply_ends_turn_without_calling_wrapped_model(tmp_path: Path) -> None:
    inner = ScriptedModel([])
    result, events = await run_agent(
        tmp_path, support, JITModel(inner, Seen(Reply(text="Please restart your phone."))), "MMS fails"
    )
    assert result.strip() == "Please restart your phone." and inner.remaining_turns == 0
    kinds = {event.kind for event in events}
    assert EventKind.MESSAGE_ASSISTANT_COMPLETE in kinds, "the thread records the reply as the assistant's message"


async def test_replies_and_wrapped_model_calls_mix_within_one_run(tmp_path: Path) -> None:
    inner = ScriptedModel([Turn(tool_calls=(("lookup_line", {"line_id": "L1003"}),)), Turn(text="Both lines checked.")])
    answer = Seen(Reply(tool_calls=(("lookup_line", {"line_id": "L1002"}),)), None, None)
    result, _ = await run_agent(tmp_path, support, JITModel(inner, answer), "check my lines")
    assert LOOKUPS == ["L1002", "L1003"] and result.strip() == "Both lines checked."
    assert len(answer.calls) == 3 and inner.remaining_turns == 0


async def test_failing_callback_leaves_call_to_wrapped_model(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    async def broken(messages, tool_specs, system_prompt) -> Reply | None:
        raise RuntimeError("decision server down")

    inner = ScriptedModel([Turn(text="I can help with that.")])
    with caplog.at_level(logging.WARNING):
        result, _ = await run_agent(tmp_path, support, JITModel(inner, broken), "MMS fails")
    assert result.strip() == "I can help with that."
    assert "no reply could be sent, so the wrapped model answers (RuntimeError: decision server down)" in caplog.text


async def test_run_cancelled_while_wrapped_model_streams_leaves_no_tool_call_without_result(tmp_path: Path) -> None:
    inner = ScriptedModel(
        [Turn(text_chunks=("checking...", AwaitBarrier("mid")), tool_calls=(("lookup_line", {"line_id": "L1"}),))]
    )
    with jit.run(tmp_path):
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(support.replace(model=JITModel(inner, Seen(None))))
            pending = handle.run("MMS fails")
            await harness.wait_for(handle.id, EventKind.MESSAGE_ASSISTANT_TOKEN)
            await handle.cancel()
            harness.release("mid")
            with pytest.raises(asyncio.CancelledError):
                await pending
            messages = reconstruct_messages(await harness.events(handle.id))
    used = {block["toolUse"]["toolUseId"] for message in messages for block in message["content"] if "toolUse" in block}
    answered = {
        block["toolResult"]["toolUseId"]
        for message in messages
        for block in message["content"]
        if "toolResult" in block
    }
    assert used <= answered and LOOKUPS == []


async def test_reply_whose_tool_input_json_cannot_encode_leaves_call_to_wrapped_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inner = ScriptedModel([Turn(text="Let me look into it.")])
    reply = Reply(tool_calls=(("lookup_line", {"line_id": "L1002", "since": datetime.date(2026, 12, 1)}),))
    with caplog.at_level(logging.WARNING):
        result, _ = await run_agent(tmp_path, support, JITModel(inner, Seen(reply)), "MMS fails")
    assert result.strip() == "Let me look into it." and LOOKUPS == []
    assert "no reply could be sent, so the wrapped model answers (TypeError: Object of type date" in caplog.text


async def test_structured_output_of_wrapped_model_passes_through(tmp_path: Path) -> None:
    class Diagnosis(BaseModel):
        cause: str = Field(description="what stops MMS")

    @ai_function[Diagnosis]
    def diagnose(message: str):
        """Find the cause: {message}"""

    inner = ScriptedModel([Turn(tool_calls=(("Diagnosis", {"cause": "roaming off"}),))])
    result, _ = await run_agent(tmp_path, diagnose, JITModel(inner, Seen(None)), "MMS fails abroad")
    assert result == Diagnosis(cause="roaming off")


async def test_reply_can_give_structured_output_tool_call(tmp_path: Path) -> None:
    class Diagnosis(BaseModel):
        cause: str

    @ai_function[Diagnosis]
    def diagnose(message: str):
        """Find the cause: {message}"""

    reply = Reply(tool_calls=(("Diagnosis", {"cause": "APN not set"}),))
    result, _ = await run_agent(tmp_path, diagnose, JITModel(ScriptedModel([]), Seen(reply)), "MMS fails")
    assert result == Diagnosis(cause="APN not set")


def test_reply_without_text_or_tool_calls_is_refused() -> None:
    with pytest.raises(ValueError, match="a reply needs text, tool calls, or both"):
        Reply()


def test_reply_events_stop_for_tool_use_only_with_tool_calls() -> None:
    [stop] = [event for event in reply_events(Reply(text="hi")) if "messageStop" in event]
    assert stop["messageStop"]["stopReason"] == "end_turn"
    events = reply_events(Reply(tool_calls=(("a", {}), ("b", {}))))
    ids = [
        event["contentBlockStart"]["start"]["toolUse"]["toolUseId"] for event in events if "contentBlockStart" in event
    ]
    assert len(set(ids)) == 2, "each tool call has an id of its own"
    assert [event["messageStop"]["stopReason"] for event in events if "messageStop" in event] == ["tool_use"]
