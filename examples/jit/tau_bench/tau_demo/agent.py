"""The support agent on ai-functions, its tools, and one tau-bench episode as one JIT run.

``run_episode`` starts a tau-bench telecom episode, whose customer is tau-bench's user simulator, and
runs the agent on the customer's first message inside ``jit.run``, so that JIT records the run, its
gates decide the agent's model calls, and the episode's reward is the run's. The agent's model is
``JITModel(TextAsMessage(model))``, in which ``TextAsMessage`` sends the agent's plain-text answers
to the customer while the episode goes on, as tau-bench's own agent does, and ``JITModel``, outside
it, lets the gates label each step as the message it becomes.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from strands.models import Model
from strands.tools.tools import PythonAgentTool
from strands.types.tools import AgentTool, ToolResult, ToolUse
from tau2.domains.telecom.environment import get_environment

from ai_functions import ai_function
from ai_functions.experimental import jit
from ai_functions.experimental.jit import JITModel

from . import episode as episodes
from .episode import Episode

_log = logging.getLogger(__name__)

AGENT_MODEL = "us.anthropic.claude-opus-4-8"
"""The support agent's model on Bedrock, which ``run_batches.py --agent-model`` changes."""

USER_MODEL = "bedrock/us.anthropic.claude-opus-4-6-v1"
"""tau-bench's user simulator's model, as litellm names it, which ``run_batches.py --user-model`` changes."""

MESSAGE_TOOL = "send_message_to_user"
"""The tool the agent talks to the customer through, whose result is the customer's reply."""

TOOL_PREFIX = "tool: "
"""The prefix of a telecom tool's result in the episode's observation, which the agent gets without it, so that a
result that is JSON reads as JSON, as the gate's options that expand need."""

RESULTS_FILE = "results.jsonl"
"""The file beside the JIT folder that holds each episode's tau-bench outcome, one line an episode."""

_EPISODE: ContextVar[Episode | None] = ContextVar("tau_episode", default=None)
"""The episode of the run in progress, which the agent's tools act on."""


def current_episode() -> Episode:
    """Return the episode of the run in progress.

    Returns:
        The episode ``run_episode`` started.

    Raises:
        RuntimeError: No episode runs here.
    """
    found = _EPISODE.get()
    if found is None:
        raise RuntimeError("no tau-bench episode runs here; run the agent through run_episode")
    return found


def _result(tool_use: ToolUse, text: str) -> ToolResult:
    """Return a tool's result as Strands takes it."""
    return {"toolUseId": tool_use["toolUseId"], "status": "success", "content": [{"text": text}]}


def episode_tools() -> list[AgentTool]:
    """Return the agent's tools: ``send_message_to_user``, the telecom agent's own tools, and ``done``.

    Returns:
        The tools, each acting on the run's episode.
    """

    async def say(tool_use: ToolUse, **_: Any) -> ToolResult:
        return _result(tool_use, await current_episode().say(str(tool_use["input"]["message"])))

    async def done(tool_use: ToolUse, **_: Any) -> ToolResult:
        return _result(tool_use, await current_episode().call("done", {}))

    message = {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}
    nothing = {"type": "object", "properties": {}}
    tools: list[AgentTool] = [
        PythonAgentTool(
            MESSAGE_TOOL,
            {
                "name": MESSAGE_TOOL,
                "description": "Send the customer a message, and get their reply.",
                "inputSchema": {"json": message},
            },
            say,
        ),
        PythonAgentTool(
            "done",
            {
                "name": "done",
                "description": "Call this when you are done with the task.",
                "inputSchema": {"json": nothing},
            },
            done,
        ),
    ]
    for found in get_environment().get_tools():
        schema = found.openai_schema["function"]
        name = str(schema["name"])

        async def call(tool_use: ToolUse, tool: str = name, **_: Any) -> ToolResult:
            result = await current_episode().call(tool, dict(tool_use["input"]))
            return _result(tool_use, result.removeprefix(TOOL_PREFIX))

        spec = {
            "name": name,
            "description": str(schema.get("description", "")),
            "inputSchema": {"json": schema.get("parameters", nothing)},
        }
        tools.append(PythonAgentTool(name, spec, call))  # pyright: ignore[reportArgumentType]
    return tools


class TextAsMessage(Model):
    """A model whose plain-text reply becomes a call of the agent's message tool while ``active()`` says so.

    tau-bench's customer reads only what the message tool sends, so an answer in plain text in the middle
    of an episode would end the agent's run with the customer unanswered. A reply with a tool call, an
    empty one, one at a call that doesn't offer the tool, or one once ``active()`` is false, such as the
    agent's final answer after ``done``, is left as it is.

    Args:
        inner: The model whose replies it changes.
        tool: The message tool's name, whose one argument is ``message``.
        active: Whether plain text is sent through the tool now.
    """

    def __init__(self, inner: Model, tool: str = MESSAGE_TOOL, active: Callable[[], bool] = lambda: True) -> None:
        super().__init__()
        self.inner = inner
        self.tool = tool
        self.active = active

    def update_config(self, **model_config: Any) -> None:
        """Pass the config on to the inner model."""
        self.inner.update_config(**model_config)

    def get_config(self) -> Any:
        """Return the inner model's config."""
        return self.inner.get_config()

    async def stream(
        self, messages: Any, tool_specs: Sequence[Any] | None = None, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """Stream the inner model's reply, or its plain text as a call of the message tool.

        Args:
            messages: The call's messages.
            tool_specs: The tools the call offers.
            system_prompt: The call's system prompt.
            kwargs: The rest of the call's arguments.

        Yields:
            The reply's stream events.
        """
        events = [event async for event in self.inner.stream(messages, tool_specs, system_prompt, **kwargs)]
        text = "".join(
            str(event["contentBlockDelta"]["delta"].get("text", "")) for event in events if "contentBlockDelta" in event
        )
        calls = any("toolUse" in event.get("contentBlockStart", {}).get("start", {}) for event in events)
        offered = self.tool in [_spec_name(spec) for spec in tool_specs or ()]
        if calls or not text.strip() or not offered or not self.active():
            for event in events:
                yield event
            return
        use = {"toolUse": {"toolUseId": f"text-{uuid.uuid4().hex[:12]}", "name": self.tool}}
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": use}}
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"message": text.strip()})}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}
        # The reply's usage, so that the call's tokens are the model's.
        for event in events:
            if "metadata" in event:
                yield event

    def structured_output(self, output_model: Any, prompt: Any, system_prompt: str | None = None, **kwargs: Any) -> Any:
        """Pass structured output on to the inner model."""
        return self.inner.structured_output(output_model, prompt, system_prompt, **kwargs)


def _spec_name(spec: Any) -> str:
    """Return a tool spec's name."""
    return str(spec.get("name") if isinstance(spec, Mapping) else getattr(spec, "name", ""))


@ai_function[str](structured_output=False, max_attempts=0)
def support(message: str) -> str:
    """{message}"""


@dataclass(frozen=True)
class EpisodeResult:
    """How one episode ended, as ``run_episode`` writes it to ``results.jsonl``.

    Args:
        run: The JIT run's id.
        task: The tau-bench task's id.
        evaluation: Whether the run was an evaluation run.
        status: ``ok``, or the error that ended the agent's run.
        reward: tau-bench's reward, or ``None`` when it couldn't score the episode.
        reward_error: Why it couldn't, or ``None``.
        termination: Why tau-bench says the episode ended, or ``None``.
        stopped_early: Whether the agent's run ended before the episode did, so that it was stopped.
        failed_checks: The tau-bench checks the episode failed, by their functions' names.
    """

    run: str
    task: str
    evaluation: bool
    status: str
    reward: float | None
    reward_error: str | None
    termination: str | None
    stopped_early: bool
    failed_checks: tuple[str, ...]


def session_of(task_id: str) -> str:
    """Return a new session id for an episode of a task, such as ``mms-issue-...-persona-easy-1a2b3c4d``.

    Args:
        task_id: The task's id.

    Returns:
        The session id, one per episode, since each episode is one customer's conversation.
    """
    text = task_id.lower()
    text = re.sub(r"\[persona:(\w+)\]", r"|persona-\1", text)
    text = re.sub(r"^\[(\w+)\]", r"\1|", text)
    return f"{text.replace('_', '-').replace('|', '-')}-{uuid.uuid4().hex[:8]}"


async def run_episode(
    folder: Path,
    task_id: str,
    model: Model,
    prompt: str,
    evaluation: bool = False,
    user_model: str = USER_MODEL,
    user_args: Mapping[str, object] | None = None,
    max_steps: int = 200,
) -> EpisodeResult:
    """Run one episode of a task as one JIT run, and append how it ended to ``results.jsonl``.

    Args:
        folder: The JIT folder.
        task_id: The tau-bench telecom task.
        model: The agent's model, which this wraps in ``TextAsMessage`` and ``JITModel``.
        prompt: The agent's system prompt, tau-bench's agent instructions and the telecom policy.
        evaluation: Whether the run is an evaluation run, which JIT never trains on.
        user_model: The user simulator's model, as litellm names it.
        user_args: The user simulator's litellm arguments, a temperature of 0 by default.
        max_steps: The most steps of the episode, the agent's and the customer's together.

    Returns:
        How the episode ended.

    Raises:
        EpisodeStartError: tau-bench's user simulator gave no first message, so no run was made.
    """
    episode = await Episode.start(task_id, user_model, dict(user_args or {"temperature": 0.0}), max_steps)
    token = _EPISODE.set(episode)
    status = "ok"
    try:
        with jit.run(folder, task=task_id, session=session_of(task_id), evaluation=evaluation) as current:
            inner = TextAsMessage(model, active=lambda: not episode.ended)
            agent = support.replace(model=JITModel(inner), system_prompt=prompt, tools=episode_tools())
            try:
                await agent(episode.first_message)
            except Exception as error:  # noqa: BLE001 -- an agent that fails has its episode scored as it stands
                status = f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"[:200]
            finally:
                stopped_early = not episode.ended
                # An agent that answers, or fails, before the episode ended is stopped as tau-bench stops an
                # agent, so that its thread ends and the episode is scored as it stands.
                limit = episodes.STOP_TIMEOUT_SECONDS
                if not await episode.stop(limit):
                    _log.warning("the episode of %s didn't end within %s seconds, so it is unscored", task_id, limit)
            if episode.reward is not None:
                current.reward(episode.reward)
    finally:
        _EPISODE.reset(token)
    found = EpisodeResult(
        run=current.id,
        task=task_id,
        evaluation=evaluation,
        status=status,
        reward=episode.reward,
        reward_error=episode.reward_error,
        termination=episode.termination(),
        stopped_early=stopped_early,
        failed_checks=tuple(failed_checks(episode.reward_info)),
    )
    with (folder.parent / RESULTS_FILE).open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(found)) + "\n")
    return found


def failed_checks(reward_info: str) -> list[str]:
    """Return the tau-bench checks an episode failed, by their functions' names, from its reward's details.

    Args:
        reward_info: tau-bench's reward details, as JSON, or an empty text.

    Returns:
        The failed checks.
    """
    info = json.loads(reward_info) if reward_info else None
    if not isinstance(info, dict):
        return []
    failed: list[str] = []
    for check in info.get("env_assertions") or []:
        if isinstance(check, dict) and not check.get("met"):
            assertion = check.get("env_assertion") or {}
            failed.append(str(assertion.get("func_name", assertion)) if isinstance(assertion, dict) else str(assertion))
    for check in info.get("action_checks") or []:
        if isinstance(check, dict) and not check.get("action_match"):
            action = check.get("action") or {}
            failed.append(f"action {action.get('name', action)}" if isinstance(action, dict) else f"action {action}")
    return failed
