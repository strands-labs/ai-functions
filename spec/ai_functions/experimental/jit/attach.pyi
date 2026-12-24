"""Attaching JIT to ai-functions from outside it, so that a decision model can answer in place of the LLM.

Two ways in reach the same core, ``decision.calls.decide``, which knows nothing of how it is called:

- ``JITModel`` wraps an agent's model, for gates, which decide at an agent's model calls. At each
  model call, the run's gates of its agent decide whether a reply, a fixed message or a fixed tool
  call, answers the call as the model's own, or whether it passes the call on to the model it wraps,
  whose step they label. Either way, it records the call in the run's record.
- ``function`` wraps an AI function with a closed output type. It renders the call's prompt, asks the
  decision model through ``decide``, and runs the AI function only when ``decide`` leaves the call to
  the LLM, recording the LLM's answer, and what it cost, as the call's label.

Both work within a run (``runs.run``), which gives the settings with which the calls are answered,
and receives their records. Outside a run, each passes every call on unchanged, records nothing, and
logs one warning that says why. Neither changes ai-functions.
"""

from .decision.calls import Answer as Answer, Hold as Hold, decide as decide, record_label as record_label
from .decision.data import DECISION_MODEL_ROW as DECISION_MODEL_ROW, LLM_ROW as LLM_ROW
from .decision.labels import BLOCKED as BLOCKED
from .decision.questions import DecisionQuestion as DecisionQuestion
from .decision.settings import (
    check_decision_point as check_decision_point,
    decision_question as decision_question,
    register_decision_point as register_decision_point,
)
from .gates.file import DEFAULT_AGENT as DEFAULT_AGENT, GateOption as GateOption
from .gates.runtime import AgentGates as AgentGates, Decision as Decision, HELD_FIELD as HELD_FIELD, SHADOW as SHADOW
from .runs import Run as Run, current_run as current_run
from ai_functions.ai_thread import AIFunction as AIFunction
from ai_functions.ai_thread.postcondition import PostConditionError as PostConditionError
from ai_functions.types import EventKind as EventKind, TokenUsageEvent as TokenUsageEvent
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from os import PathLike
from pydantic import BaseModel as BaseModel
from strands.decisions import DecisionModel as DecisionModel
from strands.models.model import Model
from strands.types.content import Messages, SystemContentBlock as SystemContentBlock
from strands.types.streaming import StreamEvent as StreamEvent
from strands.types.tools import ToolChoice as ToolChoice, ToolSpec
from typing import Any, override

NO_RUN_WARNING: str
"""What ``JITModel`` logs, once, when it is called outside any run."""
ENDED_RUN_WARNING: str
"""What ``JITModel`` logs, once, when the only run it can find has ended."""
REPLY_ID_PREFIX: str
"""How the tool-use ids of a reply that ``JITModel`` sends start, so that its calls are told apart from the model's."""

@dataclass(frozen=True)
class Reply:
    """A reply sent in place of the model's, as a message, as tool calls, or as both.

    Args:
        text: The message's text, or ``None`` for a reply of tool calls alone.
        tool_calls: Each tool call, as its tool's name and its input.
    """

    text: str | None = ...
    tool_calls: tuple[tuple[str, Mapping[str, object]], ...] = field(default_factory=tuple)
    def __post_init__(self) -> None:
        """Refuse a reply with neither text nor tool calls, which the agent could do nothing with.

        Raises:
            ValueError: The reply has neither.
        """

Answerer = Callable[[Messages, list[ToolSpec] | None, str | None], Awaitable[Reply | None]]
"""A callback that gets a model call's messages, tool specs, and system prompt, and returns the reply to
send in place of the model's, or ``None`` to pass the call to the wrapped model."""

class JITModel(Model):
    """A model that may answer a model call itself, with a reply its callback gives, and otherwise passes it on.

    Each call within a run goes to the run's gates of the model's ``agent`` first (see
    ``gates.runtime``). A confident pick of an option is streamed back as the model's own reply, with
    the same events a model sends, and otherwise the call goes to ``inner`` unchanged, its arguments
    and its stream included, and the gates label the step it takes. A model given ``answer``, a
    low-level hook for tests and custom callers, asks it instead, and the run's gates aren't used for
    that model, though its calls are still recorded. A callback or a gate that raises, or a reply that
    can't be sent, such as one whose tool input JSON can't encode, never fails the agent's call, which
    then goes to ``inner``, and the error is logged.

    Each call within a run is recorded in the run's record, as the LLM's or, for a reply, as the
    decision model's. The run is the one the model is bound to (``Run.attach``) while that run is
    open, and otherwise the one its agent's task runs in. A call outside any open run passes on
    without gates or ``answer``, records nothing, and logs ``NO_RUN_WARNING`` or
    ``ENDED_RUN_WARNING`` once.

    Args:
        inner: The model the calls go to when no reply is given.
        answer: A callback that decides each call in place of the run's gates, or ``None`` for the
            run's gates.
        agent: The agent's name, which its gates name as their ``agent``, ``main`` by default. Each
            agent of a run, a sub-agent included, needs a name of its own, so that its gates, fires,
            and open turn are its own.
    """

    inner: Model
    agent: str
    bound_run: Run | None
    def __init__(self, inner: Model, answer: Answerer | None = None, *, agent: str = ...) -> None: ...
    @override
    def update_config(self, **model_config: Any) -> None:
        """Update the wrapped model's config.

        Args:
            model_config: The settings, as the wrapped model takes them.
        """
    @override
    def get_config(self) -> Any:
        """Return the wrapped model's config.

        Returns:
            The config, as the wrapped model gives it.
        """
    @override
    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamEvent]:
        """Stream the reply that ``answer`` gives, or the wrapped model's stream when it gives none.

        Args:
            messages: The conversation so far.
            tool_specs: The tools the agent offers.
            system_prompt: The agent's system prompt.
            tool_choice: How the model must use the tools, passed to the wrapped model.
            system_prompt_content: The system prompt's content blocks, passed to the wrapped model.
            invocation_state: The agent's invocation state, passed to the wrapped model.
            kwargs: Any other argument of the wrapped model's ``stream``.

        Yields:
            The events of one model reply.
        """
    @override
    def structured_output(
        self, output_model: type[BaseModel], prompt: Messages, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncGenerator[dict[str, BaseModel | Any]]:
        """Pass a structured-output call to the wrapped model, which no reply answers.

        Args:
            output_model: The output's type.
            prompt: The conversation so far.
            system_prompt: The agent's system prompt.
            kwargs: Any other argument of the wrapped model's ``structured_output``.

        Returns:
            The wrapped model's events.
        """

def option_reply(option: GateOption) -> Reply:
    """Return the reply that a gate's option sends, its message or its tool call.

    Args:
        option: The option, which has a reply or a tool call.

    Returns:
        The reply.

    Raises:
        ValueError: The option has neither, so it can't answer a call.
    """

def reply_events(reply: Reply) -> list[StreamEvent]:
    """Return the events of a model reply that sends ``reply``, as a Bedrock model streams them.

    The message comes first, then each tool call, each with a tool-use id of its own that starts with
    ``REPLY_ID_PREFIX``. The reply stops for tool use when it has tool calls, and ends its turn when it
    has none. Its usage is all zeros, since no model was called.

    Args:
        reply: The reply to send.

    Returns:
        The events, in order.
    """

class JITFunction[**P, T]:
    """An AI function with a decision model in front of its LLM, as ``function`` returns it.

    Each call within a run renders the function's prompt from its arguments, as the call's state, and
    asks ``decide`` about it, with the function's question and the run's settings. A confident answer
    that passes the function's post-conditions is the call's result, and the function doesn't run.
    Otherwise, the function runs as it would without JIT, and its result is recorded as the call's
    label, with the tokens the function's own LLM used. A call outside any open run just runs the
    function, and logs once that its calls aren't recorded.

    Args:
        fn: The AI function.
        decision_model: Its decision model, or ``None`` for the live version its serving file names in
            each run, when one was trained on its question.
        decision_point: The decision point's name, which names its data folder.
        question: The question the decision model is asked.
    """

    fn: AIFunction[P, T]
    decision_model: DecisionModel | None
    decision_point: str
    question: DecisionQuestion
    def __init__(
        self,
        fn: AIFunction[P, T],
        decision_model: DecisionModel | None,
        decision_point: str,
        question: DecisionQuestion,
    ) -> None: ...
    async def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        """Answer one call with the decision model, or run the function and record its answer as the label.

        Args:
            args: The function's positional arguments.
            kwargs: The function's keyword arguments.

        Returns:
            The decision model's answer, or the function's result.
        """

def function[**P, T](
    fn: AIFunction[P, T],
    decision_model: DecisionModel | None = None,
    *,
    decision_point: str | None = None,
    question: str | PathLike[str] | None = None,
) -> JITFunction[P, T]:
    """Return ``fn`` with a decision model in front of its LLM, which answers the calls it is confident about.

    The question's fingerprint covers ``fn``'s docstring, as ``inspect.getdoc`` cleans it, so that an
    edited prompt starts a new data file, and reindenting one doesn't. ``JITFunction`` says how each
    call is answered and recorded.

    Args:
        fn: An AI function whose output type is a closed question, such as a ``Literal``, an ``Enum``,
            or ``bool``.
        decision_model: The decision model, or ``None`` for the live version that the decision point's
            serving file names in each run, as the runner serves it, which answers only the question it
            was trained on, so that every call goes to the LLM and is recorded before one is live.
        decision_point: The decision point's name, which names its data folder, or ``None`` for
            ``fn``'s own name.
        question: The question the decision model is asked, in place of the generic one, as its text
            or the path of a stored question file, or ``None`` for the generic question.

    Returns:
        The function, which takes ``fn``'s arguments and returns its result type.

    Raises:
        TypeError: ``fn``'s output type isn't a closed question, ``fn`` sets ``result_tool``, or
            ``question`` is neither text nor a path.
        ValueError: ``decision_point`` isn't a safe folder name, ``question`` is empty text, or a
            stored question file can't be read or doesn't fit ``fn``'s output type.
    """
