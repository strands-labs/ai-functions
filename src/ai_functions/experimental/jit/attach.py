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

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import time
import typing
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from os import PathLike
from typing import Any, cast, override

from pydantic import BaseModel
from strands.decisions import DecisionModel
from strands.models.model import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

from ai_functions.ai_thread import AIFunction
from ai_functions.ai_thread.postcondition import PostConditionError
from ai_functions.types import EventKind, TokenUsageEvent

from .decision.calls import Answer, Hold, decide, record_label
from .decision.data import DECISION_MODEL_ROW, LLM_ROW
from .decision.labels import BLOCKED
from .decision.questions import DecisionQuestion
from .decision.settings import check_decision_point, decision_question, register_decision_point
from .gates.file import DEFAULT_AGENT, GateOption
from .gates.runtime import HELD_FIELD, SHADOW, AgentGates, Decision
from .runs import Run, current_run

_log = logging.getLogger(__name__)

NO_RUN_WARNING = "this model is called outside jit.run, so its calls aren't recorded"
"""What ``JITModel`` logs, once, when it is called outside any run."""

ENDED_RUN_WARNING = (
    "this agent was spawned in an earlier run, so its calls aren't recorded; "
    "spawn it inside jit.run or use run.attach(model)"
)
"""What ``JITModel`` logs, once, when the only run it can find has ended."""

REPLY_ID_PREFIX = "jit-"
"""How the tool-use ids of a reply that ``JITModel`` sends start, so that its calls are told apart from the model's."""


@dataclass(frozen=True)
class Reply:
    """A reply sent in place of the model's, as a message, as tool calls, or as both.

    Args:
        text: The message's text, or ``None`` for a reply of tool calls alone.
        tool_calls: Each tool call, as its tool's name and its input.
    """

    text: str | None = None
    tool_calls: tuple[tuple[str, Mapping[str, object]], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Refuse a reply with neither text nor tool calls, which the agent could do nothing with.

        Raises:
            ValueError: The reply has neither.
        """
        if not self.text and not self.tool_calls:
            raise ValueError("a reply needs text, tool calls, or both")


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

    def __init__(self, inner: Model, answer: Answerer | None = None, *, agent: str = DEFAULT_AGENT) -> None:
        super().__init__()
        self.inner: Model = inner
        self.agent: str = agent
        self.bound_run: Run | None = None
        self._answer: Answerer | None = answer
        self._warned: set[str] = set()

    @override
    def update_config(self, **model_config: Any) -> None:  # pyright: ignore[reportExplicitAny, reportAny]
        """Update the wrapped model's config.

        Args:
            model_config: The settings, as the wrapped model takes them.
        """
        self.inner.update_config(**model_config)

    @override
    def get_config(self) -> Any:  # pyright: ignore[reportExplicitAny, reportAny]
        """Return the wrapped model's config.

        Returns:
            The config, as the wrapped model gives it.
        """
        return self.inner.get_config()  # pyright: ignore[reportAny]

    @override
    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,  # pyright: ignore[reportExplicitAny]
        **kwargs: Any,  # pyright: ignore[reportExplicitAny, reportAny]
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
        started = time.perf_counter()
        current = self._run()
        # The call's place is reserved as it starts, so that a gate's row names it (see Run.place_call).
        placed = None if current is None else current.place_call(messages, system_prompt, tool_specs)
        call = None if placed is None else (int(str(placed["conversation"])), int(str(placed["call"])))
        events: list[StreamEvent] | None = None
        gates: AgentGates | None = None
        decision: Decision | None = None
        seen: list[StreamEvent] = []
        failed: str | None = None
        # The decision is inside the try, so that a call reserved above gets its line however it ends, a
        # cancellation while a gate waits on its decision model included.
        try:
            if current is not None and self._answer is not None:
                try:
                    reply = await self._answer(messages, tool_specs, system_prompt)
                    # The reply's events are built before any is sent, so a reply that can't be sent is never half sent.
                    events = None if reply is None else reply_events(reply)
                except Exception as error:  # noqa: BLE001 -- a reply that fails leaves the call to the model
                    _log.warning(
                        "no reply could be sent, so the wrapped model answers (%s: %s)", type(error).__name__, error
                    )
            elif current is not None:
                try:
                    gates = current.agent_gates(self.agent, self)
                    if gates is not None:
                        decision = await gates.before(messages, cast("list[dict[str, Any]]", tool_specs or []), call)
                        if decision.option is not None:
                            events = reply_events(option_reply(decision.option))
                except Exception as error:  # noqa: BLE001 -- a gate that fails leaves the call to the model
                    _log.warning(
                        "the gates could not decide the call, so the wrapped model answers (%s: %s)",
                        type(error).__name__,
                        error,
                    )
                    decision, events = None, None
            if events is None:
                inner_stream = self.inner.stream(
                    messages,
                    tool_specs,
                    system_prompt,
                    tool_choice=tool_choice,
                    system_prompt_content=system_prompt_content,
                    invocation_state=invocation_state,
                    **kwargs,  # pyright: ignore[reportAny]
                )
                async for event in inner_stream:
                    seen.append(event)
                    yield event
                if gates is not None and decision is not None:
                    await self._label(gates, decision, seen, started)
            else:
                for event in events:
                    seen.append(event)
                    yield event
        except (asyncio.CancelledError, GeneratorExit):
            failed = "cancelled"
            if gates is not None:
                gates.failed()
            raise
        except BaseException as error:
            failed = f"{type(error).__name__}: {error}"
            if gates is not None:
                gates.failed()
            raise
        finally:
            if current is not None:
                current.record_model_call(
                    messages,
                    system_prompt,
                    tool_specs,
                    seen,
                    LLM_ROW if events is None else DECISION_MODEL_ROW,
                    round((time.perf_counter() - started) * 1000),
                    failed,
                    self.agent,
                    placed,
                )

    async def _label(self, gates: AgentGates, decision: Decision, events: list[StreamEvent], started: float) -> None:
        """Label the LLM's step at a call the gates decided, and never let a failed label fail the call."""
        try:
            await gates.after(decision, events, round((time.perf_counter() - started) * 1000))
        except Exception as error:  # noqa: BLE001 -- a step that can't be labeled gets no label
            _log.warning("the step could not be labeled, so it gets no label (%s: %s)", type(error).__name__, error)

    def _run(self) -> Run | None:
        """Return the open run this model's call records to, or log once why there is none."""
        bound = self.bound_run
        if bound is not None and bound.is_open:
            return bound
        ambient = current_run()
        if ambient is not None and ambient.is_open:
            return ambient
        warning = ENDED_RUN_WARNING if bound is not None or ambient is not None else NO_RUN_WARNING
        if warning not in self._warned:
            self._warned.add(warning)
            _log.warning(warning)
        return None

    @override
    def structured_output(
        self,
        output_model: type[BaseModel],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,  # pyright: ignore[reportExplicitAny, reportAny]
    ) -> AsyncGenerator[dict[str, BaseModel | Any]]:  # pyright: ignore[reportExplicitAny]
        """Pass a structured-output call to the wrapped model, which no reply answers.

        Args:
            output_model: The output's type.
            prompt: The conversation so far.
            system_prompt: The agent's system prompt.
            kwargs: Any other argument of the wrapped model's ``structured_output``.

        Returns:
            The wrapped model's events.
        """
        return self.inner.structured_output(output_model, prompt, system_prompt, **kwargs)


def option_reply(option: GateOption) -> Reply:
    """Return the reply that a gate's option sends, its message or its tool call.

    Args:
        option: The option, which has a reply or a tool call.

    Returns:
        The reply.

    Raises:
        ValueError: The option has neither, so it can't answer a call.
    """
    if option.tool_call is not None:
        return Reply(tool_calls=((option.tool_call.name, dict(option.tool_call.input)),))
    return Reply(text=option.reply)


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
    events: list[StreamEvent] = [{"messageStart": {"role": "assistant"}}]
    if reply.text:
        events.append({"contentBlockStart": {"start": {}}})
        events.append({"contentBlockDelta": {"delta": {"text": reply.text}}})
        events.append({"contentBlockStop": {}})
    for name, tool_input in reply.tool_calls:
        tool_use_id = f"{REPLY_ID_PREFIX}{uuid.uuid4().hex[:12]}"
        events.append({"contentBlockStart": {"start": {"toolUse": {"toolUseId": tool_use_id, "name": name}}}})
        events.append({"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(dict(tool_input))}}}})
        events.append({"contentBlockStop": {}})
    events.append({"messageStop": {"stopReason": "tool_use" if reply.tool_calls else "end_turn"}})
    events.append(
        {"metadata": {"usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}, "metrics": {"latencyMs": 0}}}
    )
    return events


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

    def __init__(
        self,
        fn: AIFunction[P, T],
        decision_model: DecisionModel | None,
        decision_point: str,
        question: DecisionQuestion,
    ) -> None:
        self.fn: AIFunction[P, T] = fn
        self.decision_model: DecisionModel | None = decision_model
        self.decision_point: str = decision_point
        self.question: DecisionQuestion = question
        self._warned: bool = False
        functools.update_wrapper(self, fn.prompt_fn)

    async def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        """Answer one call with the decision model, or run the function and record its answer as the label.

        Args:
            args: The function's positional arguments.
            kwargs: The function's keyword arguments.

        Returns:
            The decision model's answer, or the function's result.
        """
        fn = self.fn
        current = current_run()
        if current is None or not current.is_open:
            if not self._warned:
                self._warned = True
                _log.warning("the AI function %r is called outside jit.run, so its calls aren't recorded", fn.name)
            return await fn(*args, **kwargs)
        state = await fn.render_prompt(*args, **kwargs)
        check = _post_conditions(fn, args, kwargs)
        live = (
            None
            if self.decision_model is not None
            else current.function_version(self.decision_point, self.question.fingerprint)
        )
        decision_model = self.decision_model or (None if live is None else live.decision_model)
        record = current.call_record(
            fn.name, self.decision_point, fields=None if live is None else {"version": live.version}
        )
        answering = None if live is None or live.states is None else live.states.answering
        held: list[str] = []

        def hold(value: object) -> Hold | None:
            name = self.question.label(value)
            if answering is None or answering(name):
                return None
            held.append(SHADOW)
            return Hold(BLOCKED, f"the option {name} is in shadow until its picks agree with the LLM")

        decided = await decide(decision_model, self.question, state, current.settings, record, check, hold)
        if isinstance(decided, Answer):
            return cast("T", decided.value)
        started = time.perf_counter()
        traced = await fn.trace(*args, **kwargs)
        cost = await _function_cost(traced.coordinator, traced.thread_id, started, decided.latency_ms)
        fields = {HELD_FIELD: SHADOW} if held else None
        record_label(self.question, state, traced.value, decided, current.settings, record, cost, fields)
        return traced.value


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
    point = decision_point or fn.name
    check_decision_point(point)
    if question is not None and not isinstance(question, str | PathLike):
        raise TypeError(f"question must be a question's text or a file's path, got {question!r}")
    if isinstance(question, str) and not question.strip():
        raise ValueError("question must not be empty")
    asked = decision_question(
        fn.name, _annotated_output_type(fn), fn.config.result_tool, inspect.getdoc(fn.prompt_fn) or "", question
    )
    register_decision_point(point, (fn.prompt_fn.__module__, fn.prompt_fn.__qualname__))
    return JITFunction(fn, decision_model, point, asked)


def _annotated_output_type(fn: AIFunction[..., object]) -> object:
    """Return ``fn``'s output type with the ``Annotated`` metadata of its return annotation, such as ``Score``.

    The output type that ai-functions finds drops ``Annotated`` metadata, as ``typing.get_type_hints``
    does by default, but a question needs it, since ``Score`` marks a rating there
    (``-> Annotated[Literal[1, 2, 3], Score]``).
    """
    try:
        annotated = typing.get_type_hints(fn.prompt_fn, include_extras=True).get("return")
    except Exception:  # noqa: BLE001 -- annotations may name what can't be found
        return fn.output_type
    if typing.get_origin(annotated) is typing.Annotated and typing.get_args(annotated)[0] == fn.output_type:
        return annotated
    return fn.output_type


def _post_conditions(
    fn: AIFunction[..., object], args: tuple[object, ...], kwargs: Mapping[str, object]
) -> Callable[[object], Awaitable[list[str]]] | None:
    """Return the check of a decision model's answer by ``fn``'s post-conditions, as ``fn`` checks its LLM's.

    Each post-condition gets the answer and those of the call's arguments its signature names. It
    fails when it returns a result that didn't pass, with that result's message, or when it raises,
    with the error's text, except for a ``PostConditionError``, which ends the call.
    """
    conditions = fn.config.post_conditions
    if not conditions:
        return None
    try:
        bound = inspect.signature(fn.prompt_fn).bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
    except TypeError:
        arguments = dict(kwargs)

    async def check(value: object) -> list[str]:
        async def one(condition: Callable[..., object]) -> str | None:
            wanted = inspect.signature(condition).parameters
            try:
                outcome = condition(value, **{name: item for name, item in arguments.items() if name in wanted})
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            except PostConditionError:
                raise
            except Exception as error:  # noqa: BLE001 -- a condition that raises fails
                return str(error)
            if outcome is None or getattr(outcome, "passed", True):
                return None
            return str(getattr(outcome, "message", ""))

        found = await asyncio.gather(*(one(condition) for condition in conditions))
        return [message for message in found if message is not None]

    return check


async def _function_cost(
    coordinator: Any,  # pyright: ignore[reportExplicitAny]
    thread_id: Any,  # pyright: ignore[reportExplicitAny]
    started: float,
    decision_model_latency_ms: int | None,
) -> dict[str, int | None]:
    """Return what a function's call that its LLM answered cost, from its thread's token usage events.

    The tokens are those of the function's own thread, every model call and retry of it, which
    ai-functions emits as ``TOKEN_USAGE`` events whatever the model is. When they can't be read, the
    tokens are ``None``, unknown, rather than guessed.
    """
    usage: dict[str, int | None] = {
        "llm_input_tokens": 0,
        "llm_output_tokens": 0,
        "llm_cache_read_tokens": 0,
        "llm_cache_write_tokens": 0,
    }
    try:
        events = await coordinator.get_events(thread_id, kinds=[EventKind.TOKEN_USAGE])  # pyright: ignore[reportAny]
        for event in cast("list[object]", events):
            if isinstance(event, TokenUsageEvent):
                tokens = event.token_usage
                for name, count in (
                    ("llm_input_tokens", tokens.input_tokens),
                    ("llm_output_tokens", tokens.output_tokens),
                    ("llm_cache_read_tokens", tokens.cache_read_tokens),
                    ("llm_cache_write_tokens", tokens.cache_write_tokens),
                ):
                    usage[name] = (usage[name] or 0) + count
    except Exception as error:  # noqa: BLE001 -- a cost that can't be read is unknown
        _log.warning("the tokens of a call could not be read, so they are recorded as unknown (%s)", error)
        usage = dict.fromkeys(usage)
    return {
        **usage,
        "llm_latency_ms": round((time.perf_counter() - started) * 1000),
        "decision_model_latency_ms": decision_model_latency_ms,
    }
