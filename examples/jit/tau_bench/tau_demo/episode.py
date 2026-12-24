"""One tau-bench telecom episode, stepped by the agent's tools, from any of telecom's tasks."""

from __future__ import annotations

import asyncio
import functools
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from tau2.data_model.message import AssistantMessage, ToolCall
from tau2.data_model.tasks import Task
from tau2.domains.telecom.environment import get_tasks
from tau2.gym.gym_agent import AgentGymEnv

STOP_TIMEOUT_SECONDS = 60.0
"""How long ending an unfinished episode may take before it is given up, so that a stuck episode can't hold a run."""

START_TRIES = 3
"""How many times an episode is started before it fails, since tau-bench's start ends with no first message
when the user simulator's first call fails, such as when it is throttled."""

START_WAIT_SECONDS = 5.0
"""How long the first retry of a start waits, and each later retry that many seconds more."""


class EpisodeStartError(RuntimeError):
    """tau-bench's user simulator gave no first message, in every one of ``START_TRIES`` starts."""


ENDED = "(The conversation has ended. Make no more calls, and answer with a one-line summary.)"
"""What a tool's result adds once the episode has ended, so that the agent stops."""


@functools.cache
def telecom_tasks() -> dict[str, Task]:
    """Return every telecom task, by its id, of the full set, not only the 114 of tau-bench's base split."""
    return {task.id: task for task in get_tasks("full")}


class TelecomGymEnv(AgentGymEnv):
    """tau-bench's gym environment for telecom, which finds a task among all of them and takes built messages."""

    def _get_task(self) -> Task:
        try:
            return telecom_tasks()[self.task_id]
        except KeyError as error:
            raise ValueError(f"no telecom task {self.task_id!r}") from error

    def send(self, message: AssistantMessage) -> tuple[str, float | None, bool, dict[str, object]]:
        """Give the agent's message to the episode, and return what follows, as ``step`` does for an action's text.

        A message is built rather than parsed from text, so that a message to the customer that looks
        like a call, such as ``run_speed_test()``, stays a message. The reward is ``None`` when tau-bench
        can't score the ended episode, with the error in ``info["reward_error"]``.
        """
        with self._lock:
            if self._simulation_done.is_set():
                return "", *self._scored(self._get_info())
            self._agent.set_action(message)
            while not self._simulation_done.is_set() and not self._agent.is_agent_turn:
                self._simulation_done.wait(timeout=0.01)
            terminated = self._simulation_done.is_set()
            observation = self._format_observation(self._agent.observation)
            info = self._get_info()
            if not terminated:
                return observation, 0.0, False, info
            return observation, *self._scored(info)

    def _scored(self, info: dict[str, object]) -> tuple[float | None, bool, dict[str, object]]:
        """Score the ended episode, as tau-bench does by replaying it, or leave it unscored if the replay fails."""
        try:
            reward, reward_info = self._get_reward()
        except Exception as error:  # noqa: BLE001 -- an unscored episode, rather than a failed step of the agent
            info["reward_error"] = f"{type(error).__name__}: {error}"
            return None, True, info
        info["reward_info"] = reward_info
        return reward, True, info


@dataclass
class Episode:
    """A running episode: its environment, the customer's first message, and, once it ended, its reward."""

    task_id: str
    env: TelecomGymEnv
    first_message: str
    ended: bool = False
    reward: float | None = None
    reward_info: str = ""
    reward_error: str | None = None
    simulation: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    async def start(cls, task_id: str, user_model: str, user_args: dict[str, object], max_steps: int) -> Episode:
        """Start the episode of a task, whose customer is tau-bench's user simulator on ``user_model``.

        A start whose first message is blank is tried again, up to ``START_TRIES`` times, since the agent
        could do nothing with it and the model would refuse an empty message.

        Raises:
            EpisodeStartError: Every start's first message was blank.

        """
        env = TelecomGymEnv("telecom", task_id, max_steps=max_steps, user_llm=user_model, user_llm_args=user_args)
        for start in range(1, START_TRIES + 1):
            observation, _ = await asyncio.to_thread(env.reset)
            if observation.strip():
                return cls(task_id, env, observation)
            if start < START_TRIES:
                await asyncio.sleep(START_WAIT_SECONDS * start)
        raise EpisodeStartError(
            f"tau-bench's user simulator gave no first message for {task_id} in {START_TRIES} starts"
        )

    async def say(self, text: str) -> str:
        """Send the customer a message, and return their reply."""
        return await self._send(lambda: AssistantMessage(role="assistant", content=text))

    async def call(self, name: str, arguments: dict[str, object]) -> str:
        """Call one of the agent's tools, and return its result."""
        return await self._send(
            lambda: AssistantMessage(role="assistant", tool_calls=[ToolCall(name=name, arguments=arguments)])
        )

    async def _send(self, build: Callable[[], AssistantMessage]) -> str:
        if self.ended:
            return ENDED
        observation, reward, terminated, info = await asyncio.to_thread(self._locked_send, build)
        if terminated:
            self.ended = True
            self.reward = reward
            self.reward_info = str(info.get("reward_info", ""))
            error = info.get("reward_error")
            self.reward_error = None if error is None else str(error)
            self.simulation = str(info.get("simulation_run", ""))
            return f"{observation}\n{ENDED}".strip()
        return observation

    def _locked_send(self, build: Callable[[], AssistantMessage]) -> tuple[str, float | None, bool, dict[str, object]]:
        # One step at a time, since the agent may call several tools at once, and each message built only
        # once its turn comes: tau-bench orders an episode's messages by when they were made, so a message
        # made while another step was still running would be put before that step's result.
        with self.lock:
            return self.env.send(build())

    async def stop(self, timeout: float = STOP_TIMEOUT_SECONDS) -> bool:
        """End an episode that the agent left unfinished, with the agent's stop, so that tau-bench scores it.

        tau-bench's orchestrator runs in a thread that waits for the agent's next step, so an episode
        left unfinished would keep that thread, its environment, and its user simulator. A stop that
        takes longer than ``timeout`` seconds is given up, so that the run can end, though the thread,
        which can't be stopped from outside, stays until the process exits (it is a daemon).

        Returns:
            Whether the episode has ended.

        """
        if not self.ended:
            try:
                await asyncio.wait_for(self.call("done", {}), timeout)
            except TimeoutError:
                return False
        return self.ended

    def termination(self) -> str | None:
        """Return why the episode ended, as tau-bench records it, or ``None`` before it ended."""
        if not self.simulation:
            return None
        found = json.loads(self.simulation).get("termination_reason")
        return None if found is None else str(found)
