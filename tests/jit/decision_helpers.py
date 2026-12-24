"""Helpers shared by the decision tests.

They hold the fixtures folder, the settings of the fixture recipe, a writer of stand-in executables, the
first lines of a stand-in in Python, a finder of free ports, a wait for a job's status, a plan for a
first compile, an LLM that gives scripted answers, and ``decision_function``, which sets up an AI
function at a decision point.
"""

import json
import random
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from ai_functions import ai_function
from ai_functions.experimental import jit
from ai_functions.experimental.jit.config import MODEL_THRESHOLD
from ai_functions.experimental.jit.decision.planner import CompilePlan
from ai_functions.testing import ScriptedModel, Turn

FIXTURES = Path(__file__).parent / "fixtures"


def recipe_settings():
    return yaml.safe_load((FIXTURES / "decision_jobs" / "recipe.yaml").read_text())


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)


PYTHON_SHEBANG = f'#!/bin/sh\n"exec" {json.dumps(sys.executable, ensure_ascii=False)} "$0" "$@"'
"""Lines that start a stand-in program in Python, so that it runs with this Python.

A ``#!`` line can't hold a path with a space, such as that of Hatch's environments on macOS, so the shell
runs the second line, and Python reads it as strings that do nothing.
"""


def free_ports(count=30, *, probes=5):
    """A range of ports that are free now, below the ephemeral ports that client connections take.

    Only the first ``probes`` ports of the range are checked.
    """
    while True:
        first = random.randrange(20000, 32000)
        try:
            for port in range(first, first + probes):
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
        except OSError:
            continue
        return first, first + count


def wait_for(trainer, job, *statuses, timeout=40.0, poll_interval=0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = trainer.status(job)
        if status in statuses:
            return status
        time.sleep(poll_interval)
    raise AssertionError(f"{job.name} is still {trainer.status(job)} after {timeout} s")


def plan(labels=100, sessions=50):
    return CompilePlan(
        compile=True,
        trigger="first",
        reason="",
        labels=labels,
        split_labels={},
        sessions=sessions,
        utilization=None,
        agreement=None,
        audits=0,
        continue_from=None,
    )


def llm_answering(*answers):
    return ScriptedModel([Turn(tool_calls=(("FinalAnswer", {"answer": answer}),)) for answer in answers])


class DecisionFunction:
    """An AI function at a decision point, each of whose calls runs in a run of a JIT folder of its own.

    The folder's ``config.yaml`` sets the function's threshold, audits, and exploration, and its
    ``state/data/`` is the data folder the test reads, so that the tests read the rows each call
    writes where they expect them. Each call is a run of its own, with a session of its own.

    Args:
        fn: The AI function.
        decision_model: Its decision model, or ``None``.
        decision_point: Its decision point's name, or ``None`` for the function's own.
        data_dir: The data folder its rows go to, or ``None`` for one of its own.
        question: The question's text, or ``None`` for the generic question.
        live: The live settings of ``config.yaml``.
    """

    def __init__(
        self,
        fn: Any,
        decision_model: Any,
        decision_point: str | None,
        data_dir: Path | None,
        question: str | None,
        live: dict[str, object],
    ) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="jit-folder-"))
        (self.folder / "config.yaml").write_text(yaml.safe_dump({"live": live}), encoding="utf-8")
        if data_dir is not None:
            Path(data_dir).mkdir(parents=True, exist_ok=True)
            (self.folder / "state").mkdir()
            (self.folder / "state" / "data").symlink_to(Path(data_dir).resolve(), target_is_directory=True)
        self.fn = fn
        self.jit = jit.function(fn, decision_model, decision_point=decision_point, question=question)

    @property
    def decision_question(self) -> Any:
        """The question its decision model is asked."""
        return self.jit.question

    @property
    def decision_point_name(self) -> str:
        """Its decision point's name."""
        return self.jit.decision_point

    @property
    def name(self) -> str:
        """The AI function's name."""
        return self.fn.name

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run one call in a run of the function's folder."""
        with jit.run(self.folder):
            return await self.jit(*args, **kwargs)


def decision_function(
    *,
    decision_model: Any = None,
    decision_point: bool | str | None = None,
    decision_data_dir: Path | str | None = None,
    decision_question: str | None = None,
    decision_threshold: float | str | None = None,
    decision_audit_rate: float = 0.0,
    decision_audit_seed: int | None = None,
    decision_explore_rate: float = 0.0,
    decision_explore_seed: int | None = None,
    **settings: Any,
) -> Any:
    """Return a decorator that makes an AI function at a decision point, with these settings.

    Every other setting is the AI function's own, such as ``model`` or ``post_conditions``. A
    threshold of ``None`` leaves it to the decision model, as ``model`` does, which the tests' stand-in
    decision models answer at any confidence.
    """
    live = {
        "threshold": MODEL_THRESHOLD if decision_threshold is None else decision_threshold,
        "audit_rate": decision_audit_rate,
        "audit_seed": decision_audit_seed,
        "explore_rate": decision_explore_rate,
        "explore_seed": decision_explore_seed,
    }

    def wrap(prompt_fn: Any) -> DecisionFunction:
        fn = ai_function(**settings)(prompt_fn)
        name = decision_point if isinstance(decision_point, str) else None
        data_dir = None if decision_data_dir is None else Path(decision_data_dir)
        return DecisionFunction(fn, decision_model, name, data_dir, decision_question, live)

    return wrap
