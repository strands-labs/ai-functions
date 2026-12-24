"""Run the tau-bench example's episodes in batches, the episodes of each batch at the same time.

    uv run python run_batches.py --root ~/jit-tau [--batch 24] [--concurrency 12]
        [--pause-while-training [--max-pause-minutes 90]] [--evaluation]
        [--agent-provider bedrock|litellm] [--agent-model ID] [--user-model ID]

It runs the episodes of ``tasks/remaining.json``, which ``setup.py`` writes, in its order, or, with
``--evaluation``, those of ``tasks/test.json`` as evaluation runs, ``--batch`` at a time, with at most
``--concurrency`` of a batch's episodes running at once, and starts the next batch only once every
episode of the last one has ended. Each episode is one JIT run, which uses the version that is live
when it starts, so a version that goes live during a batch takes over at the next one. It prints a
line for each episode as its batch ends, and the totals at the end. After a batch whose every
episode failed, such as when the AWS credentials expired, it stops, and exits 1, rather than run the
rest. Stopped, it resumes as a run does: ``setup.py`` writes the list of the episodes still to run
again, and this runs that list.

With ``--pause-while-training``, it waits before each batch while a version of a decision point
trains, or was accepted and isn't live yet, as ``jit.status`` says, so that a version that passes
takes over before the episodes run out, as a fixed number of episodes needs. An app's traffic never
waits, so a run that pauses shows less time before a version takes over than an app would, though
the same cost per episode. It waits at most ``--max-pause-minutes`` at a time, for a version that
never moves on.

The support agent runs on Bedrock by default, or, with ``--agent-provider litellm``, on any model
LiteLLM names, such as ``openai/gpt-5.5``, with that provider's own credentials. The user simulator
takes any LiteLLM model id (``--user-model``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from strands.models import Model
from strands.models.bedrock import BedrockModel
from tau_demo.agent import AGENT_MODEL, USER_MODEL, EpisodeResult, run_episode
from tau_demo.episode import EpisodeStartError

from ai_functions.experimental import jit

DEFAULT_ROOT = Path.home() / "jit-tau"
POLL_SECONDS = 30.0
"""How often a pause checks whether the version it waits for has moved on."""

type Result = tuple[str, EpisodeResult | str]
"""An episode's task, with how it ended, or the error that kept it from starting."""


AGENT_PROVIDERS = ("bedrock", "litellm")
"""The providers the support agent's model may run on, Bedrock or any that LiteLLM supports."""


def agent_model(provider: str, model_id: str) -> Model:
    """Return the support agent's model, on Bedrock, or, for ``litellm``, the model LiteLLM names ``model_id``."""
    if provider == "litellm":
        from strands.models.litellm import LiteLLMModel

        return LiteLLMModel(model_id=model_id)
    return BedrockModel(model_id=model_id)


def main() -> None:
    """Run the episodes, in batches, as the command line says."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help=f"the example's folder (default {DEFAULT_ROOT})"
    )
    parser.add_argument("--batch", type=int, default=24, help="the episodes of each batch (default 24)")
    parser.add_argument("--concurrency", type=int, default=12, help="the most episodes running at once (default 12)")
    parser.add_argument(
        "--pause-while-training",
        action="store_true",
        help="before each batch, wait while a version trains, or was accepted and isn't live yet",
    )
    parser.add_argument("--max-pause-minutes", type=float, default=90, help="the longest one pause lasts (default 90)")
    parser.add_argument("--evaluation", action="store_true", help="run the evaluation episodes of tasks/test.json")
    parser.add_argument(
        "--agent-provider",
        choices=AGENT_PROVIDERS,
        default="bedrock",
        help="where the agent's model runs (default bedrock)",
    )
    parser.add_argument(
        "--agent-model",
        default=AGENT_MODEL,
        help=f"the agent's model, as its provider names it (default {AGENT_MODEL})",
    )
    parser.add_argument("--user-model", default=USER_MODEL, help=f"the user simulator's model (default {USER_MODEL})")
    args = parser.parse_args()
    if args.batch < 1 or args.concurrency < 1:
        raise SystemExit(f"--batch and --concurrency must be 1 or more, got {args.batch} and {args.concurrency}")
    root = args.root.expanduser().resolve()
    path = root / "tasks" / ("test.json" if args.evaluation else "remaining.json")
    if not path.exists():
        raise SystemExit(f"{path} doesn't exist (run setup.py for {root} first)")
    tasks = json.loads(path.read_text(encoding="utf-8"))
    pause = (lambda: version_in_flight(root / "jit")) if args.pause_while_training else None
    model = agent_model(args.agent_provider, args.agent_model)
    status = asyncio.run(
        run_batches(
            root,
            tasks,
            args.batch,
            args.concurrency,
            lambda: model,
            evaluation=args.evaluation,
            user_model=args.user_model,
            pause=pause,
            max_pause=args.max_pause_minutes * 60,
        )
    )
    sys.exit(status)


async def run_batches(
    root: Path,
    tasks: Sequence[str],
    batch: int,
    concurrency: int,
    models: Callable[[], Model],
    evaluation: bool = False,
    user_model: str = USER_MODEL,
    out: Callable[[str], None] = print,
    pause: Callable[[], str | None] | None = None,
    max_pause: float = 90 * 60,
    poll: float = POLL_SECONDS,
) -> int:
    """Run the episodes in batches, and return the exit status: 0 when every episode ran, else 1.

    Args:
        root: The example's folder, with the JIT folder and the agent's prompt.
        tasks: The episodes' tasks, in their order.
        batch: The episodes of each batch.
        concurrency: The most episodes running at once.
        models: Makes the agent's model for each episode, one model for them all in a real run.
        evaluation: Whether the episodes are evaluation runs.
        user_model: The user simulator's model.
        out: Where the lines go.
        pause: Called before each batch, it returns why to wait, such as a version that trains (see
            ``version_in_flight``), or ``None`` to go on. ``None`` never pauses.
        max_pause: The most seconds one pause lasts.
        poll: The seconds between two checks of ``pause``.

    Returns:
        0 when every batch ran and every episode ended ``ok``, and 1 when one didn't or a batch's every
        episode failed, which stops the rest.
    """
    prompt = (root / "prompt.md").read_text(encoding="utf-8")
    results: list[Result] = []
    for start in range(0, len(tasks), batch):
        chosen = tasks[start : start + batch]
        if pause is not None:
            await _wait(pause, max_pause, poll, out)
        out(f"== batch of episodes {start + 1}-{start + len(chosen)} of {len(tasks)}")
        done = await _run_batch(root / "jit", chosen, concurrency, models, prompt, evaluation, user_model)
        for task, found in done:
            out(_line(task, found))
        results += done
        if all(not _ok(found) for _, found in done):
            out(f"every episode of this batch failed, so the {len(tasks) - start - len(chosen)} after it don't run")
            _totals(results, out)
            return 1
    _totals(results, out)
    return 0 if all(_ok(found) for _, found in results) else 1


def version_in_flight(folder: Path) -> str | None:
    """Return which version of the JIT folder's decision points is on its way to going live, or ``None``.

    Args:
        folder: The JIT folder.

    Returns:
        Why to wait, such as ``next_step v3 is training``, or ``None``.
    """
    status = jit.status(folder)
    for name, versions in status.training.items():
        return f"{name} {versions[-1]} is training"
    for point in status.points:
        if point.waiting is not None:
            return f"{point.name} {point.waiting} was accepted and isn't live yet"
    return None


async def _wait(pause: Callable[[], str | None], max_pause: float, poll: float, out: Callable[[str], None]) -> None:
    """Wait while ``pause`` gives a reason, at most ``max_pause`` seconds, saying why each time the reason changes."""
    started = time.monotonic()
    said = None
    while (why := pause()) is not None:
        if time.monotonic() - started >= max_pause:
            out(f"waited {max_pause / 60:.0f} minutes, the most one pause lasts, while {why}, so the next batch runs")
            return
        if why != said:
            out(f"waiting before the next batch, since {why}")
            said = why
        await asyncio.sleep(poll)
    if said is not None:
        out(f"done waiting, after {(time.monotonic() - started) / 60:.1f} minutes")


async def _run_batch(
    folder: Path,
    tasks: Sequence[str],
    concurrency: int,
    models: Callable[[], Model],
    prompt: str,
    evaluation: bool,
    user_model: str,
) -> list[Result]:
    """Run a batch's episodes, at most ``concurrency`` at once, and return how each ended, in their order."""
    limit = asyncio.Semaphore(concurrency)

    async def one(task: str) -> Result:
        async with limit:
            try:
                return task, await run_episode(folder, task, models(), prompt, evaluation, user_model)
            except EpisodeStartError as error:
                return task, f"{type(error).__name__}: {error}"[:200]

    return list(await asyncio.gather(*(one(task) for task in tasks)))


def _ok(found: EpisodeResult | str) -> bool:
    """Return whether an episode ran, its agent's run ending ``ok``."""
    return isinstance(found, EpisodeResult) and found.status == "ok"


def _line(task: str, found: EpisodeResult | str) -> str:
    """Return an episode's line."""
    if isinstance(found, str):
        return f"ERROR {task}: {found}"
    shown = "unscored" if found.reward is None else f"{found.reward:.1f}"
    return f"---- {task}: {found.status}; reward {shown}; {found.termination}; run {found.run}"


def _totals(results: Sequence[Result], out: Callable[[str], None]) -> None:
    """Print how many episodes ran, and how many of them ended ``ok``."""
    ok = sum(_ok(found) for _, found in results)
    out(f"\n{len(results)} episode(s): {ok} ok, {len(results) - ok} failed")


if __name__ == "__main__":
    main()
