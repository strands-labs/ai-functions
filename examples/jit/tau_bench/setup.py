"""Set up the tau-bench example: its JIT folder, the agent's prompt, and the task lists.

The example's folder, ``--root``, holds the JIT folder, ``jit/``, which ``jit init`` makes with the
backend asked for, the agent's system prompt, ``prompt.md``, from tau-bench's agent instructions and
the telecom policy, and the task lists in ``tasks/``. ``--test-count`` evaluation tasks are chosen at
random, with ``--test-seed``, from tau-bench's telecom tasks, and their episodes run as evaluation runs,
which JIT never trains on. The other tasks are the training tasks, in an order shuffled with
``--seed``, since tau-bench lists them easiest first.

With ``--gates placed``, the default, the JIT folder starts with no gates, so every step goes to the
LLM until ``jit optimize`` places them after ``--place-after`` episodes, and a person approves them.
With ``--gates written``, it starts with the gate of ``template/gates.yaml``, which ``jit check``
applies, and which ``jit optimize`` then revises, or, with ``--no-optimize`` too, which the runner
only compiles and serves, since ``optimize.auto`` is then false, so that no update starts on its own.

``tasks/`` gets ``test.json``, the evaluation episodes, ``train_<first>-<last>.json``, ``--count``
training episodes from the one at ``--from`` on, and ``remaining.json``, the training episodes of those
lists that haven't run yet. Run for a folder that exists already, it changes nothing but
``remaining.json``, which it writes again from the JIT folder's run records, so the same command
starts a run and resumes one that was stopped. ``--tasks-only`` writes only a new training list, such
as a second batch, which ``remaining.json`` then includes.

Run it with the example's environment, from this folder:

    uv run python setup.py --manual --count 20                 # the folder and its lists
    uv run python setup.py --from 20 --count 50 --tasks-only   # a second batch of training episodes
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from tau2.agent.llm_agent import SYSTEM_PROMPT
from tau2.domains.telecom.environment import get_environment, get_tasks
from tau_demo.agent import RESULTS_FILE

from ai_functions.experimental.jit import review
from ai_functions.experimental.jit.init import Backend, InitError, init

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template"
DEFAULT_ROOT = Path.home() / "jit-tau"
TRAIN_PREFIX = "train_"
"""The start of a training list's name, which is followed by its first and last episodes' indexes."""
REMAINING = "remaining.json"
"""The list of the training episodes that haven't run yet, which every run of this script writes again."""

# Adapted from tau-bench's agent instruction (tau2/agent/llm_agent.py), MIT License, Copyright (c)
# 2025 Sierra Research, whose terms are in https://github.com/sierra-research/tau2-bench/blob/main/LICENSE.
AGENT_INSTRUCTION = """
You are a customer service agent that helps the user according to the <policy> provided below.
In each turn you can either:
- Send a message to the user, with the send_message_to_user tool, whose result is the user's reply.
- Make another tool call.
You cannot do both at the same time.

Try to be helpful and always follow the policy. When the user's request is handled, or the user ends
the conversation, call done, and then answer with a one-line summary. Never answer in plain text
before that, since the user only reads what send_message_to_user sends.
""".strip()
"""tau-bench's agent instructions, for an agent that talks to the user through a tool."""

RECIPE = [
    (
        "  max_len: 4096",
        "  # tau-bench's episodes run to dozens of steps, so a state, the whole conversation so far, is long.\n"
        "  max_len: 16384",
    ),
    (
        "  label_policy: all",
        "  # tau-bench trains on unbiased labels only, so that steps the live version left to the LLM, the hard\n"
        "  # ones, don't outweigh those it would have taken.\n"
        "  label_policy: unbiased",
    ),
    (
        "  mode: full",
        "  # tau-bench recompiles warm, from the live adapter, since its labels grow quickly once a gate is placed.\n"
        "  mode: warm",
    ),
    (
        "  target: 0.9",
        "  # tau-bench's gate has 38 options, some of them close in meaning, so it accepts at a lower target, and\n"
        "  # leaves the rest to the shadow start and the audits.\n"
        "  target: 0.85",
    ),
    (
        "  gate_target: null",
        "  # The threshold is still fitted for 0.9, so the answers the live version takes are the confident ones.\n"
        "  gate_target: 0.9",
    ),
    (
        "  llm_input_per_million: null",
        "  # The agent's model's prices, in dollars per million tokens, so the score is in dollars.\n"
        "  llm_input_per_million: 5.0",
    ),
    ("  llm_output_per_million: null", "  llm_output_per_million: 25.0"),
    ("  llm_cache_read_per_million: null", "  llm_cache_read_per_million: 0.5"),
    ("  llm_cache_write_per_million: null", "  llm_cache_write_per_million: 6.25"),
]
"""The changes to ``jit init``'s recipe that this example makes, each with why tau-bench makes it."""


def main() -> None:
    """Make the example's folder, or add a training list to it, or write its list of the episodes still to run."""
    args = parse_args()
    root = args.root.expanduser().resolve()
    folder = root / "jit"
    if args.tasks_only:
        if not (folder / "config.yaml").is_file():
            raise SystemExit(f"{root} isn't a folder made by this script (run it without --tasks-only first)")
        write_train(root, train_tasks(evaluation_tasks_of(root), args.seed), args.first, args.count)
        write_remaining(root)
        return
    made_here = (folder / "config.yaml").is_file()
    if args.fresh and root.exists():
        # Only a folder this script made, or an empty one, is deleted, so that a mistyped --root deletes nothing.
        if not made_here and any(root.iterdir()):
            raise SystemExit(f"{root} isn't a folder made by this script, so --fresh doesn't delete it")
        shutil.rmtree(root)
    if root.exists():
        if not made_here:
            raise SystemExit(f"{root} exists, but isn't a folder made by this script (choose another --root)")
        # A folder that exists already is resumed: only its list of the episodes still to run changes.
        write_remaining(root)
        return
    test = evaluation_tasks(args.test_count, args.test_seed)
    train = train_tasks(test, args.seed)
    if args.first >= len(train):
        raise SystemExit(f"--from {args.first} is past the last training task ({len(train)} of them)")
    try:
        for line in init(folder, backend_of(args)):
            print(line)
    except InitError as error:
        raise SystemExit(str(error)) from error
    configure(folder, args.place_after, args.audit_rate, args.explore_rate, not args.no_optimize)
    if args.gates == "written":
        for name in ("gates.yaml", "decision_points.yaml"):
            shutil.copyfile(TEMPLATE / name, folder / name)
        found = review.check(folder)
        print("\n".join(found.lines()))
        if found.error is not None or found.held:
            raise SystemExit(f"the written gate wasn't applied as it is ({found.error or dict(found.held)})")
    policy = get_environment().get_policy()
    prompt = SYSTEM_PROMPT.format(agent_instruction=AGENT_INSTRUCTION, domain_policy=policy)
    (root / "prompt.md").write_text(prompt + "\n", encoding="utf-8")
    (root / "tasks").mkdir()
    write_list(root / "tasks" / "test.json", test)
    write_train(root, train, args.first, args.count)
    print(f"In one terminal, the runner:\n  uv run python -m ai_functions.experimental.jit run {folder}")
    write_remaining(root)


def parse_args() -> argparse.Namespace:
    """Return the command line's settings, refusing ones that don't go together."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help=f"the example's folder (default {DEFAULT_ROOT})"
    )
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--manual", action="store_true", help="train and serve by hand (the default)")
    backends.add_argument("--local", action="store_true", help="train and serve on this machine, with --hmf-dir")
    backends.add_argument(
        "--ssh", metavar="HOST", help="train and serve on another machine, with --remote-root, --hmf-dir, and --image"
    )
    backends.add_argument("--backend-file", type=Path, help="a backend file of your own, copied as it is")
    parser.add_argument("--hmf-dir", help="HMF's training/ folder, here for --local, on the machine for --ssh")
    parser.add_argument("--remote-root", help="for --ssh, the folder on the machine to run job folders in")
    parser.add_argument("--image", help="for --ssh, the HMF image on the machine")
    parser.add_argument(
        "--gates",
        choices=("placed", "written"),
        default="placed",
        help="placed: start with no gates, which jit optimize places; written: start with the gate of "
        "template/gates.yaml (default placed)",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="with --gates written, start no update of the gates on its own (optimize.auto: false), so that the "
        "runner only compiles and serves the written gate; jit optimize still runs by hand",
    )
    parser.add_argument(
        "--place-after",
        type=int,
        default=10,
        help="the episodes jit optimize waits for before an update, and the fewest it starts with (default 10)",
    )
    parser.add_argument(
        "--audit-rate",
        type=float,
        default=0.05,
        help="the share of a live version's confident steps that the LLM also answers (default 0.05)",
    )
    parser.add_argument(
        "--explore-rate", type=float, default=0.1, help="the share of episodes left wholly to the LLM (default 0.1)"
    )
    parser.add_argument("--count", type=int, default=20, help="the training episodes of a new list (default 20)")
    parser.add_argument(
        "--from", dest="first", type=int, default=0, help="the first training episode's index (default 0)"
    )
    parser.add_argument("--seed", type=int, default=0, help="the seed of the training tasks' order (default 0)")
    parser.add_argument("--test-count", type=int, default=30, help="the evaluation tasks of a new folder (default 30)")
    parser.add_argument(
        "--test-seed", type=int, default=0, help="the seed that chooses the evaluation tasks (default 0)"
    )
    parser.add_argument("--fresh", action="store_true", help="remove the example's folder first")
    parser.add_argument("--tasks-only", action="store_true", help="write only a new training list for the folder")
    args = parser.parse_args()
    if args.first < 0 or args.count < 1 or args.test_count < 1 or args.place_after < 2:
        raise SystemExit("--from must be 0 or more, --count and --test-count 1 or more, and --place-after 2 or more")
    if not (0 <= args.audit_rate <= 1 and 0 <= args.explore_rate <= 1):
        raise SystemExit("--audit-rate and --explore-rate must be from 0 to 1")
    if args.tasks_only and args.fresh:
        raise SystemExit("--tasks-only keeps the folder, so it can't be given with --fresh")
    if args.no_optimize and args.gates == "placed":
        raise SystemExit("--no-optimize needs --gates written, since only jit optimize places gates")
    return args


def backend_of(args: argparse.Namespace) -> Backend:
    """Return the backend ``jit init`` writes, from the command line's backend flags, manual by default."""
    if args.local:
        return Backend("local", hmf_dir=args.hmf_dir)
    if args.ssh:
        return Backend("ssh", hmf_dir=args.hmf_dir, host=args.ssh, remote_root=args.remote_root, image=args.image)
    if args.backend_file:
        return Backend("file", file=args.backend_file.expanduser())
    return Backend("manual")


def configure(folder: Path, place_after: int, audit_rate: float, explore_rate: float, auto: bool = True) -> None:
    """Set the trigger and rates in ``config.yaml``, and the recipe's tau-bench settings, keeping their comments.

    Args:
        folder: The JIT folder that ``jit init`` made.
        place_after: The episodes ``jit optimize`` waits for, and the fewest it starts with.
        audit_rate: The live versions' audit rate.
        explore_rate: The share of episodes left wholly to the LLM.
        auto: Whether the runner starts updates of the gates on its own (``optimize.auto``).
    """
    _replace(
        folder / "config.yaml",
        [
            ("  audit_rate: 0.05", f"  audit_rate: {audit_rate:g}"),
            ("  explore_rate: 0.1", f"  explore_rate: {explore_rate:g}"),
            ("    new_runs: 48", f"    new_runs: {place_after}"),
            ("  min_runs: 30", f"  min_runs: {place_after}"),
            ("  auto: true", f"  auto: {'true' if auto else 'false'}"),
        ],
    )
    _replace(folder / "recipe.yaml", RECIPE)


def _replace(path: Path, changes: list[tuple[str, str]]) -> None:
    """Replace whole lines of a file, each of which it holds once."""
    lines = path.read_text(encoding="utf-8").split("\n")
    for old, new in changes:
        found = [index for index, line in enumerate(lines) if line == old]
        if len(found) != 1:
            raise SystemExit(
                f"{path} has {len(found)} lines {old!r}, so jit init's template changed; update this script"
            )
        lines[found[0]] = new
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluation_tasks(count: int, seed: int) -> list[str]:
    """Return ``count`` of tau-bench's telecom tasks, chosen at random with ``seed``, in their order by id."""
    every = sorted(task.id for task in get_tasks("full"))
    if count >= len(every):
        raise SystemExit(f"--test-count {count} leaves no training task ({len(every)} tasks in all)")
    return sorted(random.Random(seed).sample(every, count))


def evaluation_tasks_of(root: Path) -> list[str]:
    """Return the evaluation tasks of the folder at ``root``, which its ``tasks/test.json`` lists."""
    return json.loads((root / "tasks" / "test.json").read_text(encoding="utf-8"))


def train_tasks(test: list[str], seed: int) -> list[str]:
    """Return every telecom task but the evaluation ones, in an order shuffled with ``seed``."""
    held_out = set(test)
    found = sorted(task.id for task in get_tasks("full") if task.id not in held_out)
    random.Random(seed).shuffle(found)
    return found


def write_train(root: Path, train: list[str], first: int, count: int) -> None:
    """Write the training list of ``count`` episodes from the one at ``first`` on."""
    chosen = train[first : first + count]
    write_list(root / "tasks" / f"{TRAIN_PREFIX}{first}-{first + len(chosen) - 1}.json", chosen)


def write_remaining(root: Path) -> None:
    """Write ``remaining.json``, the episodes of the training lists, in their order, that haven't run yet.

    An episode has run once ``results.jsonl`` records it ended ``ok`` with tau-bench's reward, so an
    episode whose agent failed, which tau-bench scored as it stood, one it couldn't score, or one that
    was stopped before it ended, is still to run.
    """
    planned: list[str] = []
    for path in sorted((root / "tasks").glob(f"{TRAIN_PREFIX}*.json"), key=_first_index):
        for task in json.loads(path.read_text(encoding="utf-8")):
            if task not in planned:
                planned.append(task)
    results = root / RESULTS_FILE
    lines = results.read_text(encoding="utf-8").splitlines() if results.is_file() else []
    done = {
        found["task"]
        for found in (json.loads(line) for line in lines if line.strip())
        if found["status"] == "ok" and found["reward"] is not None and not found["evaluation"]
    }
    remaining = [task for task in planned if task not in done]
    write_list(root / "tasks" / REMAINING, remaining, replace=True)
    print(
        f"{len(planned) - len(remaining)} of {len(planned)} training episodes have run. In another terminal, the rest:"
    )
    print(f"  uv run python run_batches.py --root {root}")


def _first_index(path: Path) -> int:
    """Return the index of a training list's first episode, from its name ``train_<first>-<last>.json``."""
    return int(path.stem.removeprefix(TRAIN_PREFIX).split("-")[0])


def write_list(path: Path, task_ids: list[str], replace: bool = False) -> None:
    """Write a task list, replacing one only when asked."""
    if path.exists() and not replace:
        raise SystemExit(f"{path} exists already")
    path.write_text(json.dumps(task_ids, indent=1) + "\n", encoding="utf-8")
    print(f"tasks: {path} ({len(task_ids)} episodes)")


if __name__ == "__main__":
    main()
