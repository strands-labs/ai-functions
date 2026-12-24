"""Report the tau-bench example's episodes: what JIT did in each, from ``jit report``, and how tau-bench scored it.

    uv run python report.py [--root ~/jit-tau] [--last N]

Each episode is one JIT run, whose row comes from the package's report (``jit report --json``
gives the same rows). Its line joins that row with the episode's tau-bench outcome from
``results.jsonl``, which JIT doesn't record: whether it is an evaluation run, tau-bench's reward,
why the episode ended, its steps and how many a decision model answered, its LLM calls, the tokens
the decision model saved, the labeler's calls, and the agent's tokens with their dollars at the
recipe's LLM prices. The user simulator's calls are not in the cost (see README.md). The totals
add tau-bench's mean reward to the package's lines by version.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tau_demo.agent import RESULTS_FILE

from ai_functions.experimental.jit.config import load_config
from ai_functions.experimental.jit.decision.jobs import CostSettings, Recipe
from ai_functions.experimental.jit.optimize.coverage import step_dollars
from ai_functions.experimental.jit.report import report as jit_report

DEFAULT_ROOT = Path.home() / "jit-tau"


def main() -> None:
    """Print the report of the example's folder that ``--root`` names."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help=f"the example's folder (default {DEFAULT_ROOT})"
    )
    parser.add_argument("--last", type=int, default=0, help="only the last N episodes (default: all)")
    args = parser.parse_args()
    for line in report(args.root.expanduser(), args.last):
        print(line)


def report(root: Path, last: int = 0) -> list[str]:
    """Return the report's lines, one per episode, then the totals and the package's lines by version.

    Args:
        root: The example's folder.
        last: Only the last ``last`` episodes, or every one for 0.

    Returns:
        The lines.
    """
    folder = root / "jit"
    prices = Recipe.load(folder / load_config(folder).recipe).cost
    results = _results(root / RESULTS_FILE)
    found = jit_report(folder)
    rows = [row for row in found.as_json()["runs"] if row["run"] in results]  # type: ignore[union-attr]
    if last:
        rows = rows[-last:]
    lines = [describe(row, results[row["run"]], prices) for row in rows]
    rewards = [results[row["run"]].get("reward") for row in rows]
    scored = [reward for reward in rewards if reward is not None]
    if rows:
        mean = sum(scored) / len(scored) if scored else 0.0
        lines.append(f"\n{len(rows)} episodes ({len(scored)} scored): mean tau-bench reward {mean:.3f}")
        lines += [line for line in found.lines()[len(found.runs) :] if line]
    return lines


def _results(path: Path) -> dict[str, Mapping[str, Any]]:
    """Return each episode's tau-bench outcome, by its run's id."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return {found["run"]: found for found in (json.loads(line) for line in lines if line.strip())}


def describe(row: Mapping[str, Any], result: Mapping[str, Any], prices: CostSettings) -> str:
    """Return an episode's line, its ``jit report`` row joined with its tau-bench outcome.

    Args:
        row: The episode's run's row, as ``jit report --json`` gives it.
        result: Its tau-bench outcome, from ``results.jsonl``.
        prices: The recipe's LLM prices.

    Returns:
        The line.
    """
    tokens = dict(row.get("tokens") or {})
    saved = dict(row.get("saved_tokens") or {})
    dollars = step_dollars(tokens, prices)
    reward = result.get("reward")
    early = ", stopped early" if result.get("stopped_early") else ""
    failed = list(result.get("failed_checks") or [])
    return (
        f"{'eval' if result.get('evaluation') else 'run '}  {result.get('status', '')[:6]:6} "
        f"reward {'unscored' if reward is None else f'{reward:.1f}'} ({result.get('termination')}{early}) | "
        f"{row['steps']} steps, {row['by_model']} by a decision model, {row['llm_calls']} LLM calls, saved about "
        f"{saved.get('input_tokens', 0)} in and {saved.get('output_tokens', 0)} out, {row['labeler_calls']} labeler "
        f"calls | {tokens.get('input_tokens', 0)} in, {tokens.get('output_tokens', 0)} out, "
        f"{'no price' if dollars is None else f'${dollars:.3f}'} | {str(row.get('task'))[:60]}"
        + (f"\n      failed: {', '.join(failed)}" if failed else "")
    )


if __name__ == "__main__":
    main()
