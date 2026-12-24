"""Shortening a state that is too long for a decision model, the same way in training and when it answers calls.

A decision model reads its prompt (the state and the question) within a window of ``max_len``
tokens. A state that does not fit is shortened here, by one rule that both the export (for the rows
a decision model is trained, calibrated, and evaluated on) and ``HMFDecisionModel`` (for the calls
it answers) follow, so that a long state reads the same in both. The rule keeps the beginning and
the most recent part, which usually hold what a state is about and what is happening now (the first
and the latest messages of a conversation, for example), and puts a marker saying how much was left
out between them. It keeps whole lines where they fit, and part of a line, marked with "…", to
use the rest of each part.

A state's budget is in characters, estimated from the window in tokens without the model's
tokenizer, which neither the export nor the process calling the decision model has. The estimate
errs on the short side (fewer characters per token than most text has, and room for the prompt to
be read twice, as the ``read_twice`` format does), since a state that is still too long is refused
by a server run with ``--strict_window``, and the LLM answers it instead. The states a decision
model is trained on and the states it answers stay alike because both follow the same rule with the
same budget, not because the budget is exact.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

CHARS_PER_TOKEN = 3.0
"""The characters assumed per token, fewer than most English text has, so that a state rarely overflows."""

PROMPT_COPIES = 2
"""The copies of the state and the question in a prompt, as ``read_twice`` makes, assumed for every format."""

PROMPT_TOKENS = 128
"""The tokens of one copy of a prompt's fixed parts, i.e., its headers, tags, and answer marker."""

OPTION_TOKENS = 8
"""The tokens of each option's numbering and separators."""

MIN_KEPT = 200
"""Half the smallest budget that keeps both a state's beginning and its end, below which only the end is kept."""

HEAD_SHARE = 0.25
"""The share of the budget given to the beginning of a state, with the rest going to its most recent part."""

MIN_PART = 8
"""The fewest characters of a line worth keeping when only part of it fits."""


def option_texts(names: Sequence[str], descriptions: Sequence[str | None] | None = None) -> list[str]:
    """Return the text of each option that a decision model reads, its name and its description if it has one.

    Args:
        names: The options' names.
        descriptions: Their descriptions, in the same order, ``None`` for an option without one, or
            ``None`` (default) when no option has one.

    Returns:
        One text per option, for ``state_budget``.
    """
    if not descriptions:
        return [str(name) for name in names]
    return [str(name) if text is None else f"{name} {text}" for name, text in zip(names, descriptions, strict=True)]


def state_budget(max_len: int, questions: Iterable[tuple[str, Sequence[str]]]) -> int:
    """Count the characters of state that fit, with the questions asked about it, in a window of ``max_len`` tokens.

    Args:
        max_len: The decision model's window, in tokens.
        questions: Each question's text and the texts of its options, from ``option_texts``, so that
            the options' descriptions take their room too.

    Returns:
        The budget, which is 0 when the questions alone fill the window.
    """
    question_tokens = 0
    for text, options in questions:
        question_tokens += math.ceil((len(text) + sum(len(option) for option in options)) / CHARS_PER_TOKEN)
        question_tokens += OPTION_TOKENS * len(options)
    tokens = max_len // PROMPT_COPIES - PROMPT_TOKENS - question_tokens
    return max(0, int(tokens * CHARS_PER_TOKEN))


def shorten_state(state: str, budget: int) -> tuple[str, int]:
    """Shorten a state to at most ``budget`` characters, keeping its beginning and its most recent part.

    A state within the budget is returned as it is. A longer one keeps whole lines from its start (a
    quarter of the budget) and from its end (the rest), and fills what is left of each part with
    the start, or the end, of the next line, marked with "…", so that the latest message is kept as
    far as the budget allows, however its lines fall. A line between them says how many characters
    were left out. A budget too small for both parts keeps the end, after the marker if it fits.

    Args:
        state: The state.
        budget: The most characters to keep, from ``state_budget``.

    Returns:
        The state, shortened or not, and the number of its characters left out.
    """
    if len(state) <= budget:
        return state, 0
    marker = _marker(len(state))
    if budget < 2 * MIN_KEPT:
        room = budget - len(marker) - 1
        if room < MIN_PART:
            kept = state[len(state) - budget :] if budget > 0 else ""
            return kept, len(state) - len(kept)
        kept = state[len(state) - room :]
        omitted = len(state) - len(kept)
        return f"{_marker(omitted)}\n{kept}", omitted
    room = budget - len(marker) - 2
    head_budget = int(room * HEAD_SHARE)
    tail_budget = room - head_budget
    lines = state.splitlines(keepends=True)
    head = _take(lines, head_budget)
    tail = _take(reversed(lines[len(head) :]), tail_budget)[::-1]
    middle = "".join(lines[len(head) : len(lines) - len(tail)])
    head_text, tail_text = "".join(head), "".join(tail)
    tail_rest = tail_budget - len(tail_text)
    tail_part = middle[len(middle) - (tail_rest - 1) :] if tail_rest - 1 >= MIN_PART else ""
    middle = middle[: len(middle) - len(tail_part)]
    head_rest = head_budget - len(head_text)
    head_part = middle[: head_rest - 2] if head_rest - 2 >= MIN_PART and middle else ""
    omitted = len(middle) - len(head_part)
    head_block = head_text + (head_part + "…\n" if head_part else "")
    separator = "\n" if head_block and not head_block.endswith("\n") else ""
    tail_block = ("…" + tail_part if tail_part else "") + tail_text
    return f"{head_block}{separator}{_marker(omitted)}\n{tail_block}", omitted


def _take(lines: Iterable[str], budget: int) -> list[str]:
    """Take the lines, in the order given, that fit in ``budget`` characters together."""
    taken: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) > budget:
            break
        taken.append(line)
        used += len(line)
    return taken


def _marker(omitted: int) -> str:
    return f"[… {omitted} characters left out …]"
