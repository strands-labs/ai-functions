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

from collections.abc import Iterable, Sequence

CHARS_PER_TOKEN: float
"""The characters assumed per token, fewer than most English text has, so that a state rarely overflows."""

PROMPT_COPIES: int
"""The copies of the state and the question in a prompt, as ``read_twice`` makes, assumed for every format."""

PROMPT_TOKENS: int
"""The tokens of one copy of a prompt's fixed parts, i.e., its headers, tags, and answer marker."""

OPTION_TOKENS: int
"""The tokens of each option's numbering and separators."""

MIN_KEPT: int
"""Half the smallest budget that keeps both a state's beginning and its end, below which only the end is kept."""

HEAD_SHARE: float
"""The share of the budget given to the beginning of a state, with the rest going to its most recent part."""

MIN_PART: int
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
    ...

def state_budget(max_len: int, questions: Iterable[tuple[str, Sequence[str]]]) -> int:
    """Count the characters of state that fit, with the questions asked about it, in a window of ``max_len`` tokens.

    Args:
        max_len: The decision model's window, in tokens.
        questions: Each question's text and the texts of its options, from ``option_texts``, so that
            the options' descriptions take their room too.

    Returns:
        The budget, which is 0 when the questions alone fill the window.
    """
    ...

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
    ...
