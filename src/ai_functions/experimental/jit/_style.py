"""The colors of JIT's terminal output, given to a line's parts by what they mean, never by matching words.

The code that builds a line knows what its parts are, such as a decision point's name, a version's
state, or a log entry's kind, so it builds a ``Styled`` line, which is the line's text and the spans
that mark those parts. A ``Styled`` line is a ``str``, equal to its text, so logs, tests, and every
comparison read it as plain text, and only ``render`` gives its spans their styles, for a terminal.
A line built from a plain ``str`` has no spans and prints plain, and so does a ``Styled`` line once
it is changed, since joining it to another string or formatting it into one gives a plain ``str``.
That fails safe, as plain text rather than wrong colors, but a line built in pieces must stay
``Styled`` up to its print, with each piece a part of one ``Styled(...)``.

Color only adds to a word that is already there and never replaces one, since many readers can't
tell red from green: a state is always written out, and its color only makes it easier to find.
Red is kept for what needs a person (``bad``), yellow for what is under way or the system working as
designed, such as a rejected version (``pending``), and green for what worked (``good``).
"""

from __future__ import annotations

from rich.text import Text

STYLES: dict[str, str] = {
    "time": "dim",
    "path": "dim",
    "point": "bold",
    "version": "bold",
    "good": "green",
    "pending": "yellow",
    "bad": "red",
    "optimize": "cyan",
    "heading": "bold",
}
"""The style of each meaning a span may have."""

OUTCOMES: dict[str, str] = {
    "accepted": "good",
    "live": "good",
    "answering": "good",
    "approved": "good",
    "applied": "good",
    "gates_applied": "good",
    "proposed": "pending",
    "submitted": "pending",
    "training": "pending",
    "waiting": "pending",
    "unjudged": "pending",
    "rejected": "pending",
    "sent_back": "pending",
    "flagged": "pending",
    "held": "pending",
    "kept": "pending",
    "in shadow": "pending",
    "optimize_started": "optimize",
    "optimize_ended": "optimize",
    "failed": "bad",
    "serve_failed": "bad",
    "error": "bad",
    "stopped": "bad",
    "refused": "bad",
}
"""The meaning of each state, outcome, or log entry kind that JIT writes, for the word that names it."""


class Styled(str):
    """A line's text, with the spans that mark its parts by meaning, which only ``render`` styles.

    Args:
        parts: The line's parts in order, each a plain text, or a text and its meaning.
    """

    spans: tuple[tuple[int, int, str], ...]

    def __new__(cls, *parts: str | tuple[str, str | None]) -> Styled:  # noqa: D102 -- the class says what it takes
        text, spans = "", []
        for part in parts:
            piece, meaning = part if isinstance(part, tuple) else (part, None)
            if meaning is not None and piece:
                spans.append((len(text), len(text) + len(piece), meaning))
            text += piece
        found = super().__new__(cls, text)
        found.spans = tuple(spans)
        return found


def outcome(word: str) -> tuple[str, str | None]:
    """Return a state, outcome, or log entry kind as a part of a ``Styled`` line, with its meaning from ``OUTCOMES``.

    Args:
        word: The word, as JIT writes it.

    Returns:
        The word and its meaning, or ``None`` for a word with none.
    """
    return word, OUTCOMES.get(word)


def render(line: str, time: str | None = None) -> Text:
    """Return a line as rich text, its ``Styled`` spans given their styles, after the time when one is given.

    Args:
        line: The line, ``Styled`` or plain.
        time: The time to show before it, dim, or ``None``.

    Returns:
        The text to print.
    """
    text = Text()
    if time is not None:
        text.append(f"{time}  ", style=STYLES["time"])
    body = Text(str(line))
    for start, end, meaning in getattr(line, "spans", ()):
        body.stylize(STYLES.get(meaning, ""), start, end)
    text.append_text(body)
    return text
