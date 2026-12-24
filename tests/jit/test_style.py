"""The colors of JIT's terminal output, which mark a line's parts by meaning and only on a terminal."""

import io

import pytest
from rich.console import Console

from ai_functions.experimental.jit._style import OUTCOMES, Styled, outcome, render
from ai_functions.experimental.jit.decision.loop import Step
from ai_functions.experimental.jit.review import history
from ai_functions.experimental.jit.runner import Runner, Tick, step_line
from ai_functions.experimental.jit.store import Store

YELLOW, RED, BOLD = "\x1b[33m", "\x1b[31m", "\x1b[1m"


def printed(line: str, terminal: bool = True) -> str:
    """Return what a console prints of a line, with its color codes on a terminal."""
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=terminal, color_system="standard" if terminal else None, width=300)
    console.print(render(line), highlight=False, soft_wrap=True)
    return buffer.getvalue()


def test_styled_line_is_its_text_and_marks_its_parts() -> None:
    line = Styled(("next_step", "point"), "  ", ("v2", "version"), " ", outcome("rejected"), ": too few right")
    assert line == "next_step  v2 rejected: too few right" and isinstance(line, str)
    assert line.spans == ((0, 9, "point"), (11, 13, "version"), (14, 22, "pending"))
    assert not hasattr("  " + line, "spans"), "a line built from it some other way is plain"


def test_only_what_needs_person_is_red() -> None:
    assert {word for word, meaning in OUTCOMES.items() if meaning == "bad"} == {
        "failed",
        "serve_failed",
        "error",
        "stopped",
        "refused",
    }
    assert {outcome(word)[1] for word in ("rejected", "sent_back", "held", "flagged")} == {"pending"}


def test_step_line_colors_its_action_and_not_same_word_in_its_detail() -> None:
    line = step_line(Step("next_step", "accepted", "v2", "accepted, though one reply callback failed"))
    assert line == "next_step  v2 accepted: accepted, though one reply callback failed"
    shown = printed(line)
    assert f"{BOLD}next_step" in shown and RED not in shown, "the detail's 'failed' is a word of a sentence"
    assert YELLOW in printed(step_line(Step("next_step", "rejected", "v1", "no threshold reached 0.9")))


def test_color_reaches_only_terminal_and_never_with_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    line = step_line(Step("next_step", "failed", "v1", "its job failed"))
    assert printed(line, terminal=False) == "next_step  v1 failed: its job failed\n", "a pipe or a log gets the text"
    assert RED in printed(line)
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b" not in printed(line).replace("\x1b[1m", "").replace("\x1b[0m", ""), "NO_COLOR turns colors off"


def test_history_marks_each_entry_kind(tmp_path) -> None:
    store = Store(tmp_path)
    store.folder.mkdir(parents=True, exist_ok=True)
    store.log("rejected", point="next_step", version="v1", detail="too few right")
    [line] = history(tmp_path)
    assert getattr(line, "spans", ())[-1][2] == "pending" and "  rejected  " in line


def test_runner_prints_no_spinner_or_color_codes_off_terminal(tmp_path) -> None:
    buffer = io.StringIO()
    found = Runner(tmp_path, console=Console(file=buffer, width=300))
    found._update = object()  # pyright: ignore[reportAttributeAccessIssue,reportPrivateUsage]
    found._wait(0.0, Tick())  # pyright: ignore[reportPrivateUsage]
    found._print(step_line(Step("next_step", "live", "v2", "it is served")))  # pyright: ignore[reportPrivateUsage]
    shown = buffer.getvalue()
    assert "\x1b" not in shown and "\r" not in shown and shown.endswith("next_step  v2 live: it is served\n")


def test_runner_shows_spinner_while_update_runs_on_terminal(tmp_path) -> None:
    buffer = io.StringIO()
    found = Runner(tmp_path, console=Console(file=buffer, force_terminal=True, width=300))
    found._update = object()  # pyright: ignore[reportAttributeAccessIssue,reportPrivateUsage]
    found._wait(0.3, Tick())  # pyright: ignore[reportPrivateUsage]
    assert "optimize: an update is running" in buffer.getvalue()
