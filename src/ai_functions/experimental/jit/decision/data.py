"""Writing the calls recorded at decision points to a data folder, for training decision models.

Each recorded call becomes one line of ``<data dir>/<decision point>/<fingerprint>.jsonl``, written
as soon as the call finishes, so that a crash loses at most the calls still running. A file holds the
calls of one decision point asked one question, and ``<fingerprint>.question.json`` next to it
records that question, since the fingerprint is only a hash of it.

A crash in the middle of a write can leave a line cut off. The next write starts on a new line, so
that the cut-off part never runs into a whole row. ``read_rows_file``, which every reader of these
files uses, skips a line that is not a whole row with a warning, so that one lost call never stops
the planner, the export, or a copy.

Nothing is written without a data folder, since the rows hold full prompts, which may contain users'
data. The folder is set with an AI function's ``decision_data_dir`` setting, or, for every
function, with the ``AI_FUNCTIONS_DECISION_DATA_DIR`` environment variable.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import filelock

from .questions import FINGERPRINT_VERSION, DecisionQuestion, option_descriptions

logger = logging.getLogger(__name__)

LLM_ROW = "llm"
"""The ``type`` of a row that the LLM answered, whose answer is the row's label."""

DECISION_MODEL_ROW = "decision_model"
"""The ``type`` of a row that the decision model answered, which has no label."""


def write_row(data_dir: Path | None, question: DecisionQuestion, row_type: str, payload: dict[str, Any]) -> None:
    """Append one recorded call to its decision point's data file, when it has a data folder.

    Args:
        data_dir: The function's data folder, or ``None``.
        question: The function's question, whose fingerprint names the file.
        row_type: ``LLM_ROW`` or ``DECISION_MODEL_ROW``.
        payload: The call's event payload, which names the function and its decision point, and
            holds the state, the session, and the answers.
    """
    if data_dir is None:
        return
    # A payload without the decision point's name stands for a decision point named after its function.
    decision_point = str(payload.get("decision_point") or payload["function_name"])
    folder = data_dir / decision_point
    folder.mkdir(parents=True, exist_ok=True)
    _write_question(folder, question, str(payload["function_name"]), decision_point)
    row = {"type": row_type, "recorded_at": datetime.now(UTC).isoformat(), **payload}
    line = json.dumps(row, ensure_ascii=False) + "\n"
    path = folder / f"{question.fingerprint}.jsonl"
    # Each file has a lock, which other threads and processes writing the same folder respect, so that
    # their lines never interleave.
    with filelock.FileLock(str(path) + ".lock"):
        if not _ends_with_newline(path):
            line = "\n" + line
        with path.open("a", encoding="utf-8") as file:
            file.write(line)


def read_rows_file(path: Path) -> list[dict[str, Any]]:
    """Read the rows of a data file, in the order they were written, skipping any line that is not a whole row.

    A line that is not a JSON object, such as one cut off by a crash in the middle of a write (even
    inside a character of several bytes), is left out with a warning, since it can only be one lost
    call.

    Args:
        path: A data file, ``<data dir>/<decision point>/<fingerprint>.jsonl``.

    Returns:
        Its rows, or an empty list when the file does not exist.
    """
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    # A write cut off inside a character of several bytes leaves bytes that are not UTF-8. Read with
    # replacement characters, they make a line that is not JSON, which the check below skips.
    text = path.read_text(encoding="utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            logger.warning(
                "skipping line %d of %s, which is not a whole row (a write cut off by a crash?)", number, path
            )
            continue
        rows.append(row)
    return rows


def _ends_with_newline(path: Path) -> bool:
    """Return whether a file is empty, missing, or ends with a newline, so that a new line may be appended to it."""
    try:
        with path.open("rb") as file:
            file.seek(0, os.SEEK_END)
            if file.tell() == 0:
                return True
            file.seek(-1, os.SEEK_END)
            return file.read(1) == b"\n"
    except FileNotFoundError:
        return True


def call_options(row: dict[str, Any]) -> tuple[list[str], list[str | None] | None]:
    """Return the options that a recorded call was asked with, from the question its row records.

    A question whose options vary from call to call has none of its own, so its rows are read with
    the options of their own calls.

    Args:
        row: A row of a data file.

    Returns:
        The options' names, in the order they were sent, and their descriptions in the same order,
        or ``None`` when no option has one.

    Raises:
        ValueError: The row records no question with a list of options.
    """
    question = row.get("question")
    choices = question.get("choices") if isinstance(question, dict) else None
    if not isinstance(choices, list) or not all(isinstance(choice, str) for choice in choices):
        raise ValueError("the row records no question with a list of options")
    described = option_descriptions(question)  # type: ignore[arg-type]
    descriptions = list(described.values())
    return choices, descriptions if any(text is not None for text in descriptions) else None


def _write_question(folder: Path, question: DecisionQuestion, function_name: str, decision_point: str) -> None:
    """Write the question a fingerprint stands for, once, next to its data file."""
    path = folder / f"{question.fingerprint}.question.json"
    if path.exists():
        return
    content = {
        "fingerprint": question.fingerprint,
        "fingerprint_version": FINGERPRINT_VERSION,
        "function_name": function_name,
        "decision_point": decision_point,
        "kind": question.kind,
        "text": question.text,
        "template": question.template,
    }
    # A question whose options vary has no options of its own, since each call's row records the
    # options it was asked with.
    if question.options_from is not None:
        content["options_from"] = question.options_from
    else:
        content["options"] = list(question.names)
        content["question"] = question.to_question()
        if question.described is not None:
            content["descriptions"] = list(question.descriptions)
    # The question is written to a temporary file first and then moved into place, so that a reader
    # never sees half of it, and two writers of the same question leave the same file.
    descriptor, temporary = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(content, file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)
