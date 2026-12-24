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

import os
from pathlib import Path
from typing import Any

from .questions import DecisionQuestion

LLM_ROW: str
"""The ``type`` of a row that the LLM answered, whose answer is the row's label."""

DECISION_MODEL_ROW: str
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
    ...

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
    ...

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
    ...
