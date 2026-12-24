"""The checks and choices behind a decision point's calls, such as its name, its question, and its audits."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from strands.decisions import DecisionModel, UncertaintyOptions

from .questions import DecisionQuestion

NAME_PATTERN: re.Pattern[str]
"""The names a decision point may be given, which are always one safe folder name."""

MODEL_THRESHOLD: str
"""The ``decision_threshold`` that leaves the threshold to the decision model's own gate."""

def check_decision_point(value: Any) -> None:
    """Check a decision point's name, as ``jit.function``'s ``decision_point`` or the decision points file gives it.

    A name is made of letters, digits, ``_``, ``-``, and ``.``, and does not start with ``.``, so that
    it is always one safe folder name.

    Args:
        value: The name.

    Raises:
        TypeError: ``value`` isn't a string.
        ValueError: ``value`` is a string that is not such a name.
    """
    ...

def should_explore(rate: float, seed: int | None, session: str) -> bool:
    """Return whether a session runs without the decision model, so that the LLM labels every one of its calls.

    Each session's choice is a hash of the seed and the session's id, so that every call of a
    session makes the same choice, and about ``rate`` of all sessions are explored. Sessions' ids
    are random, so the explored sessions repeat across runs only where their ids do.

    Args:
        rate: The share of sessions to explore.
        seed: The seed of the choice, or ``None`` for seed 0.
        session: The call's session.

    Returns:
        Whether the session is explored.
    """
    ...

def fallback_reason(error: BaseException) -> str:
    """Return why a decision model that raised did not answer, one of ``labels.FALLBACK_REASONS``.

    A prompt too long for its window is ``too_long``, and an answer or a request that does not fit
    the question is ``invalid``. Anything else, such as a server that cannot be reached, times out,
    is throttled, or fails, is a failed call (``error``), which says nothing about the model.

    Args:
        error: The error the decision model raised.

    Returns:
        The fallback reason, ``too_long``, ``invalid``, or ``error``.
    """
    ...

def should_audit(rate: float, seed: int | None, *keys: str) -> bool:
    """Return whether to send a call that the decision model answered confidently to the LLM anyway, as an audit.

    Args:
        rate: The share of such calls to audit.
        seed: ``None`` for a fresh random choice on every call, or a seed, with which the choice is a
            hash of the seed and ``keys``, so that the same calls are audited on every run.
        keys: What identifies the call, such as its question's fingerprint and its state, which
            are the same on every run (a session is not, since its id is random).

    Returns:
        Whether to audit the call, which holds for about ``rate`` of all calls.
    """
    ...

def uncertainty_for(threshold: float | str | None) -> bool | UncertaintyOptions:
    """Return the uncertainty a function's gate allows its decision model, as Strands' setting of that name.

    Args:
        threshold: The function's ``decision_threshold`` setting.

    Returns:
        ``False`` without a threshold, so that the decision model always answers, ``True`` for
        ``"model"``, which leaves the threshold to the decision model (for HMF's server, the gate
        its calibration fitted), and ``{"min_confidence": threshold}`` for a number.
    """
    ...

def serves_question(decision_model: DecisionModel, fingerprint: str) -> bool:
    """Return whether a decision model may answer calls of a question, which it always may unless it says otherwise.

    A decision model that follows a decision point's live version (``ServedDecisionModel``) says,
    through its ``serves`` method, whether a version trained on the question is live. When none is,
    the call is the LLM's, as if the function had no decision model, and is collected as a label.

    Args:
        decision_model: The function's decision model.
        fingerprint: The fingerprint of the question the call asks.

    Returns:
        Whether the decision model may answer the call.
    """
    ...

def register_decision_point(name: str, holder: tuple[str, str]) -> None:
    """Note which function holds a decision point's name, and warn when a different one takes it.

    Args:
        name: The decision point's name.
        holder: The module and qualified name of the function that takes it. Copies of a function
            made with ``.replace()``, and functions made by one factory, have the same module and
            qualified name, and so share the decision point's name without a warning. When the
            earlier holder's module is no longer loaded (in ``sys.modules``), as with a program
            loaded again under a new module name, the new holder takes the name without a warning. A
            function whose module was never put in ``sys.modules``, as with code run by ``exec``,
            therefore never keeps the name from another one, so two such functions sharing a name
            are not warned about.
    """
    ...

def decision_question(
    function_name: str,
    output_type: Any,
    result_tool: str | None,
    template: str = "",
    question_setting: str | os.PathLike[str] | None = None,
) -> DecisionQuestion:
    """Return the question a function's decision point asks, checked against the function's other settings.

    Args:
        function_name: The AI function's name, for error messages.
        output_type: The AI function's return type.
        result_tool: Its ``result_tool`` setting, which a decision point can't have, since its decision
            model gives the function's result itself.
        template: Its docstring, which the question's fingerprint covers, or ``""`` for a function
            that builds its prompt in its body.
        question_setting: ``jit.function``'s ``question``, which is the question's text, the path of a
            stored question file (see ``read_question_file``), or ``None`` for the generic question.

    Returns:
        The question for ``output_type``.

    Raises:
        TypeError: The return type can't be asked as a question, or the function sets ``result_tool``.
        ValueError: A stored question file can't be read, or its options or kind are not the return
            type's.
    """
    ...

def read_question_file(path: Path, question: DecisionQuestion, function_name: str) -> str:
    """Read the text of a stored question, and check it against the question its function's return type makes.

    A stored question file is a JSON object with the question's ``text``, and optionally its
    ``options`` and ``kind``, which must then be the return type's. The ``.question.json`` files of
    a data folder are stored question files too, so that any question recorded there can be asked
    again.

    Args:
        path: The file.
        question: The question the function's return type makes, with its options and kind.
        function_name: The AI function's name, for error messages.

    Returns:
        The question's text.

    Raises:
        ValueError: The file cannot be read, has no text, or lists options or a kind that are not
            the return type's.
    """
    ...
