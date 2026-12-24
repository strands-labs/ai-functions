"""The questions a decision model is asked, built from an AI function's return type.

A decision model answers a ``choice`` question (one of several named options), a ``noul`` question
(whether a statement is true), or a ``score`` question (a level on an ordered scale) about a state.
``question_for`` picks the kind and the options from a return type, and the resulting
``DecisionQuestion`` writes the question for a Strands ``DecisionModel`` and turns its answer back
into a value of that type.

Strands' questions have no ``score`` kind, so a ``score`` question is a ``choice`` question over its
levels with one more key, ``"kind": "score"``. ``HMFDecisionModel`` reads that key and asks a real
``score`` question, while other decision models ignore it and choose among the levels.

Strands' questions have no descriptions of their options either, so a ``choice`` question whose
options have descriptions carries them in one more key, ``"descriptions"``, which maps each option's
name to its description. ``HMFDecisionModel`` sends them with the options, while other decision
models ignore them.

A ``choice`` question's options may also differ from call to call, as when they are made from what
each call's state holds. Such a question says how its options are made (``options_from``), which its
fingerprint covers in place of the options, and each call asks it with its own options
(``with_options``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from strands.decisions import Question, Uncertain, UncertaintyOptions

CHOICE_INSTRUCTIONS: str
"""The question of a ``choice`` or ``score`` question, whose task is in the state."""

NOUL_STATEMENT: str
"""The statement a ``noul`` question asks about, since such a question judges a statement."""

MAX_CHOICE_OPTIONS: int
"""The most options a ``choice`` question may have."""

MAX_SCORE_LEVELS: int
"""The most levels a ``score`` question may have."""

SCORE_KIND: str
"""The value of a question's ``"kind"`` key that marks it as a ``score`` question."""

DESCRIPTIONS_KEY: str
"""The key of a Strands question that maps each option's name to its description."""

RESERVED_OPTION: str
"""The option name Strands keeps for an ``Uncertain`` answer."""

FINGERPRINT_VERSION: int
"""The version of what a fingerprint covers, so that a change to it never reuses an old fingerprint."""

DecisionKind = Literal["choice", "noul", "score"]

class Score:
    """A marker that makes a ``Literal`` return type a rating, whose values are ordered levels.

    A ``Literal`` of numbers may just as well name categories, so a rating is asked as a ``score``
    question only when it is marked, as in ``Annotated[Literal[1, 2, 3, 4, 5], Score]``. The levels
    are the values in the order they are written, lowest first.
    """

@dataclass(frozen=True)
class DecisionQuestion:
    """The question asked for one return type, and how its answers map back to that type.

    Args:
        kind: The kind of question.
        values: The value each option stands for, in the order the options are sent. For ``noul``,
            it is ``(False, True)``.
        names: The name each option is sent with, in the same order. For ``noul``, it is
            ``("false", "true")``.
        text: The question's text, which, for ``noul``, is the statement whose truth is asked.
        template: The AI function's docstring, which the state is filled in from, or ``""`` for a
            function that builds its prompt in its body.
        descriptions: What each option is, in the order of ``names``, or ``None`` for an option
            without one. The decision model reads each description beside its option's name. Only
            a ``choice`` question's options may have descriptions. Empty (default) means none has one.
        options_from: How each call's options are made, for a question whose options vary from call
            to call, as text that describes them in full (the options' definitions as JSON, for
            example), or ``None`` (default) for a question asked with the same options at every
            call. The fingerprint covers it in place of the options' names and descriptions, so
            every call has the same fingerprint, and each call asks the question with its own
            options (see ``with_options``). Only a ``choice`` question's options may vary.

    Raises:
        ValueError: ``descriptions`` are given for a question that is not a ``choice`` question,
            are not one per option, or hold one that is empty or not a string, or ``options_from``
            is given for a question that is not a ``choice`` question or is empty.
    """

    kind: DecisionKind
    values: tuple[Any, ...]
    names: tuple[str, ...]
    text: str
    template: str = ""
    descriptions: tuple[str | None, ...] = ()
    options_from: str | None = None

    def __post_init__(self) -> None:
        """Refuse descriptions or an ``options_from`` that do not fit the question (see the class's Raises section)."""
        ...

    @property
    def described(self) -> dict[str, str | None] | None:
        """Each option's description by its name, or ``None`` when no option has one."""
        ...

    @property
    def varies(self) -> bool:
        """Whether the question's options vary from call to call, which ``options_from`` says."""
        ...

    @property
    def fingerprint(self) -> str:
        """A short hash of everything that decides what the decision model is asked.

        A question's fingerprint covers the kind, the question's text, the options' names, the
        template, and the options' descriptions when any option has one, so it is the same for every
        call of a function, in any process, and changes only when one of these does. Data collected
        for one fingerprint was therefore collected with the same question. For a question whose
        options vary, it covers ``options_from`` in place of the options' names and descriptions, so
        that the calls, each asked with its own options, share it.
        """
        ...

    def with_options(
        self, values: Sequence[Any], names: Sequence[str], descriptions: Sequence[str | None] = ()
    ) -> DecisionQuestion:
        """Return this question with one call's options, for a question whose options vary.

        The question returned has this one's fingerprint, so its calls' rows go with every other
        call's, and it asks, parses, and labels with the options given.

        Args:
            values: The value each option stands for, which ``parse`` returns and ``label`` names.
            names: The name each option is sent with, in the same order.
            descriptions: What each option is, ``None`` for an option without one, or empty
                (default) when none has one.

        Returns:
            The question with these options.

        Raises:
            ValueError: The question's options do not vary, or the options are not 2 to
                ``MAX_CHOICE_OPTIONS`` distinct, non-empty names other than ``"uncertain"``, one per
                value, or their descriptions do not fit them.
        """
        ...

    def to_question(self, uncertainty: bool | UncertaintyOptions = False) -> Question:
        """Return the question for a Strands ``DecisionModel``.

        Args:
            uncertainty: Whether the decision model may answer ``Uncertain``, which is Strands'
                setting of that name. ``False`` (default) forbids it, so that the decision model
                always answers, ``True`` leaves the threshold to the decision model, and
                ``{"min_confidence": t}`` sets it.

        Returns:
            A Strands ``Question``, with ``"kind": "score"`` added for a ``score`` question, and the
            options' descriptions under ``"descriptions"`` when any option has one.
        """
        ...

    def label(self, value: Any) -> str:
        """Return the name of the option that a value of the return type stands for.

        This method is the inverse of ``parse``, and it turns the LLM's answer into the label of a
        recorded call.

        Args:
            value: A value of the function's return type.

        Returns:
            For ``noul``, ``"true"`` or ``"false"``. For ``choice`` and ``score``, the name of the
            option whose value equals ``value`` and has its type, so that ``True`` is never taken
            for the option ``1``.

        Raises:
            ValueError: ``value`` is none of the question's options.
        """
        ...

    def parse(self, answer: bool | str | Uncertain) -> Any:
        """Parse a decision model's answer into the value of the return type that it stands for.

        Args:
            answer: The answer to this question, from ``DecisionResult.answers``.

        Returns:
            For ``noul``, the answer itself. For ``choice`` and ``score``, the value of the option
            the answer names.

        Raises:
            StructuredOutputException: The answer is ``Uncertain``, or does not fit the question.
        """
        ...

def is_score_question(question: Question) -> bool:
    """Return whether a Strands question is marked as a ``score`` question.

    Args:
        question: A Strands question.

    Returns:
        ``True`` when its ``"kind"`` key is ``"score"``.
    """
    ...

def option_descriptions(question: Question) -> dict[str, str | None]:
    """Return each option of a Strands ``choice`` question by name, with its description.

    Args:
        question: A Strands question whose choices are a list of names.

    Returns:
        Each option's name, in order, mapped to its description from the ``"descriptions"`` key, or
        to ``None`` for an option without one.
    """
    ...

def question_for(output_type: Any) -> DecisionQuestion:
    """Return the question a decision model is asked for an AI function's return type.

    Args:
        output_type: The function's return type.

    Returns:
        A ``choice`` question for a ``Literal`` or an ``Enum``, a ``score`` question for a
        ``Literal`` marked with ``Score``, and a ``noul`` question for ``bool``.

    Raises:
        TypeError: A decision model cannot answer for this type. The message names the types it
            can answer for.
    """
    ...
