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

import dataclasses
import enum
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, get_args, get_origin

from strands.decisions import Question, Uncertain, UncertaintyOptions
from strands.types.exceptions import StructuredOutputException

CHOICE_INSTRUCTIONS = "Choose the answer the text above asks for."
"""The question of a ``choice`` or ``score`` question, whose task is in the state."""

NOUL_STATEMENT = "The answer to the question in the text above is yes."
"""The statement a ``noul`` question asks about, since such a question judges a statement."""

MAX_CHOICE_OPTIONS = 255
"""The most options a ``choice`` question may have."""

MAX_SCORE_LEVELS = 10
"""The most levels a ``score`` question may have."""

SCORE_KIND = "score"
"""The value of a question's ``"kind"`` key that marks it as a ``score`` question."""

DESCRIPTIONS_KEY = "descriptions"
"""The key of a Strands question that maps each option's name to its description."""

RESERVED_OPTION = "uncertain"
"""The option name Strands keeps for an ``Uncertain`` answer."""

FINGERPRINT_VERSION = 1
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
        if self.options_from is not None:
            if self.kind != "choice":
                raise ValueError(f"only a choice question's options may vary, not a {self.kind} question's")
            if not isinstance(self.options_from, str) or not self.options_from:
                raise ValueError("options_from must be a non-empty string that says how the options are made")
        if not self.descriptions:
            return
        if self.kind != "choice":
            raise ValueError(f"only a choice question's options may have descriptions, not a {self.kind} question's")
        if len(self.descriptions) != len(self.names):
            raise ValueError(
                f"a question needs one description per option, got {len(self.descriptions)} for {len(self.names)}"
            )
        for name, description in zip(self.names, self.descriptions, strict=True):
            if description is not None and (not isinstance(description, str) or not description):
                raise ValueError(f"the description of the option {name!r} must be a non-empty string or None")

    @property
    def described(self) -> dict[str, str | None] | None:
        """Each option's description by its name, or ``None`` when no option has one."""
        if not any(description is not None for description in self.descriptions):
            return None
        return dict(zip(self.names, self.descriptions, strict=True))

    @property
    def varies(self) -> bool:
        """Whether the question's options vary from call to call, which ``options_from`` says."""
        return self.options_from is not None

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
        content: dict[str, Any] = {
            "version": FINGERPRINT_VERSION,
            "kind": self.kind,
            "text": self.text,
            "template": self.template,
        }
        if self.options_from is not None:
            content["options_from"] = self.options_from
        else:
            content["options"] = list(self.names)
            # Descriptions are covered only when a question has some.
            if self.described is not None:
                content["descriptions"] = list(self.descriptions)
        encoded = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]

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
        if self.options_from is None:
            raise ValueError("only a question whose options vary (options_from) takes each call's options")
        names = tuple(names)
        if len(values) != len(names):
            raise ValueError(f"a call's options need one name per value, got {len(names)} for {len(values)}")
        if any(not isinstance(name, str) or not name or name == RESERVED_OPTION for name in names):
            raise ValueError(f"a call's options must be non-empty strings other than {RESERVED_OPTION!r}, got {names}")
        if len(set(names)) != len(names):
            raise ValueError(f"a call's options must be distinct, got {list(names)}")
        if not 2 <= len(names) <= MAX_CHOICE_OPTIONS:
            raise ValueError(f"a call needs 2 to {MAX_CHOICE_OPTIONS} options, got {len(names)}")
        return dataclasses.replace(self, values=tuple(values), names=names, descriptions=tuple(descriptions))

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
        if self.kind == "noul":
            return {"question": self.text, "choices": "boolean", "uncertainty": uncertainty}
        question: Question = {"question": self.text, "choices": list(self.names), "uncertainty": uncertainty}
        if self.kind == "score":
            question["kind"] = SCORE_KIND  # type: ignore[typeddict-unknown-key]
        if self.described is not None:
            question[DESCRIPTIONS_KEY] = self.described  # type: ignore[typeddict-unknown-key]
        return question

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
        if self.kind == "noul":
            if not isinstance(value, bool):
                raise ValueError(f"expected a bool, got {value!r}")
            return "true" if value else "false"
        for name, option in zip(self.names, self.values, strict=True):
            if type(option) is type(value) and option == value:
                return name
        raise ValueError(f"{value!r} is none of the options {list(self.names)}")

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
        if isinstance(answer, Uncertain):
            raise StructuredOutputException(f"the decision model was uncertain ({answer})")
        if self.kind == "noul":
            if not isinstance(answer, bool):
                raise StructuredOutputException(f"expected a bool answer, got {answer!r}")
            return answer
        if answer not in self.names:
            raise StructuredOutputException(f"the answer {answer!r} is not one of the options {list(self.names)}")
        return self.values[self.names.index(answer)]


def is_score_question(question: Question) -> bool:
    """Return whether a Strands question is marked as a ``score`` question.

    Args:
        question: A Strands question.

    Returns:
        ``True`` when its ``"kind"`` key is ``"score"``.
    """
    return question.get("kind") == SCORE_KIND  # type: ignore[comparison-overlap]


def option_descriptions(question: Question) -> dict[str, str | None]:
    """Return each option of a Strands ``choice`` question by name, with its description.

    Args:
        question: A Strands question whose choices are a list of names.

    Returns:
        Each option's name, in order, mapped to its description from the ``"descriptions"`` key, or
        to ``None`` for an option without one.
    """
    described = question.get(DESCRIPTIONS_KEY) or {}  # type: ignore[call-overload]
    return {str(choice): described.get(str(choice)) for choice in question["choices"]}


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
    if output_type is bool:
        return DecisionQuestion(kind="noul", values=(False, True), names=("false", "true"), text=NOUL_STATEMENT)
    if get_origin(output_type) is Annotated:
        inner, *metadata = get_args(output_type)
        if any(item is Score or isinstance(item, Score) for item in metadata):
            if get_origin(inner) is not Literal:
                raise TypeError(f"Score marks a Literal of levels, got {inner!r}")
            return _options("score", get_args(inner), get_args(inner), MAX_SCORE_LEVELS, output_type)
        return question_for(inner)
    if get_origin(output_type) is Literal:
        values = get_args(output_type)
        return _options("choice", values, values, MAX_CHOICE_OPTIONS, output_type)
    if isinstance(output_type, type) and issubclass(output_type, enum.Enum):
        members = tuple(output_type)
        return _options("choice", members, tuple(m.value for m in members), MAX_CHOICE_OPTIONS, output_type)
    raise TypeError(
        f"a decision model cannot answer for the return type {output_type!r} (it answers only for a Literal "
        "or an Enum of strings or ints, a Literal of levels marked with Score, as in Annotated[Literal[...], Score], "
        "and bool)"
    )


def _options(
    kind: DecisionKind, values: tuple[Any, ...], keys: tuple[Any, ...], max_count: int, output_type: Any
) -> DecisionQuestion:
    """Build a ``choice`` or ``score`` question whose options stand for ``values`` and are named by ``keys``."""
    for key in keys:
        if isinstance(key, bool) or not isinstance(key, str | int):
            raise TypeError(
                f"the options of {output_type!r} must be strings or ints, got {key!r}"
                + (" (use bool for a yes or no answer)" if isinstance(key, bool) else "")
            )
    names = tuple(str(key) for key in keys)
    if "" in names or RESERVED_OPTION in names:
        raise TypeError(f"the options of {output_type!r} may not be empty or {RESERVED_OPTION!r}, got {list(names)}")
    if len(set(names)) != len(names):
        raise TypeError(f"the options of {output_type!r} must be distinct as strings, got {list(names)}")
    if not 2 <= len(names) <= max_count:
        raise TypeError(f"a {kind} question needs 2 to {max_count} options, but {output_type!r} has {len(names)}")
    return DecisionQuestion(kind=kind, values=values, names=names, text=CHOICE_INSTRUCTIONS)
