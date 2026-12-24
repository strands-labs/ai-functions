"""The tool calls that a gate's ``expand`` option makes at each model call, from the values its conversation holds.

An option that expands names a tool and the arguments its calls need, and at each call the gate
decides, it becomes one candidate call per set of values for those arguments that the conversation
has so far. A value comes from an earlier tool result, or an earlier call's arguments, under a key
that names the argument (the argument's own name, or one of its ``keys``), or from text that the
argument's ``pattern`` matches, in any message, the user's, the agent's, and the tools' alike::

    - id: lookup_line
      description: Look up the line
      expand:
        tool: get_details_by_id
        arguments:
          id: {keys: [line_id, line_ids], pattern: '\bL\d{4}\b', type: string}

Each argument's values are the most recent first, by where they are in the conversation, whether
under a key or matched, without repeats, at most ``MAX_VALUES`` of them, converted to the argument's
``type`` (``string``, the default, ``integer``, ``number``, or ``boolean``), and a value that
doesn't convert, or a string longer than ``MAX_VALUE_LENGTH``, is left out. The candidates are every
combination of the arguments' values, in that order, but a call the conversation already made, and
an option makes none when an argument has no value. A pattern gives its first group when it has
one, and its whole match otherwise. A call's values are compared with a candidate's once converted
to the arguments' types, so that ``5`` and ``"5"`` are one value of a ``string`` argument.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

TYPES: tuple[str, ...]
"""The types an argument's values are converted to."""
MAX_ARGUMENTS: int
"""The most arguments an option expands, since its candidates are every combination of their values."""
MAX_VALUES: int
"""The most values of each argument, the most recent first."""
MAX_VALUE_LENGTH: int
"""The longest string an argument takes, since a candidate's name shows its values."""
DEFAULT_MAX_CANDIDATES: int
"""The most candidates a gate's options that expand make at one call, together."""
CANDIDATE_SEPARATOR: str
"""The character between an option's id and its call in a candidate's name, which no option id of a gate that expands
has, so that a candidate never shares an option's name."""

@dataclass(frozen=True)
class Argument:
    """An argument of the calls an option makes, with where its values come from and their type.

    Args:
        name: The argument's name in the tool's input.
        keys: The other keys whose values it takes, besides its own name.
        pattern: A regular expression whose matches in the conversation's text it takes, or ``None``.
        type: The type its values are converted to, one of ``TYPES``.
    """

    name: str
    keys: tuple[str, ...] = ...
    pattern: re.Pattern[str] | None = ...
    type: str = ...
    def values(self, found_in: Sequence[tuple[str | None, object]]) -> list[object]:
        """Return the argument's values in a conversation, the most recent first, at most ``MAX_VALUES``.

        Args:
            found_in: The conversation's values by key and its texts, in its order (see
                ``conversation_values``).

        Returns:
            The values, converted to the argument's type, without repeats, by where they are in the
            conversation, whether under one of the argument's keys or matched by its pattern.
        """

@dataclass(frozen=True)
class Expansion:
    """The calls an option makes at each model call: its tool, with each argument's values from the conversation.

    Args:
        tool: The tool's name.
        arguments: The arguments, in the order a candidate's name shows them.
    """

    tool: str
    arguments: tuple[Argument, ...]
    def candidates(self, messages: Sequence[Mapping[str, object]], limit: int) -> list[dict[str, object]]:
        """Return the arguments of each call the option makes in a conversation, at most ``limit`` of them.

        Args:
            messages: The model call's messages, as Strands messages.
            limit: The most calls to return.

        Returns:
            Each call's arguments, by every combination of the arguments' values, in their order, but
            calls of the tool that the conversation already made with these arguments.
        """
    @property
    def types(self) -> dict[str, str]:
        """Each argument's type, by its name."""
    def settings(self) -> dict[str, object]:
        """Return the expansion's settings as plain data, for the fingerprint of the gate's question."""

def candidate_name(option_id: str, tool: str, arguments: Mapping[str, object]) -> str:
    """Return the name of a candidate call in the gate's question, such as ``lookup:get_line(id="L1002")``.

    Args:
        option_id: The id of the option that makes it.
        tool: The tool's name.
        arguments: The call's arguments, in their order.

    Returns:
        The name, which shows each value as JSON, so that two calls never share a name.
    """

def convert(value: object, kind: str) -> object | None:
    """Return a value converted to one of ``TYPES``, or ``None`` when it doesn't convert.

    Args:
        value: A value from the conversation, a JSON scalar or the text of a match.
        kind: The type.

    Returns:
        A string, from a string or a number, an integer, from an integer or a string of digits, a
        number, from a number or a string of one, as an integer when it is a whole number, so that
        ``5`` and ``"5.0"`` are one value, or a boolean, from a boolean or ``true`` or ``false`` in
        any case. A string that is empty or longer than ``MAX_VALUE_LENGTH``, and a number that isn't
        finite, don't convert.
    """

def conversation_values(messages: Sequence[Mapping[str, object]]) -> list[tuple[str | None, object]]:
    """Return a conversation's values by key, and its texts, together in its order.

    Args:
        messages: The model call's messages, as Strands messages.

    Returns:
        ``(key, value)`` for each value of the tool calls' arguments and of the tool results that are
        JSON (a whole result, or each line of one), each scalar under its key, and an item of a list
        under the list's key, and ``(None, text)`` for the text of every message, tool result, and
        JSON block of a tool result.
    """

def made_calls(messages: Sequence[Mapping[str, object]]) -> list[tuple[str, Mapping[str, object]]]:
    """Return the tool calls a conversation made, each its tool's name and its arguments, in its order."""

def blocks(message: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Return a message's content blocks."""

def includes(given: Mapping[str, object], arguments: Mapping[str, object], types: Mapping[str, str]) -> bool:
    """Return whether a call's arguments include every one of ``arguments``, with the same value once converted.

    Args:
        given: The call's arguments, as the call gives them.
        arguments: The arguments to find, such as a candidate's.
        types: The type of each argument, by its name, to which the call's value is converted before
            it is compared, or none for an argument compared as it is.

    Returns:
        Whether each of ``arguments`` is in ``given`` with an equal value.
    """
