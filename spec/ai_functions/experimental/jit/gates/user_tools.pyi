"""The tools through which an agent and its user talk, when not in plain messages, from the gates file's ``user_tools``.

A gates file's ``user_tools`` has two lists of tools. ``replies`` are tools whose result is the
user's words, such as an ``ask_human`` tool. ``messages`` are tools whose call is the agent's
message to the user, such as a chat's ``post_message``, whose result is only an acknowledgment. A
tool that sends the agent's message and returns the user's reply is in both. With both lists empty,
the agent and its user talk in plain messages. The user's words are then the newest user message
with text, a turn starts at a call whose last message is the user's and holds no tool result, and a
turn ends with the agent's text answer.

Gates at run time, and coverage and backfill on recorded runs, find the user's words, where a turn
starts, and what answers it with these functions, so that they agree.
"""

from .._yaml import Node as Node
from .expand import blocks as blocks
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

USER_TOOLS_KEY: str
"""The gates file's top-level key for its ``UserTools``."""

@dataclass(frozen=True)
class UserTools:
    """The tools through which an agent and its user talk, which a gates file's gates share.

    Args:
        replies: The tools whose result is the user's words.
        messages: The tools whose call is the agent's message to the user.
    """

    replies: frozenset[str] = ...
    messages: frozenset[str] = ...
    @property
    def names(self) -> frozenset[str]:
        """Every tool either list names."""

NO_USER_TOOLS: UserTools
"""The setting of a gates file without ``user_tools``, whose agent and user talk in plain messages."""

def parse_user_tools(node: Node | None) -> UserTools:
    """Return a gates file's ``user_tools`` from its node, or ``NO_USER_TOOLS`` when it has none.

    Args:
        node: The ``user_tools`` node, or ``None``.

    Returns:
        The setting.

    Raises:
        ConfigError: It isn't a mapping of ``replies`` and ``messages``, each a list of distinct,
            non-empty tool names.
    """

def user_words(messages: Sequence[Mapping[str, object]], tools: UserTools = ...) -> str:
    """Return the user's newest words in a call's messages.

    They are the text of the newest user message that has any, or, with ``replies``, the newest
    result of a ``replies`` tool when it comes later. A tool result is matched to its call by its
    ``toolUseId``, which gives the tool's name.

    Args:
        messages: The call's messages, as Strands messages.
        tools: The gates file's ``user_tools``.

    Returns:
        The words, or an empty string when there are none.
    """

def starts_turn(messages: Sequence[Mapping[str, object]], tools: UserTools = ...) -> bool:
    """Return whether a call is the first of a turn, since its last message is the user's words.

    That is a user message with no tool result, or, with ``replies``, one that holds a result of a
    ``replies`` tool. The result of any other tool, such as a lookup's, continues the turn.

    Args:
        messages: The call's messages, as Strands messages.
        tools: The gates file's ``user_tools``.

    Returns:
        Whether the call starts a turn.
    """

def answers_turn(step: str | tuple[str, Mapping[str, object]], tools: UserTools = ...) -> bool:
    """Return whether the LLM's step answers its turn: a text answer, or a call of a ``messages`` tool.

    Args:
        step: The step, the LLM's text or its first tool call, as the tool's name and its arguments.
        tools: The gates file's ``user_tools``.

    Returns:
        Whether the step ends the turn.
    """
