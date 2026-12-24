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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from .._yaml import Node
from .expand import blocks

USER_TOOLS_KEY = "user_tools"
"""The gates file's top-level key for its ``UserTools``."""


@dataclass(frozen=True)
class UserTools:
    """The tools through which an agent and its user talk, which a gates file's gates share.

    Args:
        replies: The tools whose result is the user's words.
        messages: The tools whose call is the agent's message to the user.
    """

    replies: frozenset[str] = frozenset()
    messages: frozenset[str] = frozenset()

    @property
    def names(self) -> frozenset[str]:
        """Every tool either list names."""
        return self.replies | self.messages


NO_USER_TOOLS = UserTools()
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
    if node is None:
        return NO_USER_TOOLS
    node.mapping(allowed={"replies", "messages"})
    return UserTools(_names(node.get("replies")), _names(node.get("messages")))


def _names(node: Node | None) -> frozenset[str]:
    if node is None:
        return frozenset()
    # Node.string refuses an empty or blank name.
    names = [item.string() for item in node.items()]
    if len(set(names)) != len(names):
        raise node.error("must list distinct tool names")
    return frozenset(names)


def user_words(messages: Sequence[Mapping[str, object]], tools: UserTools = NO_USER_TOOLS) -> str:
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
    names = _call_names(messages) if tools.replies else {}
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        found = blocks(message)
        texts = [str(block["text"]) for block in found if "text" in block]
        if texts:
            return "\n".join(texts)
        for block in reversed(found):
            result = block.get("toolResult")
            if isinstance(result, Mapping) and _name_of(cast("Mapping[str, object]", result), names) in tools.replies:
                return _result_text(cast("Mapping[str, object]", result))
    return ""


def starts_turn(messages: Sequence[Mapping[str, object]], tools: UserTools = NO_USER_TOOLS) -> bool:
    """Return whether a call is the first of a turn, since its last message is the user's words.

    That is a user message with no tool result, or, with ``replies``, one that holds a result of a
    ``replies`` tool. The result of any other tool, such as a lookup's, continues the turn.

    Args:
        messages: The call's messages, as Strands messages.
        tools: The gates file's ``user_tools``.

    Returns:
        Whether the call starts a turn.
    """
    if not messages or messages[-1].get("role") != "user":
        return False
    results = [
        cast("Mapping[str, object]", block["toolResult"])
        for block in blocks(messages[-1])
        if isinstance(block.get("toolResult"), Mapping)
    ]
    if not results:
        return True
    names = _call_names(messages) if tools.replies else {}
    return any(_name_of(result, names) in tools.replies for result in results)


def answers_turn(step: str | tuple[str, Mapping[str, object]], tools: UserTools = NO_USER_TOOLS) -> bool:
    """Return whether the LLM's step answers its turn: a text answer, or a call of a ``messages`` tool.

    Args:
        step: The step, the LLM's text or its first tool call, as the tool's name and its arguments.
        tools: The gates file's ``user_tools``.

    Returns:
        Whether the step ends the turn.
    """
    return isinstance(step, str) or step[0] in tools.messages


def _call_names(messages: Sequence[Mapping[str, object]]) -> dict[str, str]:
    """Return the name of each tool call the messages hold, by its ``toolUseId``."""
    names: dict[str, str] = {}
    for message in messages:
        for block in blocks(message):
            use = block.get("toolUse")
            if isinstance(use, Mapping):
                found = cast("Mapping[str, object]", use)
                if found.get("toolUseId"):
                    names[str(found["toolUseId"])] = str(found.get("name", ""))
    return names


def _name_of(result: Mapping[str, object], names: Mapping[str, str]) -> str | None:
    return names.get(str(result.get("toolUseId", "")))


def _result_text(result: Mapping[str, object]) -> str:
    parts = cast("Sequence[object]", result.get("content", []))
    found = [cast("Mapping[str, object]", part) for part in parts if isinstance(part, Mapping)]
    return "\n".join(str(part["text"]) for part in found if "text" in part)
