"""A model call's state as a gate's decision model reads it, which is the call's messages as text, or the user's words.

A gate's ``state`` is ``messages``, for ``rendered``'s text of every message of the call, one line
per text, tool call, and tool result, or ``last_user_message``, for the user's newest words only
(see ``user_tools.user_words``). Gates at run time and backfill on recorded runs both read a call's
state with ``gate_state``, so that they agree.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import cast

from .expand import blocks
from .file import Gate
from .user_tools import user_words


def gate_state(gate: Gate, messages: Sequence[Mapping[str, object]]) -> str:
    """Return a model call's state as a gate's decision model reads it.

    Args:
        gate: The gate.
        messages: The call's messages, as Strands messages.

    Returns:
        The user's newest words under ``state: last_user_message``, and otherwise the text of every
        message (``rendered``).
    """
    if gate.state == "last_user_message":
        return user_words(messages, gate.user_tools)
    return rendered(messages)


def rendered(messages: Sequence[Mapping[str, object]]) -> str:
    """Return a call's messages as text, one line for each text, tool call, and tool result, in their order.

    Args:
        messages: The call's messages, as Strands messages.

    Returns:
        The text, as a gate's ``messages`` state reads.
    """
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", ""))
        for block in blocks(message):
            if "text" in block:
                lines.append(f"{role}: {block['text']}")
            elif "toolUse" in block:
                use = cast("Mapping[str, object]", block["toolUse"])
                arguments = json.dumps(use.get("input"), sort_keys=True, ensure_ascii=False)
                lines.append(f"{role} calls {use.get('name')}: {arguments}")
            elif "toolResult" in block:
                result = cast("Mapping[str, object]", block["toolResult"])
                parts = cast("Sequence[object]", result.get("content", []))
                found = [cast("Mapping[str, object]", part) for part in parts if isinstance(part, Mapping)]
                texts = [str(part["text"]) for part in found if "text" in part]
                lines.append(f"tool result: {' '.join(texts)}")
    return "\n".join(lines)
