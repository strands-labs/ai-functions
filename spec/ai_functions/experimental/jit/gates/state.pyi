"""A model call's state as a gate's decision model reads it, which is the call's messages as text, or the user's words.

A gate's ``state`` is ``messages``, for ``rendered``'s text of every message of the call, one line
per text, tool call, and tool result, or ``last_user_message``, for the user's newest words only
(see ``user_tools.user_words``). Gates at run time and backfill on recorded runs both read a call's
state with ``gate_state``, so that they agree.
"""

from .expand import blocks as blocks
from .file import Gate as Gate
from .user_tools import user_words as user_words
from collections.abc import Mapping, Sequence

def gate_state(gate: Gate, messages: Sequence[Mapping[str, object]]) -> str:
    """Return a model call's state as a gate's decision model reads it.

    Args:
        gate: The gate.
        messages: The call's messages, as Strands messages.

    Returns:
        The user's newest words under ``state: last_user_message``, and otherwise the text of every
        message (``rendered``).
    """

def rendered(messages: Sequence[Mapping[str, object]]) -> str:
    """Return a call's messages as text, one line for each text, tool call, and tool result, in their order.

    Args:
        messages: The call's messages, as Strands messages.

    Returns:
        The text, as a gate's ``messages`` state reads.
    """
