"""A Strands decision model served by Hybrid Model Factory's decision server.

``hmf decision-serve`` serves a trained decision model over HTTP, in the System One protocol
(``POST /v1/systemone``) that Strands' hosted decision models also use, but at an address of the
user's choosing and without an API key. ``HMFDecisionModel`` asks such a server questions through
Strands' ``DecisionModel`` interface, so the class can be used wherever Strands takes a decision
model.
"""

from __future__ import annotations

from typing import Any, Literal

from strands.decisions import DecisionInput, DecisionModel, DecisionResult, Question

SYSTEMONE_PATH: str
"""The path of the decision server's endpoint."""

PROVIDER_NAME: str
"""The provider name recorded in each result's metadata."""

HEALTH_PATH: str
"""The path at which the decision server describes the model it serves, with its window."""

SERVER_WINDOW: str
"""The ``max_len`` that reads the window from the server."""

HEALTH_TIMEOUT: float
"""The longest wait for ``/health``, in seconds, so that a hanging ``/health`` delays a call only this long."""

RETRIED_STATUSES: frozenset[int]
"""The ``/health`` statuses of a problem that may pass (a timeout, throttling, or a failure).

After one of them, the server is asked again at the next call.
"""

def trust_env(url: str) -> bool:
    """Return whether httpx may take proxy settings from the environment for a server's address.

    A decision server on this machine is reached directly, so that requests, which hold users'
    conversations, never pass through a proxy that ``HTTP_PROXY`` or the system's settings name.

    Args:
        url: The server's address, or one of its paths.

    Returns:
        ``False`` for a loopback address, and ``True`` otherwise.
    """
    ...

class HMFDecisionModel(DecisionModel):
    """A decision model served by ``hmf decision-serve``, or any server of the System One protocol.

    ``boolean`` questions are asked as ``noul`` questions, lists of choices as ``choice`` questions,
    and questions marked with ``"kind": "score"`` as ``score`` questions over their choices, lowest
    first. An answer is ``Uncertain`` when its confidence is below the question's minimum, as for
    Strands' other System One decision models, where the confidence of a ``noul`` answer is
    ``|2p - 1|``, and that of a ``choice`` or ``score`` answer is the server's. A question that
    allows ``Uncertain`` without its own minimum leaves the choice to the server's gate, when the
    served model was calibrated with one (its replies' ``take`` flag), and to
    ``default_min_confidence`` otherwise.

    ``ask`` raises ``httpx.HTTPError`` when the server cannot be reached or replies with an error
    status, ``ContextWindowOverflowException`` for status 413, ``ModelThrottledException`` for
    status 429, 503, or 529, ``ValueError`` for a request the server cannot be asked, and
    ``StructuredOutputException`` for a reply that does not answer the questions.

    Args:
        url: The server's address, such as ``http://127.0.0.1:8099``, with or without the
            ``/v1/systemone`` path.
        timeout: The longest wait for a reply, in seconds.
        default_min_confidence: The minimum confidence of an answer, in ``[0.0, 1.0]``, for
            questions that allow ``Uncertain`` without setting their own.
        max_len: The served model's window, in tokens, within which a long state is shortened
            before it is sent, by the same rule as the rows the model was trained on (see
            ``ai_functions.experimental.jit.decision.states``). ``"server"``, the default, reads it once from the
            server's ``/health`` (its ``max_length``), which, for a server started with
            ``--max_len auto``, is the model's own, the one its rows were exported with. A number
            sets it and must be the recipe's ``base_model.max_len``, and ``None`` sends every state
            as it is, which the server then shortens or refuses by its own rule. A server without
            ``/health`` is warned about once, and its states are sent as they are.

    Raises:
        ValueError: ``default_min_confidence`` is not a number in ``[0, 1]``, or ``max_len`` is not an
            integer of at least 1, ``"server"``, or ``None``.

    Example:
        decisions = HMFDecisionModel("http://127.0.0.1:8099")
        result = await decisions.ask(
            "My payouts have failed for three days.",
            {"team": {"question": "Which team should handle this?", "choices": ["billing", "sales"]}},
        )
    """

    url: str
    timeout: float
    default_min_confidence: float

    max_len: int | Literal["server"] | None

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 30.0,
        default_min_confidence: float = 0.5,
        max_len: int | Literal["server"] | None = "server",
    ) -> None: ...
    @property
    def endpoint(self) -> str:
        """The URL questions are sent to."""
        ...

    async def _ask(self, state: DecisionInput, questions: dict[str, Question], **kwargs: Any) -> DecisionResult:
        """Ask the server every question in one request, and read its answers."""
        ...
