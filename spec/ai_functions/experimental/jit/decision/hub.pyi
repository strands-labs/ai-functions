"""Resolving a base decision model on the Hugging Face Hub to a commit, and telling what kind of model it holds.

A recipe can name its base model on the Hub, by its id and a revision (``main`` by default). The
revision is resolved to its commit when a compile is planned, so that every job of a version, and
every recompile that continues its adapter, uses the very same checkpoint, even if ``main`` later
moves, and the registry records which one it was. The checkpoint is refused unless its files show
that it is one of these decision models, the only ones HMF can train:

- an HMF decision model, with its ``decision_prompt.json``, which HMF uses as it is
- a Strands Decider v1 checkpoint (``strands_decider_config.json``, or ``hobson_config.json``, and
  ``head.safetensors``, or ``slot_head.pt`` in older ones), which HMF's
  ``scripts/strands_to_hmf_decision.py`` converts
- a Strands Decider v2 checkpoint (``decision_config.json`` and ``readout.safetensors``), which
  HMF's ``scripts/strands_v2_to_hmf_decision.py`` converts

One small request is made to the Hub's model API, and, for a gated model, one more to check that
the token may download it. A v1 checkpoint's base model, which its conversion downloads too, is
checked the same way. The weights are downloaded later, by the machine that trains. Every request
goes to the address in ``HF_ENDPOINT`` (``https://huggingface.co`` by default). The token for private
and gated models is found as the Hub's own tools find it, in ``HF_TOKEN`` (or the older
``HUGGING_FACE_HUB_TOKEN``), or else in the file that ``huggingface-cli login`` writes
(``HF_TOKEN_PATH``, or ``token`` in ``HF_HOME``, ``~/.cache/huggingface`` by default).
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_ENDPOINT: str
"""The Hub's address when ``HF_ENDPOINT`` is not set."""

HMF: str
"""An HMF decision model, used as it is."""

STRANDS_V1: str
"""A Strands Decider v1 checkpoint, converted by HMF's ``scripts/strands_to_hmf_decision.py``."""

STRANDS_V2: str
"""A Strands Decider v2 checkpoint, converted by HMF's ``scripts/strands_v2_to_hmf_decision.py``."""

KINDS: tuple[str, ...]
"""The kinds of base model a compile can start from."""

MAX_NAME: int
"""The longest owner or model name the Hub allows."""

class HubError(ValueError):
    """A base model on the Hub cannot be found or read, or is not a decision model HMF can train."""

@dataclass(frozen=True)
class HubModel:
    """A base decision model on the Hub, at one commit.

    Args:
        repo_id: Its id on the Hub, such as ``StrandsAgents/strands-decider-E2B-gemma4-v2-2611``.
        revision: The revision it was asked for, such as ``main``.
        commit: The commit that revision was when it was resolved.
        kind: What it is, one of ``KINDS``.
        base: For a Strands Decider v1 checkpoint, the base model its conversion downloads, pinned
            as ``<id>@<commit>``, and ``None`` for other kinds.
    """

    repo_id: str
    revision: str
    commit: str
    kind: str
    base: str | None = None

    @property
    def pinned(self) -> str:
        """The model at its commit, as ``<id>@<commit>``, as the registry records a version's base model."""
        ...

def kind_of(files: set[str]) -> str | None:
    """Tell what kind of decision model a checkpoint with these files is.

    Args:
        files: The names of the checkpoint's files.

    Returns:
        One of ``KINDS``, or ``None`` when the checkpoint is none of them.
    """
    ...

def resolve(repo_id: str, revision: str = "main", *, timeout: float = 30.0) -> HubModel:
    """Resolve a model's revision to the commit it is now, and tell what kind of model it holds.

    Args:
        repo_id: The model's id on the Hub.
        revision: A branch, a tag, or a commit.
        timeout: The longest wait for the Hub, in seconds.

    Returns:
        The model at that commit.

    Raises:
        HubError: The id or revision is not valid, the Hub cannot be reached, the model or revision
            does not exist or needs a token, or the model is not a decision model HMF can train.
    """
    ...

def hub_token() -> str | None:
    """Find the Hub token in ``HF_TOKEN`` (or the older ``HUGGING_FACE_HUB_TOKEN``), or else in the login file.

    Like the Hub's own tools, ``hub_token`` looks for the login file that ``huggingface-cli login``
    writes, at ``HF_TOKEN_PATH``, or else ``token`` in ``HF_HOME``.

    Returns:
        The token, or ``None`` when neither the variables nor the login file holds one.
    """
    ...

def is_repo_id(value: object) -> bool:
    """Return whether a value is a model id that the Hub allows, ``owner/name`` with each part a valid name.

    Args:
        value: The value to check.

    Returns:
        ``True`` when ``value`` is a string of the form ``owner/name`` that the Hub would accept.
    """
    ...
