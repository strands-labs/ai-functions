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

import os
import re
from dataclasses import dataclass
from urllib.parse import quote

import httpx

DEFAULT_ENDPOINT = "https://huggingface.co"
"""The Hub's address when ``HF_ENDPOINT`` is not set."""

HMF = "hmf"
"""An HMF decision model, used as it is."""

STRANDS_V1 = "strands_v1"
"""A Strands Decider v1 checkpoint, converted by HMF's ``scripts/strands_to_hmf_decision.py``."""

STRANDS_V2 = "strands_v2"
"""A Strands Decider v2 checkpoint, converted by HMF's ``scripts/strands_v2_to_hmf_decision.py``."""

KINDS = (HMF, STRANDS_V1, STRANDS_V2)
"""The kinds of base model a compile can start from."""

MAX_NAME = 96
"""The longest owner or model name the Hub allows."""

_COMMIT = re.compile(r"[0-9a-f]{40}")
_NAME = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?")
_V1_CONFIGS = {"strands_decider_config.json", "hobson_config.json"}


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
        return f"{self.repo_id}@{self.commit}"


def kind_of(files: set[str]) -> str | None:
    """Tell what kind of decision model a checkpoint with these files is.

    Args:
        files: The names of the checkpoint's files.

    Returns:
        One of ``KINDS``, or ``None`` when the checkpoint is none of them.
    """
    if {"decision_config.json", "readout.safetensors"} <= files:
        return STRANDS_V2
    if files & {"head.safetensors", "slot_head.pt"} and files & _V1_CONFIGS:
        return STRANDS_V1
    if {"decision_prompt.json", "config.json"} <= files:
        return HMF
    return None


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
    if not is_repo_id(repo_id):
        raise HubError(
            "a model on the Hub is named as owner/name, each of letters, digits, -, _, and ., without -- or .., "
            f"not starting or ending with - or ., and at most {MAX_NAME} characters, got {repo_id!r}"
        )
    if not isinstance(revision, str) or not revision or any(c.isspace() for c in revision):
        raise HubError(f"a revision is a branch, a tag, or a commit, got {revision!r}")
    endpoint = os.environ.get("HF_ENDPOINT", DEFAULT_ENDPOINT).rstrip("/")
    token = hub_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    info, commit, names = _model_info(endpoint, repo_id, revision, headers, timeout, repo_id)
    kind = kind_of(names)
    if kind is None:
        raise HubError(
            f"{repo_id} at {commit} is neither an HMF decision model (with decision_prompt.json) nor a Strands "
            "Decider v1 checkpoint (strands_decider_config.json or hobson_config.json, and head.safetensors or "
            "slot_head.pt) or v2 checkpoint "
            "(decision_config.json and readout.safetensors), so HMF cannot train it"
        )
    if info.get("gated"):
        _check_gated_access(endpoint, repo_id, commit, _probe_file(kind, names), headers, timeout, repo_id)
    base = _check_v1_base(endpoint, repo_id, commit, names, headers, timeout) if kind == STRANDS_V1 else None
    return HubModel(repo_id=repo_id, revision=revision, commit=commit, kind=kind, base=base)


def _model_info(
    endpoint: str, repo_id: str, revision: str, headers: dict[str, str], timeout: float, label: str
) -> tuple[dict, str, set[str]]:
    """Read a model's info from the Hub's model API at a revision, as the reply, its commit, and its files."""
    url = f"{endpoint}/api/models/{repo_id}/revision/{quote(revision, safe='')}"
    try:
        response = httpx.get(url, headers=headers, timeout=timeout)
    except httpx.HTTPError as error:
        raise HubError(f"cannot reach the Hub at {endpoint} for {label} ({type(error).__name__})") from error
    if response.status_code in (401, 403):
        hint = (
            "since the token does not give access to it" if headers else "so set HF_TOKEN, or log in, if it is private"
        )
        raise HubError(f"the Hub refused access to {label} ({response.status_code}), {hint}")
    if response.status_code == 404:
        raise HubError(f"the Hub has no model {label} at the revision {revision!r}")
    if not response.is_success:
        raise HubError(f"the Hub replied to {label} with status {response.status_code}")
    try:
        info = response.json()
    except ValueError as error:
        raise HubError(f"the Hub's reply about {label} is not JSON") from error
    commit = info.get("sha") if isinstance(info, dict) else None
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise HubError(f"the Hub's reply about {label} has no commit")
    siblings = info.get("siblings")
    files = (
        {item.get("rfilename") for item in siblings if isinstance(item, dict)} if isinstance(siblings, list) else set()
    )
    return info, commit, {name for name in files if isinstance(name, str)}


def _check_v1_base(
    endpoint: str, repo_id: str, commit: str, files: set[str], headers: dict[str, str], timeout: float
) -> str:
    """Check that the base model of a Strands Decider v1 checkpoint can be downloaded, and return it pinned.

    A v1 checkpoint holds only its adapter and head, so its conversion downloads the base model too,
    at the revision the checkpoint records (``base_revision`` in its settings, or the
    ``base_model_revision`` of its ``provenance.json``, as HMF's converter reads them, or else
    ``main``). Checking it here, as for the checkpoint, makes a gated base without an accepted
    license fail when the job is written, rather than while it runs.
    """
    config_name = sorted(files & _V1_CONFIGS)[0]
    config = _read_file(endpoint, repo_id, commit, config_name, headers, timeout)
    base = config.get("base_model") if isinstance(config, dict) else None
    if not is_repo_id(base):
        raise HubError(f"{repo_id}'s {config_name} names no base model on the Hub (base_model), got {base!r}")
    revision = config.get("base_revision")
    if not revision and "provenance.json" in files:
        provenance = _read_file(endpoint, repo_id, commit, "provenance.json", headers, timeout)
        if isinstance(provenance, dict) and provenance.get("base_model") == base:
            revision = provenance.get("base_model_revision")
    revision = revision if isinstance(revision, str) and revision else "main"
    label = f"the base model {base} that {repo_id} was trained on"
    info, base_commit, _ = _model_info(endpoint, base, revision, headers, timeout, label)
    if info.get("gated"):
        _check_gated_access(endpoint, base, base_commit, "config.json", headers, timeout, label)
    return f"{base}@{base_commit}"


def _read_file(endpoint: str, repo_id: str, commit: str, name: str, headers: dict[str, str], timeout: float) -> object:
    """Read a small JSON file of a model on the Hub, at a commit."""
    url = f"{endpoint}/{repo_id}/resolve/{commit}/{quote(name)}"
    try:
        response = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    except httpx.HTTPError as error:
        raise HubError(f"cannot read {name} of {repo_id} ({type(error).__name__})") from error
    if not response.is_success:
        raise HubError(f"cannot read {name} of {repo_id} (status {response.status_code})")
    try:
        return response.json()
    except ValueError as error:
        raise HubError(f"{name} of {repo_id} is not JSON") from error


def hub_token() -> str | None:
    """Find the Hub token in ``HF_TOKEN`` (or the older ``HUGGING_FACE_HUB_TOKEN``), or else in the login file.

    Like the Hub's own tools, ``hub_token`` looks for the login file that ``huggingface-cli login``
    writes, at ``HF_TOKEN_PATH``, or else ``token`` in ``HF_HOME``.

    Returns:
        The token, or ``None`` when neither the variables nor the login file holds one.
    """
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        token = os.environ.get(name, "").strip()
        if token:
            return token
    path = os.environ.get("HF_TOKEN_PATH")
    if not path:
        home = os.environ.get("HF_HOME") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "huggingface"
        )
        path = os.path.join(home, "token")
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as file:
            token = file.read().strip()
    except OSError:
        return None
    return token or None


def _check_gated_access(
    endpoint: str, repo_id: str, commit: str, probe: str, headers: dict[str, str], timeout: float, label: str
) -> None:
    """Refuse a gated model that the token may not download, before its download fails on the machine that trains."""
    if not headers:
        raise HubError(
            f"{label} is gated, so accept its terms on the Hub, then set HF_TOKEN or log in with huggingface-cli"
        )
    url = f"{endpoint}/{repo_id}/resolve/{commit}/{quote(probe)}"
    try:
        response = httpx.head(url, headers=headers, timeout=timeout, follow_redirects=False)
    except httpx.HTTPError as error:
        raise HubError(f"cannot check access to the gated {label} ({type(error).__name__})") from error
    if response.status_code in (401, 403):
        raise HubError(
            f"{label} is gated, and the token may not download it ({response.status_code}), so accept its terms "
            "on the Hub with the account the token belongs to"
        )
    if response.status_code >= 400:
        raise HubError(f"cannot check access to the gated {label} (status {response.status_code})")


def _probe_file(kind: str, files: set[str]) -> str:
    """Pick a small file of the checkpoint, whose download shows whether the token has access to it."""
    if kind == STRANDS_V2:
        return "decision_config.json"
    if kind == STRANDS_V1:
        return sorted(files & _V1_CONFIGS)[0]
    return "decision_prompt.json"


def is_repo_id(value: object) -> bool:
    """Return whether a value is a model id that the Hub allows, ``owner/name`` with each part a valid name.

    Args:
        value: The value to check.

    Returns:
        ``True`` when ``value`` is a string of the form ``owner/name`` that the Hub would accept.
    """
    if not isinstance(value, str) or value.count("/") != 1:
        return False
    return all(
        len(part) <= MAX_NAME and _NAME.fullmatch(part) and "--" not in part and ".." not in part
        for part in value.split("/")
    )
