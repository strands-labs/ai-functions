"""Fixtures for every JIT test."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

import pytest

AGENT_PROGRAMS = ("claude", "codex", "opencode")
"""The coding agents' programs, which ``jit optimize`` checks for on the ``PATH`` before an update."""


@pytest.fixture(scope="session")
def agent_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a folder of stand-in coding agents, which exit at once, as no test starts one."""
    folder = tmp_path_factory.mktemp("agents")
    for name in AGENT_PROGRAMS:
        program = folder / name
        program.write_text("#!/bin/sh\nexit 0\n")
        program.chmod(0o755)
    return folder


@pytest.fixture(autouse=True)
def stand_in_agents(agent_bin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the stand-in coding agents on the ``PATH``, so that no test depends on the agents this machine has."""
    monkeypatch.setenv("PATH", f"{agent_bin}{os.pathsep}{os.environ['PATH']}")
    for cli in ("CLAUDE_CODE", "CODEX", "OPENCODE"):
        monkeypatch.delenv(f"AUTOHELIX_{cli}_CMD", raising=False)


@pytest.fixture(autouse=True)
def no_aws_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Refuse every AWS call a test makes, such as a labeler's on Bedrock, and fail the test that made one.

    A call refused this way may be caught where JIT treats a labeler or a model as down, so the test
    fails at its end, whatever the call's error led to. The processes a test starts, such as
    ``jit optimize``, get no AWS credentials, so none of them can make a call either.
    """
    import botocore.client

    for name in (
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    calls: list[str] = []

    def refuse(client: object, operation: str, params: object) -> NoReturn:
        calls.append(f"{client.meta.service_model.service_name} {operation}")  # type: ignore[attr-defined]
        raise RuntimeError(f"a test may not call AWS, but this one called {calls[-1]}")

    monkeypatch.setattr(botocore.client.BaseClient, "_make_api_call", refuse)
    yield
    assert calls == [], f"the test called AWS: {', '.join(calls)}"
