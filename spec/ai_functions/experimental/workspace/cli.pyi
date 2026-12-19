"""The ``ai-workspace`` command."""

from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast
from . import claude_code, repos, sessions, updates
from . import harness as harnesses
from .repos import WorkspaceError

COMMAND: str
HARNESSES_FILE: str
NATIVE_HOOK: str
NO_TERMINAL: str

def main(argv: list[str] | None = ...) -> int:
    """Run the command line; returns the exit code."""
    ...

def native_hook() -> int:
    """``native-hook``: what the Claude Code harness's hooks run, their JSON on stdin (``claude_code.native_hook``).

    It never blocks or fails a session, so it returns 0 always: it's handled before argparse, so no
    argument makes it exit otherwise, and whatever goes wrong is caught. It prints only what Claude
    Code is meant to read (``SessionStart``'s line and context), never anything on stderr.
    """
    ...

NAME_CHARS: frozenset[str]
CONFIG_TEMPLATE: str
