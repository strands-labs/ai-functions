"""JIT's commands, run as ``python -m ai_functions.experimental.jit <command> ...``.

``run <folder>`` starts the runner of a JIT folder (see ``runner``), and ``optimize <folder>`` runs
one update of its gates now (see ``optimize.driver``). The others are the review commands (see
``review``), each with the folder first:

- ``init <folder> --local | --ssh HOST | --manual | --backend-file FILE`` makes a JIT folder;
- ``check <folder>`` checks its gates file and applies it, so that runs use it;
- ``diff``, ``approve``, and ``reject <folder> <id>`` review a proposal;
- ``rollback <folder> <hash>`` makes a kept gates file the gates file again;
- ``status <folder>`` and ``history <folder>`` show where things stand and the log;
- ``report <folder> [--json]`` reports what JIT did in each run and for each version (see ``report``);
- ``serve <folder> <point> <version> --url URL`` makes a version live on a server started by hand;
- ``stop`` and ``resume <folder> <point>`` take a live version down, and serve it again in shadow.
"""

from collections.abc import Sequence

COMMANDS: tuple[str, ...]
"""The commands, by name."""

def main(argv: Sequence[str] | None = None) -> int:
    """Run one of JIT's commands.

    Args:
        argv: The command and its arguments, or ``None`` for the process's.

    Returns:
        The exit status, 2 for a command that isn't one of ``COMMANDS``.
    """
