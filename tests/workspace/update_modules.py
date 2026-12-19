"""Update modules for the tests, loaded by ``entrypoint`` from ``ai-workspace.yaml``; each test sets ``PLAN``."""

from collections.abc import Callable
from pathlib import Path

from ai_functions.experimental.workspace import UpdateContext, UpdateModule, WorkspaceCopy

PLAN: dict[str, object] = {}
"""``write`` {path: text or bytes}, ``delete`` [paths], ``notes`` [texts], ``during`` (a callable), ``fail``."""
SEEN: dict[str, object] = {}
"""What the last run was given."""


async def scripted(copy: WorkspaceCopy, context: UpdateContext) -> WorkspaceCopy:
    SEEN.update(
        root=copy.root,
        base=copy.base,
        goal=context.goal,
        config=dict(context.config),
        frozen=context.frozen,
        traces=[t.id for t in context.traces()],
        two=[t.id for t in context.traces(limit=2)],
        of_s2=[t.id for t in context.traces(session="s2")],
        state=context.state,
        files=sorted(p.relative_to(copy.root).as_posix() for p in copy.root.rglob("*") if p.is_file()),
    )
    runs = context.state / "runs"
    runs.write_text(str(int(runs.read_text()) + 1 if runs.exists() else 1))
    if "fail" in PLAN:
        raise RuntimeError(str(PLAN["fail"]))
    for path in list(PLAN.get("delete", [])):  # type: ignore[call-overload]
        target = copy.root / path
        if target.is_symlink() or target.is_file():
            target.unlink()
    for path, text in dict(PLAN.get("write", {})).items():  # type: ignore[call-overload]
        (copy.root / path).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            (copy.root / path).write_bytes(text)
        else:
            (copy.root / path).write_text(text)
    for note in list(PLAN.get("notes", [])):  # type: ignore[call-overload]
        context.note(note)
    during = PLAN.get("during")
    if callable(during):
        during()
    return copy


async def elsewhere(copy: WorkspaceCopy, context: UpdateContext) -> WorkspaceCopy:
    """Builds a new copy beside the one it was given."""
    other = copy.root.parent / "other"
    other.mkdir()
    for path in copy.root.rglob("*"):
        if path.is_file():
            (other / path.relative_to(copy.root)).parent.mkdir(parents=True, exist_ok=True)
            (other / path.relative_to(copy.root)).write_bytes(path.read_bytes())
    (other / "INSTRUCTIONS.md").write_text("from another copy\n")
    return WorkspaceCopy(other, copy.base)


async def not_a_copy(copy: WorkspaceCopy, context: UpdateContext) -> object:
    return Path(copy.root)


SCRIPTED = UpdateModule("scripted", "2", scripted, "for the tests")
ELSEWHERE = UpdateModule("elsewhere", "1", elsewhere)
NOT_A_COPY = UpdateModule("not-a-copy", "1", not_a_copy)  # type: ignore[arg-type]
NOT_A_MODULE: Callable[..., object] = scripted
