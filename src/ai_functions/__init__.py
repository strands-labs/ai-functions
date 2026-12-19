"""AI-enhanced functions and thread orchestration."""

# The exports load on first use (PEP 562), so that importing a light submodule, such as the
# ``ai-workspace`` command's hooks that Claude Code runs on every turn, doesn't load the rest.

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .ai_thread import (
        AIFunction,
        AIThread,
        DefaultSummarizationStrategy,
        SummarizationFailedError,
        SummarizationStrategy,
        ai_function,
    )
    from .connect import connect
    from .discovery import (
        CoordinatorAlreadyRunningError,
        NoCoordinatorError,
        RuntimeInfo,
        discover_coordinator,
    )
    from .handle import ThreadHandle
    from .memory import AgentCoreMemoryBackend, Frozen, JSONMemoryBackend, MemoryBackend, Procedural
    from .optimizer import TextGradOptimizer, build_graph, build_graph_from_result
    from .protocols import Coordinator, Spawnable, Thread
    from .runtime import (
        InMemoryCoordinator,
        LocalWorker,
        WorkerAdapter,
    )
    from .scope import scope
    from .serve import aserve, serve
    from .session import FileSessionStore, SessionData, SessionStore
    from .types import ParameterView, Result, Traceable
    from .utils import run_blocking

_EXPORTS: dict[str, str] = {
    "AIFunction": ".ai_thread",
    "AIThread": ".ai_thread",
    "DefaultSummarizationStrategy": ".ai_thread",
    "SummarizationFailedError": ".ai_thread",
    "SummarizationStrategy": ".ai_thread",
    "ai_function": ".ai_thread",
    "connect": ".connect",
    "CoordinatorAlreadyRunningError": ".discovery",
    "NoCoordinatorError": ".discovery",
    "RuntimeInfo": ".discovery",
    "discover_coordinator": ".discovery",
    "ThreadHandle": ".handle",
    "AgentCoreMemoryBackend": ".memory",
    "Frozen": ".memory",
    "JSONMemoryBackend": ".memory",
    "MemoryBackend": ".memory",
    "Procedural": ".memory",
    "TextGradOptimizer": ".optimizer",
    "build_graph": ".optimizer",
    "build_graph_from_result": ".optimizer",
    "Coordinator": ".protocols",
    "Spawnable": ".protocols",
    "Thread": ".protocols",
    "InMemoryCoordinator": ".runtime",
    "LocalWorker": ".runtime",
    "WorkerAdapter": ".runtime",
    "scope": ".scope",
    "aserve": ".serve",
    "serve": ".serve",
    "FileSessionStore": ".session",
    "SessionData": ".session",
    "SessionStore": ".session",
    "ParameterView": ".types",
    "Result": ".types",
    "Traceable": ".types",
    "run_blocking": ".utils",
}

__all__ = [
    "AgentCoreMemoryBackend",
    "ai_function",
    "AIFunction",
    "AIThread",
    "aserve",
    "build_graph",
    "build_graph_from_result",
    "connect",
    "Coordinator",
    "CoordinatorAlreadyRunningError",
    "DefaultSummarizationStrategy",
    "discover_coordinator",
    "FileSessionStore",
    "Frozen",
    "InMemoryCoordinator",
    "JSONMemoryBackend",
    "LocalWorker",
    "MemoryBackend",
    "NoCoordinatorError",
    "ParameterView",
    "Procedural",
    "Result",
    "run_blocking",
    "RuntimeInfo",
    "scope",
    "serve",
    "SessionData",
    "SessionStore",
    "Spawnable",
    "SummarizationFailedError",
    "SummarizationStrategy",
    "TextGradOptimizer",
    "Thread",
    "ThreadHandle",
    "Traceable",
    "WorkerAdapter",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is not None:
        value = getattr(importlib.import_module(module, __name__), name)
    elif importlib.util.find_spec(f"{__name__}.{name}") is not None:
        value = importlib.import_module(f"{__name__}.{name}")  # a subpackage, as the eager imports bound some
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


class _Package(types.ModuleType):
    """Keeps ``connect``, ``scope`` and ``serve`` the functions when their submodules load.

    Loading a submodule binds it on this package under its name, which would hide the function of
    the same name that the package exports (the eager imports used to bind the function after it).
    """

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, types.ModuleType) and value.__name__ == f"{__name__}.{name}" and name in _EXPORTS:
            value = getattr(value, name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package
