"""``jit init``, which makes a JIT folder from the templates, with every setting written out.

``init`` writes ``config.yaml``, ``recipe.yaml``, ``decision_points.yaml``, ``backend.yaml``, and a
``.gitignore`` that keeps ``backend.yaml`` and ``state/`` out of git. The backend is a required
choice of four, with no default:

- ``local``, on this machine, which needs HMF's ``training/`` folder here (``--hmf-dir``), which
  ``init`` checks;
- ``ssh``, on another machine, which needs the machine (``--ssh``), the folder there to run jobs in
  (``--remote-root``), HMF's folder there (``--hmf-dir``), and an HMF image there (``--image``);
- ``manual``, which trains and serves by hand, from a ``README.md`` the runner writes in each job
  folder;
- a backend file that already exists (``--backend-file``), copied as it is.

Every other setting is written at its default, with a comment on each. ``init`` loads the backend
file it wrote before it finishes, so that a wrong path or a missing setting fails there, with the
backend's own message, rather than at the runner's first tick.

The templates are files of this package (``templates/``), read through ``importlib.resources``, as
installed code reads them.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from string import Template

from .config import CONFIG_FILE

_PACKAGE = __name__.rpartition(".")[0]

TEMPLATES = "templates"
"""The package's folder of templates."""

BACKENDS = ("local", "ssh", "manual", "file")
"""The ways ``init`` writes the backend file, one of which it needs."""

FILES = {
    CONFIG_FILE: "config.yaml",
    "recipe.yaml": "recipe.yaml",
    "decision_points.yaml": "decision_points.yaml",
    ".gitignore": "gitignore",
}
"""The files ``init`` writes besides the backend file, by their names in the JIT folder, with the template of each."""


class InitError(RuntimeError):
    """A JIT folder can't be made as asked, such as one that isn't empty, or a backend that doesn't load."""


@dataclass(frozen=True)
class Backend:
    """The backend ``init`` writes, one of ``BACKENDS``, with the settings it can't default.

    Args:
        kind: One of ``BACKENDS``.
        hmf_dir: HMF's ``training/`` folder, here for ``local``, or on the machine for ``ssh``.
        host: For ``ssh``, the machine, as ``ssh`` takes it, such as an alias of ``~/.ssh/config``.
        remote_root: For ``ssh``, the folder on the machine to run job folders in.
        image: For ``ssh``, the HMF image on the machine that jobs and servers run in.
        file: For ``file``, the backend file to copy.
    """

    kind: str
    hmf_dir: str | None = None
    host: str | None = None
    remote_root: str | None = None
    image: str | None = None
    file: Path | None = None


def kind_name(kind: str) -> str:
    """Return how messages name a kind of backend, such as ``an ssh backend``.

    Args:
        kind: One of ``BACKENDS``.

    Returns:
        The name, with its article.
    """
    return "a copied backend file" if kind == "file" else f"{'an' if kind == 'ssh' else 'a'} {kind} backend"


def template(name: str) -> str:
    """Return the text of one of the package's templates.

    Args:
        name: The template's file name in ``templates/``, such as ``config.yaml``.

    Returns:
        Its text.
    """
    return resources.files(_PACKAGE).joinpath(TEMPLATES, name).read_text(encoding="utf-8")


def backend_text(backend: Backend) -> str:
    """Return the backend file's text that ``init`` writes, with every setting at its default but the given ones.

    Args:
        backend: The backend.

    Returns:
        The text.

    Raises:
        InitError: The backend's kind isn't one of ``BACKENDS``, it lacks a setting it needs, or its
            file can't be read.
    """
    needs = {"local": ("hmf_dir",), "ssh": ("host", "remote_root", "hmf_dir", "image"), "manual": (), "file": ("file",)}
    if backend.kind not in needs:
        raise InitError(f"the backend is one of {', '.join(BACKENDS)}, got {backend.kind!r}")
    missing = [name for name in needs[backend.kind] if getattr(backend, name) is None]
    if missing:
        flags = ", ".join("--backend-file" if name == "file" else f"--{name.replace('_', '-')}" for name in missing)
        raise InitError(f"{kind_name(backend.kind)} needs {flags}")
    if backend.kind == "file":
        assert backend.file is not None
        try:
            return backend.file.expanduser().read_text(encoding="utf-8")
        except OSError as error:
            raise InitError(f"the backend file {backend.file} can't be read ({error})") from error
    values = {
        name: json.dumps(value)
        for name, value in (
            ("hmf_dir", backend.hmf_dir if backend.kind == "ssh" else _absolute(backend.hmf_dir)),
            ("host", backend.host),
            ("remote_root", backend.remote_root),
            ("image", backend.image),
        )
        if value is not None
    }
    return Template(template(f"backend_{backend.kind}.yaml")).substitute(values)


def init(folder: str | Path, backend: Backend) -> list[str]:
    """Make a JIT folder from the templates, with the backend asked for, and load the backend to check it.

    Args:
        folder: The JIT folder, which must not exist or be empty.
        backend: The backend.

    Returns:
        What ``init`` did, and what to do next, one line each.

    Raises:
        InitError: The folder isn't empty, the backend lacks a setting or doesn't load, or, for
            ``local``, HMF's folder doesn't exist. A folder ``init`` made is removed again then.
    """
    root = Path(folder)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise InitError(f"{root} isn't an empty folder, so init leaves it as it is")
    if backend.kind == "local" and backend.hmf_dir is not None:
        found = Path(str(_absolute(backend.hmf_dir)))
        if not (found / "scripts").is_dir() or not (found / "src" / "hmf").is_dir():
            raise InitError(
                f"{backend.hmf_dir} isn't HMF's training/ folder (it has no scripts/ and src/hmf/), which --hmf-dir "
                "names for a local backend. To get HMF, clone the Hybrid Model Factory repository on the machine "
                "that trains, install it as its README says, and pass its training/ folder"
            )
    text = backend_text(backend)
    made = not root.exists()
    root.mkdir(parents=True, exist_ok=True)
    try:
        for name, source in FILES.items():
            (root / name).write_text(template(source), encoding="utf-8")
        (root / "backend.yaml").write_text(text, encoding="utf-8")
        _load_backend(root / "backend.yaml")
    except BaseException:
        if made:
            shutil.rmtree(root, ignore_errors=True)
        else:
            for path in list(root.iterdir()):
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        raise
    kind = f"the backend file {backend.file}" if backend.kind == "file" else kind_name(backend.kind)
    return [
        f"made {root} with {', '.join(sorted([*FILES, 'backend.yaml']))}, from {kind}",
        f"next: wrap each run in `with jit.run({str(root)!r}, ...)`, and run "
        f"`python -m ai_functions.experimental.jit run {root}` beside it",
    ]


def _load_backend(path: Path) -> None:
    """Load a backend file as the runner does, its trainer and, but for ``manual``, its serving manager."""
    from .decision.jobs import ManualTrainer
    from .decision.serving import load_serving
    from .decision.trainers import load_trainer

    try:
        trainer = load_trainer(path)
        if not isinstance(trainer, ManualTrainer):
            load_serving(path)
    except Exception as error:
        raise InitError(f"the backend file doesn't load ({error})") from error


def _absolute(path: str | None) -> str | None:
    """Return a path of this machine with ``~`` expanded and made absolute, or ``None``."""
    return None if path is None else str(Path(path).expanduser().resolve())
