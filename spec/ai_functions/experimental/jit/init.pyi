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

from .config import CONFIG_FILE as CONFIG_FILE
from dataclasses import dataclass
from pathlib import Path

TEMPLATES: str
"""The package's folder of templates."""
BACKENDS: tuple[str, ...]
"""The ways ``init`` writes the backend file, one of which it needs."""
FILES: dict[str, str]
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
    hmf_dir: str | None = ...
    host: str | None = ...
    remote_root: str | None = ...
    image: str | None = ...
    file: Path | None = ...

def kind_name(kind: str) -> str:
    """Return how messages name a kind of backend, such as ``an ssh backend``.

    Args:
        kind: One of ``BACKENDS``.

    Returns:
        The name, with its article.
    """

def template(name: str) -> str:
    """Return the text of one of the package's templates.

    Args:
        name: The template's file name in ``templates/``, such as ``config.yaml``.

    Returns:
        Its text.
    """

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
