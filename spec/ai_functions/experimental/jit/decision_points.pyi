"""The settings of each decision point, read from the JIT folder's ``decision_points.yaml``.

``decision_points.yaml`` holds what differs from one decision point to another. Its one section,
``points``, has an entry for each decision point, by name, with the question it asks, the live
settings of its own, and the recipe settings that differ for it, such as its acceptance rules. An
entry may be empty, for a decision point that asks its generic question with the live settings and
the recipe as they are:

.. code-block:: yaml

    points:
      next_step:
        question: What will the support agent do in its next step?
        audit_rate: 0.1
        acceptance: {gate_target: 0.9}
      route:

Every decision point shares ``config.yaml``'s ``live`` section, and an entry's own live settings
replace those settings for its decision point alone. A recipe setting in an entry replaces that
setting of the recipe's section, for the one decision point. An entry may change only the recipe's
known sections (``RECIPE_SECTIONS``), and ``DecisionPoints.check`` makes each decision point's recipe
once, so that a change that makes a recipe that isn't valid is found when the runner starts, rather
than at the decision point's first compile.
"""

from .config import (
    Config as Config,
    ConfigError as ConfigError,
    LIVE_KEYS as LIVE_KEYS,
    LiveSettings as LiveSettings,
    load_config as load_config,
    parse_live as parse_live,
)
from .decision.jobs import Recipe as Recipe, RecipeError as RecipeError
from .decision.settings import check_decision_point as check_decision_point
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

RECIPE_SECTIONS: tuple[str, ...]
"""The sections of the recipe whose settings a decision point's entry may change for it."""

@dataclass(frozen=True)
class PointSettings:
    """A decision point's own settings, from its entry in ``decision_points.yaml``.

    Args:
        name: The decision point's name.
        question: The question it asks, or ``None`` for its generic question.
        live: How its live version answers, which is ``config.yaml``'s ``live`` section with the
            entry's own live settings.
        recipe_changes: The recipe settings its entry changes, by section, as the entry writes them.
    """

    name: str
    question: str | None = ...
    live: LiveSettings = field(default_factory=LiveSettings)
    recipe_changes: Mapping[str, object] = ...
    def recipe(self, recipe: Recipe) -> Recipe:
        """Return the recipe this decision point compiles with, which is ``recipe`` with its entry's changes.

        A change to a section replaces the settings it names and keeps the section's others, so that
        ``acceptance: {gate_target: 0.9}`` keeps the recipe's other acceptance settings. A recipe with
        changes keeps them in its text, which each job folder keeps a copy of, so that a job folder
        shows the settings it was trained with.

        Args:
            recipe: The recipe that every decision point shares.

        Returns:
            ``recipe`` itself when the entry changes nothing, and otherwise a new recipe with the
            entry's changes.

        Raises:
            ConfigError: The changed recipe isn't valid, which the error names.
        """

@dataclass(frozen=True)
class DecisionPoints:
    """The settings of each decision point, from ``decision_points.yaml``.

    Args:
        points: Each decision point's settings, by name.
        where: The file's name, for error messages.
    """

    points: Mapping[str, PointSettings] = ...
    where: str = ...
    def point(self, name: str) -> PointSettings:
        """Return a decision point's settings.

        Args:
            name: The decision point's name.

        Returns:
            Its settings.

        Raises:
            ConfigError: The file has no entry for ``name``. The error lists the names it has.
        """
    def check(self, recipe: Recipe) -> None:
        """Make every decision point's recipe from ``recipe`` once, to find a change that isn't valid.

        Args:
            recipe: The recipe that every decision point shares.

        Raises:
            ConfigError: A decision point's changes make a recipe that isn't valid, which the error names.
        """

def load_decision_points(folder: Path, config: Config | None = None) -> DecisionPoints:
    """Read a JIT folder's ``decision_points.yaml``, or return no entries when the folder has none.

    Args:
        folder: The JIT folder.
        config: The folder's settings, or ``None`` to read them from its ``config.yaml``.

    Returns:
        The decision points, with ``config.yaml``'s live settings under each entry's own.

    Raises:
        ConfigError: The file can't be read, or it isn't valid, which the error names.
    """

def parse_decision_points(data: object, where: str, live: LiveSettings | None = None) -> DecisionPoints:
    """Return the decision points that a parsed ``decision_points.yaml`` gives.

    Args:
        data: The file's content, as YAML parses it, or ``None`` for an empty file.
        where: The file's name, for error messages.
        live: The live settings every decision point shares, or ``None`` for the defaults.

    Returns:
        The decision points.

    Raises:
        ConfigError: The file has a section other than ``points``, or an entry isn't valid.
    """
