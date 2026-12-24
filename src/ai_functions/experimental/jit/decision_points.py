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

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import yaml

from . import _yaml
from .config import LIVE_KEYS, Config, ConfigError, LiveSettings, load_config, parse_live
from .decision.jobs import Recipe, RecipeError
from .decision.settings import check_decision_point

RECIPE_SECTIONS = ("base_model", "compile", "recompile", "kl_weight", "acceptance", "train", "quality")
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
    question: str | None = None
    live: LiveSettings = field(default_factory=LiveSettings)
    recipe_changes: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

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
        if not self.recipe_changes:
            return recipe
        settings = recipe.as_mapping()
        for section, changes in self.recipe_changes.items():
            if isinstance(changes, Mapping):
                current = settings.get(section)
                settings[section] = {**(current if isinstance(current, Mapping) else {}), **changes}
            else:
                settings[section] = changes
        text = f"# The recipe with the changes of {self.name}'s entry in its decision points file.\n"
        text += yaml.safe_dump(settings, sort_keys=False)
        try:
            return Recipe.from_mapping(settings, text)
        except RecipeError as error:
            raise ConfigError(f"points.{self.name}: the recipe with its changes isn't valid ({error})") from error


@dataclass(frozen=True)
class DecisionPoints:
    """The settings of each decision point, from ``decision_points.yaml``.

    Args:
        points: Each decision point's settings, by name.
        where: The file's name, for error messages.
    """

    points: Mapping[str, PointSettings] = field(default_factory=lambda: MappingProxyType({}))
    where: str = "decision_points.yaml"

    def point(self, name: str) -> PointSettings:
        """Return a decision point's settings.

        Args:
            name: The decision point's name.

        Returns:
            Its settings.

        Raises:
            ConfigError: The file has no entry for ``name``. The error lists the names it has.
        """
        found = self.points.get(name)
        if found is None:
            raise ConfigError(f"{self.where} has no entry for {name!r}, only for {sorted(self.points)}")
        return found

    def check(self, recipe: Recipe) -> None:
        """Make every decision point's recipe from ``recipe`` once, to find a change that isn't valid.

        Args:
            recipe: The recipe that every decision point shares.

        Raises:
            ConfigError: A decision point's changes make a recipe that isn't valid, which the error names.
        """
        for settings in self.points.values():
            try:
                settings.recipe(recipe)
            except ConfigError as error:
                raise ConfigError(f"{self.where}: {error}") from error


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
    settings = config or load_config(folder)
    path = folder / settings.decision_points
    if not path.exists():
        return DecisionPoints(where=settings.decision_points)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"{settings.decision_points}: can't be read ({error})") from error
    return parse_decision_points(_yaml.load(text, settings.decision_points), settings.decision_points, settings.live)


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
    if data is None:
        return DecisionPoints(where=where)
    top = _yaml.Node(data, where)
    top.mapping(allowed={"points"})
    points: dict[str, PointSettings] = {}
    entries = top.get("points")
    for name, entry in [] if entries is None else entries.entries():
        try:
            check_decision_point(name)
        except ValueError as error:
            raise entry.error(str(error)) from error
        points[name] = _point(name, entry, live or LiveSettings())
    return DecisionPoints(MappingProxyType(points), where)


def _point(name: str, entry: _yaml.Node, live: LiveSettings) -> PointSettings:
    """Return a decision point's settings from its entry."""
    if entry.value is None:
        return PointSettings(name, live=live)
    found = entry.mapping(allowed={"question", *LIVE_KEYS, *RECIPE_SECTIONS})
    question = entry.get("question")
    own = {key: value for key, value in found.items() if key in LIVE_KEYS}
    changes: dict[str, object] = {}
    for section in RECIPE_SECTIONS:
        node = entry.get(section)
        if node is not None:
            changes[section] = node.value if section == "kl_weight" else MappingProxyType(node.mapping())
    return PointSettings(
        name,
        None if question is None else question.string(),
        parse_live(own, entry.where, live),
        MappingProxyType(changes),
    )
