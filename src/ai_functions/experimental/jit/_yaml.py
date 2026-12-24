"""Reading JIT's YAML files, with each value's place in its file for error messages.

``load`` parses a file's text with YAML 1.2's booleans, in which only ``true`` and ``false`` are
booleans, so that options such as ``yes`` and ``no``, or ``on`` and ``off``, stay the strings they
are written as, and it refuses a mapping that repeats a key, such as a gate named twice. ``Node``
holds a parsed value with its place, such as ``gates.yaml: gates.route.options[0]``, and narrows it
to the kind of value a setting needs, refusing anything else with a ``ConfigError`` that names the
place.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from typing import cast

import yaml

from .config import ConfigError


class Node:
    """A parsed YAML value and its place in its file.

    Args:
        value: The value.
        where: Its place, such as ``gates.yaml: gates.route``.
    """

    def __init__(self, value: object, where: str) -> None:
        self.value: object = value
        self.where: str = where

    def error(self, message: str) -> ConfigError:
        """Return an error that names this value's place.

        Args:
            message: What is wrong.

        Returns:
            The error, for the caller to raise.
        """
        return ConfigError(f"{self.where}: {message}")

    def mapping(self, *, allowed: set[str] | None = None, required: set[str] | None = None) -> dict[str, object]:
        """Return the value as a mapping with string keys, refusing keys it doesn't allow and keys it lacks.

        Args:
            allowed: The keys it may have, or ``None`` for any.
            required: The keys it must have, or ``None`` for none.

        Returns:
            The mapping.

        Raises:
            ConfigError: The value isn't a mapping of string keys, or has a key outside ``allowed``,
                or lacks one of ``required``.
        """
        if not isinstance(self.value, Mapping):
            raise self.error(f"expected a mapping, got {_describe(self.value)}")
        found: dict[str, object] = {}
        for key, value in cast("Mapping[object, object]", self.value).items():
            if not isinstance(key, str):
                raise self.error(f"keys must be strings, got {key!r}")
            found[key] = value
        if allowed is not None:
            unknown = sorted(set(found) - allowed)
            if unknown:
                raise self.error(f"unknown key(s) {', '.join(unknown)}; expected some of {', '.join(sorted(allowed))}")
        if required is not None:
            missing = sorted(required - set(found))
            if missing:
                raise self.error(f"missing key(s) {', '.join(missing)}")
        return found

    def get(self, key: str) -> Node | None:
        """Return the value at a key of the mapping, or ``None`` when the key is absent or null.

        Args:
            key: The key.

        Returns:
            The value, with its place.

        Raises:
            ConfigError: The value isn't a mapping.
        """
        found = self.mapping()
        if found.get(key) is None:
            return None
        return Node(found[key], f"{self.where}.{key}")

    def entries(self) -> list[tuple[str, Node]]:
        """Return each key of the mapping with its value, in the file's order.

        Returns:
            The keys and their values, with their places.

        Raises:
            ConfigError: The value isn't a mapping.
        """
        return [(key, Node(value, f"{self.where}.{key}")) for key, value in self.mapping().items()]

    def items(self) -> list[Node]:
        """Return the items of the list, in their order.

        Returns:
            The items, with their places.

        Raises:
            ConfigError: The value isn't a list.
        """
        if not isinstance(self.value, list | tuple):
            raise self.error(f"expected a list, got {_describe(self.value)}")
        values = cast("list[object] | tuple[object, ...]", self.value)
        return [Node(value, f"{self.where}[{index}]") for index, value in enumerate(values)]

    def string(self) -> str:
        """Return the value as text that isn't empty.

        Returns:
            The text.

        Raises:
            ConfigError: The value isn't text, or is empty or blank.
        """
        if not isinstance(self.value, str):
            hint = ' (quote versions and dates, e.g. "0.4")' if isinstance(self.value, int | float | date) else ""
            raise self.error(f"expected a string, got {_describe(self.value)}{hint}")
        if not self.value.strip():
            raise self.error("must not be empty")
        return self.value

    def strings(self) -> tuple[str, ...]:
        """Return the value as a list of texts that aren't empty.

        Returns:
            The texts, in their order.

        Raises:
            ConfigError: The value isn't a list, or an item isn't text or is empty.
        """
        return tuple(item.string() for item in self.items())

    def choice(self, options: tuple[str, ...]) -> str:
        """Return the value as one of ``options``.

        Args:
            options: The texts it may be.

        Returns:
            The text.

        Raises:
            ConfigError: The value isn't one of them.
        """
        value = self.string()
        if value not in options:
            raise self.error(f"expected one of {', '.join(options)}, got {value!r}")
        return value


def load(text: str, name: str) -> object:
    """Parse a YAML file's text, with YAML 1.2's booleans, refusing a mapping that repeats a key.

    Args:
        text: The file's text.
        name: The file's name, for error messages.

    Returns:
        The parsed value.

    Raises:
        ConfigError: The text isn't valid YAML, or a mapping repeats a key.
    """
    # The loader is built and read directly, so that the YAML is read only with this SafeLoader.
    try:
        loader = _UniqueKeyLoader(text)
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()
    except yaml.YAMLError as error:
        raise ConfigError(f"{name}: not valid YAML ({error})") from error


def _describe(value: object) -> str:
    """Return what kind of value something is, for an error message."""
    if value is None:
        return "nothing"
    if isinstance(value, Mapping):
        return "a mapping"
    if isinstance(value, list):
        return "a list"
    return f"{type(value).__name__} {value!r}"


class _UniqueKeyLoader(yaml.SafeLoader):
    """A ``SafeLoader`` with YAML 1.2's booleans that refuses a mapping that repeats a key."""


_UniqueKeyLoader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag != "tag:yaml.org,2002:bool"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_UniqueKeyLoader.add_implicit_resolver(  # pyright: ignore[reportUnknownMemberType]
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[object, object]:
    """Build a mapping, refusing one that repeats a key or whose key is a list or a mapping."""
    seen: set[object] = set()
    for key_node, _ in node.value:
        key = cast("object", loader.construct_object(key_node, deep=deep))  # pyright: ignore[reportUnknownMemberType]
        try:
            hash(key)
        except TypeError:
            raise yaml.constructor.ConstructorError(
                None, None, "has a key that is a list or a mapping", key_node.start_mark
            ) from None
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"repeats the key {key!r}", key_node.start_mark)
        seen.add(key)
    return cast("dict[object, object]", dict(loader.construct_mapping(node, deep=deep)))


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
