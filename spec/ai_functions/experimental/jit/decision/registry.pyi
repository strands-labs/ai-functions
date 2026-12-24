"""The record of which of each decision point's model versions were trained, which were accepted, and which is live.

Each decision point has one JSON file, ``<models dir>/<decision point>.json``, which lists its
versions in the order they were trained, ``v1``, ``v2``, and so on, and marks one version as live.
Each version keeps the fingerprint of the question it was trained on, its base model, its adapter (a
path or a URI, which the registry never opens), its recipe, what the compile planner found when it
was planned, its acceptance, and its share of answered calls once it went live. Each version also
keeps the job that trained it and its stage (``training``, then ``failed``, ``rejected``, or
``accepted``, then ``live``, and ``retired`` once another took its place, or ``stopped`` once a
person took it down), so that a loop that stops and starts again finds where each compile is from
the record alone. Activating a version requires it to be accepted and trained on the decision
point's current question, so that a model never answers a question it was not trained on. Rolling
back activates the previous accepted version of that question.

``compile_state`` turns the record into the compile planner's ``CompileState``, so that the planner
learns from the registry when the last compile ran, how many labels it used, and how the live version
did. Writes take a file lock and replace the file at once, and ``Registry.edit`` holds the lock from
loading to saving, so that several processes can share a registry without losing changes.
"""

from __future__ import annotations

import re

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .acceptance import AcceptanceResult
from .planner import CompilePlan, CompileState

TRAINING: str
"""The stage of a version whose job was submitted, and has not been judged yet."""
FAILED: str
"""The stage of a version whose job failed, so it was never judged."""
REJECTED: str
"""The stage of a version that the acceptance check rejected."""
ACCEPTED: str
"""The stage of a version that the acceptance check accepted, and that is not live."""
LIVE: str
"""The stage of the live version."""
RETIRED: str
"""The stage of an accepted version that was live until another version took its place."""
STOPPED: str
"""The stage of an accepted version that a person took down.

The loop never serves such a version unless a person makes it live again.
"""

SHELL_SAFE: re.Pattern[str]
"""The characters a path or reference in a job's or server's script may have, so that it needs no quoting.

Use it with ``fullmatch``, so that a value can't end in a newline, which would split a command in two.
"""

class RegistryError(ValueError):
    """A version cannot be activated, rolled back to, or found."""

@dataclass(frozen=True)
class Version:
    """One trained version of a decision point's decision model.

    Args:
        id: The version's id, ``v1``, ``v2``, and so on, in the order versions were trained.
        fingerprint: The fingerprint of the question it was trained on.
        base_model: The base decision model its adapter was trained on.
        adapter: Where its adapter is, as a path or a URI.
        recipe: The recipe it was trained with.
        trigger: The compile planner's trigger that led to it.
        compiled_at_session: The number of sessions seen when its compile was planned.
        labels_at_compile: The labels counted when its compile was planned.
        created_at: When it was added, in UTC.
        accepted: Whether it was accepted, or ``None`` before its acceptance is recorded.
        acceptance: The acceptance check's reason and numbers, once recorded.
        live_utilization: Its share of answered calls after it went live, or ``None`` until that share
            is recorded.
        split_seed: The seed that assigned its labels' sessions to the training, calibration, and
            held-out splits, or ``None`` in a record that has none.
        base_kind: What its base model is (``hmf``, ``strands_v1``, or ``strands_v2``), or ``None``
            in a record that has none.
        base_revision: The Hub revision its base model was pinned from, such as ``main``, or
            ``None`` for a base named by its path.
        checkpoint_base: For a Strands Decider v1 base, the model it was converted from, pinned as
            ``<id>@<commit>``, and ``None`` otherwise.
        base_folder: The folder of its base model on the machine it was trained on, which its
            server loads, or ``None`` in a record that has none.
        job: The folder of the job that trained it, on this machine, or ``None``.
        stage: Where it is (``training``, ``failed``, ``rejected``, ``accepted``, ``live``,
            ``retired``, or ``stopped``), or ``None`` in a record that has none.
        live_from_row: How many of its question's rows were recorded when it went live, so that
            its share of answered calls is measured from there, or ``None``.
        serve_failures: How many times its server failed to start.
        serve_error: Why its server last failed to start, or ``None``.
        judge_failures: How many times its finished job's reports couldn't be read, so that it
            couldn't be judged yet.
    """

    id: str
    fingerprint: str
    base_model: str
    adapter: str
    recipe: dict[str, Any]
    trigger: str | None
    compiled_at_session: int
    labels_at_compile: int
    created_at: str
    accepted: bool | None = None
    acceptance: dict[str, Any] | None = None
    live_utilization: float | None = None
    split_seed: int | None = None
    base_kind: str | None = None
    base_revision: str | None = None
    checkpoint_base: str | None = None
    base_folder: str | None = None
    job: str | None = None
    stage: str | None = None
    live_from_row: int | None = None
    serve_failures: int = 0
    serve_error: str | None = None
    judge_failures: int = 0

@dataclass
class Registry:
    """The model versions of one decision point, kept in ``<models dir>/<decision point>.json``.

    Args:
        path: The registry's file.
        decision_point: The decision point's name.
        versions: Its versions, in the order they were trained.
        active: The id of the live version, or ``None`` when none is live.
        paused: Whether a person took its live version down (``deactivate``), so its LLM answers
            every call, and the loop neither serves nor compiles, until a version is made live again
            or it is resumed (``resume``).
        restored: The fingerprint of the question that a rollback of the gates file restored while no
            version was live, so that the loop serves that question's newest accepted or retired version
            (see ``restore``), or ``None``.
        resumed: The stopped version that ``jit resume`` asked the loop to serve again, or ``None``.
        failures_lifted: The newest failed version when a person lifted the block of failed jobs with
            ``jit resume`` (``lift_failures``), so that only the jobs that fail after it count toward
            the block, or ``None``.
    """

    path: Path
    decision_point: str
    versions: list[Version] = field(default_factory=list)
    active: str | None = None
    paused: bool = False
    restored: str | None = None
    resumed: str | None = None
    failures_lifted: str | None = None
    @classmethod
    def load(cls, models_dir: str | Path, decision_point: str) -> Registry:
        """Load the registry of a decision point, which is empty when it has no file yet.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point's name.

        Returns:
            The registry.

        Raises:
            RegistryError: A version's id isn't ``v`` and a number, or a path or reference that jobs
                and servers put in their scripts holds a character outside ``SHELL_SAFE``, such as a
                space or a quote.
        """
        ...

    @classmethod
    @contextmanager
    def edit(cls, models_dir: str | Path, decision_point: str) -> Iterator[Registry]:
        """Load a decision point's registry, let the caller change it, and save it, all under one lock.

        Holding the lock from loading to saving keeps two processes that change one registry at once
        from losing each other's changes, as loading and saving separately could.

        Args:
            models_dir: The folder of the registries.
            decision_point: The decision point's name.

        Yields:
            The registry, which is saved when the ``with`` block ends without an error.
        """
        ...

    def save(self) -> None:
        """Write the registry, under a file lock, by replacing its file at once.

        To change a registry that other processes may change too, use ``edit``, which also holds
        the lock while loading it.
        """
        ...

    def version(self, version_id: str) -> Version:
        """Return a version, by its id.

        Args:
            version_id: The version's id.

        Returns:
            The version.

        Raises:
            RegistryError: There is no such version.
        """
        ...

    def active_version(self) -> Version | None:
        """Return the live version, or ``None`` when none is live.

        Returns:
            The live version, or ``None`` when none is live.
        """
        ...

    def add_version(
        self,
        fingerprint: str,
        base_model: str,
        adapter: str,
        recipe: dict[str, Any],
        plan: CompilePlan,
        split_seed: int,
        base_kind: str | None = None,
        base_revision: str | None = None,
        checkpoint_base: str | None = None,
        base_folder: str | None = None,
        job: str | None = None,
    ) -> Version:
        """Add a newly trained version, which is not accepted until its acceptance is recorded.

        A question's versions all split their labels with one seed, so that rows an earlier version
        trained on never move into a later one's calibration or held-out split. A new question
        starts again, with new labels, and may use another seed.

        Args:
            fingerprint: The fingerprint of the question it was trained on.
            base_model: The base decision model.
            adapter: Where its adapter is.
            recipe: The recipe it was trained with.
            plan: The compile planner's plan that led to it.
            split_seed: The seed that assigned its labels' sessions to splits.
            base_kind: What its base model is, or ``None`` when it is not known.
            base_revision: The Hub revision its base model was pinned from, or ``None``.
            checkpoint_base: For a Strands Decider v1 base, the model it was converted from, pinned as
                ``<id>@<commit>``, or ``None``.
            base_folder: The folder of its base model on the machine it trains on, or ``None``.
            job: The folder of the job that trains it, on this machine, which makes its stage
                ``training``, or ``None``.

        Returns:
            The new version.

        Raises:
            RegistryError: An earlier version of the same question used another seed.
            TypeError: ``split_seed`` is not an int.
        """
        ...

    def next_version_id(self) -> str:
        """Return the id the next version added will have.

        Returns:
            The id, such as ``v3`` after two versions.
        """
        ...

    def check_split_seed(self, fingerprint: str, split_seed: int) -> None:
        """Check that a new version of a question may split its labels with a seed, before anything is trained.

        Args:
            fingerprint: The fingerprint of the question.
            split_seed: The seed the new version would split its labels with.

        Raises:
            RegistryError: An earlier version of the same question used another seed.
            TypeError: ``split_seed`` is not an int.
        """
        ...

    def split_seed(self, fingerprint: str) -> int | None:
        """Return the seed a question's versions split their labels with, or ``None`` before a version records one.

        Args:
            fingerprint: The fingerprint of the question.

        Returns:
            The seed of the question's newest version that records one, or ``None``.
        """
        ...

    def record_acceptance(self, version_id: str, result: AcceptanceResult) -> Version:
        """Record whether a version was accepted, with the acceptance check's reason and numbers.

        An accepted version that was rolled back from (``retired``) or taken down (``stopped``)
        keeps its stage when the check accepts it again, so that judging it again never undoes a
        rollback or a stop. A version that the check rejects becomes ``rejected``, whatever its stage.

        Args:
            version_id: The version's id.
            result: The acceptance check's result.

        Returns:
            The version, updated.

        Raises:
            RegistryError: There is no such version.
        """
        ...

    def record_failure(self, version_id: str, reason: str) -> Version:
        """Record that a version's job failed, so it is never judged or made live.

        Args:
            version_id: The version's id.
            reason: Why the job failed.

        Returns:
            The version, updated.

        Raises:
            RegistryError: There is no such version.
        """
        ...

    def record_went_live(self, version_id: str, rows: int) -> Version:
        """Record how many rows of a version's question there were when it went live.

        The version's share of answered calls is measured from there.

        Args:
            version_id: The version's id.
            rows: The rows of the version's question recorded when it went live.

        Returns:
            The version, updated.

        Raises:
            RegistryError: There is no such version.
        """
        ...

    def record_serve_failure(self, version_id: str, reason: str) -> Version:
        """Record that a version's server failed to start, and why.

        Args:
            version_id: The version's id.
            reason: Why the server failed to start.

        Returns:
            The version, updated.

        Raises:
            RegistryError: There is no such version.
        """
        ...

    def record_unjudged(self, version_id: str) -> Version:
        """Record that a version's finished job couldn't be judged, since its reports couldn't be read.

        Args:
            version_id: The version's id.

        Returns:
            The version, updated.

        Raises:
            RegistryError: There is no such version.
        """
        ...

    def training(self) -> list[Version]:
        """Return the versions whose jobs are still to be judged.

        Returns:
            The versions in the ``training`` stage, in the order they were trained.
        """
        ...

    def record_live_utilization(self, version_id: str, utilization: float) -> Version:
        """Record a live version's share of answered calls after it went live, which the planner compares against.

        Args:
            version_id: The version's id.
            utilization: The share of the calls it was asked that it answered.

        Returns:
            The version, updated.

        Raises:
            RegistryError: There is no such version.
        """
        ...

    def activate(self, version_id: str, fingerprint: str) -> Version:
        """Make a version the live one.

        Args:
            version_id: The version.
            fingerprint: The fingerprint of the decision point's current question.

        Returns:
            The version.

        Raises:
            RegistryError: The version was not accepted, or was trained on another question.
        """
        ...

    def rollback(self, fingerprint: str) -> Version:
        """Make the accepted version before the live one, for the same question, live again.

        Args:
            fingerprint: The fingerprint of the decision point's current question.

        Returns:
            The version made live.

        Raises:
            RegistryError: No version is live, or no accepted version of this question came before it.
        """
        ...

    def deactivate(self) -> None:
        """Take the live version down and pause the decision point, so that the LLM answers every call.

        The decision point stays paused, so the loop neither serves nor compiles, until a version is
        made live again (``activate`` or ``rollback``) or it is resumed (``resume``). The version taken
        down is ``stopped``, which the loop never serves unless a person makes it live again.
        """
        ...

    def resume(self, version_id: str | None = None) -> None:
        """Let the loop compile and serve again after a pause, and serve a stopped version again if asked.

        Without ``version_id``, no version is made live, and the version that was taken down stays
        ``stopped``, so that the loop serves the next version that is accepted. With it, the loop
        serves that stopped version again (``resumed``), whose options start in shadow (see
        ``ai_functions.experimental.jit.quality``), until a version goes live.

        Args:
            version_id: A stopped version to serve again, or ``None``.

        Raises:
            RegistryError: The version doesn't exist, or wasn't stopped.
        """
        ...

    def lift_failures(self, version_id: str) -> None:
        """Lift the block of failed jobs, so that the loop submits compiles again and counts failures anew.

        Args:
            version_id: The newest failed version, after which failures count again.

        Raises:
            RegistryError: The version doesn't exist, or didn't fail.
        """
        ...

    def restore(self, fingerprint: str | None) -> None:
        """Name the question that a rollback restored, or clear it, so that the loop serves the right version.

        With no version live, the loop serves only a newly accepted version, never a retired one,
        since a retired version may share the fault of the version stopped after it. A person who
        rolls the gates file back to an earlier question chose that question's versions, so the loop
        then serves its newest accepted or retired version, as after a rollback with a version of
        another question live. The name is cleared once a version goes live.

        Args:
            fingerprint: The restored question's fingerprint, or ``None`` to clear it.
        """
        ...

    def compile_state(self, fingerprint: str) -> CompileState:
        """Return the compile planner's state for the decision point's current question.

        Only the versions trained on that question count, so that a decision point whose question
        changed starts again from its first compile. Of those, only the versions that were judged
        count, since a version whose job failed says nothing about its labels
        (``ai_functions.experimental.jit.decision.loop`` waits out the cooldown after a failed job instead). With a
        version live, a newer version that was rejected gives the labels the next compile waits to
        grow past (``CompileRules.growth_after_rejected``).

        Args:
            fingerprint: The fingerprint of the decision point's current question.

        Returns:
            The state, which is the state before a first compile when no version of the question
            was judged.
        """
        ...
