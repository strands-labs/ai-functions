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

import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import filelock

from .acceptance import AcceptanceResult
from .labels import DEFAULT_LABEL_POLICY
from .planner import CompilePlan, CompileState

TRAINING = "training"
"""The stage of a version whose job was submitted, and has not been judged yet."""

FAILED = "failed"
"""The stage of a version whose job failed, so it was never judged."""

REJECTED = "rejected"
"""The stage of a version that the acceptance check rejected."""

ACCEPTED = "accepted"
"""The stage of a version that the acceptance check accepted, and that is not live."""

LIVE = "live"
"""The stage of the live version."""

RETIRED = "retired"
"""The stage of an accepted version that was live until another version took its place."""

STOPPED = "stopped"
"""The stage of an accepted version that a person took down.

The loop never serves such a version unless a person makes it live again.
"""


SHELL_SAFE = re.compile(r"[\w./:@+=,~-]+")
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
        path = Path(models_dir) / f"{decision_point}.json"
        if not path.exists():
            return cls(path=path, decision_point=decision_point)
        content = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            path=path,
            decision_point=content["decision_point"],
            versions=[_checked(path, Version(**version)) for version in content["versions"]],
            active=content.get("active"),
            paused=bool(content.get("paused", False)),
            restored=content.get("restored"),
            resumed=content.get("resumed"),
            failures_lifted=content.get("failures_lifted"),
        )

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
        path = Path(models_dir) / f"{decision_point}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(str(path) + ".lock"):
            registry = cls.load(models_dir, decision_point)
            yield registry
            registry._write()

    def save(self) -> None:
        """Write the registry, under a file lock, by replacing its file at once.

        To change a registry that other processes may change too, use ``edit``, which also holds
        the lock while loading it.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(str(self.path) + ".lock"):
            self._write()

    def _write(self) -> None:
        content = {
            "decision_point": self.decision_point,
            "active": self.active,
            "paused": self.paused,
            "restored": self.restored,
            "resumed": self.resumed,
            "failures_lifted": self.failures_lifted,
            "versions": [asdict(version) for version in self.versions],
        }
        descriptor, temporary = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(content, file, ensure_ascii=False, indent=2)
        os.replace(temporary, self.path)

    def version(self, version_id: str) -> Version:
        """Return a version, by its id.

        Args:
            version_id: The version's id.

        Returns:
            The version.

        Raises:
            RegistryError: There is no such version.
        """
        for version in self.versions:
            if version.id == version_id:
                return version
        raise RegistryError(f"{self.decision_point!r} has no version {version_id}")

    def active_version(self) -> Version | None:
        """Return the live version, or ``None`` when none is live.

        Returns:
            The live version, or ``None`` when none is live.
        """
        return None if self.active is None else self.version(self.active)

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
        self.check_split_seed(fingerprint, split_seed)
        version = Version(
            id=self.next_version_id(),
            fingerprint=fingerprint,
            base_model=base_model,
            adapter=adapter,
            recipe=recipe,
            trigger=plan.trigger,
            compiled_at_session=plan.sessions,
            labels_at_compile=plan.labels,
            created_at=datetime.now(UTC).isoformat(),
            split_seed=split_seed,
            base_kind=base_kind,
            base_revision=base_revision,
            checkpoint_base=checkpoint_base,
            base_folder=base_folder,
            job=job,
            stage=TRAINING if job is not None else None,
        )
        self.versions.append(version)
        return version

    def next_version_id(self) -> str:
        """Return the id the next version added will have.

        Returns:
            The id, such as ``v3`` after two versions.
        """
        return f"v{len(self.versions) + 1}"

    def check_split_seed(self, fingerprint: str, split_seed: int) -> None:
        """Check that a new version of a question may split its labels with a seed, before anything is trained.

        Args:
            fingerprint: The fingerprint of the question.
            split_seed: The seed the new version would split its labels with.

        Raises:
            RegistryError: An earlier version of the same question used another seed.
            TypeError: ``split_seed`` is not an int.
        """
        if isinstance(split_seed, bool) or not isinstance(split_seed, int):
            raise TypeError(f"split_seed must be an int, got {split_seed!r}")
        pinned = self.split_seed(fingerprint)
        if pinned is not None and pinned != split_seed:
            raise RegistryError(
                f"the question {fingerprint} of {self.decision_point!r} splits its labels with the seed {pinned}, not "
                f"{split_seed} (a new seed would move rows already trained on into the calibration and held-out "
                "splits)"
            )

    def split_seed(self, fingerprint: str) -> int | None:
        """Return the seed a question's versions split their labels with, or ``None`` before a version records one.

        Args:
            fingerprint: The fingerprint of the question.

        Returns:
            The seed of the question's newest version that records one, or ``None``.
        """
        for version in reversed(self.versions):
            if version.fingerprint == fingerprint and version.split_seed is not None:
                return version.split_seed
        return None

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
        numbers = None if result.numbers is None else asdict(result.numbers)
        stage = self.version(version_id).stage
        kept = result.accepted and stage in (RETIRED, STOPPED)
        return self._update(
            version_id,
            accepted=result.accepted,
            acceptance={"reason": result.reason, "numbers": numbers},
            stage=stage if kept else ACCEPTED if result.accepted else REJECTED,
        )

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
        return self._update(version_id, accepted=False, acceptance={"reason": reason, "numbers": None}, stage=FAILED)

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
        return self._update(version_id, live_from_row=rows)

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
        version = self.version(version_id)
        return self._update(version_id, serve_failures=version.serve_failures + 1, serve_error=reason)

    def record_unjudged(self, version_id: str) -> Version:
        """Record that a version's finished job couldn't be judged, since its reports couldn't be read.

        Args:
            version_id: The version's id.

        Returns:
            The version, updated.

        Raises:
            RegistryError: There is no such version.
        """
        version = self.version(version_id)
        return self._update(version_id, judge_failures=version.judge_failures + 1)

    def training(self) -> list[Version]:
        """Return the versions whose jobs are still to be judged.

        Returns:
            The versions in the ``training`` stage, in the order they were trained.
        """
        return [version for version in self.versions if version.stage == TRAINING]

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
        return self._update(version_id, live_utilization=utilization)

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
        version = self.version(version_id)
        if not version.accepted:
            raise RegistryError(
                f"version {version_id} of {self.decision_point!r} was not accepted, so it cannot be activated"
            )
        if version.fingerprint != fingerprint:
            raise RegistryError(
                f"version {version_id} of {self.decision_point!r} was trained on the question {version.fingerprint}, "
                f"but the function now asks {fingerprint}, so it cannot be activated"
            )
        self._make_live(version_id)
        return self.version(version_id)

    def rollback(self, fingerprint: str) -> Version:
        """Make the accepted version before the live one, for the same question, live again.

        Args:
            fingerprint: The fingerprint of the decision point's current question.

        Returns:
            The version made live.

        Raises:
            RegistryError: No version is live, or no accepted version of this question came before it.
        """
        if self.active is None:
            raise RegistryError(f"{self.decision_point!r} has no live version to roll back from")
        position = [version.id for version in self.versions].index(self.active)
        for version in reversed(self.versions[:position]):
            if version.accepted and version.fingerprint == fingerprint:
                self._make_live(version.id)
                return self.version(version.id)
        raise RegistryError(f"{self.decision_point!r} has no accepted version before {self.active} to roll back to")

    def deactivate(self) -> None:
        """Take the live version down and pause the decision point, so that the LLM answers every call.

        The decision point stays paused, so the loop neither serves nor compiles, until a version is
        made live again (``activate`` or ``rollback``) or it is resumed (``resume``). The version taken
        down is ``stopped``, which the loop never serves unless a person makes it live again.
        """
        if self.active is not None:
            self._update(self.active, stage=STOPPED)
        self.active = None
        self.paused = True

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
        if version_id is not None and self.version(version_id).stage != STOPPED:
            raise RegistryError(f"version {version_id} of {self.decision_point!r} isn't stopped, so it isn't resumed")
        self.paused = False
        self.resumed = version_id

    def lift_failures(self, version_id: str) -> None:
        """Lift the block of failed jobs, so that the loop submits compiles again and counts failures anew.

        Args:
            version_id: The newest failed version, after which failures count again.

        Raises:
            RegistryError: The version doesn't exist, or didn't fail.
        """
        if self.version(version_id).stage != FAILED:
            raise RegistryError(f"version {version_id} of {self.decision_point!r} didn't fail, so no block is lifted")
        self.failures_lifted = version_id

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
        self.restored = fingerprint

    def _make_live(self, version_id: str) -> None:
        """Make a version the live one, and the one it replaces retired."""
        if self.active is not None and self.active != version_id:
            self._update(self.active, stage=RETIRED)
        self.active = version_id
        self.paused = False
        self.restored = None
        self.resumed = None
        self._update(version_id, stage=LIVE)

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
        versions = [
            version for version in self.versions if version.fingerprint == fingerprint and version.stage != FAILED
        ]
        if not versions:
            return CompileState()
        last = versions[-1]
        active = self.active_version()
        live = active is not None and active.fingerprint == fingerprint
        # When the last compile came after the live version's and was rejected, its labels are the ones
        # the next compile waits to grow past.
        rejected = live and last.id != active.id and last.stage == REJECTED
        return CompileState(
            compiled_at_session=last.compiled_at_session,
            labels_at_compile=(active if live else last).labels_at_compile,
            live=live,
            live_utilization=active.live_utilization if live else None,
            adapter=active.adapter if live else None,
            label_policy=_label_policy(active.recipe) if live else None,
            rejected_labels=last.labels_at_compile if rejected else None,
        )

    def _update(self, version_id: str, **changes: Any) -> Version:
        version = replace(self.version(version_id), **changes)
        self.versions = [version if v.id == version_id else v for v in self.versions]
        return version


def _label_policy(recipe: dict[str, Any]) -> str | None:
    """Return the label policy a version's recipe counted labels under, or ``None`` when the recipe does not say.

    A recipe without one used the default, ``all``. A recipe without a ``compile`` section is not one
    the registry can read, so its policy is unknown.
    """
    compile_rules = recipe.get("compile") if isinstance(recipe, dict) else None
    if not isinstance(compile_rules, dict):
        return None
    policy = compile_rules.get("label_policy", DEFAULT_LABEL_POLICY)
    return policy if isinstance(policy, str) else None


_VERSION_ID = re.compile(r"v[0-9]+")
_SCRIPT_FIELDS = ("base_model", "adapter", "base_folder", "checkpoint_base")
"""The fields of a version that jobs and servers put in their scripts, unquoted."""


def _checked(path: Path, version: Version) -> Version:
    """Return a version read from a registry file, once its id and its scripts' fields are safe to use."""
    if not _VERSION_ID.fullmatch(version.id):
        raise RegistryError(f"{path}: the version id {version.id!r} isn't v and a number")
    for name in _SCRIPT_FIELDS:
        value = getattr(version, name)
        if value is not None and not SHELL_SAFE.fullmatch(str(value)):
            raise RegistryError(
                f"{path}: the {name} of {version.id}, {value!r}, holds a character that a shell reads, so it isn't used"
            )
    return version
