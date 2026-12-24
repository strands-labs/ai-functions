"""``jit.status``, a JIT folder's structured, read-only status, and ``jit status``'s text, which comes from it."""

from pathlib import Path

from test_gates_runtime import OPTIONS, STEP, write_folder

from ai_functions.experimental import jit
from ai_functions.experimental.jit import review
from ai_functions.experimental.jit.decision.registry import FAILED, Registry, Version
from ai_functions.experimental.jit.gates import load_gates
from ai_functions.experimental.jit.quality import ANSWERING, SHADOW, OptionState, OptionStates, write_states
from ai_functions.experimental.jit.store import Store


def folder_with_versions(tmp_path: Path) -> tuple[Path, str]:
    folder = write_folder(tmp_path / "jit", {STEP: {"calls": "every_call", "options": OPTIONS}})
    loaded = load_gates(folder)
    assert loaded is not None
    fingerprint = loaded.gates[0].question.fingerprint
    with Registry.edit(Store(folder).models_dir, STEP) as registry:
        registry.versions.append(Version("v1", fingerprint, "base", "adapter", {}, None, 0, 0, "t", True))
        registry.activate("v1", fingerprint)
        registry.versions.append(
            Version("v2", fingerprint, "base", "adapter", {}, None, 0, 0, "t", None, stage="training")
        )
    return folder, fingerprint


def test_status_gives_versions_in_training_by_decision_point(tmp_path: Path) -> None:
    folder, _ = folder_with_versions(tmp_path)
    found = jit.status(folder)
    assert isinstance(found, jit.Status) and found.training == {STEP: ["v2"]}
    [point] = found.points
    assert (point.name, point.live, point.answers, point.training) == (STEP, "v1", True, ("v2",))


def test_jit_status_prints_lines_of_same_status_object(tmp_path: Path) -> None:
    folder, _ = folder_with_versions(tmp_path)
    Store(folder).propose({"gates.yaml": (folder / "gates.yaml").read_text() + "# a change\n"}, "notes")
    assert review.status(folder) == jit.status(folder).lines()
    lines = review.status(folder)
    assert f"  {STEP}  v1 live; training v2" in lines and lines[-2] == "pending proposals:"


def test_options_file_is_no_decision_point_of_its_own(tmp_path: Path) -> None:
    folder, fingerprint = folder_with_versions(tmp_path)
    options = {"ask_reboot": OptionState(ANSWERING, "now", "set by the test", cause="earned")}
    write_states(Store(folder).models_dir, STEP, OptionStates("v1", "t", fingerprint, options))
    assert [point.name for point in jit.status(folder).points] == [STEP]


def test_status_reads_folder_and_changes_nothing(tmp_path: Path) -> None:
    folder, _ = folder_with_versions(tmp_path)
    (folder / "gates.yaml").write_text((folder / "gates.yaml").read_text() + "# a hand edit\n")
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in folder.rglob("*") if path.is_file()}
    found = jit.status(folder)
    after = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in folder.rglob("*") if path.is_file()}
    assert after == before, "a status check writes nothing"
    assert found.unapplied is not None and found.unapplied != found.applied, "the hand edit isn't applied yet"


def test_status_shows_live_version_option_states_with_their_causes(tmp_path: Path) -> None:
    folder, fingerprint = folder_with_versions(tmp_path)
    options = {
        "ask_reboot": OptionState(ANSWERING, "now", "its picks agree", cause="earned"),
        "lookup_line": OptionState(SHADOW, "now", "its audits disagree", cause="sent_back"),
        "agent_tool": OptionState(SHADOW, "now", "shadow: always", pinned=True, cause="pinned"),
        "other_message": OptionState(SHADOW, "now", "a new version", cause="start"),
    }
    write_states(Store(folder).models_dir, STEP, OptionStates("v1", "t", fingerprint, options))
    [point] = jit.status(folder).points
    assert point.options == options
    lines = jit.status(folder).lines()
    at = lines.index(f"  {STEP}  v1 live; training v2")
    assert lines[at + 1 : at + 3] == [
        "    answering: ask_reboot",
        "    in shadow: lookup_line (sent back), agent_tool (shadow: always), other_message",
    ]


def test_status_leaves_out_option_states_of_another_version(tmp_path: Path) -> None:
    folder, fingerprint = folder_with_versions(tmp_path)
    options = {"ask_reboot": OptionState(ANSWERING, "now", "its picks agree", cause="earned")}
    write_states(Store(folder).models_dir, STEP, OptionStates("v0", "t", fingerprint, options))
    assert jit.status(folder).points[0].options == {}


def test_status_shows_block_of_failed_jobs_until_jit_resume_lifts_it(tmp_path: Path) -> None:
    folder, fingerprint = folder_with_versions(tmp_path)
    with Registry.edit(Store(folder).models_dir, STEP) as registry:
        for number in (3, 4, 5):
            registry.versions.append(
                Version(f"v{number}", fingerprint, "base", "adapter", {}, None, 0, 0, "t", False, stage=FAILED)
            )
    [point] = jit.status(folder).points
    assert point.failed_jobs == 3
    assert (
        "its last 3 jobs failed, so none is submitted until `jit resume` lifts the block"
        in jit.status(folder).lines()[2]
    )
    review.resume(folder, STEP)
    assert jit.status(folder).points[0].failed_jobs == 0
