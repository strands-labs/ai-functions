"""The runner, ``jit run``, whose ticks follow, judge, serve, and compile a JIT folder's decision points.

The trainer is the loop tests' stand-in, which writes job folders and finishes a job when a test says
so, and the serving manager is a stand-in that writes the serving files and keeps its servers in a
list, so that no test starts a training job or a server.
"""

import io
import json
import shlex
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from decision_helpers import FIXTURES, recipe_settings
from rich.console import Console
from test_decision_loop import FakeTrainer

from ai_functions.experimental import jit
from ai_functions.experimental.jit import review
from ai_functions.experimental.jit import runner as runner_module
from ai_functions.experimental.jit.decision.data import LLM_ROW, write_row
from ai_functions.experimental.jit.decision.labels import label_payload
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.experimental.jit.decision.registry import Registry
from ai_functions.experimental.jit.decision.serving import (
    ServedDecisionModel,
    ServingError,
    _write_serving,  # pyright: ignore[reportPrivateUsage]
    read_serving,
    stop_serving,
)
from ai_functions.experimental.jit.decision.serving import Serving as ServingRecord
from ai_functions.experimental.jit.gates.caps import caps_path, read_caps
from ai_functions.experimental.jit.runner import Runner, current_fingerprint, main, stored_question
from ai_functions.experimental.jit.runs import LiveVersion
from ai_functions.experimental.jit.store import Store, StoreError

QUESTION = question_for(Literal["billing", "technical", "sales"])
TRIAGE = "triage"

GATE = {
    "calls": "every_call",
    "options": [
        {"id": "ask_reboot", "tool_call": {"name": "send", "input": {"message": "Reboot?"}}, "max_fires": "learned"},
        {"id": "other_message", "labels": "other_answers"},
    ],
}


class Record:
    """A stand-in server's record, with the version it serves and when it retires."""

    def __init__(self, decision_point: str, version: str, retire_at: float | None = None) -> None:
        self.decision_point, self.version, self.retire_at = decision_point, version, retire_at


class StandInServing:
    """A serving manager that starts no server, keeps its servers in a list, and writes the serving files."""

    def __init__(self) -> None:
        self.records: list[Record] = []
        self.failing: set[str] = set()
        self.served: list[str] = []

    def serve(self, models_dir: Path, decision_point: str, version_id: str, fingerprint: str) -> ServingRecord:
        if version_id in self.failing:
            raise ServingError(f"{decision_point} {version_id} cannot be served (the server exited)")
        with Registry.edit(models_dir, decision_point) as registry:
            registry.activate(version_id, fingerprint)
            trained_at = registry.version(version_id).created_at
        serving = ServingRecord(
            decision_point,
            version_id,
            fingerprint,
            "http://127.0.0.1:1",
            2048,
            datetime.now(UTC).isoformat(),
            trained_at,
        )
        _write_serving(models_dir, serving)
        self.records = [record for record in self.records if record.decision_point != decision_point]
        self.records.append(Record(decision_point, version_id))
        self.served.append(version_id)
        return serving

    def servers(self, models_dir: Path, decision_point: str | None = None) -> list[Record]:
        return [record for record in self.records if decision_point in (None, record.decision_point)]

    def stop_servers(
        self, models_dir: Path, decision_point: str | None = None, version: str | None = None
    ) -> list[Record]:
        stopped = [
            record
            for record in self.records
            if decision_point in (None, record.decision_point) and version in (None, record.version)
        ]
        self.records = [record for record in self.records if record not in stopped]
        return stopped

    def tidy(self, models_dir: Path) -> list[Record]:
        return []


def write_folder(folder: Path, recipe: dict[str, object] | None = None) -> Path:
    """Write a JIT folder with a recipe whose first compile needs 100 labels, and a manual backend."""
    folder.mkdir(parents=True, exist_ok=True)
    settings = recipe_settings()
    settings["compile"] = {"first_labels": 100, "min_split_labels": 5, "cooldown_sessions": 5}
    settings.update(recipe or {})
    (folder / "recipe.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    (folder / "backend.yaml").write_text("kind: manual\n", encoding="utf-8")
    (folder / "config.yaml").write_text(yaml.safe_dump({"live": {"audit_rate": 0.0, "explore_rate": 0.0}}))
    return folder


def label(folder: Path, point: str, question: Any, sessions: range, label_of: Any = None) -> None:
    """Write two labels for each session, as a function's calls do."""
    for n in sessions:
        for m in range(2):
            value = label_of(n, m) if label_of else question.names[(n + m) % len(question.names)]
            payload = label_payload(point, point, question, f"Ticket {m} of session {n}", f"s-{n:04d}", value, None)
            write_row(Store(folder).data_dir, question, LLM_ROW, {**payload, "run": f"r-{n:04d}"})


def runner(folder: Path, **settings: Any) -> tuple[Runner, FakeTrainer, StandInServing, io.StringIO]:
    out = io.StringIO()
    trainer, serving = FakeTrainer(folder / "jobs"), StandInServing()
    found = Runner(folder, trainer=trainer, serving=serving, console=Console(file=out, width=200), **settings)
    return found, trainer, serving, out


def logged(folder: Path) -> list[dict[str, object]]:
    return [entry for entry in Store(folder).entries() if entry["kind"] != "unchecked_gates"]


def test_folder_without_recipe_compiles_nothing_and_says_so_once(tmp_path: Path) -> None:
    folder = tmp_path / "jit"
    folder.mkdir()
    found, _, _, _ = runner(folder)
    first, second = found.tick(), found.tick()
    assert len(first.lines) == 1 and "can't be read, so nothing compiles" in first.lines[0]
    assert second.lines == []


def test_function_with_enough_labels_is_compiled_judged_and_served(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    found, trainer, serving, _ = runner(folder)
    done = found.tick()
    assert done.points == [TRIAGE] and trainer.submitted == ["v1"] and done.training == {TRIAGE: ["v1"]}
    assert any("submitted" in line for line in done.lines)
    trainer.finish("v1")
    found.tick()
    assert serving.served == ["v1"] and read_serving(Store(folder).models_dir, TRIAGE).version == "v1"  # pyright: ignore[reportOptionalMemberAccess]
    assert [entry["kind"] for entry in logged(folder)][:2] == ["submitted", "accepted"]


def test_function_without_entry_compiles_with_defaults_and_is_said_once(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(10))
    found, _, _, _ = runner(folder)
    lines = found.tick().lines + found.tick().lines
    assert [line for line in lines if "has no entry" in line] == [
        f"{TRIAGE}  has no entry in decision_points.yaml, so it compiles with the defaults"
    ]


def test_finished_job_cost_is_logged_with_gpu_hours_and_dollars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = write_folder(tmp_path / "jit", {"cost": {"gpu_hour": 3.0}})
    label(folder, TRIAGE, QUESTION, range(50))
    monkeypatch.setattr(runner_module, "job_gpu_hours", lambda job: 0.5)
    found, trainer, _, _ = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    [accepted] = [entry for entry in logged(folder) if entry["kind"] == "accepted"]
    assert (accepted["gpu_hours"], accepted["dollars"]) == (0.5, 1.5)


def write_gates(folder: Path, checked: bool = True) -> str:
    text = yaml.safe_dump({"gates": {"next_step": GATE}}, sort_keys=False)
    (folder / "gates.yaml").write_text(text, encoding="utf-8")
    (folder / "decision_points.yaml").write_text(yaml.safe_dump({"points": {"next_step": {"question": "Next?"}}}))
    if checked:
        Store(folder).apply_gates(text)
    loaded = jit.gates.load_gates(folder)
    assert loaded is not None
    return loaded.gates[0].question.fingerprint


def gate_labels(folder: Path, fingerprint: str, sessions: range) -> None:
    """Write the labels of a gate's calls, whose sessions asked for a reboot once or twice."""
    loaded = jit.gates.load_gates(folder)
    assert loaded is not None
    question = loaded.gates[0].question
    assert question.fingerprint == fingerprint
    label(folder, "next_step", question, sessions, lambda n, m: "ask_reboot" if m == 0 or n % 2 else "other_message")


def test_submitted_gate_writes_its_learned_caps(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    fingerprint = write_gates(folder)
    gate_labels(folder, fingerprint, range(50))
    found, trainer, _, _ = runner(folder)
    done = found.tick()
    assert trainer.submitted == ["v1"]
    assert any("learned max_fires ask_reboot 2" in line for line in done.lines)
    version = Registry.load(Store(folder).models_dir, "next_step").version("v1")
    caps = read_caps(caps_path(Store(folder).models_dir, "next_step", "v1"), version.created_at)
    assert caps is not None and caps.options["ask_reboot"] == 2


def test_half_saved_gates_file_compiles_no_gate_keeps_its_server_and_leaves_runs_to_llm(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    fingerprint = write_gates(folder)
    gate_labels(folder, fingerprint, range(50))
    found, trainer, serving, _ = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    assert serving.served == ["v1"]
    # An editor is still saving a hand edit that adds an option, and a function has labels.
    saved = (folder / "gates.yaml").read_text()
    (folder / "gates.yaml").write_text(saved + "  - {id: ask_apn, reply: 'Please chec")
    label(folder, TRIAGE, QUESTION, range(50))
    serving.records.clear()
    done = found.tick()
    assert done.points == [TRIAGE] and trainer.submitted == ["v1", "v1"], "the function compiles, the gate doesn't"
    assert sum("the gates file can't be read, so no gate compiles" in line for line in done.lines) == 1
    assert any("next_step  the server of v1 is up again" in line for line in done.lines), "the gate's server is kept"
    assert Store(folder).is_applied(saved), "the half-saved file isn't applied"
    with jit.run(folder) as current:
        assert current.agent_gates("main", object()) is None, "a run on it leaves every gate to the LLM"
    assert not any("the gates file can't be read" in line for line in found.tick().lines), "said once"


def test_tick_checks_and_applies_hand_edit_so_runs_use_it(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    write_gates(folder, checked=False)
    found, _, _, _ = runner(folder)
    done = found.tick()
    assert done.lines[0].startswith("gates file ") and "applied, checked against no earlier gates file" in done.lines[0]
    assert done.points == ["next_step"]
    edited = (folder / "gates.yaml").read_text() + "# edited by hand\n"
    (folder / "gates.yaml").write_text(edited)
    with jit.run(folder) as current:
        assert current.agent_gates("main", object()) is None, "a run before the tick has no gates"
    done = found.tick()
    assert Store(folder).is_applied(edited) and any("next_step  unchanged" in line for line in done.lines)
    with jit.run(folder) as current:
        assert current.agent_gates("main", object()) is not None
    assert [entry["kind"] for entry in logged(folder)].count("gates_applied") == 2
    assert not any("applied" in line for line in found.tick().lines), "an applied file isn't checked again"


def test_held_gate_does_not_compile_and_others_do(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    fingerprint = write_gates(folder)
    gate_labels(folder, fingerprint, range(50))
    found, trainer, _, _ = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    moved = yaml.safe_dump({"gates": {"next_step": {**GATE, "calls": "every_turn"}}}, sort_keys=False)
    (folder / "gates.yaml").write_text(moved, encoding="utf-8")
    label(folder, TRIAGE, QUESTION, range(50))
    done = found.tick()
    assert any("next_step  held, so runs leave it out and it doesn't compile:" in line for line in done.lines)
    assert done.points == [TRIAGE], "the held gate compiles neither as a gate nor as a function"
    assert not any("next_step" in line for line in found.guard()), "nor does the guard judge it"
    assert not (Store(folder).models_dir / "next_step.options.json").exists()


def test_live_server_that_stopped_is_started_again_and_given_up_after_its_failures(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    found, trainer, serving, _ = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    serving.records.clear()
    lines = found.tick().lines
    assert any("the server of v1 is up again" in line for line in lines) and serving.served == ["v1", "v1"]
    serving.records.clear()
    serving.failing.add("v1")
    for _ in range(4):
        lines = found.tick().lines
    assert Registry.load(Store(folder).models_dir, TRIAGE).version("v1").serve_failures == 3
    assert any("doesn't start the server of v1 again, since it failed 3 times" in line for line in lines)


def test_first_tick_reuses_live_server_left_from_before_and_stops_others(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    first, trainer, serving, _ = runner(folder)
    first.tick()
    trainer.finish("v1")
    first.tick()
    serving.records.append(Record(TRIAGE, "v0"))
    again = Runner(folder, trainer=trainer, serving=serving, console=Console(file=io.StringIO()))
    lines = again.tick().lines
    assert f"{TRIAGE}  reuses the server of v1 left running from before" in lines
    assert any("stopped a server of v0 left running from before, since v1 is live" in line for line in lines)
    assert [record.version for record in serving.records] == ["v1"]


def test_stopping_runner_stops_its_servers_unless_it_keeps_them(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    found, trainer, serving, out = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    kept = Runner(folder, trainer=trainer, serving=serving, keep_serving=True, console=Console(file=io.StringIO()))
    kept.stop()
    assert [record.version for record in serving.records] == ["v1"]
    found.stop()
    assert serving.records == [] and "stopped the server of v1, since the runner stopped" in out.getvalue()


def test_failed_jobs_block_is_said_once_and_jit_resume_lifts_it(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    found, trainer, _, _ = runner(folder)
    lines: list[str] = []
    sessions = 50
    for version in ("v1", "v2", "v3"):
        lines += found.tick().lines
        assert trainer.submitted[-1] == version
        trainer.fail(version)
        lines += found.tick().lines
        label(folder, TRIAGE, QUESTION, range(sessions, sessions + 5))
        sessions += 5
    lines += found.tick().lines + found.tick().lines
    assert [line for line in lines if "jobs failed" in line] == [
        f"{TRIAGE}  its last 3 jobs failed, so no more are submitted until the machine that trains is checked and "
        f"`python -m ai_functions.experimental.jit resume {folder} {TRIAGE}` lifts the block"
    ], "said once"
    assert trainer.submitted == ["v1", "v2", "v3"]
    assert review.resume(folder, TRIAGE) == [
        f"{TRIAGE}  the block after 3 failed jobs is lifted, so it compiles again when due"
    ]
    assert logged(folder)[-1] | {"at": None} == {
        "at": None,
        "kind": "resumed",
        "point": TRIAGE,
        "version": None,
        "failures_lifted": "v3",
    }
    found.tick()
    assert trainer.submitted == ["v1", "v2", "v3", "v4"]
    trainer.fail("v4")
    found.tick()
    assert Registry.load(Store(folder).models_dir, TRIAGE).failures_lifted == "v3"
    with pytest.raises(review.ReviewError, match="isn't stopped, and no failed jobs block it"):
        review.resume(folder, TRIAGE)


def test_second_runner_of_folder_is_refused(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    found, _, _, _ = runner(folder)
    with Store(folder).runner_lock(), pytest.raises(StoreError):
        found.run_forever(ticks=1)


def test_second_jit_run_of_folder_is_refused_with_one_line_and_status_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = write_folder(tmp_path / "jit")
    with Store(folder).runner_lock():
        assert main([str(folder), "--once"]) == 1
    assert capsys.readouterr().err == f"jit run: another `jit run` already runs on {folder}\n"


def test_once_runs_one_tick(tmp_path: Path) -> None:
    made: list[dict[str, object]] = []

    class Counted:
        def __init__(self, folder: Path, **settings: object) -> None:
            made.append({"folder": folder, **settings})

        def run_forever(self, interval: float | None = None, ticks: int | None = None) -> None:
            made.append({"ticks": ticks})

    assert main([str(tmp_path), "--once", "--keep-serving"], runner=Counted) == 0  # pyright: ignore[reportArgumentType]
    assert made == [{"folder": tmp_path, "keep_serving": True}, {"ticks": 1}]


def test_runs_take_live_version_from_serving_file_pinned_so_stop_or_swap_ends_it_mid_run(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    found, trainer, serving, _ = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    with jit.run(folder) as current:
        model = current.served_model(TRIAGE, QUESTION.fingerprint)
        assert isinstance(model, ServedDecisionModel) and model.version == "v1"
        assert model.serves(QUESTION.fingerprint)
        stop_serving(Store(folder).models_dir, TRIAGE)
        assert not model.serves(QUESTION.fingerprint), "a stopped version stops answering at once"
    with jit.run(folder) as current:
        assert current.served_model(TRIAGE, QUESTION.fingerprint) is None
        assert current.served_model(TRIAGE, "another") is None


def test_evaluation_sessions_never_count_toward_compile(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    for n in range(10):
        with jit.run(folder, session=f"s-{n:04d}", evaluation=True):
            pass
    found, trainer, _, _ = runner(folder)
    found.tick()
    assert trainer.submitted == [], "the ten evaluation sessions leave 80 of the 100 labels"


def rows_of(folder: Path, fingerprint: str, count: int, start: int) -> None:
    path = folder / f"{fingerprint}.jsonl"
    with path.open("a") as file:
        for n in range(start, start + count):
            file.write(json.dumps({"type": "llm", "recorded_at": f"2026-12-19T10:{n // 60:02d}:{n % 60:02d}"}) + "\n")


def test_stray_writer_of_old_question_does_not_flip_function_question(tmp_path: Path) -> None:
    rows_of(tmp_path, "new", 60, 0)
    rows_of(tmp_path, "old", 1, 100)
    assert current_fingerprint(tmp_path) == "new"


def test_function_question_switches_once_new_fingerprint_holds_most_newest_rows(tmp_path: Path) -> None:
    rows_of(tmp_path, "old", 200, 0)
    rows_of(tmp_path, "new", 20, 200)
    assert current_fingerprint(tmp_path) == "old", "20 of the newest 50"
    rows_of(tmp_path, "new", 10, 220)
    assert current_fingerprint(tmp_path) == "new", "30 of the newest 50"
    assert current_fingerprint(tmp_path / "none") is None


def test_function_question_is_rebuilt_from_its_question_file_and_checked_by_fingerprint(tmp_path: Path) -> None:
    question = question_for(Literal["happy", "angry"])
    for found in (question, question_for(bool)):
        write_row(
            tmp_path, found, LLM_ROW, {"function_name": "f", "session": "s", "state": "x", "label": found.names[0]}
        )
        rebuilt = stored_question(tmp_path / "f" / f"{found.fingerprint}.question.json")
        assert rebuilt is not None and (rebuilt.fingerprint, rebuilt.names) == (found.fingerprint, found.names)
    moved = tmp_path / "f" / "0000000000000000.question.json"
    moved.write_text((tmp_path / "f" / f"{question.fingerprint}.question.json").read_text())
    assert stored_question(moved) is None, "a file whose question doesn't rebuild to its name is left out"


def test_swap_mid_run_ends_pinned_version_though_new_one_serves_same_question(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    found, trainer, _, _ = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    models = Store(folder).models_dir
    with jit.run(folder) as current:
        model = current.served_model(TRIAGE, QUESTION.fingerprint)
        assert model is not None and model.serves(QUESTION.fingerprint)  # pyright: ignore[reportAttributeAccessIssue]
        now = read_serving(models, TRIAGE)
        assert now is not None
        _write_serving(models, ServingRecord(TRIAGE, "v2", QUESTION.fingerprint, now.url, now.max_len, now.since, "t"))
        assert not model.serves(QUESTION.fingerprint), "the run's v1 ends at the swap, though v2 asks the same"  # pyright: ignore[reportAttributeAccessIssue]
        assert ServedDecisionModel(models, TRIAGE).serves(QUESTION.fingerprint), "a model that isn't pinned follows"


async def test_function_without_decision_model_asks_live_version_of_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_function import SetDecisionModel, mood

    folder = write_folder(tmp_path / "jit")
    asked: list[tuple[str, str]] = []

    def served(self: Any, decision_point: str, fingerprint: str) -> Any:
        asked.append((decision_point, fingerprint))
        return LiveVersion(SetDecisionModel(answer="happy"), "v1", fingerprint)

    monkeypatch.setattr(jit.Run, "function_version", served)
    classify = jit.function(mood())
    with jit.run(folder):
        assert await classify("Loved it.") == "happy"
    assert asked == [("classify", classify.question.fingerprint)]


def test_gate_whose_serving_file_names_version_of_another_question_has_no_live_version(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "jit")
    fingerprint = write_gates(folder)
    models = Store(folder).models_dir
    models.mkdir(parents=True)
    other = ServingRecord("next_step", "v1", "0" * 16, "http://127.0.0.1:1", 2048, "now", "t")
    _write_serving(models, other)
    with jit.run(folder) as current:
        gates = current.agent_gates("main", object())
        assert gates is not None and (gates.gates[0].version, gates.gates[0].decision_model) == (None, None)
    _write_serving(models, ServingRecord("next_step", "v1", fingerprint, "http://127.0.0.1:1", 2048, "now", "t"))
    with jit.run(folder) as current:
        gates = current.agent_gates("main", object())
        assert gates is not None and gates.gates[0].version == "v1"


def manual_folder(tmp_path: Path) -> Path:
    """Write a JIT folder whose backend is manual, so the runner writes job folders and serves nothing."""
    folder = write_folder(tmp_path / "jit")
    (folder / "backend.yaml").write_text("kind: manual\njobs_dir: state/jobs\n", encoding="utf-8")
    return folder


def finish_by_hand(folder: Path, version: str) -> Path:
    """Copy a job's reports into its folder, as a person does once the job ran on the machine that trains."""
    [job] = [path for path in Store(folder).jobs_dir.iterdir() if path.name.endswith(f"_{version}")]
    (job / "adapter").mkdir(exist_ok=True)
    (job / "reports").mkdir(exist_ok=True)
    reports = FIXTURES / "decision_reports"
    shutil.copy(reports / "decision_calibration.json", job / "adapter")
    shutil.copy(reports / "adapter_heldout.json", job / "reports")
    shutil.copy(reports / "base_heldout.json", job / "reports")
    return job


def test_manual_backend_writes_and_judges_jobs_serves_nothing_and_says_so_once(tmp_path: Path) -> None:
    folder = manual_folder(tmp_path)
    label(folder, TRIAGE, QUESTION, range(50))
    out = io.StringIO()
    found = Runner(folder, console=Console(file=out, width=200))
    done = found.tick()
    assert done.lines.count(runner_module.MANUAL_SERVES_NOTHING) == 1
    assert any(line.startswith(f"{TRIAGE}  v1 waits to be trained by hand, as ") for line in done.lines)
    job = finish_by_hand(folder, "v1")
    assert (job / "README.md").exists()
    done = found.tick()
    assert any("v1 accepted" in line for line in done.lines) and runner_module.MANUAL_SERVES_NOTHING not in done.lines
    assert not any(" error: " in line for line in done.lines), "nothing tries to serve or tidy servers"
    assert read_serving(Store(folder).models_dir, TRIAGE) is None, "a manual backend serves nothing"
    assert Registry.load(Store(folder).models_dir, TRIAGE).active is None
    found.stop()
    assert "couldn't be stopped" not in out.getvalue(), "stopping a manual runner stops no servers"


def test_manual_job_readme_names_its_point_and_version_and_its_serve_line_parses(tmp_path: Path) -> None:
    folder = manual_folder(tmp_path)
    label(folder, TRIAGE, QUESTION, range(50))
    Runner(folder, console=Console(file=io.StringIO())).tick()
    [job] = list(Store(folder).jobs_dir.iterdir())
    readme = (job / "README.md").read_text()
    assert readme.startswith(f"# Training {TRIAGE} v1 by hand")
    assert f"bash {job}/commands.sh" in readme and "hmf decision-serve" in readme and "--host 127.0.0.1" in readme
    assert "Keep the tunnel open while runs use the\n   version; if it closes, runs fall back to the LLM" in readme
    assert "$" + "point" not in readme and "$" + "version" not in readme
    [line] = [line.strip() for line in readme.splitlines() if "ai_functions.experimental.jit serve" in line]
    words = shlex.split(line)
    assert words[:4] == ["python", "-m", "ai_functions.experimental.jit", "serve"]
    parsed = review._parser("serve").parse_args(words[4:])  # pyright: ignore[reportPrivateUsage]
    assert (parsed.folder, parsed.point, parsed.version, parsed.url) == (folder, TRIAGE, "v1", "http://127.0.0.1:8100")


def live_version(folder: Path, point: str, question: Any, version: str, live: bool = True) -> None:
    """Add an accepted version of a question to a registry, and make it live if asked."""
    from ai_functions.experimental.jit.decision.registry import Version

    with Registry.edit(Store(folder).models_dir, point) as registry:
        registry.versions.append(Version(version, question.fingerprint, "base", "adapter", {}, None, 0, 0, "t", True))
        if live:
            registry.activate(version, question.fingerprint)


def poor_reward(folder: Path, point: str, question: Any) -> None:
    """Write rows and rewards in which the live version's runs did far worse than the explored sessions'."""
    path = Store(folder).data_dir / point / f"{question.fingerprint}.jsonl"
    with path.open("a") as file:
        for number in range(30):
            for side, reward in (("m", 0.0), ("e", 1.0)):
                run = f"{point}-{side}{number}"
                row = {"version": "v1", "session": run, "run": run, "recorded_at": "2026-12-19T00:00:00+00:00"}
                row |= {"type": "decision_model"} if side == "m" else {"type": "llm", "source": "exploration"}
                file.write(json.dumps(row) + "\n")
                record = Store(folder).runs_dir / f"{run}.jsonl"
                record.parent.mkdir(parents=True, exist_ok=True)
                lines = [{"kind": "run_started", "run": run, "session": run}, {"kind": "reward", "value": reward}]
                record.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_guard_gives_new_live_version_its_starting_states(tmp_path: Path) -> None:
    from ai_functions.experimental.jit.quality import read_states

    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(50))
    found, trainer, _, _ = runner(folder)
    found.tick()
    trainer.finish("v1")
    found.tick()
    lines = found.guard()
    assert lines and lines[0].startswith(f"{TRIAGE}  v1 starts with ")
    states = read_states(Store(folder).models_dir, TRIAGE)
    assert states is not None and states.version == "v1" and set(states.options) == set(QUESTION.names)
    assert found.guard() == [], "a version's states are written once"


def test_guard_stops_versions_while_tick_waits_on_slow_server_start_which_then_stays_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from ai_functions.experimental.jit.decision import serving as serving_module
    from ai_functions.experimental.jit.decision.serving import ServerRecord, ServingManager

    monkeypatch.setattr(serving_module, "check_server", lambda url, version, timeout=10.0: {})
    started, release = threading.Event(), threading.Event()

    class SlowServing(ServingManager):
        """A serving manager whose server start waits until the test releases it."""

        def check(self) -> None:
            self._checked = True

        def _start(self, models: Path, decision_point: str, version: Any) -> ServerRecord:
            started.set()
            assert release.wait(20)
            record = ServerRecord(decision_point, version.id, 8100, 0, None, "base", "adapter", "now")
            self._folder(models, record).mkdir(parents=True, exist_ok=True)
            return self._save(models, record)

        def _alive(self, record: ServerRecord) -> bool:
            return True

        def _stop(self, models: Path, record: ServerRecord) -> None:
            self._forget(models, record)

    other = question_for(Literal["yes", "no"])
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(5))
    label(folder, "urgent", other, range(5))
    live_version(folder, TRIAGE, QUESTION, "v1")
    live_version(folder, TRIAGE, QUESTION, "v2", live=False)
    live_version(folder, "urgent", other, "v1")
    poor_reward(folder, TRIAGE, QUESTION)
    poor_reward(folder, "urgent", other)
    serving = SlowServing(grace_seconds=0)
    found = Runner(folder, trainer=FakeTrainer(folder / "jobs"), serving=serving, console=Console(file=io.StringIO()))
    ticked: list[Any] = []
    ticking = threading.Thread(target=lambda: ticked.append(found.tick()))
    ticking.start()
    assert started.wait(10), "the tick is starting v2's server"
    guarded: list[list[str]] = []
    guarding = threading.Thread(target=lambda: guarded.append(found.guard()))
    guarding.start()
    guarding.join(10)
    assert not guarding.is_alive(), "the guard never waits on the tick's server start"
    assert sum(" stopped (the mean reward" in line for line in guarded[0]) == 2
    release.set()
    ticking.join(20)
    models = Store(folder).models_dir
    for point in (TRIAGE, "urgent"):
        registry = Registry.load(models, point)
        assert (registry.active, registry.paused) == (None, True), point
    assert Registry.load(models, TRIAGE).version("v2").stage != "live" and serving.servers(models, TRIAGE) == []
    assert any(f"{TRIAGE}  v2 not_served:" in line and "so it stays stopped" in line for line in ticked[0].lines)
    assert Registry.load(models, TRIAGE).version("v2").serve_failures == 0


def test_version_made_live_by_hand_is_replaced_by_newer_accepted_version_or_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_functions.experimental.jit.decision import serving as serving_module

    monkeypatch.setattr(serving_module, "check_server", lambda url, version, timeout=10.0: {})
    folder = write_folder(tmp_path / "jit")
    label(folder, TRIAGE, QUESTION, range(5))
    live_version(folder, TRIAGE, QUESTION, "v1", live=False)
    review.serve(folder, TRIAGE, "v1", "http://127.0.0.1:8100")
    assert Registry.load(Store(folder).models_dir, TRIAGE).active == "v1"
    live_version(folder, TRIAGE, QUESTION, "v2", live=False)
    found, _, serving, _ = runner(folder)
    found.tick()
    assert serving.served == ["v2"] and Registry.load(Store(folder).models_dir, TRIAGE).active == "v2"
    (folder / "backend.yaml").write_text("kind: manual\njobs_dir: state/jobs\n")
    review.stop(folder, TRIAGE)
    registry = Registry.load(Store(folder).models_dir, TRIAGE)
    assert (registry.active, registry.paused) == (None, True)
