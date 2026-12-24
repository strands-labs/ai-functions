"""The review commands of a JIT folder, starting with ``jit check``, which checks the gates file and applies it.

Each test writes a JIT folder with a gates file, makes a gate's version live in its registry when it
needs one, and writes the run records the run-data rule reads by hand, so no test trains or
serves a model.
"""

import json
import threading
from pathlib import Path

import pytest
import yaml

from ai_functions.experimental import jit
from ai_functions.experimental.jit import review
from ai_functions.experimental.jit.__main__ import main
from ai_functions.experimental.jit.decision import serving as serving_module
from ai_functions.experimental.jit.decision.loop import newest_to_serve
from ai_functions.experimental.jit.decision.registry import Registry, Version
from ai_functions.experimental.jit.decision.serving import ServingError, read_serving
from ai_functions.experimental.jit.gates import load_gates
from ai_functions.experimental.jit.review import GATES_APPLIED, check
from ai_functions.experimental.jit.store import Store, StoreError, gates_hash

STEP = "next_step"
ROUTE = "route"
PHONE = "555-123-2002"

OPTIONS: list[dict[str, object]] = [
    {"id": "ask_reboot", "tool_call": {"name": "send_message_to_user", "input": {"message": "Please reboot."}}},
    {"id": "other_message", "labels": "other_answers"},
]


def gate(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


def write_gates(folder: Path, gates: dict[str, object], **settings: object) -> str:
    """Write a JIT folder's gates file, with a decision points entry for each gate, and return the file's text."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    text = yaml.safe_dump({"gates": gates}, sort_keys=False)
    (folder / "gates.yaml").write_text(text, encoding="utf-8")
    points = {"points": {name: {"question": "What does the agent do next?"} for name in gates}}
    (folder / "decision_points.yaml").write_text(yaml.safe_dump(points), encoding="utf-8")
    return text


def make_live(folder: Path, name: str, version: str = "v1") -> None:
    """Make a version of a gate's current question live in its registry."""
    loaded = load_gates(folder)
    assert loaded is not None
    [fingerprint] = [item.question.fingerprint for item in loaded.gates if item.gate.name == name]
    with Registry.edit(Store(folder).models_dir, name) as registry:
        registry.versions.append(Version(version, fingerprint, "base", "adapter", {}, None, 0, 0, "now", accepted=True))
        registry.activate(version, fingerprint)


def write_run(folder: Path, number: int, text: str, evaluation: bool = False) -> None:
    """Write a run's record whose user said ``text``, the runs' ids ordered by ``number``."""
    run = f"20261219-{number:06d}-aaaaaa"
    lines = [
        {"kind": "run_started", "at": "now", "run": run, "session": run, "evaluation": evaluation},
        {
            "kind": "model_call",
            "at": "now",
            "conversation": 1,
            "call": 1,
            "messages": [{"role": "user", "content": [{"text": text}]}],
            "reply": {},
            "answered_by": "llm",
        },
    ]
    path = Store(folder).runs_dir / f"{run}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def held(folder: Path) -> dict[str, tuple[str, ...]]:
    applied = Store(folder).applied()
    assert applied is not None
    return dict(applied.held)


def test_first_check_applies_gates_file_and_logs_it(tmp_path: Path) -> None:
    text = write_gates(tmp_path, {STEP: gate()})
    found = check(tmp_path)
    assert found.applied and found.hash == gates_hash(text) and Store(tmp_path).is_applied(text)
    assert found.lines() == [
        f"gates file {found.hash} applied, checked against no earlier gates file and the 0 newest runs:",
        f"  {STEP}  added, so it collects labels",
        "runs that start from now on use it",
    ]
    [entry] = [entry for entry in Store(tmp_path).entries() if entry["kind"] == GATES_APPLIED]
    assert (entry["gates"], entry["previous"], entry["held"]) == (found.hash, None, {})


def test_fixed_text_change_keeps_live_version_answering(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    fixed = [{**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Restart it."}}}]
    write_gates(tmp_path, {STEP: gate(options=[*fixed, OPTIONS[1]])})
    found = check(tmp_path)
    assert f"  {STEP}  fixed text changed (ask_reboot), and v1 keeps answering" in found.lines()
    assert found.held == {}


def test_question_change_says_whether_live_version_answers_new_question(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    write_gates(tmp_path, {STEP: gate(options=[*OPTIONS, {"id": "ask_apn", "reply": "Check the APN."}])})
    found = check(tmp_path)
    assert f"  {STEP}  its question changed, so its labels start over, and v1 no longer answers it" in found.lines()
    write_gates(tmp_path, {STEP: gate()})
    found = check(tmp_path)
    assert f"  {STEP}  its question changed, so its labels start over, and v1 answers it" in found.lines()


def test_moved_live_gate_is_held_until_moved_back(tmp_path: Path) -> None:
    placed = write_gates(tmp_path, {STEP: gate(), ROUTE: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    moved = write_gates(tmp_path, {STEP: gate(calls="every_turn"), ROUTE: gate(calls="every_turn")})
    found = check(tmp_path)
    assert list(found.held) == [STEP], "a gate without a live version may move"
    [reason] = found.held[STEP]
    assert reason.startswith(f"the gate {STEP} moved under its own name (calls changed) while v1 is live")
    assert f"  {STEP}  held, so runs leave it out and it doesn't compile:" in found.lines()
    assert Store(tmp_path).is_applied(moved), "the file is applied, with the gate held"
    write_gates(tmp_path, {STEP: gate(), ROUTE: gate(calls="every_turn")})
    found = check(tmp_path)
    assert found.held == {} and f"  {STEP}  moved (calls changed), and v1 keeps answering" in found.lines()
    assert not Store(tmp_path).is_applied(placed), "moving one gate back is a new file"


def test_moved_gate_edited_again_stays_held(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    write_gates(tmp_path, {STEP: gate(calls="every_turn")})
    check(tmp_path)
    write_gates(tmp_path, {STEP: gate(calls="every_turn", max_fires=3)})
    found = check(tmp_path)
    assert list(found.held) == [STEP], "the gate is still where v1 never answered"


def test_gate_moved_while_its_question_differs_is_held_once_question_is_back(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    other = [*OPTIONS, {"id": "ask_apn", "reply": "Check the APN."}]
    write_gates(tmp_path, {STEP: gate(options=other)})
    assert check(tmp_path).held == {}, "v1 doesn't answer another question, so nothing is held"
    write_gates(tmp_path, {STEP: gate(calls="every_turn", options=other)})
    assert check(tmp_path).held == {}
    write_gates(tmp_path, {STEP: gate(calls="every_turn")})
    assert list(check(tmp_path).held) == [STEP], "v1 answers its question again, at a place it never answered"


def test_version_that_went_live_after_gate_moved_answers_where_it_went_live(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    write_gates(tmp_path, {STEP: gate(calls="every_turn")})
    assert check(tmp_path).held == {}, "no version is live, so the gate may move"
    make_live(tmp_path, STEP)
    write_gates(tmp_path, {STEP: gate()})
    assert list(check(tmp_path).held) == [STEP], "moving it back to where v1 never answered holds it"


def test_new_live_version_answers_where_it_went_live_not_where_old_one_did(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    other = [*OPTIONS, {"id": "ask_apn", "reply": "Check the APN."}]
    write_gates(tmp_path, {STEP: gate(calls="every_turn", options=other)})
    assert check(tmp_path).held == {}, "a new question may move, since v1 doesn't answer it"
    make_live(tmp_path, STEP, "v2")
    write_gates(tmp_path, {STEP: gate(calls="every_turn", options=other, max_fires=3)})
    assert check(tmp_path).held == {}, "v2 went live at every_turn, so it answers there"


def test_renamed_gate_trains_anew_and_is_not_held(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    write_gates(tmp_path, {"next_turn": gate(calls="every_turn")})
    found = check(tmp_path)
    assert found.held == {}
    assert found.lines()[1:3] == [
        "  next_turn  added, so it collects labels",
        f"  {STEP}  removed, so v1 answers no more",
    ]


def test_hand_revert_to_older_kept_file_is_checked_again_against_what_is_live(tmp_path: Path) -> None:
    placed = write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    write_gates(tmp_path, {STEP: gate(calls="every_turn")})
    check(tmp_path)
    make_live(tmp_path, STEP)
    (tmp_path / "gates.yaml").write_text(placed, encoding="utf-8")
    assert not Store(tmp_path).is_applied(placed), "a kept file isn't applied until checked again"
    assert list(check(tmp_path).held) == [STEP]


def test_fixed_text_holding_run_data_is_held_unless_allowed(tmp_path: Path) -> None:
    leaky = [{"id": "ask_reboot", "reply": f"Is {PHONE} your number?"}, OPTIONS[1]]
    write_gates(tmp_path, {STEP: gate(options=leaky), ROUTE: gate()})
    write_run(tmp_path, 1, f"Hi, it's {PHONE}.", evaluation=True)
    found = check(tmp_path)
    assert list(found.held) == [STEP], "evaluation runs count too"
    assert (
        "a run's data in fixed text: the option ask_reboot of the gate next_step holds '555-123-2002'"
        in (found.held[STEP][0])
    )
    write_gates(tmp_path, {STEP: gate(options=leaky), ROUTE: gate()}, allowed_fixed_values=[PHONE])
    assert check(tmp_path).held == {}


def test_check_reads_only_newest_runs_and_says_how_many(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review, "CHECKED_RUNS", 2)
    write_gates(tmp_path, {STEP: gate(options=[{"id": "ask_reboot", "reply": f"Is {PHONE} yours?"}, OPTIONS[1]])})
    write_run(tmp_path, 1, f"Hi, it's {PHONE}.")
    write_run(tmp_path, 2, "Hi.")
    write_run(tmp_path, 3, "Hello.")
    found = check(tmp_path)
    assert found.held == {} and found.runs == 2, "the run with the number is older than the 2 newest"
    assert "and the 2 newest runs:" in found.lines()[0]
    write_run(tmp_path, 4, f"It's {PHONE} again.")
    (Store(tmp_path).runs_dir / "20261219-000003-aaaaaa.jsonl").write_text("not a record\n", encoding="utf-8")
    found = check(tmp_path)
    assert list(found.held) == [STEP] and (found.runs, found.unreadable) == (1, 1)
    assert "and the 1 newest run (1 of them couldn't be read):" in found.lines()[0]


def test_held_gate_is_left_out_of_runs_and_other_gates_stay(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate(), ROUTE: gate(agent="router")})
    check(tmp_path)
    make_live(tmp_path, STEP)
    write_gates(tmp_path, {STEP: gate(state="last_user_message"), ROUTE: gate(agent="router")})
    assert list(check(tmp_path).held) == [STEP]
    with jit.run(tmp_path) as current:
        assert current.agent_gates("main", object()) is None, "the held gate is left out"
        router = current.agent_gates("router", object())
        assert router is not None and [active.gate.name for active in router.gates] == [ROUTE]


def test_run_with_unreadable_applied_record_has_no_gates_and_goes_on(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    (Store(tmp_path).gates_dir / "applied.json").write_text("{", encoding="utf-8")
    with jit.run(tmp_path) as current:
        assert current.agent_gates("main", object()) is None


def test_invalid_gates_file_is_not_applied_and_earlier_one_stays_applied(tmp_path: Path) -> None:
    text = write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    (tmp_path / "gates.yaml").write_text(text + "  - {id: ask_apn, reply: 'Please chec", encoding="utf-8")
    found = check(tmp_path)
    assert not found.applied and found.error is not None and Store(tmp_path).is_applied(text)
    [line] = found.lines()
    assert line.startswith(f"the gates file {found.hash} isn't applied, since it isn't valid")
    assert line.endswith("so runs leave every gate to the LLM until a valid one is checked")


def test_folder_without_gates_file_has_nothing_to_check(tmp_path: Path) -> None:
    found = check(tmp_path)
    assert not found.applied and found.lines() == ["the folder has no gates file yet, so there is nothing to check"]


def test_check_waits_for_gates_lock(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    store = Store(tmp_path)
    done: list[bool] = []
    with store.gates_lock():
        worker = threading.Thread(target=lambda: done.append(check(tmp_path).applied))
        worker.start()
        worker.join(timeout=0.5)
        assert worker.is_alive() and done == [], "the check waits while another holds the lock"
    worker.join(timeout=10)
    assert done == [True]


def test_check_command_prints_what_it_found_and_fails_for_invalid_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = write_gates(tmp_path, {STEP: gate()})
    assert main(["check", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "runs that start from now on use it"
    (tmp_path / "gates.yaml").write_text(text + "  - [", encoding="utf-8")
    assert main(["check", str(tmp_path)]) == 1
    assert "isn't applied, since it isn't valid" in capsys.readouterr().out


def add_version(folder: Path, name: str, version: str, fingerprint: str, stage: str, accepted: bool = True) -> None:
    """Add a version of a question to a gate's registry, at a stage, without making it live."""
    with Registry.edit(Store(folder).models_dir, name) as registry:
        registry.versions.append(
            Version(version, fingerprint, "base", "adapter", {}, None, 0, 0, "now", accepted=accepted, stage=stage)
        )


def question_of(folder: Path, name: str = STEP) -> str:
    loaded = load_gates(folder)
    assert loaded is not None
    return next(item.question.fingerprint for item in loaded.gates if item.gate.name == name)


def propose(folder: Path, **files: str) -> str:
    """Make a proposal of the folder's files, by their names, as optimize will."""
    names = {"gates": "gates.yaml", "points": "decision_points.yaml"}
    return Store(folder).propose({names[key]: text for key, text in files.items()}, "Ask for a reboot first.").id


def gates_text(gates: dict[str, object]) -> str:
    return yaml.safe_dump({"gates": gates}, sort_keys=False)


def points_text(**entries: dict[str, object]) -> str:
    return yaml.safe_dump({"points": entries})


FIXED_TEXT = [
    {**OPTIONS[0], "tool_call": {"name": "send_message_to_user", "input": {"message": "Restart it."}}},
    OPTIONS[1],
]


def test_approve_applies_files_then_checks_and_settles_proposal(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    lines = review.approve(tmp_path, found)
    assert lines[0] == f"approved the proposal {found}" and lines[-1] == "runs that start from now on use it"
    assert Store(tmp_path).is_applied((tmp_path / "gates.yaml").read_text())
    assert "Restart it." in (tmp_path / "gates.yaml").read_text()
    assert Store(tmp_path).proposal(found).status == "approved"
    kinds = [entry["kind"] for entry in Store(tmp_path).entries()]
    assert kinds[-2:] == [GATES_APPLIED, "approved"], "the files are applied before the proposal is settled"


def test_proposal_whose_record_names_file_config_does_not_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    folder = Store(tmp_path).proposals_dir / found
    meta = json.loads((folder / "proposal.json").read_text())
    (folder / "proposal.json").write_text(json.dumps({**meta, "files": ["config.yaml", "gates.yaml"]}))
    (folder / "files" / "config.yaml").write_text("optimize:\n  auto_approve: true\n")
    before = (tmp_path / "config.yaml").read_text()
    with pytest.raises(StoreError, match="may change only gates.yaml and decision_points.yaml"):
        review.approve(tmp_path, found)
    assert (tmp_path / "config.yaml").read_text() == before
    assert "Restart it." not in (tmp_path / "gates.yaml").read_text(), "no file of the proposal is written"


def test_approving_again_after_crash_before_settling_finishes_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))

    def crash(*args: object) -> None:
        raise OSError("the machine went down")

    with monkeypatch.context() as patched:
        patched.setattr(Store, "settle", crash)
        with pytest.raises(OSError):
            review.approve(tmp_path, found)
    assert (
        Store(tmp_path).proposal(found).status == "pending" and "Restart it." in (tmp_path / "gates.yaml").read_text()
    )
    review.approve(tmp_path, found)
    assert Store(tmp_path).proposal(found).status == "approved", "files already applied leave nothing stale"


def test_approved_proposal_whose_files_the_folder_lacks_is_applied_again(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    review.approve(tmp_path, found)
    assert review.approve(tmp_path, found) == [
        f"the proposal {found} is approved, and its files are the folder's already"
    ]
    write_gates(tmp_path, {STEP: gate()})
    lines = review.approve(tmp_path, found)
    assert lines[0].startswith(f"the proposal {found} was approved, but the folder lacks its files")
    assert "Restart it." in (tmp_path / "gates.yaml").read_text() and Store(tmp_path).is_applied(
        (tmp_path / "gates.yaml").read_text()
    )


def test_stale_proposal_is_refused_unless_forced(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    write_gates(tmp_path, {STEP: gate(max_fires=3)})
    with pytest.raises(review.ReviewError, match="was made before gates.yaml changed, so approving it may undo"):
        review.approve(tmp_path, found)
    assert "max_fires: 3" in (tmp_path / "gates.yaml").read_text(), "nothing is written"
    review.approve(tmp_path, found, force=True)
    assert Store(tmp_path).proposal(found).status == "approved"


def test_decision_points_edit_makes_proposal_stale_too(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    (tmp_path / "decision_points.yaml").write_text(points_text(next_step={"question": "What next?"}))
    with pytest.raises(review.ReviewError, match="was made before decision_points.yaml changed"):
        review.approve(tmp_path, found)


def test_proposal_without_recorded_hashes_is_stale(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    meta = Store(tmp_path).proposals_dir / found / "proposal.json"
    data = json.loads(meta.read_text())
    del data["bases"]
    meta.write_text(json.dumps(data))
    with pytest.raises(review.ReviewError, match="was made before gates.yaml, decision_points.yaml changed"):
        review.approve(tmp_path, found)


def test_proposal_that_breaks_rule_is_refused_even_when_forced(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    moved = propose(tmp_path, gates=gates_text({STEP: gate(calls="every_turn")}))
    write_run(tmp_path, 1, f"Hi, it's {PHONE}.")
    leaky = propose(
        tmp_path,
        gates=gates_text({STEP: gate(options=[{"id": "ask_reboot", "reply": f"Is {PHONE} yours?"}, OPTIONS[1]])}),
    )
    person = propose(
        tmp_path, points=points_text(next_step={"question": "What does the agent do next?", "threshold": 0.9})
    )
    for found, message in [
        (moved, "moved under its own name"),
        (leaky, "a run's data in fixed text"),
        (person, "points.next_step.threshold changed; only a gate's question may change"),
    ]:
        with pytest.raises(review.ReviewError, match="breaks the rules, so it isn't applied") as refused:
            review.approve(tmp_path, found, force=True)
        assert message in str(refused.value)
        assert Store(tmp_path).proposal(found).status == "pending"
    assert (tmp_path / "gates.yaml").read_text() == gates_text({STEP: gate()}), "nothing is written"


def test_decision_points_only_approval_checks_gates_file_again(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, points=points_text(next_step={"question": "What does the support agent do next?"}))
    lines = review.approve(tmp_path, found)
    assert any(f"  {STEP}  its question changed" in line for line in lines)
    assert [entry["kind"] for entry in Store(tmp_path).entries()].count(GATES_APPLIED) == 2


def test_rejected_proposal_cannot_be_approved_or_rejected_again(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    assert review.reject(tmp_path, found) == [f"rejected the proposal {found}"]
    with pytest.raises(review.ReviewError, match="was rejected, so it can't be approved"):
        review.approve(tmp_path, found)
    with pytest.raises(StoreError, match="is rejected, not pending"):
        review.reject(tmp_path, found)


def test_diff_shows_files_gates_reasons_and_commands(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT)}))
    lines = review.diff(tmp_path, found)
    assert lines[0].startswith(f"proposal {found}, pending, made ") and "Ask for a reboot first." in lines
    assert "--- gates.yaml (now)" in lines and "+++ gates.yaml (proposed)" in lines
    assert "-          message: Please reboot." in lines and "+          message: Restart it." in lines
    assert f"  {STEP}  fixed text changed (ask_reboot)" in lines
    assert lines[-2:] == [
        f"python -m ai_functions.experimental.jit approve {tmp_path} {found}",
        f"python -m ai_functions.experimental.jit reject {tmp_path} {found}",
    ]
    assert "it can't be approved as it is:" not in lines
    write_gates(tmp_path, {STEP: gate(max_fires=3)})
    stale = review.diff(tmp_path, found)
    assert "  - it was made before gates.yaml changed, so approving it may undo that change" in stale


def write_versions(folder: Path, first: str, second: str) -> None:
    """Give the gate v1 of question ``first``, retired, and v2 of ``second``, stopped and resumed, with nothing live."""
    add_version(folder, STEP, "v1", first, "retired")
    add_version(folder, STEP, "v2", second, "stopped")


def test_rollback_with_nothing_live_serves_restored_question_last_live_version(tmp_path: Path) -> None:
    first = write_gates(tmp_path, {STEP: gate()})
    kept = check(tmp_path).hash
    assert kept is not None
    write_gates(tmp_path, {STEP: gate(options=[*OPTIONS, {"id": "ask_apn", "reply": "Check the APN."}])})
    check(tmp_path)
    write_versions(tmp_path, gates_hash_question(tmp_path, first), question_of(tmp_path))
    lines = review.rollback(tmp_path, kept)
    assert (
        lines[0] == f"rolled the gates file back to {kept}"
        and f"{STEP}  v1 is served again at the runner's next tick" in lines
    )
    assert (tmp_path / "gates.yaml").read_text() == first and Store(tmp_path).is_applied(first)
    registry = Registry.load(Store(tmp_path).models_dir, STEP)
    assert registry.restored == question_of(tmp_path)
    assert newest_to_serve(registry, question_of(tmp_path), 3).id == "v1"  # pyright: ignore[reportOptionalMemberAccess]
    with Registry.edit(Store(tmp_path).models_dir, STEP) as edited:
        edited.activate("v1", question_of(tmp_path))
    assert Registry.load(Store(tmp_path).models_dir, STEP).restored is None, "going live clears it"
    assert Store(tmp_path).entries()[-1]["kind"] == review.ROLLED_BACK


def gates_hash_question(folder: Path, text: str) -> str:
    """Return the question a gates file's text gives the gate, with the folder's decision points file."""
    from ai_functions.experimental.jit.gates.file import gates_file

    return gates_file(folder, text).gates[0].question.fingerprint


def test_later_rollback_to_another_question_clears_restored_question(tmp_path: Path) -> None:
    first = write_gates(tmp_path, {STEP: gate()})
    kept_first = check(tmp_path).hash
    write_gates(tmp_path, {STEP: gate(options=[*OPTIONS, {"id": "ask_apn", "reply": "Check the APN."}])})
    kept_second = check(tmp_path).hash
    assert kept_first is not None and kept_second is not None
    write_versions(tmp_path, gates_hash_question(tmp_path, first), question_of(tmp_path))
    review.rollback(tmp_path, kept_first)
    lines = review.rollback(tmp_path, kept_second)
    assert f"{STEP}  has no version of this question to serve, so it collects labels" in lines, "v2 is stopped"
    assert Registry.load(Store(tmp_path).models_dir, STEP).restored is None


def test_rollback_leaves_stopped_point_stopped_and_manual_point_waits_for_serve(tmp_path: Path) -> None:
    first = write_gates(tmp_path, {STEP: gate()})
    kept = check(tmp_path).hash
    assert kept is not None
    write_gates(tmp_path, {STEP: gate(options=[*OPTIONS, {"id": "ask_apn", "reply": "Check the APN."}])})
    check(tmp_path)
    write_versions(tmp_path, gates_hash_question(tmp_path, first), question_of(tmp_path))
    (tmp_path / "backend.yaml").write_text("kind: manual\njobs_dir: state/jobs\n")
    assert f"{STEP}  v1 waits to be served with `jit serve`" in review.rollback(tmp_path, kept)
    with Registry.edit(Store(tmp_path).models_dir, STEP) as edited:
        edited.paused = True
    assert f"{STEP}  is stopped, so it serves nothing until it is resumed" in review.rollback(tmp_path, kept)


def test_rollback_holds_gate_that_breaks_rule_as_hand_edit_does(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate(calls="every_turn")})
    moved = check(tmp_path).hash
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    assert moved is not None
    review.rollback(tmp_path, moved)
    assert list(held(tmp_path)) == [STEP]


def test_rollback_to_file_that_no_longer_loads_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate(), ROUTE: gate()})
    kept = check(tmp_path).hash
    now = write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    assert kept is not None
    with pytest.raises(review.ReviewError, match=f"the gates file {kept} doesn't load with the folder's files now"):
        review.rollback(tmp_path, kept)
    assert (tmp_path / "gates.yaml").read_text() == now and Store(tmp_path).is_applied(now)


def test_rollback_to_hash_that_is_not_kept_or_short_is_refused(tmp_path: Path) -> None:
    text = write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    with pytest.raises(StoreError, match="no gates file is kept under the hash"):
        review.rollback(tmp_path, "0123456789abcdef")
    with pytest.raises(StoreError, match="a gates hash is 16 hexadecimal digits"):
        review.rollback(tmp_path, gates_hash(text)[:8])


def test_status_shows_applied_file_held_gates_points_and_pending_proposals(tmp_path: Path) -> None:
    write_gates(tmp_path, {STEP: gate(), ROUTE: gate()})
    check(tmp_path)
    make_live(tmp_path, STEP)
    add_version(tmp_path, ROUTE, "v1", question_of(tmp_path, ROUTE), "accepted")
    add_version(tmp_path, ROUTE, "v2", question_of(tmp_path, ROUTE), "training", accepted=False)
    found = propose(tmp_path, gates=gates_text({STEP: gate(options=FIXED_TEXT), ROUTE: gate()}))
    write_gates(tmp_path, {STEP: gate(), ROUTE: gate(), "billing": gate()})
    lines = review.status(tmp_path)
    assert lines[0].startswith("gates file ") and ", applied at " in lines[0]
    assert any(
        line.endswith("isn't applied yet; the runner checks it at its next tick, or run `jit check`") for line in lines
    )
    assert f"  {STEP}  v1 live" in lines
    assert f"  {ROUTE}  no version live; training v2; v1 accepted, served at the runner's next tick" in lines
    assert lines[-2:-1] == ["pending proposals:"] and lines[-1].startswith(f"  {found}  made ")
    (tmp_path / "backend.yaml").write_text("kind: manual\njobs_dir: state/jobs\n")
    assert f"  {ROUTE}  no version live; training v2; v1 accepted, waiting to be served (`jit serve`)" in review.status(
        tmp_path
    )


def test_history_shows_newest_entries_first(tmp_path: Path) -> None:
    store = Store(tmp_path)
    for number in range(3):
        store.log("compiled", point=STEP, version=f"v{number}")
    lines = review.history(tmp_path, 2)
    assert [line.split("  ", 2)[1:] for line in lines] == [
        ["compiled", "point=next_step, version=v2"],
        ["compiled", "point=next_step, version=v1"],
    ]


def test_serve_makes_version_live_on_server_started_by_hand_so_runs_use_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serving_module, "check_server", lambda url, version, timeout=10.0: {})
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    add_version(tmp_path, STEP, "v1", question_of(tmp_path), "accepted")
    lines = review.serve(tmp_path, STEP, "v1", "http://127.0.0.1:8100")
    assert lines == [f"{STEP}  v1 is live, served at http://127.0.0.1:8100, and the runs that start from now on use it"]
    assert read_serving(Store(tmp_path).models_dir, STEP).version == "v1"  # pyright: ignore[reportOptionalMemberAccess]
    with jit.run(tmp_path) as current:
        gates = current.agent_gates("main", object())
        assert gates is not None and gates.gates[0].version == "v1"
    assert Store(tmp_path).entries()[-1]["kind"] == review.SERVED


def test_serve_refuses_version_that_cannot_go_live_and_point_without_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_gates(tmp_path, {STEP: gate()})
    check(tmp_path)
    add_version(tmp_path, STEP, "v1", question_of(tmp_path), "rejected", accepted=False)
    add_version(tmp_path, STEP, "v2", "0" * 16, "accepted")
    add_version(tmp_path, STEP, "v3", question_of(tmp_path), "accepted")

    def unreachable(url: str, version: object, timeout: float = 10.0) -> dict[str, object]:
        raise ServingError(f"{url} can't be reached")

    monkeypatch.setattr(serving_module, "check_server", unreachable)
    for version, message in [
        ("v1", "was not accepted"),
        ("v2", "was trained on the question 0000000000000000"),
        ("v3", "can't be reached"),
        ("v9", "has no version v9"),
    ]:
        with pytest.raises(review.ReviewError, match=f"{STEP} {version} can't go live") as refused:
            review.serve(tmp_path, STEP, version, "http://127.0.0.1:8100")
        assert message in str(refused.value)
    with pytest.raises(review.ReviewError, match="nowhere has no current question"):
        review.serve(tmp_path, "nowhere", "v1", "http://127.0.0.1:8100")
    assert read_serving(Store(tmp_path).models_dir, STEP) is None
