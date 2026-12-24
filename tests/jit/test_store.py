"""A JIT folder's state: the log, gates files by hash, proposals, the runner's lock, and atomic writes."""

import json
import logging
import multiprocessing
from pathlib import Path

import pytest

from ai_functions.experimental.jit.store import (
    APPROVED,
    PENDING,
    REJECTED,
    Store,
    StoreError,
    gates_hash,
    write_atomically,
)

GATES = "gates:\n  next_step:\n    options: []\n"


def append_entries(folder: str, writer: int, count: int) -> None:
    store = Store(Path(folder))
    for index in range(count):
        store.log("step", writer=writer, index=index, padding="x" * 2000)


def test_log_entries_come_back_in_order_with_their_time(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.log("approved", proposal="a")
    store.log("compiled", point="route", version="v1")
    entries = store.entries()
    assert [(entry["kind"], entry.get("proposal"), entry.get("version")) for entry in entries] == [
        ("approved", "a", None),
        ("compiled", None, "v1"),
    ]
    assert all(str(entry["at"]).endswith("+00:00") for entry in entries)


def test_log_of_new_folder_is_empty(tmp_path: Path) -> None:
    assert Store(tmp_path).entries() == []


def test_log_entries_of_many_processes_never_mix(tmp_path: Path) -> None:
    writers = [multiprocessing.Process(target=append_entries, args=(str(tmp_path), w, 50)) for w in range(4)]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()
    entries = Store(tmp_path).entries()
    assert len(entries) == 200
    for writer in range(4):
        assert [entry["index"] for entry in entries if entry["writer"] == writer] == list(range(50))


def test_last_log_line_cut_off_by_crash_is_skipped(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.log("approved", proposal="a")
    with store.log_path.open("a", encoding="utf-8") as file:
        file.write('{"at": "2026-12-18T00:00:00+00:00", "kind": "comp')
    assert [entry["kind"] for entry in store.entries()] == ["approved"]


def test_entry_after_cut_off_line_starts_line_of_its_own(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = Store(tmp_path)
    store.log("approved", proposal="a")
    with store.log_path.open("a", encoding="utf-8") as file:
        file.write('{"at": "2026-12-18T00:00:00+00:00", "kind": "comp')
    store.log("rejected", proposal="b")
    with caplog.at_level(logging.WARNING):
        entries = store.entries()
    assert [(entry["kind"], entry["proposal"]) for entry in entries] == [("approved", "a"), ("rejected", "b")]
    assert "line 2 was cut off, as by a crash during a write, so it is skipped" in caplog.text


def test_log_line_cut_off_inside_character_of_several_bytes_is_skipped(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.log("approved", note="fine — thanks")
    line = '{"kind": "rejected", "note": "broken — again"}'.encode()
    with store.log_path.open("ab") as file:
        file.write(line[: line.index("—".encode()) + 1])
    store.log("rejected", proposal="b")
    assert [entry["kind"] for entry in store.entries()] == ["approved", "rejected"]


def test_log_line_that_is_json_but_not_object_is_refused(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.state.mkdir(parents=True)
    store.log_path.write_text('[1, 2]\n{"at": "x", "kind": "approved"}\n')
    with pytest.raises(StoreError, match="line 1 isn't a JSON object"):
        store.entries()


def test_log_field_named_like_field_every_entry_has_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="can't be named at"):
        Store(tmp_path).log("approved", at="later")


def test_gates_file_is_kept_under_its_hash(tmp_path: Path) -> None:
    store = Store(tmp_path)
    found = store.keep_gates(GATES)
    assert found == gates_hash(GATES) and len(found) == 16
    assert store.gates_text(found) == GATES
    assert store.keep_gates(GATES) == found, "keeping the same text again changes nothing"
    assert not store.is_applied(GATES), "a kept file isn't applied until a check applies it"


def test_applied_gates_file_is_kept_and_only_its_hash_is_applied(tmp_path: Path) -> None:
    store = Store(tmp_path)
    assert store.applied() is None and not store.is_applied(GATES)
    applied = store.apply_gates(GATES, {"route": ["moved"]}, {"route": ("v1", "0123456789abcdef")})
    assert store.gates_text(applied.hash) == GATES, "the applied hash always names a kept file"
    assert store.applied() == applied
    assert (applied.held, applied.anchors) == ({"route": ("moved",)}, {"route": ("v1", "0123456789abcdef")})
    assert store.is_applied(GATES)
    edited = GATES + "# a hand edit\n"
    assert not store.is_applied(edited)
    store.apply_gates(edited)
    assert not store.is_applied(GATES), "an older kept file isn't applied once another one is"
    assert store.applied() is not None and store.applied().held == {}  # pyright: ignore[reportOptionalMemberAccess]


def test_unreadable_applied_record_is_refused(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.apply_gates(GATES)
    (store.gates_dir / "applied.json").write_text('{"hash": "0123456789abcdef"}', encoding="utf-8")
    with pytest.raises(StoreError, match="applied.json can't be read"):
        store.applied()


def test_unknown_gates_hash_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="no gates file is kept under the hash '0123456789abcdef'"):
        Store(tmp_path).gates_text("0123456789abcdef")


def test_proposal_reads_back_with_its_files_and_notes(tmp_path: Path) -> None:
    store = Store(tmp_path)
    made = store.propose({"gates.yaml": GATES, "decision_points.yaml": "points: {}\n"}, notes="Added next_step.")
    read = store.proposal(made.id)
    assert read == made and read.status == PENDING
    assert dict(read.files) == {"gates.yaml": GATES, "decision_points.yaml": "points: {}\n"}
    assert store.proposals() == [read]


def test_proposals_are_listed_oldest_first(tmp_path: Path) -> None:
    store = Store(tmp_path)
    first = store.propose({"gates.yaml": GATES})
    second = store.propose({"gates.yaml": GATES + "#\n"})
    assert [proposal.id for proposal in store.proposals()] == [first.id, second.id]


def test_settled_proposal_keeps_its_status_and_is_logged(tmp_path: Path) -> None:
    store = Store(tmp_path)
    made = store.propose({"gates.yaml": GATES})
    assert store.settle(made.id, APPROVED).status == APPROVED
    assert store.proposal(made.id).status == APPROVED
    assert [(entry["kind"], entry["proposal"]) for entry in store.entries()] == [(APPROVED, made.id)]


def test_settled_proposal_cannot_be_settled_again(tmp_path: Path) -> None:
    store = Store(tmp_path)
    made = store.propose({"gates.yaml": GATES})
    store.settle(made.id, REJECTED)
    with pytest.raises(StoreError, match="is rejected, not pending"):
        store.settle(made.id, APPROVED)


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({}, "needs at least one file"),
        ({"../outside.yaml": "x"}, "may change only gates.yaml and decision_points.yaml"),
        ({"/etc/x": "x"}, "got /etc/x"),
        ({"state/gates/0000000000000000.yaml": "x"}, "got state/gates/0000000000000000.yaml"),
        ({"config.yaml": "x"}, "got config.yaml"),
        ({"recipe.yaml": "x"}, "got recipe.yaml"),
    ],
)
def test_proposal_of_files_other_than_gates_and_decision_points_is_refused(
    tmp_path: Path, files: dict[str, str], message: str
) -> None:
    with pytest.raises(StoreError, match=message):
        Store(tmp_path).propose(files)


def test_proposal_may_change_files_that_config_names(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text("gates: jit_gates.yaml\ndecision_points: points.yaml\n")
    store = Store(tmp_path)
    assert store.propose({"jit_gates.yaml": GATES, "points.yaml": "points: {}\n"}).status == PENDING
    with pytest.raises(StoreError, match="may change only jit_gates.yaml and points.yaml"):
        store.propose({"gates.yaml": GATES})


@pytest.mark.parametrize("name", ["/elsewhere/notes.txt", "../outside.yaml", "state/log.jsonl", ""])
def test_proposal_whose_record_names_file_outside_folder_is_refused_when_read(tmp_path: Path, name: str) -> None:
    store = Store(tmp_path)
    found = store.propose({"gates.yaml": GATES})
    meta_path = store.proposals_dir / found.id / "proposal.json"
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), "files": [name]}))
    with pytest.raises(StoreError, match="isn't a file a proposal may change"):
        store.proposal(found.id)


@pytest.mark.parametrize(
    "bad", ["../../etc", "20261218-120000-abc", "20261218-120000-ABCDEF", "20261218-120000-abcdef\n", "x"]
)
def test_malformed_proposal_id_is_refused(tmp_path: Path, bad: str) -> None:
    store = Store(tmp_path)
    for read in (store.proposal, lambda found: store.settle(found, APPROVED)):
        with pytest.raises(StoreError, match="a proposal id is YYYYMMDD-HHMMSS- and 6 hexadecimal digits"):
            read(bad)


@pytest.mark.parametrize(
    "bad", ["../../etc/passwd", "abc", "0123456789ABCDEF", "0123456789abcdef0", "0123456789abcdef\n"]
)
def test_malformed_gates_hash_is_refused(tmp_path: Path, bad: str) -> None:
    with pytest.raises(StoreError, match="a gates hash is 16 hexadecimal digits"):
        Store(tmp_path).gates_text(bad)


def test_unknown_proposal_and_unknown_status_are_refused(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(StoreError, match="no proposal has the id '20261218-120000-abcdef'"):
        store.proposal("20261218-120000-abcdef")
    made = store.propose({"gates.yaml": GATES})
    with pytest.raises(StoreError, match="settled as 'approved' or 'rejected'"):
        store.settle(made.id, PENDING)


def test_second_runner_of_same_folder_is_refused(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with store.runner_lock():
        with pytest.raises(StoreError, match="another `jit run` already runs"):
            with Store(tmp_path).runner_lock():
                pass
    with store.runner_lock():
        pass


def test_atomic_write_replaces_file_whole_and_leaves_no_scratch_file(tmp_path: Path) -> None:
    path = tmp_path / "state" / "proposal.json"
    write_atomically(path, json.dumps({"status": "pending"}))
    write_atomically(path, json.dumps({"status": "approved"}))
    assert json.loads(path.read_text()) == {"status": "approved"}
    assert [entry.name for entry in path.parent.iterdir()] == ["proposal.json"]


def test_failed_atomic_write_keeps_old_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.json"
    write_atomically(path, "old")

    def fail(source: str, destination: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("ai_functions.experimental.jit.store.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_atomically(path, "new")
    assert path.read_text() == "old" and [entry.name for entry in tmp_path.iterdir()] == ["config.json"]
