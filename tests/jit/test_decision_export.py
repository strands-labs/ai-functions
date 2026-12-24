"""Exporting the calls recorded at decision points as HMF decision datasets."""

import dataclasses
import json
from typing import Annotated, Literal

import pytest
from decision_helpers import decision_function, llm_answering

import ai_functions
from ai_functions.experimental.jit.decision import Score, data, export, labels
from ai_functions.experimental.jit.decision.hmf_decision_model import _wire_question
from ai_functions.experimental.jit.decision.questions import question_for


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def mood_function(data_dir, *answers):
    @decision_function(decision_point=True, decision_data_dir=data_dir, model=llm_answering(*answers))
    def classify(review: str) -> Literal["happy", "angry"]:
        """Classify how the customer feels: {review}"""

    return classify


def write_sessions(data_dir, question, function_name, sessions, calls_per_session=3):
    for session in sessions:
        for n in range(calls_per_session):
            payload = {"function_name": function_name, "session": session, "state": f"{session}-{n}", "label": "happy"}
            data.write_row(data_dir, question, data.LLM_ROW, payload)


def split_of_each_session(out_dir):
    splits = {}
    for path in out_dir.glob("*/*/*.jsonl"):
        for row in read(path):
            session = row["state"].rsplit("-", 1)[0]
            splits.setdefault(session, set()).add(path.stem)
    return splits


async def test_labeled_calls_become_hmf_rows(tmp_path):
    classify = mood_function(tmp_path / "data", "angry")
    await classify("It broke.")
    summary = export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0))
    fingerprint = classify.decision_question.fingerprint
    assert summary.rows == {f"classify_{fingerprint}_train": 1}
    assert read(tmp_path / "out" / "classify" / fingerprint / "train.jsonl") == [
        {
            "kind": "choice",
            "state": "Classify how the customer feels: It broke.",
            "instructions": "Choose the answer the text above asks for.",
            "options": [["happy", None], ["angry", None]],
            "label": 1,
            "task": "classify",
        }
    ]


async def test_yes_or_no_and_rating_questions_become_noul_and_score_rows(tmp_path):
    @decision_function(decision_point=True, decision_data_dir=tmp_path / "data", model=llm_answering(True))
    def urgent(message: str) -> bool:
        """Is this urgent? {message}"""

    @decision_function(decision_point=True, decision_data_dir=tmp_path / "data", model=llm_answering(3))
    def rate(review: str) -> Annotated[Literal[1, 2, 3], Score]:
        """Rate the review: {review}"""

    await urgent("Rent is due.")
    await rate("Great.")
    export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0))
    [noul] = read(next((tmp_path / "out" / "urgent").glob("*/train.jsonl")))
    [score] = read(next((tmp_path / "out" / "rate").glob("*/train.jsonl")))
    assert (noul["kind"], noul["options"], noul["label"]) == ("noul", None, 1)
    assert noul["instructions"] == "The answer to the question in the text above is yes."
    assert (score["kind"], score["options"], score["label"]) == ("score", [["0", "1"], ["1", "2"], ["2", "3"]], 2)


def server_options(wire: dict) -> list | None:
    """The options HMF's server reads from a request's question (``question_row`` in its server.py)."""
    if wire["type"] == "noul":
        return [[name, description] for name, description in (wire.get("criteria") or {}).items()] or None
    if wire["type"] == "choice":
        return [[name, description] for name, description in wire["criteria"].items()]
    return [[str(level), description] for level, description in enumerate(wire["criteria"])]


@pytest.mark.parametrize(
    ("returns", "kind"),
    [(bool, "noul"), (Literal["a", "b", "c"], "choice"), (Annotated[Literal[1, 2, 3], Score], "score")],
)
def test_training_rows_show_options_as_server_reads_them(returns, kind):
    question = question_for(returns)
    wire = _wire_question("q", question.to_question())
    assert wire["type"] == kind
    assert export.hmf_options(kind, question.names) == server_options(wire)


def test_training_rows_show_described_options_as_server_reads_them():
    question = dataclasses.replace(question_for(Literal["a", "b", "c"]), descriptions=("first", None, "third"))
    wire = _wire_question("q", question.to_question())
    assert export.hmf_options("choice", question.names, question.descriptions) == server_options(wire)
    assert server_options(wire) == [["a", "first"], ["b", None], ["c", "third"]]


async def test_calls_answered_by_decision_model_are_left_out(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    data.write_row(
        tmp_path / "data", question, data.DECISION_MODEL_ROW, {"function_name": "classify", "answer": "happy"}
    )
    summary = export.export(tmp_path / "data", tmp_path / "out")
    assert summary.rows == {}


def test_every_call_of_session_goes_to_same_split(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    sessions = [f"session{n}" for n in range(200)]
    write_sessions(tmp_path / "data", question, "classify", sessions)
    summary = export.export(tmp_path / "data", tmp_path / "out")
    splits = split_of_each_session(tmp_path / "out")
    assert all(len(found) == 1 for found in splits.values())
    assert sum(summary.rows.values()) == 600
    counts = {split: sum(1 for found in splits.values() if found == {split}) for split in export.SPLITS}
    assert 110 <= counts["train"] <= 170 and counts["calibration"] >= 10 and counts["heldout"] >= 10


def splits_of_function(function_dir):
    """The split of each session in one function's exported files."""
    return {row["state"].rsplit("-", 1)[0]: path.stem for path in function_dir.glob("*/*.jsonl") for row in read(path)}


def test_session_keeps_its_split_as_data_grows_and_across_functions(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    write_sessions(tmp_path / "few", question, "classify", [f"s{n}" for n in range(20)])
    write_sessions(tmp_path / "many", question, "classify", [f"s{n}" for n in range(100)])
    write_sessions(tmp_path / "many", question, "other", [f"s{n}" for n in range(100)])
    export.export(tmp_path / "few", tmp_path / "few_out")
    export.export(tmp_path / "many", tmp_path / "many_out")
    few = splits_of_function(tmp_path / "few_out" / "classify")
    many = splits_of_function(tmp_path / "many_out" / "classify")
    assert len(few) == 20 and len(many) == 100
    assert all(many[session] == split for session, split in few.items())
    assert splits_of_function(tmp_path / "many_out" / "other") == many


def test_seed_changes_split_of_sessions():
    sessions = [f"s{n}" for n in range(50)]
    assert [export.split_of(s, seed=0) for s in sessions] != [export.split_of(s, seed=1) for s in sessions]


def test_dataset_info_registers_every_file_for_hmf(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    write_sessions(tmp_path / "data", question, "classify", [f"s{n}" for n in range(60)])
    summary = export.export(tmp_path / "data", tmp_path / "out")
    info = json.loads((tmp_path / "out" / "dataset_info.json").read_text())
    assert set(info) == set(summary.rows)
    for name, entry in info.items():
        assert entry["formatting"] == "decision"
        assert len(read(tmp_path / "out" / entry["file_name"])) == summary.rows[name]


async def test_only_named_functions_are_exported(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    write_sessions(tmp_path / "data", question, "classify", ["s1"])
    write_sessions(tmp_path / "data", question, "other", ["s1"])
    summary = export.export(tmp_path / "data", tmp_path / "out", decision_points=["other"], fractions=(1.0, 0.0, 0.0))
    assert list(summary.rows) == [f"other_{question.fingerprint}_train"]


def test_label_that_is_none_of_options_is_left_out_and_counted(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    payload = {"function_name": "classify", "session": "s", "state": "x", "label": "sad"}
    data.write_row(tmp_path / "data", question, data.LLM_ROW, payload)
    write_sessions(tmp_path / "data", question, "classify", ["s"], calls_per_session=1)
    summary = export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0))
    assert summary.skipped == 1
    assert sum(summary.rows.values()) == 1


@pytest.mark.parametrize("fractions", [(0.5, 0.5), (0.5, 0.3, 0.3), (1.2, -0.1, -0.1)])
def test_fractions_must_be_three_shares_that_sum_to_one(tmp_path, fractions):
    with pytest.raises(ValueError, match="fractions"):
        export.export(tmp_path, tmp_path / "out", fractions=fractions)


async def test_command_line_exports_and_prints_counts(tmp_path, capsys):
    classify = mood_function(tmp_path / "data", "angry")
    async with ai_functions.scope():
        await classify("It broke.")
    export.main([str(tmp_path / "data"), str(tmp_path / "out"), "--fractions", "1", "0", "0"])
    assert capsys.readouterr().out == f"classify_{classify.decision_question.fingerprint}_train: 1 rows\n"


async def test_rows_of_named_decision_point_have_its_name_as_task(tmp_path):
    @decision_function(decision_point="mood", decision_data_dir=tmp_path / "data", model=llm_answering("angry"))
    def classify(review: str) -> Literal["happy", "angry"]:
        """Classify how the customer feels: {review}"""

    await classify("It broke.")
    summary = export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0))
    assert list(summary.rows) == [f"mood_{classify.decision_question.fingerprint}_train"]
    [row] = read(tmp_path / "out" / "mood" / classify.decision_question.fingerprint / "train.jsonl")
    assert row["task"] == "mood"


def write_sourced(data_dir, question, sources):
    for n, source in enumerate(sources):
        payload = {"function_name": "classify", "session": f"s{n}", "state": f"{source}-{n}", "label": "happy"}
        if source is not None:
            payload["source"] = source
        data.write_row(data_dir, question, data.LLM_ROW, payload)


def exported_states(out_dir):
    return sorted(row["state"].rsplit("-", 1)[0] for path in out_dir.glob("*/*/*.jsonl") for row in read(path))


def test_every_label_is_exported_by_default(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    write_sourced(tmp_path / "data", question, ["collecting", "audit", "deferred", "fallback", None])
    summary = export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0))
    assert exported_states(tmp_path / "out") == ["None", "audit", "collecting", "deferred", "fallback"]
    assert summary.excluded == 0


def test_unbiased_policy_keeps_only_collecting_audit_and_exploration_labels(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    write_sourced(tmp_path / "data", question, ["collecting", "audit", "deferred", "fallback", "exploration", None])
    summary = export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0), labels="unbiased")
    assert exported_states(tmp_path / "out") == ["None", "audit", "collecting", "exploration"]
    assert summary.excluded == 2


def test_weighted_policy_writes_weight_of_each_audit(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    for n, (source, rate) in enumerate([("audit", 0.05), ("deferred", 0.05), ("collecting", 0.0)]):
        payload = {"function_name": "classify", "session": f"s{n}", "state": source, "label": "happy"}
        data.write_row(tmp_path / "data", question, data.LLM_ROW, {**payload, "source": source, "audit_rate": rate})
    export.export(tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0), labels="all_weighted")
    rows = {row["state"]: row for path in (tmp_path / "out").glob("*/*/*.jsonl") for row in read(path)}
    assert rows["audit"]["weight"] == pytest.approx(20.0)
    assert "weight" not in rows["deferred"] and "weight" not in rows["collecting"]


def test_unknown_label_policy_is_refused(tmp_path):
    with pytest.raises(ValueError, match="labels must be one of"):
        export.export(tmp_path, tmp_path / "out", labels="some")


def test_command_line_takes_label_policy(tmp_path, capsys):
    question = mood_function(tmp_path, "angry").decision_question
    write_sourced(tmp_path / "data", question, ["collecting", "deferred"])
    export.main([str(tmp_path / "data"), str(tmp_path / "all"), "--fractions", "1", "0", "0"])
    assert exported_states(tmp_path / "all") == ["collecting", "deferred"]
    export.main([str(tmp_path / "data"), str(tmp_path / "out"), "--fractions", "1", "0", "0", "--labels", "unbiased"])
    assert "1 labeled calls were left out by the label policy 'unbiased'" in capsys.readouterr().out
    assert exported_states(tmp_path / "out") == ["collecting"]


TRIAGE = question_for(Literal["billing", "technical", "sales"])


def triage_labels(data_dir, sessions=60, sources=("collecting",)):
    """Write labels of ``sessions`` sessions (60 by default) of 2 messages each, in order, each naming its position."""
    position = 0
    for n in range(sessions):
        for _ in range(2):
            data.write_row(
                data_dir,
                TRIAGE,
                data.LLM_ROW,
                labels.label_payload(
                    "triage",
                    "triage",
                    TRIAGE,
                    f"position {position}",
                    f"session-{n:03d}",
                    TRIAGE.names[position % 3],
                    None,
                    source=sources[position % len(sources)],
                ),
            )
            position += 1
    return data_dir


def positions(out_dir, split):
    files = list((out_dir / "triage").glob(f"*/{split}.jsonl"))
    return [int(row["state"].split()[1]) for row in read(files[0])] if files else []


def test_recompile_can_train_on_new_labels_and_replay_of_earlier_ones(tmp_path):
    data_dir = triage_labels(tmp_path / "data")
    export.export(data_dir, tmp_path / "all")
    summary = export.export(data_dir, tmp_path / "warm", train_after=80)
    every = positions(tmp_path / "all", "train")
    new = [p for p in every if p >= 80]
    trained = positions(tmp_path / "warm", "train")
    assert [p for p in trained if p >= 80] == new
    replayed = [p for p in trained if p < 80]
    assert len(replayed) == len(new) and set(replayed) <= set(every)
    assert replayed == sorted(replayed)
    name = f"triage_{TRIAGE.fingerprint}_train"
    assert (summary.new_training_rows[name], summary.replayed_rows[name]) == (len(new), len(new))
    assert summary.rows[name] == 2 * len(new)
    for split in ("calibration", "heldout"):
        assert positions(tmp_path / "warm", split) == positions(tmp_path / "all", split)


@pytest.mark.parametrize(("replay", "expected"), [(0, 0), (0.5, None), (2.0, None), (100.0, "all")])
def test_replay_sets_how_many_earlier_rows_come_back(tmp_path, replay, expected):
    data_dir = triage_labels(tmp_path / "data")
    export.export(data_dir, tmp_path / "all")
    export.export(data_dir, tmp_path / "warm", train_after=80, replay=replay)
    earlier = [p for p in positions(tmp_path / "all", "train") if p < 80]
    new = [p for p in positions(tmp_path / "all", "train") if p >= 80]
    replayed = [p for p in positions(tmp_path / "warm", "train") if p < 80]
    if expected == "all":
        assert replayed == earlier
    else:
        assert len(replayed) == min(len(earlier), round(replay * len(new)))


def test_replayed_rows_depend_only_on_seed(tmp_path):
    data_dir = triage_labels(tmp_path / "data")
    picks = {}
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        export.export(data_dir, tmp_path / name, train_after=80, replay_seed=seed)
        picks[name] = positions(tmp_path / name, "train")
    assert picks["a"] == picks["b"]
    assert picks["a"] != picks["c"]


def test_without_new_training_rows_every_training_row_is_kept(tmp_path):
    data_dir = triage_labels(tmp_path / "data")
    export.export(data_dir, tmp_path / "all")
    summary = export.export(data_dir, tmp_path / "warm", train_after=120)
    assert positions(tmp_path / "warm", "train") == positions(tmp_path / "all", "train")
    name = f"triage_{TRIAGE.fingerprint}_train"
    assert summary.new_training_rows[name] == 0 and name not in summary.replayed_rows


def test_labels_left_out_by_policy_do_not_count_toward_train_after(tmp_path):
    data_dir = triage_labels(tmp_path / "data", sources=("collecting", "deferred"))
    export.export(data_dir, tmp_path / "unbiased", labels="unbiased")
    export.export(data_dir, tmp_path / "warm", labels="unbiased", train_after=40, replay=0)
    kept = positions(tmp_path / "unbiased", "train")
    assert all(p % 2 == 0 for p in kept)
    assert positions(tmp_path / "warm", "train") == [p for p in kept if p >= 80]


def test_train_after_zero_trains_on_every_label_as_new(tmp_path):
    data_dir = triage_labels(tmp_path / "data")
    export.export(data_dir, tmp_path / "all")
    summary = export.export(data_dir, tmp_path / "warm", train_after=0)
    assert positions(tmp_path / "warm", "train") == positions(tmp_path / "all", "train")
    assert summary.replayed_rows[f"triage_{TRIAGE.fingerprint}_train"] == 0


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"train_after": -1}, "train_after must be"),
        ({"train_after": True}, "train_after must be"),
        ({"train_after": 1.5}, "train_after must be"),
        ({"replay": -0.5}, "replay must be"),
        ({"replay": "1"}, "replay must be"),
    ],
)
def test_wrong_recompile_settings_are_refused(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        export.export(tmp_path, tmp_path / "out", **settings)


def test_each_recompile_replays_fresh_sample_of_earlier_rows(tmp_path):
    data_dir = triage_labels(tmp_path / "data")
    picks = {}
    for train_after in (60, 70, 70):
        export.export(data_dir, tmp_path / f"out{train_after}", train_after=train_after, replay=0.5)
        replayed = [p for p in positions(tmp_path / f"out{train_after}", "train") if p < 60]
        picks.setdefault(train_after, []).append(replayed)
    assert picks[70][0] == picks[70][1]
    assert picks[60][0] != picks[70][0]


def test_backfilled_labels_of_read_runs_go_to_training_and_those_of_scored_runs_to_their_sessions_split(tmp_path):
    question = mood_function(tmp_path, "angry").decision_question
    for n, part in enumerate(["read", "read", "scored", "scored"]):
        payload = {"function_name": "classify", "session": f"s{n}", "state": f"{part}{n}", "label": "happy"}
        row = {**payload, "source": "backfilled", "backfilled_from": part}
        data.write_row(tmp_path / "data", question, data.LLM_ROW, row)
    # Every session's split is held-out, so only the rule sends a row to training.
    export.export(tmp_path / "data", tmp_path / "out", fractions=(0.0, 0.0, 1.0), labels="unbiased")
    found = {row["state"]: path.stem for path in (tmp_path / "out").glob("*/*/*.jsonl") for row in read(path)}
    assert found == {"read0": "train", "read1": "train", "scored2": "heldout", "scored3": "heldout"}
    assert (
        export.row_split({"session": "s9", "source": "collecting", "backfilled_from": "read"}, 0, (0, 0, 1))
        == "heldout"
    )


def test_calls_of_excluded_sessions_are_not_exported(tmp_path):
    question = question_for(Literal["happy", "angry"])
    write_sessions(tmp_path / "data", question, "classify", ["kept", "evaluated"])
    summary = export.export(
        tmp_path / "data", tmp_path / "out", fractions=(1.0, 0.0, 0.0), exclude_sessions={"evaluated"}
    )
    assert sum(summary.rows.values()) == 3
