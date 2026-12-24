"""Run records: their lines, what a stream of events says, conversations, and reading records back."""

import datetime
import json
import logging
from pathlib import Path

import pytest

from ai_functions.experimental.jit import records
from ai_functions.experimental.jit.records import (
    Conversations,
    RecordError,
    RecordWriter,
    first_line,
    read_record,
    read_records,
    summarize_stream,
)


def user(text: str) -> dict[str, object]:
    return {"role": "user", "content": [{"text": text}]}


def assistant(text: str, *tool_ids: str) -> dict[str, object]:
    blocks: list[dict[str, object]] = [{"text": text}]
    blocks += [{"toolUse": {"toolUseId": tool_id, "name": "lookup", "input": {}}} for tool_id in tool_ids]
    return {"role": "assistant", "content": blocks}


def write_record(path: Path, *entries: dict[str, object]) -> Path:
    writer = RecordWriter(path)
    writer.write(records.RUN_STARTED, run="r1", session="s1", task="t1", evaluation=False, explored=False)
    for entry in entries:
        writer.write(**entry)  # pyright: ignore[reportArgumentType]
    return path


def call(conversation: int, number: int, messages: list[dict[str, object]], **fields: object) -> dict[str, object]:
    return {
        "kind": records.MODEL_CALL,
        "conversation": conversation,
        "call": number,
        "messages": messages,
        "reply": {"text": "ok", "tool_calls": []},
        "answered_by": "llm",
        **fields,
    }


def test_record_comes_back_from_its_file_exactly(tmp_path: Path) -> None:
    path = write_record(
        tmp_path / "r1.jsonl",
        call(1, 1, [user("hi")], system_prompt="Be brief.", tool_specs=[{"name": "lookup"}], cost={"input_tokens": 5}),
        call(1, 2, [assistant("ok"), user("and?")]),
        {"kind": records.DECISION, "event": "decision_label", "label": "happy"},
        {"kind": records.REWARD, "value": 0.0},
        {"kind": records.REWARD, "value": 1.0},
        {"kind": records.RUN_ENDED, "status": "ok"},
    )
    record = read_record(path)
    assert (record.run, record.session, record.task, record.evaluation, record.explored) == (
        "r1",
        "s1",
        "t1",
        False,
        False,
    )
    first, second = record.calls
    assert first.messages == (user("hi"),) and first.system_prompt == "Be brief."
    assert second.messages == (user("hi"), assistant("ok"), user("and?"))
    assert second.system_prompt == "Be brief." and second.tool_specs == ({"name": "lookup"},)
    assert first.cost == {"input_tokens": 5}
    assert [line["label"] for line in record.decisions] == ["happy"]
    assert record.reward == 1.0, "the last reward counts"
    assert record.ended is not None and record.ended["status"] == "ok"


def test_folder_reads_back_in_order_of_its_run_ids(tmp_path: Path) -> None:
    for name in ("20261218-120001-bbbbbb", "20261218-120000-aaaaaa"):
        writer = RecordWriter(tmp_path / f"{name}.jsonl")
        writer.write(records.RUN_STARTED, run=name, session="s")
    assert [record.run for record in read_records(tmp_path)] == ["20261218-120000-aaaaaa", "20261218-120001-bbbbbb"]
    assert read_records(tmp_path / "none") == []


def test_record_with_few_fields_gets_defaults(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text('{"kind": "run_started"}\n{"kind": "model_call", "conversation": 1, "call": 1}\n')
    record = read_record(path)
    assert (record.evaluation, record.explored, record.reward, record.ended) == (False, False, None, None)
    [only] = record.calls
    assert (only.messages, only.reply, only.cost, only.error) == ((), {}, {}, None)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "has no lines"),
        ('{"kind": "model_call"}\n', "isn't a run's start"),
        ('{"kind": "run_started"}\n[1, 2]\n', "isn't a JSON object"),
        ('{"kind": "run_started", "run": "../../outside"}\n', "isn't a plain name"),
        ('{"kind": "run_started", "run": "/home/op/x"}\n', "isn't a plain name"),
        ('{"kind": "run_started", "run": ".hidden"}\n', "isn't a plain name"),
        ('{"kind": "run_started"}\n{"kind": "note"}\n', "has the kind 'note'"),
        ('{"kind": "run_started"}\n{"kind": "model_call", "conversation": 3, "call": 2}\n', "no earlier line started"),
    ],
)
def test_data_that_is_not_run_record_is_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text(text)
    with pytest.raises(RecordError, match=message):
        read_record(path)


def test_cut_off_lines_are_skipped_and_earlier_one_is_warned_about(tmp_path: Path, caplog) -> None:
    path = write_record(tmp_path / "r.jsonl", call(1, 1, [user("hi")]))
    with path.open("a") as file:
        file.write('{"kind": "model_call", "conv\n')
    RecordWriter(path).write(**call(1, 2, [assistant("ok"), user("more")]))  # pyright: ignore[reportArgumentType]
    with path.open("a") as file:
        file.write('{"kind": "run_ended", "sta')
    with caplog.at_level(logging.WARNING):
        record = read_record(path)
    assert [len(item.messages) for item in record.calls] == [1, 3] and record.ended is None
    assert caplog.text.count("was cut off") == 1


def test_bytes_read_back_as_bytes_and_other_values_as_their_text(tmp_path: Path) -> None:
    image = {"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": b"\x89PNG\x00"}}}]}
    path = write_record(tmp_path / "r.jsonl", call(1, 1, [image], when=datetime.date(2026, 12, 1)))
    assert '"__bytes__"' in path.read_text()
    [found] = read_record(path).calls
    assert found.messages == (image,)
    assert json.loads(path.read_text().splitlines()[1])["when"] == "2026-12-01"


def test_stream_summary_joins_tool_input_split_over_deltas() -> None:
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {}}},
        {"contentBlockDelta": {"delta": {"text": "Let me "}}},
        {"contentBlockDelta": {"delta": {"text": "check."}}},
        {"contentBlockStop": {}},
        {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "lookup"}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"line_'}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": 'id": "L1"}'}}}},
        {"contentBlockStop": {}},
        {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t2", "name": "broken"}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": "{not json"}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
        {"metadata": {"usage": {"inputTokens": 12, "outputTokens": 3, "cacheReadInputTokens": 8}}},
    ]
    summary = summarize_stream(events)  # pyright: ignore[reportArgumentType]
    assert summary.text == "Let me check." and summary.stop_reason == "tool_use"
    assert [dict(item) for item in summary.tool_calls] == [
        {"id": "t1", "name": "lookup", "input": {"line_id": "L1"}},
        {"id": "t2", "name": "broken", "input": "{not json"},
    ]
    assert summary.usage == {"input_tokens": 12, "output_tokens": 3, "cache_read_tokens": 8, "cache_write_tokens": None}


def test_stream_cut_off_before_its_end_has_no_stop_reason_or_usage() -> None:
    summary = summarize_stream([{"messageStart": {"role": "assistant"}}])  # pyright: ignore[reportArgumentType]
    assert (summary.text, summary.tool_calls, summary.stop_reason) == (None, (), None)
    assert set(summary.usage.values()) == {None}


def test_conversation_records_system_prompt_and_tool_specs_only_when_they_change() -> None:
    known = Conversations()
    first = known.place([user("hi")], "Be brief.", [{"name": "a"}])
    second = known.place([user("hi"), assistant("ok"), user("more")], "Be brief.", [{"name": "a"}])
    third = known.place([user("hi"), assistant("ok"), user("more"), assistant("ok"), user("x")], "Be kind.", [])
    assert ("system_prompt" in first, "system_prompt" in second, third.get("system_prompt")) == (
        True,
        False,
        "Be kind.",
    )
    assert ("tool_specs" in second, third.get("tool_specs")) == (False, [])
    assert [first["call"], second["call"], third["call"]] == [1, 2, 3]
    assert second["messages"] == [assistant("ok"), user("more")]


def test_call_that_continues_no_conversation_starts_one_of_its_own() -> None:
    known = Conversations()
    known.place([user("hi")], None, None)
    shortened = known.place([user("summary of the talk so far")], None, None)
    same_start = known.place([user("hi")], None, None)
    assert (shortened["conversation"], same_start["conversation"]) == (2, 3)


def test_agents_given_same_first_message_are_told_apart_by_tool_ids_of_their_replies() -> None:
    known = Conversations()
    for number in (1, 2):
        known.place([user("hi")], None, None)
        known.replied(number, [f"tool-{number}"])
    second = known.place([user("hi"), assistant("", "tool-2"), user("result")], None, None)
    first = known.place([user("hi"), assistant("", "tool-1"), user("result")], None, None)
    assert (first["conversation"], second["conversation"]) == (1, 2)


def test_first_line_reads_only_whole_run_start(tmp_path: Path) -> None:
    path = write_record(tmp_path / "r.jsonl", call(1, 1, [user("hi")]))
    assert first_line(path) is not None and first_line(path)["run"] == "r1"  # pyright: ignore[reportOptionalSubscript]
    for text in ('{"kind": "run_sta', '{"kind": "model_call"}\n', "not json\n"):
        (tmp_path / "other.jsonl").write_text(text)
        assert first_line(tmp_path / "other.jsonl") is None
    assert first_line(tmp_path / "missing.jsonl") is None


def test_retry_of_failed_call_continues_its_conversation_and_adds_no_messages() -> None:
    known = Conversations()
    failed = known.place([user("hi")], None, None, failed=True)
    retry = known.place([user("hi")], None, None)
    after = known.place([user("hi"), assistant("ok"), user("more")], None, None)
    assert [failed["conversation"], retry["conversation"], after["conversation"]] == [1, 1, 1]
    assert [failed["call"], retry["call"], after["call"]] == [1, 2, 3]
    assert retry["messages"] == [] and after["messages"] == [assistant("ok"), user("more")]


def test_call_with_same_messages_as_call_that_did_not_fail_starts_conversation_of_its_own() -> None:
    known = Conversations()
    known.place([user("hi")], None, None)
    assert known.place([user("hi")], None, None)["conversation"] == 2
