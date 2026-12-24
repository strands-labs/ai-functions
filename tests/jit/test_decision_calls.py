"""Deciding and labeling a call with ``decision.calls`` alone, as a caller such as an agent's gate does."""

import json
import logging
from pathlib import Path
from typing import Literal

import pytest
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult, Uncertain

from ai_functions.experimental.jit.decision.ask import DECISION_MODEL_EVENT, QUESTION_ID
from ai_functions.experimental.jit.decision.calls import (
    Answer,
    CallRecord,
    CallSettings,
    Deferral,
    Hold,
    decide,
    record_label,
)
from ai_functions.experimental.jit.decision.labels import DECISION_LABEL_EVENT
from ai_functions.experimental.jit.decision.questions import question_for
from ai_functions.types.events import CustomEvent

QUESTION = question_for(Literal["billing", "technical", "sales"])
STATE = "user: I was charged twice"


class SetDecisionModel(DecisionModel):
    """A decision model with a set answer and confidence, uncertain below the question's minimum."""

    def __init__(self, answer: str, confidence: float = 0.9) -> None:
        self.answer, self.confidence = answer, confidence

    async def _ask(self, state, questions, **kwargs) -> DecisionResult:
        uncertainty = questions[QUESTION_ID].get("uncertainty")
        minimum = uncertainty["min_confidence"] if isinstance(uncertainty, dict) else None
        uncertain = minimum is not None and self.confidence < minimum
        return DecisionResult(
            answers={QUESTION_ID: Uncertain() if uncertain else self.answer},
            metadata=DecisionMetadata(latency_ms=4, confidence={QUESTION_ID: self.confidence}),
        )


def recorder(tmp_path: Path, decision_point: str | None = "route") -> tuple[CallRecord, list[CustomEvent]]:
    events: list[CustomEvent] = []
    record = CallRecord("route-gate", decision_point, "session-1", events.append, tmp_path / "data")
    return record, events


def rows(tmp_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for path in (tmp_path / "data").rglob("*.jsonl") for line in path.read_text().splitlines()]


async def test_without_decision_model_call_is_collected_and_records_nothing_yet(tmp_path: Path) -> None:
    record, events = recorder(tmp_path)
    assert await decide(None, QUESTION, STATE, CallSettings(), record) == Deferral("collecting")
    assert events == [] and rows(tmp_path) == []


async def test_confident_answer_is_recorded_with_its_event_and_row(tmp_path: Path) -> None:
    record, events = recorder(tmp_path)
    assert await decide(SetDecisionModel("billing"), QUESTION, STATE, CallSettings(), record) == Answer("billing")
    [event] = events
    assert (event.kind, event.payload["outcome"], event.payload["session"]) == (
        DECISION_MODEL_EVENT,
        "answered",
        "session-1",
    )
    [row] = rows(tmp_path)
    assert (row["type"], row["function_name"], row["decision_point"], row["state"]) == (
        "decision_model",
        "route-gate",
        "route",
        STATE,
    )


async def test_label_recorded_later_takes_cost_it_is_given_and_why_llm_answered(tmp_path: Path) -> None:
    record, events = recorder(tmp_path)
    settings = CallSettings(threshold=0.95)
    deferral = await decide(SetDecisionModel("billing", confidence=0.5), QUESTION, STATE, settings, record)
    assert isinstance(deferral, Deferral) and deferral.source == "deferred" and deferral.latency_ms == 4
    # The label is recorded once the LLM's answer is known, which for a gate may be several model calls later.
    cost = {"llm_input_tokens": 300, "llm_output_tokens": 20, "decision_model_latency_ms": deferral.latency_ms}
    record_label(QUESTION, STATE, "technical", deferral, settings, record, cost)
    label = events[-1]
    assert label.kind == DECISION_LABEL_EVENT
    assert (label.payload["label"], label.payload["source"], label.payload["cost"]) == ("technical", "deferred", cost)
    assert [row["type"] for row in rows(tmp_path)] == ["llm"]


async def test_label_outside_options_or_outside_decision_point_records_nothing(tmp_path: Path) -> None:
    record, events = recorder(tmp_path)
    record_label(QUESTION, STATE, "refunds", Deferral("collecting"), CallSettings(), record, {})
    outside, outside_events = recorder(tmp_path, decision_point=None)
    record_label(QUESTION, STATE, "billing", Deferral("collecting"), CallSettings(), outside, {})
    assert events == outside_events == [] and rows(tmp_path) == []


async def test_answer_that_fails_check_falls_back_with_its_reasons(tmp_path: Path) -> None:
    record, events = recorder(tmp_path)

    async def no_billing(value: object) -> list[str]:
        return ["billing is handled elsewhere"] if value == "billing" else []

    deferral = await decide(SetDecisionModel("billing"), QUESTION, STATE, CallSettings(), record, no_billing)
    assert deferral == Deferral("fallback", answer="billing", latency_ms=4, reason="post_condition", confidence=0.9)
    [event] = events
    assert event.payload["post_condition_errors"] == ["billing is handled elsewhere"]


@pytest.mark.parametrize("reason", ["handed_off", "blocked"])
async def test_answer_held_back_falls_back_with_hold_and_no_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    record, events = recorder(tmp_path)

    def hold_billing(value: object) -> Hold | None:
        return Hold(reason, "billing can't be used here") if value == "billing" else None

    caplog.set_level(logging.WARNING, logger="ai_functions.experimental.jit.decision.calls")
    deferral = await decide(SetDecisionModel("billing"), QUESTION, STATE, CallSettings(), record, hold=hold_billing)
    assert deferral == Deferral("fallback", answer="billing", latency_ms=4, reason=reason, confidence=0.9)
    [event] = events
    assert (event.payload["outcome"], event.payload["reason"], event.payload["held"]) == (
        "fell_back",
        reason,
        "billing can't be used here",
    )
    assert caplog.records == []
    record_label(QUESTION, STATE, "billing", deferral, CallSettings(), record, {})
    [row] = rows(tmp_path)
    assert (row["source"], row["fallback_reason"]) == ("fallback", reason)


async def test_answer_held_back_is_not_checked_or_audited(tmp_path: Path) -> None:
    record, events = recorder(tmp_path)
    checked: list[object] = []

    async def check(value: object) -> list[str]:
        checked.append(value)
        return []

    settings = CallSettings(audit_rate=1.0)
    hold = lambda value: Hold("handed_off", "hands the call to the LLM")  # noqa: E731
    deferral = await decide(SetDecisionModel("billing"), QUESTION, STATE, settings, record, check, hold)
    assert isinstance(deferral, Deferral) and deferral.reason == "handed_off" and checked == []


async def test_answer_not_held_back_is_used(tmp_path: Path) -> None:
    record, _ = recorder(tmp_path)
    decided = await decide(
        SetDecisionModel("billing"), QUESTION, STATE, CallSettings(), record, hold=lambda value: None
    )
    assert decided == Answer("billing")


def test_hold_with_reason_that_is_not_hold_reason_is_refused() -> None:
    with pytest.raises(ValueError, match=r"a hold's reason must be one of \['handed_off', 'blocked'\], got 'invalid'"):
        Hold("invalid", "why")


async def test_label_takes_more_fields_in_its_event_and_row(tmp_path: Path) -> None:
    record, events = recorder(tmp_path)
    record_label(QUESTION, STATE, "billing", Deferral("collecting"), CallSettings(), record, {}, {"labeled_by": "llm"})
    assert events[-1].payload["labeled_by"] == "llm"
    [row] = rows(tmp_path)
    assert (row["label"], row["labeled_by"]) == ("billing", "llm")


@pytest.mark.parametrize("name", ["label", "source", "type", "recorded_at", "fallback_reason"])
async def test_label_field_that_replaces_recorded_one_is_refused(tmp_path: Path, name: str) -> None:
    record, events = recorder(tmp_path)
    with pytest.raises(ValueError, match=rf"a label's fields can't replace the ones it records, got \['{name}'\]"):
        record_label(QUESTION, STATE, "billing", Deferral("collecting"), CallSettings(), record, {}, {name: "x"})
    assert events == [] and rows(tmp_path) == []


async def test_record_that_writes_no_rows_still_records_events_and_logs_no_warning(tmp_path: Path, caplog) -> None:
    events: list[CustomEvent] = []
    record = CallRecord("route-gate", "route", "session-1", events.append, None, write_rows=False)
    with caplog.at_level(logging.WARNING):
        assert await decide(SetDecisionModel("billing"), QUESTION, STATE, CallSettings(), record) == Answer("billing")
        record_label(QUESTION, STATE, "technical", Deferral("collecting"), CallSettings(), record, {})
    assert [event.kind for event in events] == [DECISION_MODEL_EVENT, DECISION_LABEL_EVENT]
    assert not caplog.records


async def test_record_fields_go_into_every_event_and_row(tmp_path: Path) -> None:
    events: list[CustomEvent] = []
    record = CallRecord("route-gate", "route", "session-1", events.append, tmp_path / "data", fields={"run": "r1"})
    await decide(SetDecisionModel("billing"), QUESTION, STATE, CallSettings(), record)
    record_label(QUESTION, STATE, "technical", Deferral("collecting"), CallSettings(), record, {})
    assert [event.payload["run"] for event in events] == ["r1", "r1"]
    assert [row["run"] for row in rows(tmp_path)] == ["r1", "r1"]


def test_record_field_named_like_field_of_label_is_refused(tmp_path: Path) -> None:
    record = CallRecord(
        "route-gate", "route", "session-1", lambda event: None, tmp_path / "data", fields={"label": "x"}
    )
    with pytest.raises(ValueError, match="can't replace the ones it records"):
        record_label(QUESTION, STATE, "technical", Deferral("collecting"), CallSettings(), record, {})
