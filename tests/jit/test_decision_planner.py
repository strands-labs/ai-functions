"""Deciding when a decision point should compile, from the calls it recorded."""

import dataclasses

import pytest
from decision_helpers import decision_function

from ai_functions.experimental.jit.decision import data
from ai_functions.experimental.jit.decision.planner import (
    AGREEMENT,
    FIRST,
    GROWTH,
    UTILIZATION,
    CompileRules,
    CompileState,
    plan_compile,
    read_rows,
)

RULES = CompileRules(
    first_labels=100,
    min_split_labels=5,
    growth_before_live=50,
    growth_factor_live=2.0,
    utilization_ratio=0.8,
    agreement_target=0.85,
    min_audits=10,
    window_sessions=20,
    cooldown_sessions=10,
)


def label(session, source="collecting", label_name="a", decision_model_answer=None):
    return {
        "type": "llm",
        "session": session,
        "label": label_name,
        "source": source,
        "decision_model_answer": decision_model_answer,
    }


def answered(session):
    return {"type": "decision_model", "session": session, "answer": "a"}


def collecting(count, start=0):
    return [label(f"s{n}") for n in range(start, start + count)]


def test_no_compile_before_enough_labels():
    plan = plan_compile(collecting(99), CompileState(), RULES)
    assert not plan.compile
    assert plan.labels == 99
    assert "99 of the 100 labels" in plan.reason


def test_first_compile_fires_with_enough_labels_in_every_split():
    plan = plan_compile(collecting(150), CompileState(), RULES)
    assert (plan.compile, plan.trigger, plan.continue_from) == (True, FIRST, None)
    assert sum(plan.split_labels.values()) == 150
    assert min(plan.split_labels.values()) >= 5


def test_first_compile_waits_for_enough_labels_to_check_it():
    plan = plan_compile(collecting(150), CompileState(), dataclasses.replace(RULES, min_split_labels=1000))
    assert not plan.compile
    assert "the smaller of the calibration and held-out splits holds only" in plan.reason
    assert "a new version needs 1000 in each to be checked" in plan.reason


def test_labels_are_counted_under_label_policy():
    rows = collecting(60) + [label(f"d{n}", "deferred") for n in range(60)]
    assert plan_compile(rows, CompileState(), RULES).labels == 120
    assert plan_compile(rows, CompileState(), dataclasses.replace(RULES, label_policy="unbiased")).labels == 60


def test_cooldown_holds_off_compile():
    state = CompileState(compiled_at_session=145, labels_at_compile=0)
    plan = plan_compile(collecting(150), state, RULES)
    assert not plan.compile
    assert "cooldown" in plan.reason


def test_new_labels_after_compile_that_was_not_accepted_trigger_another():
    state = CompileState(compiled_at_session=100, labels_at_compile=100)
    assert not plan_compile(collecting(149), state, RULES).compile
    plan = plan_compile(collecting(150), state, RULES)
    assert (plan.compile, plan.trigger) == (True, GROWTH)


def live_state(**changes):
    settings = {
        "compiled_at_session": 0,
        "labels_at_compile": 100,
        "live": True,
        "live_utilization": 0.9,
        "adapter": "adapters/v1",
    }
    return CompileState(**(settings | changes))


def live_rows(answered_share=0.9, audits=0, agreeing=0, sessions=40, extra_labels=0):
    """Sessions of a live version, each with 10 calls of which it answers a share, and audits in the last session."""
    rows = collecting(extra_labels, start=10_000)
    for n in range(sessions):
        session = f"live{n}"
        for call in range(10):
            rows.append(answered(session) if call < answered_share * 10 else label(session, "deferred"))
    for n in range(audits):
        rows.append(label(f"live{sessions - 1}", "audit", "a", "a" if n < agreeing else "b"))
    return rows


def test_live_version_doing_well_does_not_compile():
    plan = plan_compile(live_rows(audits=20, agreeing=19), live_state(), RULES)
    assert not plan.compile
    assert plan.utilization == pytest.approx(0.9, abs=0.02)
    assert plan.agreement == pytest.approx(0.95)


def test_doubling_labels_since_live_version_compile_triggers_recompile():
    plan = plan_compile(live_rows(extra_labels=200), live_state(), RULES)
    assert (plan.compile, plan.trigger, plan.continue_from) == (True, GROWTH, "adapters/v1")


def test_after_rejected_recompile_no_trigger_fires_until_enough_new_labels_arrive():
    rules = dataclasses.replace(RULES, growth_after_rejected=100)
    # Labels have doubled since the live version's compile, and the live version answers fewer calls. A
    # recompile on 250 labels was just rejected, though, and only 50 new labels have come in since.
    rows = live_rows(answered_share=0.5, extra_labels=200)
    state = live_state(rejected_labels=plan_compile(rows, live_state(), rules).labels - 50)
    plan = plan_compile(rows, state, rules)
    assert not plan.compile and plan.reason == (
        "only 50 of the 100 new labels since a recompile that was not accepted are recorded"
    )
    again = plan_compile(rows, live_state(rejected_labels=plan.labels - 100), rules)
    assert (again.compile, again.trigger) == (True, GROWTH)


def test_answering_smaller_share_of_calls_triggers_recompile():
    plan = plan_compile(live_rows(answered_share=0.6), live_state(), RULES)
    assert (plan.compile, plan.trigger) == (True, UTILIZATION)
    assert plan.utilization == pytest.approx(0.6)


def test_agreeing_less_on_audits_triggers_recompile():
    plan = plan_compile(live_rows(audits=20, agreeing=12), live_state(), RULES)
    assert (plan.compile, plan.trigger) == (True, AGREEMENT)
    assert plan.agreement == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("audits", "agreeing", "reason"),
    [
        (
            39,
            30,
            "the live version agreed with the LLM on 30 of 39 recent audits (76.9%), with a 68% confidence interval "
            "of [69.6%, 82.9%], whose upper end, 82.9%, is below the 85.0% target",
        ),
        (
            43,
            36,
            "the live version agreed with the LLM on 36 of 43 recent audits (83.7%), with a 68% confidence interval "
            "of [77.3%, 88.6%], whose upper end, 88.6%, reaches the 85.0% target, so the drop may be chance",
        ),
        (
            40,
            33,
            "the live version agreed with the LLM on 33 of 40 recent audits (82.5%), with a 68% confidence interval "
            "of [75.7%, 87.7%], whose upper end, 87.7%, reaches the 85.0% target, so the drop may be chance",
        ),
    ],
)
def test_agreement_triggers_recompile_only_when_interval_upper_end_is_below_target(audits, agreeing, reason):
    plan = plan_compile(live_rows(audits=audits, agreeing=agreeing), live_state(), RULES)
    fires = "is below" in reason
    assert (plan.compile, plan.trigger) == ((True, AGREEMENT) if fires else (False, None))
    assert plan.reason == reason
    assert (plan.agreement, plan.audits) == (pytest.approx(agreeing / audits), audits)


def test_upper_end_just_under_target_is_shown_apart_from_it():
    plan = plan_compile(live_rows(audits=67, agreeing=54), live_state(), RULES)
    assert (plan.compile, plan.trigger) == (True, AGREEMENT)
    assert (
        "(80.60%), with a 68% confidence interval of [75.33%, 84.96%], whose upper end, 84.96%, is below the 85.00%"
        in (plan.reason)
    )


def test_agreement_z_of_zero_compares_measured_agreement_with_target():
    rules = dataclasses.replace(RULES, agreement_z=0.0)
    plan = plan_compile(live_rows(audits=33, agreeing=28), live_state(), rules)
    assert (plan.compile, plan.trigger) == (True, AGREEMENT)
    assert (
        plan.reason == "the live version agreed with the LLM on 28 of 33 recent audits (84.8%), below the 85.0% target"
    )
    assert not plan_compile(live_rows(audits=33, agreeing=28), live_state(), RULES).compile


def test_wider_interval_needs_agreement_to_fall_further():
    rules = dataclasses.replace(RULES, agreement_z=1.96)
    plan = plan_compile(live_rows(audits=39, agreeing=30), live_state(), rules)
    assert not plan.compile
    assert "with a 95% confidence interval of [61.7%, 87.4%], whose upper end, 87.4%, reaches" in plan.reason
    assert plan_compile(live_rows(audits=39, agreeing=20), live_state(), rules).trigger == AGREEMENT


def test_agreement_at_target_does_not_name_interval():
    plan = plan_compile(live_rows(audits=20, agreeing=17), live_state(), RULES)
    assert not plan.compile
    assert plan.reason == "the live version is doing well, and its labels have not grown enough"


def test_no_audits_judge_no_agreement_even_when_none_are_needed():
    plan = plan_compile(live_rows(), live_state(), dataclasses.replace(RULES, min_audits=0))
    assert (plan.agreement, plan.audits, plan.compile) == (None, 0, False)


def test_utilization_compile_names_share_it_fell_below():
    plan = plan_compile(live_rows(answered_share=0.6), live_state(), RULES)
    assert "below 72.0%, which is 0.8 of its 90.0% when it went live" in plan.reason


def test_too_few_audits_do_not_judge_agreement():
    plan = plan_compile(live_rows(audits=5, agreeing=0), live_state(), RULES)
    assert not plan.compile
    assert (plan.agreement, plan.audits) == (None, 5)


def test_only_recent_sessions_measure_live_version():
    old_and_poor = live_rows(answered_share=0.3, sessions=40)
    recent_and_good = [row | {"session": f"new{row['session']}"} for row in live_rows(answered_share=0.9, sessions=20)]
    plan = plan_compile(old_and_poor + recent_and_good, live_state(labels_at_compile=10_000), RULES)
    assert plan.utilization == pytest.approx(0.9, abs=0.02)
    assert not plan.compile


def test_yes_or_no_audit_agrees_when_its_bool_answer_matches_label():
    rows = live_rows() + [label("live39", "audit", "true", True) for _ in range(20)]
    assert plan_compile(rows, live_state(), RULES).agreement == 1.0


def test_rules_come_from_compile_section_of_recipe():
    rules = CompileRules.from_mapping({"first_labels": 500, "label_policy": "unbiased"})
    assert (rules.first_labels, rules.label_policy, rules.cooldown_sessions) == (500, "unbiased", 24)
    with pytest.raises(ValueError, match="unknown compile rules"):
        CompileRules.from_mapping({"first_label": 500})


def test_compile_rules_have_documented_defaults():
    rules = CompileRules()
    assert (rules.first_labels, rules.growth_before_live, rules.growth_factor_live) == (1000, 750, 2.0)
    assert (rules.utilization_ratio, rules.agreement_target, rules.cooldown_sessions) == (0.8, 0.85, 24)
    assert rules.label_policy == "all"
    assert (rules.min_audits, rules.agreement_z) == (20, 1.0)


def test_rows_are_read_for_one_question_in_order_they_were_written(tmp_path):
    from typing import Literal

    @decision_function(decision_point=True)
    def classify(review: str) -> Literal["a", "b"]:
        """Classify: {review}"""

    question = classify.decision_question
    for n in range(3):
        data.write_row(
            tmp_path, question, data.LLM_ROW, {"function_name": "classify", "session": f"s{n}", "label": "a"}
        )
    rows = read_rows(tmp_path, "classify", question.fingerprint)
    assert [row["session"] for row in rows] == ["s0", "s1", "s2"]
    assert read_rows(tmp_path, "classify", "0" * 16) == []


def test_audited_calls_count_as_ones_live_version_was_confident_about():
    rows = [answered("s1") for _ in range(8)] + [label("s1", "audit", "a", "a") for _ in range(2)]
    rows += [label("s1", "deferred") for _ in range(10)]
    assert plan_compile(rows, live_state(labels_at_compile=10_000), RULES).utilization == pytest.approx(0.5)


def test_recompile_names_labels_its_adapter_was_trained_on():
    plan = plan_compile(live_rows(extra_labels=200), live_state(labels_at_compile=100), RULES)
    assert (plan.continue_from, plan.continue_from_labels) == ("adapters/v1", 100)


def test_first_compile_and_one_after_rejection_start_from_no_adapter():
    first = plan_compile(collecting(1200), CompileState(), RULES)
    assert (first.trigger, first.continue_from, first.continue_from_labels) == ("first", None, None)
    rejected = CompileState(compiled_at_session=0, labels_at_compile=100)
    again = plan_compile(collecting(1200), rejected, RULES)
    assert (again.trigger, again.continue_from, again.continue_from_labels) == ("growth", None, None)


def test_recompile_names_policy_its_adapter_labels_were_counted_under():
    plan = plan_compile(live_rows(extra_labels=200), live_state(label_policy="unbiased"), RULES)
    assert plan.continue_from_policy == "unbiased"
    first = plan_compile(collecting(1200), CompileState(), RULES)
    assert first.continue_from_policy is None


def failed(session):
    return {**label(session, "fallback"), "fallback_reason": "error"}


def test_failed_share_counts_only_failed_calls_among_those_decision_model_was_asked():
    from ai_functions.experimental.jit.decision.planner import failed_share

    rows = [answered("s1")] * 6 + [label("s1", "deferred"), failed("s1"), failed("s1")]
    rows += [{**label("s1", "fallback"), "fallback_reason": reason} for reason in ("invalid", "post_condition")]
    rows += [label("s2"), label("s3", "exploration"), label("s4", "audit", "a", "a")]
    assert failed_share(rows) == pytest.approx(2 / 12)
    assert failed_share([label("s1"), label("s2", "exploration")]) is None


def test_window_with_many_failed_calls_does_not_trigger_recompile():
    rows = live_rows(answered_share=0.6)
    sessions = [f"live{n}" for n in range(40)]
    rows += [failed(session) for session in sessions[-20:]]
    plan = plan_compile(rows, live_state(), RULES)
    assert not plan.compile
    assert plan.failed_share == pytest.approx(20 / 220)
    assert (
        "9.1% of the live version's recent calls failed, more than 5.0%, so the window does not judge it" in plan.reason
    )


def test_few_failed_calls_still_let_window_judge_model():
    rows = live_rows(answered_share=0.6) + [failed("live39")]
    plan = plan_compile(rows, live_state(), RULES)
    assert (plan.compile, plan.trigger) == (True, UTILIZATION)
    assert plan.failed_share == pytest.approx(1 / 201)


def test_many_failed_calls_never_stop_growth_compile():
    rows = live_rows(extra_labels=200) + [failed(f"live{n}") for n in range(20, 40)]
    plan = plan_compile(rows, live_state(), RULES)
    assert (plan.compile, plan.trigger) == (True, GROWTH)


def test_higher_max_failed_share_lets_window_judge_more_failed_calls():
    rows = live_rows(answered_share=0.6) + [failed(f"live{n}") for n in range(20, 40)]
    rules = dataclasses.replace(RULES, max_failed_share=0.2)
    assert plan_compile(rows, live_state(), rules).trigger == UTILIZATION


def test_explored_calls_are_not_counted_as_calls_decision_model_was_asked():
    rows = live_rows(answered_share=0.9)
    rows += [label(f"live{n}", "exploration") for n in range(20, 40) for _ in range(10)]
    plan = plan_compile(rows, live_state(), RULES)
    assert plan.utilization == pytest.approx(0.9) and plan.trigger != UTILIZATION


def test_few_failed_calls_do_not_lower_share_of_calls_live_version_answers():
    rows = live_rows(answered_share=0.9) + [failed("live39")] * 4
    plan = plan_compile(rows, live_state(), RULES)
    assert plan.utilization == pytest.approx(0.9) and plan.failed_share == pytest.approx(4 / 204)


def test_backfilled_labels_say_nothing_of_a_live_decision_model():
    from ai_functions.experimental.jit.decision.planner import failed_share

    backfilled = [label(f"r{n}", source="backfilled") for n in range(4)]
    live = [answered(f"s{n}") for n in range(4)]
    plan = plan_compile([*backfilled, *live], CompileState(), RULES)
    assert plan.utilization == 1.0, "no model was asked the backfilled calls, so they aren't calls it declined"
    failed = {**label("f", source="fallback"), "fallback_reason": "error"}
    assert failed_share([*backfilled, answered("s"), failed]) == 0.5


def test_a_read_runs_backfilled_labels_count_toward_training_only():
    read = [{**label(f"s{n}", source="backfilled"), "backfilled_from": "read"} for n in range(30)]
    plan = plan_compile(read, CompileState(), RULES)
    assert plan.split_labels == {"train": 30, "calibration": 0, "heldout": 0}


def test_rows_of_excluded_sessions_are_left_out(tmp_path):
    from typing import Literal

    from ai_functions.experimental.jit.decision import labels
    from ai_functions.experimental.jit.decision.questions import question_for

    question = question_for(Literal["billing", "technical"])
    for session in ("kept", "evaluated"):
        payload = labels.label_payload("triage", "triage", question, "Hi", session, "billing", None)
        data.write_row(tmp_path, question, data.LLM_ROW, payload)
    assert [row["session"] for row in read_rows(tmp_path, "triage", question.fingerprint)] == ["kept", "evaluated"]
    assert [row["session"] for row in read_rows(tmp_path, "triage", question.fingerprint, {"evaluated"})] == ["kept"]
