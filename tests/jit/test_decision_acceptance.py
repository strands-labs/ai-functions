"""Deciding whether a newly trained decision model is accepted, from HMF's reports."""

import json
import shutil

import pytest
from decision_helpers import FIXTURES

from ai_functions.experimental.jit.decision._percent import interval_against_target
from ai_functions.experimental.jit.decision.acceptance import (
    AcceptanceRules,
    ReportError,
    bootstrap_interval,
    check_acceptance,
    job_report_paths,
    live_report_paths,
    pipeline_confusion,
    pipeline_f1,
    read_reports,
    wilson_interval,
    wilson_lower_bound,
)


@pytest.fixture
def job(tmp_path):
    """A job folder holding HMF's reports, as a compile leaves them."""
    (tmp_path / "adapter").mkdir()
    (tmp_path / "reports").mkdir()
    shutil.copy(
        FIXTURES / "decision_reports" / "decision_calibration.json", tmp_path / "adapter" / "decision_calibration.json"
    )
    shutil.copy(FIXTURES / "decision_reports" / "adapter_heldout.json", tmp_path / "reports" / "adapter_heldout.json")
    shutil.copy(FIXTURES / "decision_reports" / "base_heldout.json", tmp_path / "reports" / "base_heldout.json")
    return tmp_path


def edit(path, change):
    report = json.loads(path.read_text())
    change(report)
    path.write_text(json.dumps(report))


def test_report_numbers_are_read(job):
    calibration, heldout, base = job_report_paths(job)
    numbers = read_reports(calibration, heldout, "choice", base)
    assert (numbers.threshold, numbers.heldout_rows, numbers.heldout_taken) == (0.83, 144, 96)
    assert numbers.heldout_accuracy == pytest.approx(0.979)
    assert (numbers.heldout_overall_accuracy, numbers.base_overall_accuracy) == (
        pytest.approx(0.903),
        pytest.approx(0.42),
    )


def test_model_whose_taken_answers_are_accurate_enough_is_accepted(job):
    calibration, heldout, base = job_report_paths(job)
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules(), base)
    assert result.accepted
    assert result.reason.startswith("accepted")


def test_model_without_threshold_is_rejected(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r["gate"]["thresholds"].update(choice=None))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert not result.accepted
    assert "no threshold" in result.reason


@pytest.mark.parametrize(
    ("threshold", "accepted", "message"),
    [
        (0.5, True, "accepted"),
        (1.0, True, "accepted"),
        (0.83, True, "accepted"),
        (0.499, False, "threshold 0.499 is below the lowest accepted, 0.500"),
        (0.4996, False, "threshold 0.4996 is below the lowest accepted, 0.5000"),
        (1.0004, False, "threshold 1.0004 is above 1.0000, so it takes no answer"),
        (0.2, False, "would take answers the model is not confident about"),
        (0.0, False, "threshold 0.000 is below the lowest accepted, 0.500"),
        (1.2, False, "threshold 1.200 is above 1.000, so it takes no answer"),
    ],
)
def test_gate_threshold_must_be_between_one_half_and_one(job, threshold, accepted, message):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r["gate"]["thresholds"].update(choice=threshold))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert result.accepted is accepted
    assert message in result.reason
    assert result.numbers.threshold == threshold


def test_lowest_accepted_threshold_is_set_by_min_threshold(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r["gate"]["thresholds"].update(choice=0.4))
    assert not check_acceptance(calibration, heldout, "choice", AcceptanceRules()).accepted
    assert check_acceptance(calibration, heldout, "choice", AcceptanceRules(min_threshold=0.34)).accepted
    edit(calibration, lambda r: r["gate"]["thresholds"].update(choice=0.83))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules(min_threshold=0.9))
    assert not result.accepted and "threshold 0.830 is below the lowest accepted, 0.900" in result.reason


def test_threshold_outside_range_is_checked_before_answers_it_takes(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r["gate"]["thresholds"].update(choice=0.3))
    edit(heldout, lambda r: r["gate"]["by_kind"]["choice"].update(taken=5))
    assert "below the lowest accepted" in check_acceptance(calibration, heldout, "choice", AcceptanceRules()).reason


def test_too_few_taken_answers_are_rejected(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(heldout, lambda r: r["gate"]["by_kind"]["choice"].update(taken=10))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert not result.accepted
    assert "only 10 held-out answers" in result.reason


def test_taken_answers_below_target_are_rejected(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(heldout, lambda r: r["gate"]["by_kind"]["choice"].update(accuracy=0.88))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert not result.accepted
    assert result.reason.startswith("rejected: ") and "is below the 90.0% target" in result.reason


def test_bound_just_under_target_is_shown_apart_from_it(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(heldout, lambda r: r["gate"]["by_kind"]["choice"].update(taken=58, accuracy=52 / 58))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules(target=0.85))
    assert not result.accepted
    assert (
        "52 of 58 held-out answers taken at the threshold 0.830 were right (89.66%), with a 68% confidence "
        "interval of [84.96%, 93.00%], whose lower end, 84.96%, is below the 85.00% target"
    ) in result.reason


@pytest.mark.parametrize(
    ("right", "taken", "reason"),
    [
        (
            62,
            72,
            "rejected: 62 of 72 held-out answers taken at the threshold 0.830 were right (86.1%), with a 68% "
            "confidence interval of [81.5%, 89.7%], whose lower end, 81.5%, is below the 85.0% target",
        ),
        (
            132,
            141,
            "accepted: 132 of 141 held-out answers taken at the threshold 0.830 were right (93.6%), with a 68% "
            "confidence interval of [91.2%, 95.4%], whose lower end, 91.2%, reaches the 85.0% target",
        ),
    ],
)
def test_reason_gives_counts_interval_and_its_lower_end(job, right, taken, reason):
    calibration, heldout, _ = job_report_paths(job)
    edit(heldout, lambda r: r["gate"]["by_kind"]["choice"].update(taken=taken, accuracy=right / taken))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules(target=0.85))
    assert result.reason == reason
    assert result.accepted is reason.startswith("accepted")


def test_reason_gives_confidence_level_that_z_sets(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(heldout, lambda r: r["gate"]["by_kind"]["choice"].update(taken=141, accuracy=132 / 141))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules(target=0.85, z=1.96))
    assert "with a 95% confidence interval of [88.3%, 96.6%], whose lower end, 88.3%" in result.reason


def test_wilson_interval_stays_between_zero_and_one_and_holds_share():
    for right, count in [(0, 20), (20, 20), (62, 72), (1, 1)]:
        lower, upper = wilson_interval(right / count, count, 1.0)
        assert 0 <= lower <= right / count <= upper + 1e-12 and upper <= 1
    assert wilson_interval(1.0, 20, 1.0) == (pytest.approx(0.9524, abs=1e-4), pytest.approx(1.0))
    assert wilson_interval(0.6, 30, 0.0) == (pytest.approx(0.6), pytest.approx(0.6))
    assert wilson_interval(0.5, 0, 1.0) == (0.0, 1.0)
    assert wilson_lower_bound(62 / 72, 72, 1.0) == wilson_interval(62 / 72, 72, 1.0)[0]


def test_few_taken_answers_need_higher_accuracy():
    assert wilson_lower_bound(0.95, 20, 1.0) < wilson_lower_bound(0.95, 200, 1.0) < 0.95
    rules = AcceptanceRules(target=0.9, min_taken=10)
    assert wilson_lower_bound(0.93, 20, rules.z) < rules.target < wilson_lower_bound(0.93, 2000, rules.z)


@pytest.mark.parametrize(
    ("which", "change", "message"),
    [
        ("calibration", lambda r: r.pop("gate"), "has no gate"),
        ("calibration", lambda r: r["gate"].pop("thresholds"), "has no gate.thresholds"),
        ("calibration", lambda r: r["gate"]["thresholds"].pop("choice"), "no threshold for the kind 'choice'"),
        ("calibration", lambda r: r["gate"]["thresholds"].update(choice="high"), "neither a number nor null"),
        ("heldout", lambda r: r.pop("gate"), "has no gate.by_kind.choice"),
        ("heldout", lambda r: r["gate"]["by_kind"]["choice"].pop("taken"), "has no gate.by_kind.choice.taken"),
        ("heldout", lambda r: r["gate"]["by_kind"]["choice"].update(rows="144"), "rows is not an integer"),
        ("heldout", lambda r: r.pop("overall"), "has no overall.accuracy"),
    ],
)
def test_report_missing_field_rejects_model_and_names_field(job, which, change, message):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration if which == "calibration" else heldout, change)
    with pytest.raises(ReportError, match=message):
        read_reports(calibration, heldout, "choice")
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert not result.accepted
    assert result.numbers is None
    assert "could not be read" in result.reason and message in result.reason


def test_missing_or_broken_report_rejects_model(job):
    calibration, heldout, _ = job_report_paths(job)
    heldout.unlink()
    assert not check_acceptance(calibration, heldout, "choice", AcceptanceRules()).accepted
    heldout.write_text("{not json")
    assert "cannot be read" in check_acceptance(calibration, heldout, "choice", AcceptanceRules()).reason


def test_extra_fields_in_report_are_ignored(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(heldout, lambda r: r.update(a_new_field={"from": "a newer HMF"}))
    assert check_acceptance(calibration, heldout, "choice", AcceptanceRules()).accepted


def test_base_report_is_optional(job):
    calibration, heldout, _ = job_report_paths(job)
    assert read_reports(calibration, heldout, "choice").base_overall_accuracy is None


def test_raised_threshold_is_judged_at_raised_one_and_reason_names_both(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r["gate"]["thresholds"].update(choice=0.5))
    edit(calibration, lambda r: r.update(gate_floor={"floor": 0.5, "fitted": {"choice": 0.443}}))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert result.accepted
    assert "taken at the threshold 0.500 (raised from the fitted 0.443) were right (97.9%)" in result.reason
    assert (result.numbers.threshold, result.numbers.fitted_threshold) == (0.5, 0.443)


def test_threshold_that_was_not_raised_has_no_fitted_one(job):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r.update(gate_floor={"floor": 0.5, "fitted": {"noul": 0.4}}))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert result.accepted and result.numbers.fitted_threshold is None
    assert "raised" not in result.reason


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"floor": 0.5}, "has no gate_floor.fitted"),
        ({"fitted": {"choice": "low"}}, "gate_floor.fitted.choice is not a number"),
    ],
)
def test_broken_record_of_raised_threshold_rejects_model(job, record, message):
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r.update(gate_floor=record))
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules())
    assert not result.accepted and message in result.reason


def noul_job(job, by_label, threshold=0.9):
    """Turns the job's reports into those of a noul question, whose held-out gate section has by_label."""
    calibration, heldout, _ = job_report_paths(job)
    edit(calibration, lambda r: r["gate"]["thresholds"].update(noul=threshold))
    rows = sum(entry["rows"] for entry in by_label.values())
    taken = sum(entry["taken"] for entry in by_label.values())
    right = sum(entry["taken_as"].get(label, 0) for label, entry in by_label.items())
    block = {"rows": rows, "taken": taken, "share": taken / rows, "accuracy": right / taken if taken else None}
    edit(heldout, lambda r: r["gate"]["by_kind"].update(noul={**block, "by_label": by_label}))
    return calibration, heldout


PIPELINE = AcceptanceRules(measure="pipeline_f1", target=0.9)


def test_pipeline_f1_counts_llm_labels_for_rows_not_taken():
    by_label = {
        "true": {"rows": 20, "taken": 10, "taken_as": {"true": 9, "false": 1}},
        "false": {"rows": 180, "taken": 170, "taken_as": {"false": 168, "true": 2}},
    }
    confusion = pipeline_confusion(by_label)
    # The LLM answers true for the 10 true rows not taken, and the decision model for 9 taken ones.
    assert confusion[("true", "true")] == 19 and confusion[("true", "false")] == 1
    assert confusion[("false", "true")] == 2 and confusion[("false", "false")] == 178
    assert pipeline_f1(confusion, ["true"]) == pytest.approx(2 * 19 / (2 * 19 + 2 + 1))


def test_model_that_leaves_every_true_answer_to_llm_is_accepted(job):
    by_label = {
        "true": {"rows": 30, "taken": 0, "taken_as": {}},
        "false": {"rows": 270, "taken": 200, "taken_as": {"false": 200}},
    }
    calibration, heldout = noul_job(job, by_label)
    result = check_acceptance(calibration, heldout, "noul", PIPELINE)
    assert result.accepted
    assert result.numbers.heldout_f1 == 1.0
    assert result.reason.startswith(
        "accepted: 200 of 200 held-out answers taken at the threshold 0.900 were right (100.0%), with a 68% "
        "confidence interval of [99.5%, 100.0%], whose lower end, 99.5%, reaches the 90.0% gate target, and with "
        "the LLM's labels for the other 100, the pipeline's F1 on the answer true is 100.0%, with a 68% "
        "confidence interval of [100.0%, 100.0%], whose lower end, 100.0%, reaches the 90.0% target"
    )


def test_wrongly_taken_answers_of_rare_label_are_rejected_though_accuracy_passes(job):
    # Of 280 taken answers, 15 are true rows answered false, so the taken answers are 94.6% accurate, but the F1
    # of the true label falls far below the target.
    by_label = {
        "true": {"rows": 30, "taken": 15, "taken_as": {"false": 15}},
        "false": {"rows": 270, "taken": 265, "taken_as": {"false": 265}},
    }
    calibration, heldout = noul_job(job, by_label)
    assert check_acceptance(calibration, heldout, "noul", AcceptanceRules(target=0.9)).accepted
    result = check_acceptance(calibration, heldout, "noul", PIPELINE)
    assert not result.accepted
    assert result.numbers.heldout_f1 == pytest.approx(2 * 15 / (2 * 15 + 15))
    assert "is below the 90.0% target" in result.reason


def test_too_few_taken_answers_are_rejected_by_pipeline_f1_too(job):
    by_label = {
        "true": {"rows": 30, "taken": 0, "taken_as": {}},
        "false": {"rows": 270, "taken": 5, "taken_as": {"false": 5}},
    }
    calibration, heldout = noul_job(job, by_label)
    result = check_acceptance(calibration, heldout, "noul", PIPELINE)
    assert not result.accepted and "only 5 held-out answers" in result.reason


def test_noul_question_with_no_true_label_or_answer_is_rejected(job):
    by_label = {"false": {"rows": 300, "taken": 250, "taken_as": {"false": 250}}}
    calibration, heldout = noul_job(job, by_label)
    result = check_acceptance(calibration, heldout, "noul", PIPELINE)
    assert not result.accepted
    assert result.reason.startswith("rejected: 250 of 250 held-out answers taken at the threshold 0.900 were right")
    assert result.reason.endswith(
        "reaches the 90.0% gate target, and no held-out label or answer is true, so the F1 of true cannot be judged"
    )


def test_choice_question_is_judged_by_mean_f1_over_its_labels():
    confusion = pipeline_confusion(
        {
            "a": {"rows": 10, "taken": 10, "taken_as": {"a": 8, "b": 2}},
            "b": {"rows": 10, "taken": 0, "taken_as": {}},
        }
    )
    a = 2 * 8 / (2 * 8 + 0 + 2)
    b = 2 * 10 / (2 * 10 + 2 + 0)
    assert pipeline_f1(confusion) == pytest.approx((a + b) / 2)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.pop("by_label"), "has no gate.by_kind.noul.by_label"),
        (lambda b: b["by_label"]["true"].pop("taken_as"), "has no gate.by_kind.noul.by_label.true.taken_as"),
        (lambda b: b["by_label"]["true"].update(taken=3), "by_label.true has counts that do not add up"),
        (
            lambda b: b["by_label"]["true"].update(taken=40, taken_as={"true": 40}),
            "by_label.true has counts that do not add up",
        ),
        (lambda b: b["by_label"]["true"]["taken_as"].update(true="9"), "taken_as.true is not an integer"),
    ],
)
def test_held_out_report_without_readable_by_label_table_rejects_model(job, change, message):
    by_label = {
        "true": {"rows": 30, "taken": 10, "taken_as": {"true": 10}},
        "false": {"rows": 270, "taken": 200, "taken_as": {"false": 200}},
    }
    calibration, heldout = noul_job(job, by_label)
    edit(heldout, lambda r: change(r["gate"]["by_kind"]["noul"]))
    result = check_acceptance(calibration, heldout, "noul", PIPELINE)
    assert not result.accepted
    assert message in result.reason
    # The accuracy measure does not read the by_label table, so it judges the same reports without a read error.
    assert "could not be read" not in check_acceptance(calibration, heldout, "noul", AcceptanceRules()).reason


def test_bootstrap_interval_repeats_holds_f1_and_narrows_with_more_rows():
    small = pipeline_confusion(
        {
            "true": {"rows": 20, "taken": 10, "taken_as": {"true": 8, "false": 2}},
            "false": {"rows": 80, "taken": 70, "taken_as": {"false": 69, "true": 1}},
        }
    )
    large = pipeline_confusion(
        {
            "true": {"rows": 200, "taken": 100, "taken_as": {"true": 80, "false": 20}},
            "false": {"rows": 800, "taken": 700, "taken_as": {"false": 690, "true": 10}},
        }
    )
    for confusion in (small, large):
        low, high = bootstrap_interval(confusion, ["true"], 1.0)
        assert low <= pipeline_f1(confusion, ["true"]) <= high
        assert bootstrap_interval(confusion, ["true"], 1.0) == (low, high)
    assert (lambda i: i[1] - i[0])(bootstrap_interval(large, ["true"], 1.0)) < (lambda i: i[1] - i[0])(
        bootstrap_interval(small, ["true"], 1.0)
    )
    assert bootstrap_interval(small, ["true"], 1.96)[0] <= bootstrap_interval(small, ["true"], 1.0)[0]


def test_few_poor_taken_answers_are_rejected_though_their_pipeline_f1_passes(job):
    # 100 of 1,000 rows are true, and 10 of the 30 taken answers are true rows answered false.
    by_label = {
        "true": {"rows": 100, "taken": 10, "taken_as": {"false": 10}},
        "false": {"rows": 900, "taken": 20, "taken_as": {"false": 20}},
    }
    assert pipeline_f1(pipeline_confusion(by_label), ["true"]) == pytest.approx(0.947, abs=0.001)
    calibration, heldout = noul_job(job, by_label)
    result = check_acceptance(calibration, heldout, "noul", AcceptanceRules(measure="pipeline_f1", gate_target=0.97))
    assert not result.accepted
    assert result.reason.startswith("rejected: 20 of 30 held-out answers taken at the threshold 0.900 were right")
    # Both checks are given, and the reason says which one falls short.
    assert "is below the 97.0% gate target, and with the LLM's labels for the other 970" in result.reason
    assert "the pipeline's F1 on the answer true is 94.7%" in result.reason
    assert result.numbers.heldout_f1 == pytest.approx(0.947, abs=0.001)


def test_taken_answers_are_judged_by_gate_target_and_pipeline_by_target(job):
    # 380 of 400 taken answers are right (95%), which reaches a 0.9 target, but not a 0.97 gate target.
    by_label = {
        "true": {"rows": 50, "taken": 0, "taken_as": {}},
        "false": {"rows": 450, "taken": 400, "taken_as": {"false": 380, "true": 20}},
    }
    calibration, heldout = noul_job(job, by_label)
    assert "reaches the 90.0% gate target" in check_acceptance(calibration, heldout, "noul", PIPELINE).reason
    strict = AcceptanceRules(measure="pipeline_f1", target=0.7, gate_target=0.97)
    result = check_acceptance(calibration, heldout, "noul", strict)
    assert not result.accepted and "is below the 97.0% gate target" in result.reason


def test_unknown_measure_is_refused_rather_than_checked_by_accuracy(job):
    calibration, heldout, _ = job_report_paths(job)
    with pytest.raises(ValueError, match="measure must be one of"):
        check_acceptance(calibration, heldout, "choice", AcceptanceRules(measure="f1"))


def test_interval_wording_can_leave_out_parentheses_and_name_target():
    shared = (0.861, (0.815, 0.897), 1.0, "lower", 0.85)
    assert interval_against_target(*shared).startswith("(86.1%), with a 68% confidence interval")
    assert interval_against_target(*shared, parenthesized=False).startswith("86.1%, with a 68% confidence interval")
    assert interval_against_target(*shared, target_name="gate target").endswith("is below the 85.0% gate target")
    assert interval_against_target(0.861, (0.861, 0.861), 0.0, "lower", 0.85, parenthesized=False) == (
        "86.1%, which reaches the 85.0% target"
    )


def test_pipeline_f1_below_target_rejects_though_taken_answers_reach_gate_target(job):
    by_label = {
        "true": {"rows": 30, "taken": 15, "taken_as": {"false": 15}},
        "false": {"rows": 270, "taken": 265, "taken_as": {"false": 265}},
    }
    calibration, heldout = noul_job(job, by_label)
    result = check_acceptance(calibration, heldout, "noul", AcceptanceRules(measure="pipeline_f1", gate_target=0.9))
    assert result.reason.startswith("rejected: 265 of 280 held-out answers")
    assert "reaches the 90.0% gate target, and with the LLM's labels" in result.reason
    assert result.reason.endswith("is below the 90.0% target")


def write_answers(path, labels, answers, taken):
    """An evaluation's answers, one line per held-out row, as HMF's --rows_out writes them."""
    path.write_text(
        "".join(
            json.dumps({"position": i, "label": label, "answer": answer, "taken": took}) + "\n"
            for i, (label, answer, took) in enumerate(zip(labels, answers, taken, strict=True))
        )
    )


def compared(job, new, live, labels=None, kind="choice", **rules):
    """The acceptance check of a recompile whose new and live versions answered the held-out rows as given.

    ``new`` and ``live`` are each ``(answers, taken)``, over ``labels`` (by default, 200 rows of 0 and 1).
    """
    labels = labels if labels is not None else [i % 2 for i in range(200)]
    paths = live_report_paths(job)
    write_answers(paths[0], labels, *new)
    shutil.copy(FIXTURES / "decision_reports" / "adapter_heldout.json", paths[1])
    write_answers(paths[2], labels, *live)
    calibration, heldout, base = job_report_paths(job)
    return check_acceptance(
        calibration, heldout, kind, AcceptanceRules(**{"compare_to_live": True, **rules}), base, paths
    )


def answers(labels, wrong, taken=None):
    """Answers that are right except at the rows ``wrong``, all taken unless ``taken`` says which."""
    picked = [1 - label if i in wrong else label for i, label in enumerate(labels)]
    return picked, [True] * len(labels) if taken is None else taken


LABELS = [i % 2 for i in range(200)]


def test_recompile_that_answers_better_is_accepted_though_it_misses_fixed_target(job):
    # The fixed target (99% of the taken answers right) would reject the new version, and a wrong answer costs 99.
    result = compared(job, answers(LABELS, set()), answers(LABELS, set(range(0, 20))), target=0.99)
    assert result.accepted, result.reason
    assert result.reason.startswith(
        "accepted: compared with the live version on the same 200 held-out rows, the new version takes 200 answers, "
        "0 of them wrong, and the live version takes 200 answers, 20 of them wrong. With each right answer counted as "
        "1 and each wrong one as -99.0 (the cost at which the gate's 99% target pays), the new version's value is "
        "100.0 per hundred rows against -900.0, a difference of +1000.0"
    )
    calibration, heldout, base = job_report_paths(job)
    assert not check_acceptance(calibration, heldout, "choice", AcceptanceRules(target=0.99), base).accepted


def test_answering_more_wins_only_when_extra_answers_are_as_accurate_as_gate_aims_for(job):
    labels = [i % 2 for i in range(1000)]
    # The live version takes 200 answers, 2 of them wrong (99% right).
    live = answers(labels, {0, 1}, [i < 200 for i in range(1000)])
    # A recompile takes 600, 18 of them wrong (97% right). Its 400 extra answers are 96% right, below the gate's
    # 97% target, so they cost more than they save, and the recompile is rejected.
    loose = answers(labels, set(range(0, 18)), [i < 600 for i in range(1000)])
    assert not compared(job, loose, live, labels, gate_target=0.97).accepted
    # Another takes 600 with 10 wrong (98.3% right), so its extra answers are 98% right, and it is accepted.
    careful = answers(labels, set(range(0, 10)), [i < 600 for i in range(1000)])
    result = compared(job, careful, live, labels, gate_target=0.97)
    assert result.accepted, result.reason
    assert (
        "the new version takes 600 answers, 10 of them wrong, and the live version takes 200 answers, 2 of them wrong"
        in result.reason
    )


def test_answering_more_rightly_is_accepted_and_answering_less_is_rejected(job):
    more = answers(LABELS, set(), [i < 150 for i in range(200)])
    fewer = answers(LABELS, set(), [i < 100 for i in range(200)])
    assert compared(job, more, fewer).accepted
    assert not compared(job, fewer, more).accepted


def test_recompile_with_more_wrong_answers_is_rejected(job):
    result = compared(job, answers(LABELS, set(range(0, 10))), answers(LABELS, set(range(0, 2))))
    assert not result.accepted
    assert (
        result.reason.startswith("rejected: compared with the live version") and "is below the margin" in result.reason
    )


def test_recompile_that_answers_same_is_accepted_and_margin_allows_slightly_less(job):
    same = answers(LABELS, set(range(0, 4)))
    assert compared(job, same, same).accepted
    # A recompile with one more wrong answer (a cost of 9 at the default 90% target, so 5 per hundred rows lower)
    # is rejected at the default margin, and accepted within a margin of 10 per hundred rows.
    worse = answers(LABELS, set(range(0, 5)))
    assert not compared(job, worse, same).accepted
    assert compared(job, worse, same, margin=0.1).accepted


def test_equally_good_versions_pass_only_with_margin_about_as_wide_as_noise(job):
    labels = [i % 2 for i in range(1000)]
    # Each version takes 600 answers, 12 of them wrong (98% right), on different rows. Their values are equal,
    # and the interval of their difference is several right answers per hundred rows wide.
    first = answers(labels, set(range(0, 12)), [i < 600 for i in range(1000)])
    second = answers(labels, set(range(300, 312)), [100 <= i < 700 for i in range(1000)])
    result = compared(job, first, second, labels)
    assert not result.accepted and "a difference of +0.0" in result.reason
    assert not compared(job, first, second, labels, margin=0.01).accepted
    assert compared(job, first, second, labels, margin=0.1).accepted


@pytest.mark.parametrize(
    ("damage", "why"),
    [
        (lambda paths: paths[1].unlink(), "live_heldout.json is missing"),
        (lambda paths: paths[2].unlink(), "live_heldout_rows.jsonl is missing"),
        (lambda paths: paths[0].write_text("not json\n"), "line 1, is not JSON"),
        (lambda paths: write_answers(paths[2], LABELS[:199], LABELS[:199], [True] * 199), "rows do not match"),
        (lambda paths: write_answers(paths[2], LABELS, LABELS, [None] * 200), "has no gate"),
    ],
)
def test_recompile_that_cannot_be_compared_is_judged_by_fixed_targets_and_gives_reason(job, damage, why):
    compared(job, answers(LABELS, set()), answers(LABELS, set()))
    paths = live_report_paths(job)
    damage(paths)
    calibration, heldout, base = job_report_paths(job)
    result = check_acceptance(calibration, heldout, "choice", AcceptanceRules(compare_to_live=True), base, paths)
    assert result.accepted  # the fixture's taken answers reach the fixed target
    assert "accepted: 94 of 96 held-out answers" in result.reason
    assert "(judged by the fixed targets, since " in result.reason
    assert "so the live version could not be compared)" in result.reason
    assert why in result.reason


def test_fixed_targets_judge_without_compare_to_live_or_live_version(job):
    result = compared(job, answers(LABELS, set(range(0, 20))), answers(LABELS, set()), compare_to_live=False)
    assert result.reason.startswith("accepted: 94 of 96") and "live" not in result.reason
    calibration, heldout, base = job_report_paths(job)
    first = check_acceptance(calibration, heldout, "choice", AcceptanceRules(compare_to_live=True), base, None)
    assert first.reason.startswith("accepted: 94 of 96") and "live" not in first.reason


def test_checks_made_before_comparison_can_reject_recompile(job):
    result = compared(job, answers(LABELS, set()), answers(LABELS, set(range(0, 50))), min_taken=500)
    assert not result.accepted and "fewer than the 500 needed to judge" in result.reason
