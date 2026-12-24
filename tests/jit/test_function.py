"""An AI function with a decision model in front of its LLM, as ``attach.function`` wraps it, within a run.

Each call runs inside ``jit.run``, whose ``config.yaml`` sets the threshold and the audit and
exploration rates. The rows, question files, and events of each way a call ends are checked field by
field against the saved ones in ``fixtures/decision_call_records``, since training reads these rows,
so a change to any of their fields shows here. The saved labels have ``decision_model_confidence``,
the pick's confidence, which is ``null`` where no decision model gave an answer, as for a
collected, explored, or failed call.
"""

import asyncio
import enum
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any, Literal

import pytest
import yaml
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult, Uncertain

from ai_functions import ai_function
from ai_functions.ai_thread.postcondition import PostConditionResult
from ai_functions.experimental import jit
from ai_functions.experimental.jit.decision import Score, data, settings
from ai_functions.experimental.jit.decision.ask import QUESTION_ID
from ai_functions.experimental.jit.records import read_record
from ai_functions.testing import RuntimeHarness, ScriptedModel, Turn

FIXTURES = Path(__file__).parent / "fixtures"

EXPECTED = json.loads((FIXTURES / "decision_call_records" / "records.json").read_text(encoding="utf-8"))
"""What each way a call ends records, with placeholders for what differs on every run."""

VOLATILE = {"session": "<session>", "recorded_at": "<time>", "llm_latency_ms": "<ms>", "run": "<run>", "at": "<time>"}
"""The fields that differ on every run, and their placeholders."""


@pytest.fixture(autouse=True)
def no_names_from_other_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    # The names of decision points are noted for the whole process, so another test file's function of
    # the same name would make these tests warn that two functions share it.
    monkeypatch.setattr(settings, "_holders", {})


class SetDecisionModel(DecisionModel):
    """A decision model with a set answer, error, and confidence, uncertain below the question's minimum."""

    def __init__(self, answer: Any = None, error: Exception | None = None, confidence: float = 0.8) -> None:
        self.answer, self.error, self.confidence = answer, error, confidence

    async def _ask(self, state: Any, questions: Any, **kwargs: Any) -> DecisionResult:
        if self.error is not None:
            raise self.error
        uncertainty = questions[QUESTION_ID].get("uncertainty")
        minimum = uncertainty["min_confidence"] if isinstance(uncertainty, dict) else None
        uncertain = minimum is not None and self.confidence < minimum
        return DecisionResult(
            answers={QUESTION_ID: Uncertain() if uncertain else self.answer},
            metadata=DecisionMetadata(
                latency_ms=3,
                provider_name="fake",
                model_id="fake-1",
                probabilities={QUESTION_ID: {"happy": 0.9, "angry": 0.1}},
                confidence={QUESTION_ID: self.confidence},
            ),
        )


def write_config(folder: Path, **live: object) -> Path:
    """Write a JIT folder whose calls are answered with ``live``, with no audits or exploration unless it sets them."""
    folder.mkdir(parents=True, exist_ok=True)
    settings_ = {"audit_rate": 0.0, "explore_rate": 0.0, **live}
    (folder / "config.yaml").write_text(yaml.safe_dump({"live": settings_}), encoding="utf-8")
    return folder


def llm(*answers: object, input_tokens: int = 100, output_tokens: int = 7) -> ScriptedModel:
    """An LLM that answers each call with the next answer, or one with no turns, which fails any call."""
    return ScriptedModel(
        [
            Turn(
                tool_calls=(("FinalAnswer", {"answer": answer}),),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            for answer in answers
        ]
    )


def mood(model: ScriptedModel | None = None, **config: Any):
    @ai_function(model=model or llm(), **config)
    def classify(review: str) -> Literal["happy", "angry"]:
        """Classify how the customer feels: {review}"""

    return classify


def rows(folder: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in sorted((folder / "state" / "data").rglob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalized(value: Any, sessions: set[str]) -> Any:
    """Return ``value`` with its volatile fields replaced by placeholders, collecting the sessions it names."""
    if isinstance(value, dict):
        found = {}
        for key, item in value.items():
            if key == "session" and isinstance(item, str):
                sessions.add(item)
            found[key] = VOLATILE[key] if key in VOLATILE and item is not None else normalized(item, sessions)
        return found
    if isinstance(value, list):
        return [normalized(item, sessions) for item in value]
    return value


def not_happy(result: str, review: str) -> PostConditionResult:
    return PostConditionResult(passed=result != "happy", message="it can't be happy")


CASES: dict[str, Any] = {
    "answered": lambda: (SetDecisionModel(answer="happy"), llm(), {}, {}),
    "deferred": lambda: (SetDecisionModel(answer="happy", confidence=0.2), llm("angry"), {"threshold": 0.9}, {}),
    "deferred_then_llm_fails": lambda: (
        SetDecisionModel(answer="happy", confidence=0.2),
        llm(),
        {"threshold": 0.9},
        {},
    ),
    "audited": lambda: (SetDecisionModel(answer="happy"), llm("angry"), {"audit_rate": 1.0}, {}),
    "explored": lambda: (SetDecisionModel(answer="happy"), llm("angry"), {"explore_rate": 1.0}, {}),
    "fell_back_error": lambda: (SetDecisionModel(error=ConnectionError("server down")), llm("angry"), {}, {}),
    "fell_back_invalid": lambda: (SetDecisionModel(answer="sad"), llm("angry"), {}, {}),
    "fell_back_post_condition": lambda: (
        SetDecisionModel(answer="happy"),
        llm("angry"),
        {},
        {"post_conditions": [not_happy]},
    ),
    "collected": lambda: (None, llm("angry"), {}, {}),
}
"""Each way a call ends, as a function that makes its decision model, its LLM, its live settings, and the function's."""


async def recorded(folder: Path, case: str) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]], Path]:
    """Run one call of the case's decision point in a run, and return its value, decision lines, rows, and record."""
    decision_model, model, live, config = CASES[case]()
    write_config(folder, **live)
    classify = jit.function(mood(model, **config), decision_model)
    with jit.run(folder) as current:
        try:
            value: Any = await classify("It broke.")
        except Exception:  # noqa: BLE001 -- a failed call is recorded as failed, whatever the LLM raised
            value = {"failed": True}
    return value, list(read_record(current.path).decisions), rows(folder), current.path


@pytest.mark.parametrize("case", sorted(CASES))
async def test_rows_and_question_files_match_saved_ones_field_by_field(case: str, tmp_path: Path) -> None:
    value, _, written, _ = await recorded(tmp_path, case)
    sessions: set[str] = set()
    expected_rows = [{**row, "run": "<run>"} for row in EXPECTED[case]["rows"]]
    assert normalized(written, sessions) == expected_rows
    assert value == EXPECTED[case]["value"]
    assert len(sessions) <= 1
    questions = [
        json.loads(path.read_text()) for path in sorted((tmp_path / "state" / "data").rglob("*.question.json"))
    ]
    assert questions == EXPECTED[case]["questions"]


@pytest.mark.parametrize("case", sorted(CASES))
async def test_decision_lines_are_saved_events_without_question_or_session(case: str, tmp_path: Path) -> None:
    _, decisions, _, _ = await recorded(tmp_path, case)
    sessions: set[str] = set()
    expected = []
    for event in EXPECTED[case]["events"]:
        line = {key: item for key, item in event.items() if key not in ("question", "session", "kind")}
        if event["kind"] == "decision_label":
            line["answered_by"] = "llm"
        elif event.get("outcome") == "answered":
            line["answered_by"] = "decision_model"
        expected.append({"kind": "decision", "at": "<time>", "event": event["kind"], **line})
    assert normalized(decisions, sessions) == expected


async def test_function_decision_line_keeps_rendered_prompt(tmp_path: Path) -> None:
    _, decisions, _, _ = await recorded(tmp_path, "deferred")
    assert [line["state"] for line in decisions] == ["Classify how the customer feels: It broke."] * 2


async def test_label_records_tokens_of_function_llm(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("angry", input_tokens=120, output_tokens=9)))
    with jit.run(tmp_path) as current:
        assert await classify("It broke.") == "angry"
    [row] = rows(tmp_path)
    assert (row["cost"]["llm_input_tokens"], row["cost"]["llm_output_tokens"]) == (120, 9)
    ended = read_record(current.path).ended
    assert ended is not None and ended["tokens"]["input_tokens"] == 120
    assert (ended["function_calls"], ended["function_answers"]) == (1, 0)


async def test_function_used_as_tool_of_another_agent_records_its_own_tokens(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("happy", input_tokens=50, output_tokens=4)))

    async def read_review(review: str) -> str:
        """Read a review and say how the customer feels."""
        return await classify(review)

    from strands.tools import tool

    @ai_function(
        model=ScriptedModel(
            [
                Turn(tool_calls=(("read_review", {"review": "Loved it."}),), input_tokens=999),
                Turn(tool_calls=(("FinalAnswer", {"answer": "done"}),)),
            ]
        ),
        tools=[tool(read_review)],
    )
    def triage() -> str:
        """Triage the reviews."""

    with jit.run(tmp_path):
        async with RuntimeHarness() as harness:
            handle = await harness.spawn(triage)
            assert await handle.run() == "done"
    [row] = rows(tmp_path)
    assert (row["label"], row["cost"]["llm_input_tokens"]) == ("happy", 50)


async def test_call_outside_run_runs_function_and_records_nothing(tmp_path: Path, caplog) -> None:
    classify = jit.function(mood(llm("angry", "happy")), SetDecisionModel(answer="happy"))
    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.attach"):
        assert await classify("It broke.") == "angry"
        assert await classify("Loved it.") == "happy"
    assert not (tmp_path / "state").exists()
    assert caplog.text.count("is called outside jit.run, so its calls aren't recorded") == 1


async def test_evaluation_run_writes_no_rows_and_logs_no_warning(tmp_path: Path, caplog) -> None:
    write_config(tmp_path, audit_rate=1.0, explore_rate=1.0)
    classify = jit.function(mood(llm()), SetDecisionModel(answer="happy"))
    with caplog.at_level(logging.WARNING), jit.run(tmp_path, evaluation=True) as current:
        assert await classify("Loved it.") == "happy", "no audit or exploration sends the call to the LLM"
    assert rows(tmp_path) == []
    assert not caplog.records
    [line] = read_record(current.path).decisions
    assert (line["outcome"], line["state"]) == ("answered", "Classify how the customer feels: Loved it.")


class Team(enum.Enum):
    BILLING = "billing"
    TECHNICAL = "technical"


async def test_enum_output_returns_member(tmp_path: Path) -> None:
    write_config(tmp_path)

    @ai_function(model=llm("technical"))
    def route(ticket: str) -> Team:
        """Route this ticket: {ticket}"""

    routed = jit.function(route)
    answered = jit.function(route, SetDecisionModel(answer="billing"))
    with jit.run(tmp_path):
        assert await routed("MMS fails") is Team.TECHNICAL
        assert await answered("charged twice") is Team.BILLING
    assert [row.get("label") for row in rows(tmp_path)] == ["technical", None]


async def test_bool_output_returns_bool(tmp_path: Path) -> None:
    write_config(tmp_path)

    @ai_function(model=llm(True))
    def urgent(message: str) -> bool:
        """Is this urgent? {message}"""

    with jit.run(tmp_path):
        assert await jit.function(urgent)("The site is down.") is True
        assert await jit.function(urgent, SetDecisionModel(answer=False))("A small typo.") is False


async def test_labeled_calls_are_written_to_decision_point_and_fingerprint_file(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("angry", "happy")))
    with jit.run(tmp_path) as current:
        await classify("It broke.")
        await classify("Loved it.")
    path = tmp_path / "state" / "data" / "classify" / f"{classify.question.fingerprint}.jsonl"
    written = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["label"] for row in written] == ["angry", "happy"]
    assert {row["type"] for row in written} == {data.LLM_ROW}
    assert {row["run"] for row in written} == {current.id}
    assert {row["session"] for row in written} == {current.session}


async def test_calls_answered_by_decision_model_are_written_without_label(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(), SetDecisionModel(answer="happy"))
    with jit.run(tmp_path):
        assert await classify("Loved it.") == "happy"
    [row] = rows(tmp_path)
    assert (row["type"], row["answer"]) == (data.DECISION_MODEL_ROW, "happy")
    assert "label" not in row


async def test_edited_docstring_starts_new_file_and_reindented_one_does_not(tmp_path: Path) -> None:
    @ai_function(model=llm("angry"))
    def edited(review: str) -> Literal["happy", "angry"]:
        """Classify the mood of this review: {review}"""

    @ai_function(model=llm("angry"))
    def reindented(review: str) -> Literal["happy", "angry"]:
        """
        Classify how the customer feels: {review}
        """

    original = jit.function(mood())
    assert jit.function(edited).question.fingerprint != original.question.fingerprint
    assert jit.function(reindented).question.fingerprint == original.question.fingerprint
    assert original.question.fingerprint == EXPECTED["answered"]["rows"][0]["fingerprint"], "as saved"


async def test_calls_running_at_same_time_each_write_one_whole_line(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(), SetDecisionModel(answer="happy"))
    with jit.run(tmp_path) as current:
        await asyncio.gather(*(classify(f"Review {n}.") for n in range(40)))
    assert sorted(row["state"] for row in rows(tmp_path)) == sorted(
        f"Classify how the customer feels: Review {n}." for n in range(40)
    )
    assert len(read_record(current.path).decisions) == 40


def test_threads_writing_same_file_never_interleave_their_lines(tmp_path: Path) -> None:
    question = jit.function(mood()).question
    payload = {"function_name": "classify", "state": "x" * 5000}

    def write(n: int) -> None:
        data.write_row(tmp_path, question, data.LLM_ROW, {**payload, "label": str(n)})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(200)))
    path = tmp_path / "classify" / f"{question.fingerprint}.jsonl"
    written = [json.loads(line) for line in path.read_text().splitlines()]
    assert sorted(int(row["label"]) for row in written) == list(range(200))


async def test_failed_write_does_not_fail_call(tmp_path: Path, caplog) -> None:
    write_config(tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "data").write_text("")
    classify = jit.function(mood(llm("angry")))
    with caplog.at_level(logging.WARNING), jit.run(tmp_path):
        assert await classify("It broke.") == "angry"
    assert "could not be written" in caplog.text


async def test_named_decision_point_writes_to_its_own_folder(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("angry")), decision_point="mood")
    with jit.run(tmp_path):
        await classify("It broke.")
    [row] = rows(tmp_path)
    assert (row["function_name"], row["decision_point"]) == ("classify", "mood")
    assert not (tmp_path / "state" / "data" / "classify").exists()


def test_rows_are_typed_by_who_answered() -> None:
    assert (data.LLM_ROW, data.DECISION_MODEL_ROW) == ("llm", "decision_model")


async def test_write_after_cut_off_line_starts_on_new_line_and_readers_skip_it(tmp_path: Path, caplog) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("angry", "happy", "angry")))
    path = tmp_path / "state" / "data" / "classify" / f"{classify.question.fingerprint}.jsonl"
    with jit.run(tmp_path):
        await classify("It broke.")
        await classify("Loved it.")
        with path.open("a") as file:
            file.write('{"type": "llm", "label": "ha')
        await classify("It broke again.")
    lines = path.read_text().splitlines()
    assert len(lines) == 4 and lines[2] == '{"type": "llm", "label": "ha'
    with caplog.at_level(logging.WARNING):
        assert [row["label"] for row in data.read_rows_file(path)] == ["angry", "happy", "angry"]
    assert "which is not a whole row" in caplog.text


def test_missing_data_file_has_no_rows(tmp_path: Path) -> None:
    assert data.read_rows_file(tmp_path / "none.jsonl") == []


def test_bool_and_score_return_types_get_their_questions() -> None:
    @ai_function
    def urgent(message: str) -> bool:
        """Is this urgent? {message}"""

    @ai_function
    def rate(review: str) -> Annotated[Literal[1, 2, 3], Score]:
        """Rate the review: {review}"""

    @ai_function[Annotated[Literal["low", "high"], Score]]
    def bracketed(review: str):
        """Rate the review: {review}"""

    @ai_function
    def noted(review: str) -> Annotated[Literal["a", "b"], "a note"]:
        """Classify: {review}"""

    assert jit.function(urgent).question.kind == "noul"
    assert jit.function(rate).question.kind == "score"
    assert jit.function(bracketed).question.kind == "score"
    assert jit.function(noted).question.kind == "choice"


def test_typed_decorator_form_gives_question_its_options() -> None:
    @ai_function[Literal["yes", "no"]]
    def answer(question: str):
        """{question}"""

    assert jit.function(answer).question.names == ("yes", "no")


def test_open_output_type_and_result_tool_are_refused() -> None:
    @ai_function
    def summarize(text: str) -> str:
        """Summarize: {text}"""

    with pytest.raises(TypeError, match=r"can't wrap 'summarize', since .*cannot answer for"):
        jit.function(summarize)
    with pytest.raises(TypeError, match="can't wrap 'classify', which sets result_tool"):
        jit.function(mood(result_tool="submit"))


def test_question_records_docstring_and_functions_with_same_question_share_fingerprint() -> None:
    first, second = jit.function(mood()), jit.function(mood(), SetDecisionModel(answer="happy"))
    assert first.question.template == "Classify how the customer feels: {review}"
    assert first.question.fingerprint == second.question.fingerprint


@pytest.mark.parametrize("value", ["../up", ".hidden", "a b", "a/b"])
def test_decision_point_name_that_is_not_one_safe_folder_name_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="decision_point must be a name"):
        jit.function(mood(), decision_point=value)


@pytest.mark.parametrize("value", [True, 3])
def test_decision_point_that_is_not_name_is_refused(value: object) -> None:
    with pytest.raises(TypeError, match="decision_point must be a name"):
        jit.function(mood(), decision_point=value)  # pyright: ignore[reportArgumentType]


def test_decision_point_is_named_after_its_function_unless_given_name() -> None:
    assert jit.function(mood()).decision_point == "classify"
    assert jit.function(mood(), decision_point="support_route").decision_point == "support_route"


def test_question_text_replaces_generic_question() -> None:
    asked, generic = jit.function(mood(), question="How does the customer feel?"), jit.function(mood())
    assert asked.question.to_question()["question"] == "How does the customer feel?"
    assert asked.question.names == generic.question.names
    assert asked.question.fingerprint != generic.question.fingerprint


def test_question_text_for_bool_is_statement_judged() -> None:
    @ai_function
    def urgent(message: str) -> bool:
        """Is this urgent? {message}"""

    assert jit.function(urgent, question="The customer needs an answer today.").question.to_question() == {
        "question": "The customer needs an answer today.",
        "choices": "boolean",
        "uncertainty": False,
    }


def test_question_file_from_data_folder_can_be_asked_again(tmp_path: Path) -> None:
    recorded_ = jit.function(mood(), question="How does the customer feel?").question
    payload = {"function_name": "classify", "session": "s", "state": "x", "label": "happy"}
    data.write_row(tmp_path, recorded_, data.LLM_ROW, payload)
    stored = tmp_path / "classify" / f"{recorded_.fingerprint}.question.json"
    assert jit.function(mood(), question=stored).question.fingerprint == recorded_.fingerprint


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"text": "Q?", "options": ["happy", "sad"]}, "lists the options"),
        ({"text": "Q?", "kind": "noul"}, "is a noul question"),
        ({"options": ["happy", "angry"]}, "has no text"),
    ],
)
def test_stored_question_that_does_not_fit_output_type_is_refused(tmp_path: Path, content, message) -> None:
    path = tmp_path / "q.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message):
        jit.function(mood(), question=path)


def test_missing_or_broken_question_file_is_refused(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    for path in (tmp_path / "missing.json", broken):
        with pytest.raises(ValueError, match="can't be read"):
            jit.function(mood(), question=path)


@pytest.mark.parametrize(("value", "error"), [("", ValueError), ("   ", ValueError), (42, TypeError)])
def test_question_that_is_not_text_or_path_is_refused(value: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="question must"):
        jit.function(mood(), question=value)  # pyright: ignore[reportArgumentType]


def test_two_different_functions_with_one_name_are_warned_about(caplog, monkeypatch) -> None:
    monkeypatch.setattr(settings, "_holders", {})

    @ai_function
    def other(review: str) -> Literal["happy", "angry"]:
        """Classify: {review}"""

    with caplog.at_level(logging.WARNING, logger="ai_functions.experimental.jit.decision.settings"):
        jit.function(mood(), decision_point="mood")
        jit.function(mood(), decision_point="mood")
        assert "named" not in caplog.text, "copies of one function share their name"
        jit.function(other, decision_point="mood")
    assert "named" in caplog.text


def test_seeded_audit_choice_repeats_and_audits_at_about_audit_rate() -> None:
    keys = [("fingerprint", "session", f"state {n}") for n in range(2000)]
    first = [settings.should_audit(0.2, 3, *key) for key in keys]
    assert first == [settings.should_audit(0.2, 3, *key) for key in keys]
    assert first != [settings.should_audit(0.2, 4, *key) for key in keys]
    assert 0.17 < sum(first) / len(first) < 0.23
    assert not any(settings.should_audit(0.0, None, str(n)) for n in range(100))
    assert all(settings.should_audit(1.0, None, str(n)) for n in range(100))


def test_sessions_are_explored_whole_at_about_exploration_rate() -> None:
    sessions = [f"session-{n}" for n in range(4000)]
    explored = [settings.should_explore(0.1, None, session) for session in sessions]
    assert 0.08 < sum(explored) / len(sessions) < 0.12
    assert explored == [settings.should_explore(0.1, 0, session) for session in sessions]
    assert explored != [settings.should_explore(0.1, 7, session) for session in sessions]
    assert not any(settings.should_explore(0.0, 1, session) for session in sessions[:50])
    assert all(settings.should_explore(1.0, 1, session) for session in sessions[:50])


def test_why_decision_model_did_not_answer_tells_failed_calls_from_its_own_misses() -> None:
    import httpx
    from strands.types.exceptions import ContextWindowOverflowException, StructuredOutputException

    def status(code: int, text: str = "") -> httpx.HTTPStatusError:
        request = httpx.Request("POST", "http://127.0.0.1:8100/v1/systemone")
        response = httpx.Response(code, text=text, request=request)
        return httpx.HTTPStatusError("error", request=request, response=response)

    cases: dict[str, list[BaseException]] = {
        "error": [ConnectionError("refused"), httpx.ConnectError("refused"), TimeoutError(), status(500), status(429)],
        "too_long": [
            ContextWindowOverflowException("too long"),
            status(413),
            status(422, '{"detail":"prompt of 9000 tokens exceeds the context window of 8192 tokens"}'),
        ],
        "invalid": [StructuredOutputException("not one of its choices"), ValueError("bad"), status(422, "bad")],
    }
    for reason, errors in cases.items():
        for error in errors:
            assert settings.fallback_reason(error) == reason, error


async def test_answer_that_passes_its_post_conditions_is_used(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm(), post_conditions=[not_happy]), SetDecisionModel(answer="angry"))
    with jit.run(tmp_path) as current:
        assert await classify("It broke.") == "angry"
    assert [line["outcome"] for line in read_record(current.path).decisions] == ["answered"]


async def test_tokens_of_every_retry_of_function_llm_are_added_up(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("happy", "angry"), post_conditions=[not_happy]))
    with jit.run(tmp_path):
        assert await classify("It broke.") == "angry"
    [row] = rows(tmp_path)
    assert (row["cost"]["llm_input_tokens"], row["cost"]["llm_output_tokens"]) == (200, 14)


async def test_cost_of_one_call_does_not_carry_into_next(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("angry", "angry")))
    with jit.run(tmp_path):
        await classify("It broke.")
        await classify("Still broken.")
    assert [row["cost"]["llm_input_tokens"] for row in rows(tmp_path)] == [100, 100]


async def test_score_answer_comes_back_as_its_level(tmp_path: Path) -> None:
    write_config(tmp_path)

    @ai_function(model=llm(2))
    def rate(review: str) -> Annotated[Literal[1, 2, 3], Score]:
        """Rate the review: {review}"""

    with jit.run(tmp_path):
        assert await jit.function(rate)("Fine.") == 2
        assert await jit.function(rate, SetDecisionModel(answer="3"))("Great.") == 3


class ServesNothing(SetDecisionModel):
    """A decision model that serves no version of any question."""

    def serves(self, fingerprint: str) -> bool:
        return False


async def test_decision_model_that_serves_no_version_of_question_leaves_call_to_llm(tmp_path: Path) -> None:
    write_config(tmp_path)
    classify = jit.function(mood(llm("angry")), ServesNothing(answer="happy"))
    with jit.run(tmp_path):
        assert await classify("It broke.") == "angry"
    [row] = rows(tmp_path)
    assert (row["source"], row["decision_model_answer"]) == ("collecting", None)


async def test_every_call_of_explored_session_goes_to_llm_and_others_to_decision_model(tmp_path: Path) -> None:
    write_config(tmp_path, explore_rate=0.5)
    explored = next(f"s{n}" for n in range(100) if settings.should_explore(0.5, None, f"s{n}"))
    other = next(f"s{n}" for n in range(100) if not settings.should_explore(0.5, None, f"s{n}"))
    classify = jit.function(mood(llm("angry", "angry")), SetDecisionModel(answer="happy"))
    with jit.run(tmp_path, session=explored):
        assert [await classify("A."), await classify("B.")] == ["angry", "angry"]
    with jit.run(tmp_path, session=other):
        assert await classify("C.") == "happy"
    assert [row.get("source", row["type"]) for row in rows(tmp_path)] == [
        "exploration",
        "exploration",
        "decision_model",
    ]


async def test_function_option_in_shadow_is_held_and_its_row_records_pick_and_version(tmp_path: Path) -> None:
    from ai_functions.experimental.jit.quality import ANSWERING, OptionState, OptionStates, StatesView, write_states
    from ai_functions.experimental.jit.runs import LiveVersion
    from ai_functions.experimental.jit.store import Store

    write_config(tmp_path, threshold=0.5)
    classify = jit.function(mood(llm("angry", "happy")))
    models = Store(tmp_path).models_dir
    states = StatesView(models, "classify", "v1", "t")
    given = {
        "classify": LiveVersion(SetDecisionModel(answer="happy"), "v1", classify.question.fingerprint, None, states)
    }
    with jit.run(tmp_path, live=given):
        assert await classify("It broke.") == "angry", "happy is in shadow, so the function's LLM answers"
    [row] = rows(tmp_path)
    assert (row["held"], row["decision_model_answer"], row["label"], row["version"]) == (
        "shadow",
        "happy",
        "angry",
        "v1",
    )
    options = {"happy": OptionState(ANSWERING, "now", "set by the test")}
    write_states(models, "classify", OptionStates("v1", "t", classify.question.fingerprint, options))
    with jit.run(tmp_path, live=given):
        assert await classify("Loved it.") == "happy", "happy answers now"
