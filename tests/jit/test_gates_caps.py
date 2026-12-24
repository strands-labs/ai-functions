"""Caps on a gate's fires that each version learns (``max_fires: learned``), from the sessions the LLM handled whole."""

from pathlib import Path

import pytest
import yaml

from ai_functions.experimental.jit.gates import Gate, parse_gates
from ai_functions.experimental.jit.gates.caps import RUN_FIELD, FireCaps, caps_path, learned_caps, read_caps, write_caps
from ai_functions.experimental.jit.gates.expand import candidate_name
from ai_functions.experimental.jit.gates.file import LEARNED

STEP = "next_step"
REBOOT = "Could you reboot your phone and let me know once it's done?"

OPTIONS: list[dict[str, object]] = [
    {"id": "ask_reboot", "tool_call": {"name": "send_message_to_user", "input": {"message": REBOOT}}},
    {"id": "lookup_line", "expand": {"tool": "lookup", "arguments": {"id": {"keys": ["line_ids"]}}}},
    {"id": "agent_tool", "labels": "other_tool_calls"},
    {"id": "other_message", "labels": "other_answers"},
]
"""The options of a gate at every step of a support agent, a message, a lookup per line, and two hand-offs."""


def gate_entry(**changes: object) -> dict[str, object]:
    return {"calls": "every_call", "options": OPTIONS, **changes}


def declared(entry: dict[str, object]) -> Gate:
    [found] = parse_gates(yaml.safe_dump({"gates": {STEP: entry}}, sort_keys=False), "gates.yaml")
    return found


def label(session: str, run: str, value: str, source: str = "collecting") -> dict[str, object]:
    return {"type": "llm", "session": session, RUN_FIELD: run, "label": value, "source": source}


def runs_taking(option: str, counts: list[int]) -> list[dict[str, object]]:
    """Rows of one session and run per count, each run labeled ``option`` that many times."""
    return [label(f"s{n}", f"r{n}", option) for n, count in enumerate(counts) for _ in range(count)]


LOOKUP_L1 = candidate_name("lookup_line", "lookup", {"id": "L1"})
LOOKUP_L2 = candidate_name("lookup_line", "lookup", {"id": "L2"})


def test_cap_is_90th_percentile_of_runs_that_took_option_so_one_odd_run_does_not_set_it() -> None:
    gate = declared(gate_entry())
    rows = runs_taking("ask_reboot", [1, 1, 1, 2, 2, 2, 3, 3, 3, 9]) + [label("s99", "r99", "other_message")]
    caps = learned_caps(gate, rows)
    assert caps.options["ask_reboot"] == 3 and caps.runs == 11
    # An option the LLM never took gets the smallest cap, and the runs that didn't take one don't lower it.
    assert caps.options["lookup_line"] == 1
    assert learned_caps(gate, runs_taking("ask_reboot", [4])).options["ask_reboot"] == 4
    # Runs that never took the option don't count, so an option that most runs skip keeps its cap.
    others = [label(f"o{n}", f"q{n}", "other_message") for n in range(20)]
    assert learned_caps(gate, [*runs_taking("ask_reboot", [5]), *others]).options["ask_reboot"] == 5


def test_candidates_count_as_option_that_made_them_and_gate_counts_options_that_fire() -> None:
    gate = declared(gate_entry())
    rows = [
        label("s1", "r1", LOOKUP_L1),
        label("s1", "r1", LOOKUP_L2),
        label("s1", "r1", "ask_reboot"),
        label("s1", "r1", "agent_tool"),
        label("s1", "r1", "other_message"),
    ]
    caps = learned_caps(gate, rows)
    assert (caps.options["lookup_line"], caps.options["ask_reboot"]) == (2, 1)
    # agent_tool and other_message hand the step to the LLM, so they never fire and don't count for the gate.
    assert caps.gate == 3


@pytest.mark.parametrize(
    "rest",
    [
        [{"type": "decision_model", "session": "s1", RUN_FIELD: "r2", "answer": "ask_reboot"}],
        [label("s1", "r2", "ask_reboot", source="deferred")],
        [label("s1", "r2", "ask_reboot", source="fallback")],
        [label("s1", "r2", "ask_reboot", source="audit")],
    ],
)
def test_session_where_live_version_answered_or_deferred_does_not_count(rest: list[dict[str, object]]) -> None:
    gate = declared(gate_entry())
    # A session collected first, and then, in a later run, met by a newly live version.
    first = [label("s1", "r1", "ask_reboot") for _ in range(5)]
    caps = learned_caps(gate, [*first, *rest, *runs_taking("ask_reboot", [2])])
    assert caps.options["ask_reboot"] == 2 and caps.runs == 1


def test_explored_sessions_count_after_version_is_live() -> None:
    gate = declared(gate_entry())
    rows = [label("s1", "r1", "ask_reboot", source="exploration") for _ in range(3)]
    assert learned_caps(gate, rows).options["ask_reboot"] == 3


def test_session_of_several_runs_is_counted_by_run_as_max_fires_is() -> None:
    gate = declared(gate_entry())
    rows = [label("chat", run, "ask_reboot") for run in ("r1", "r1", "r2", "r2")]
    caps = learned_caps(gate, rows)
    assert (caps.options["ask_reboot"], caps.runs) == (2, 2)
    # A row with no run is counted by its session.
    assert (
        learned_caps(gate, [{k: v for k, v in row.items() if k != RUN_FIELD} for row in rows]).options["ask_reboot"]
        == 4
    )


def test_caps_are_written_whole_and_read_back_for_model_trained_when_they_say(tmp_path: Path) -> None:
    caps = FireCaps({"ask_reboot": 3, "lookup_line": 2}, 5, 40, "2026-12-14T10:00:00")
    path = caps_path(tmp_path, STEP, "v1")
    write_caps(path, caps)
    assert read_caps(path, "2026-12-14T10:00:00") == caps
    assert read_caps(tmp_path / "missing.json", "2026-12-14T10:00:00") is None
    # Another model of the same id, such as a rebuilt registry's v1, has none of these caps.
    assert read_caps(path, "2026-12-15T09:00:00") is None


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"options": {}, "gate": 0, "runs": 1, "trained_at": "t"}',
        '{"options": {"a": 0}, "gate": 1, "runs": 1, "trained_at": "t"}',
        '{"options": {"a": true}, "gate": 1, "runs": 1, "trained_at": "t"}',
        '{"options": [], "gate": 1, "runs": 1, "trained_at": "t"}',
        '{"options": {}, "gate": 1, "trained_at": "t"}',
        # A file that doesn't say when its version was trained.
        '{"options": {"a": 2}, "gate": 1, "runs": 1}',
    ],
)
def test_caps_file_that_is_not_valid_reads_as_none(tmp_path: Path, text: str) -> None:
    path = tmp_path / "caps.json"
    path.write_text(text)
    assert read_caps(path, "t") is None


def test_learned_max_fires_take_caps_of_live_version_and_numbers_stay() -> None:
    options = [{**OPTIONS[0], "max_fires": LEARNED}, {**OPTIONS[1], "max_fires": 4}, *OPTIONS[2:]]
    gate = declared(gate_entry(options=options, max_fires=LEARNED))
    assert gate.learned == ("ask_reboot",) and gate.learns_caps
    caps = FireCaps({"ask_reboot": 3, "lookup_line": 9}, 7, 10)
    resolved = gate.with_caps(caps, live=True)
    assert [option.max_fires for option in resolved.options[:2]] == [3, 4] and resolved.max_fires == 7
    # Without a live version nothing fires, and a live version without caps gets the smallest.
    assert [option.max_fires for option in gate.with_caps(None, live=False).options[:2]] == [None, 4]
    assert gate.with_caps(None, live=True).options[0].max_fires == 1 and gate.with_caps(None, live=True).max_fires == 1
    numbers = declared(gate_entry(max_fires=20))
    assert numbers.with_caps(caps, live=True) is numbers and not numbers.learns_caps
