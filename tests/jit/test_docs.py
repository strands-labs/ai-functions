"""JIT's page, ``docs/jit.md``, whose tables match the package's commands and templates, and whose links resolve."""

import asyncio
import re
import runpy
from collections import Counter
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ai_functions.experimental.jit.__main__ import COMMANDS, main
from ai_functions.experimental.jit.attach import JITFunction
from ai_functions.experimental.jit.records import read_records
from ai_functions.experimental.jit.store import Store
from ai_functions.testing import ScriptedModel, Turn

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "jit.md"
PAGES = (PAGE, ROOT / "examples" / "jit" / "tau_bench" / "README.md")
"""The pages whose links are checked: JIT's page and the example's README."""

GUIDE_START = "\n## In depth\n"
"""Where the page's guide starts, the section that leads into its detail, after the overview and quick start."""


def overview() -> str:
    """Return the page's overview and quick start, the part before the guide."""
    text = PAGE.read_text(encoding="utf-8")
    return text[: text.index(GUIDE_START)]


def guide() -> str:
    """Return the page's guide, from "In depth" to its end."""
    text = PAGE.read_text(encoding="utf-8")
    return text[text.index(GUIDE_START) :]


TEMPLATES = {
    "config.yaml": "`config.yaml`, the folder's settings",
    "recipe.yaml": "`recipe.yaml`, how every decision point compiles and is accepted",
    "backend_local.yaml": "`backend.yaml` for `--local`",
    "backend_ssh.yaml": "`backend.yaml` for `--ssh`",
    "backend_manual.yaml": "`backend.yaml` for `--manual`",
}
"""Each template, by the title of its table in the guide."""

PASSED_ON = ("train",)
"""The sections whose settings go to HMF as they are, which the guide names as a whole."""


def setting_paths(text: str) -> list[str]:
    """Return the dotted path of each setting a template writes out, sections that hold others left out."""
    paths: list[str] = []
    stack: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        depth = (len(line) - len(line.lstrip())) // 2
        key, _, value = stripped.partition(":")
        stack = [*stack[:depth], key]
        path = ".".join(stack)
        if any(path.startswith(f"{section}.") for section in PASSED_ON):
            continue
        if value.strip() or path in PASSED_ON:
            paths.append(path)
    return paths


def table(title: str) -> list[str]:
    """Return the first column of the guide's table under a heading, without its backticks."""
    return list(defaults(title))


def defaults(title: str) -> dict[str, str]:
    """Return the second column of the guide's table under a heading, by its first column without backticks."""
    text = guide()
    start = text.index(f"\n### {title}\n") if title.startswith("`") else text.index(f"\n## {title}\n")
    end = text.find("\n#", start + 1)
    section = text[start : end if end != -1 else len(text)]
    rows = re.finditer(r"^\| `([^`]+)` \| ([^|]*) \|", section, re.MULTILINE)
    return {match.group(1): match.group(2).strip() for match in rows}


def template_value(settings: object, path: str) -> object:
    """Return the value a template's settings hold at a dotted path."""
    for key in path.split("."):
        settings = settings[key] if isinstance(settings, dict) else None
    return settings


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_guide_lists_every_setting_of_each_template_and_no_other(template: str) -> None:
    text = resources.files("ai_functions.experimental.jit").joinpath("templates", template).read_text("utf-8")
    assert table(TEMPLATES[template]) == setting_paths(text)


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_guide_gives_each_setting_its_template_default(template: str) -> None:
    text = resources.files("ai_functions.experimental.jit").joinpath("templates", template).read_text("utf-8")
    settings = yaml.safe_load(text)
    shown = {path: cell for path, cell in defaults(TEMPLATES[template]).items() if re.fullmatch(r"`[^`]*`", cell)}
    assert shown, "the table shows defaults"
    assert {path: yaml.safe_load(cell[1:-1]) for path, cell in shown.items()} == {
        path: template_value(settings, path) for path in shown
    }


def test_guide_lists_every_command_and_no_other() -> None:
    listed = {row.split()[1] for row in table("Commands")}
    assert listed == set(COMMANDS)


def links(page: Path) -> list[tuple[str, str]]:
    """Return each relative link of a page, figures included, as its text and its target without an anchor."""
    prose = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL | re.MULTILINE)
    found = re.findall(r"!?\[([^\]]*)\]\(([^)\s]+)\)", prose)
    return [(text, target.split("#")[0]) for text, target in found if "://" not in target and target.split("#")[0]]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.parent.name + "/" + page.name)
def test_every_relative_link_of_page_resolves(page: Path) -> None:
    missing = [target for _, target in links(page) if not (page.parent / target).exists()]
    assert missing == []


def prose_of(page: Path) -> str:
    """Return a page's text without its fenced code, whose lines are neither headings nor links."""
    return re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL | re.MULTILINE)


def anchors(page: Path) -> set[str]:
    """Return the anchor of each heading of a page, as GitHub makes them, a repeated one numbered from 1."""
    found: set[str] = set()
    seen: Counter[str] = Counter()
    for heading in re.findall(r"^#+ (.+)$", prose_of(page), re.MULTILINE):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        found.add(f"{slug}-{seen[slug]}" if seen[slug] else slug)
        seen[slug] += 1
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.parent.name + "/" + page.name)
def test_every_anchor_a_page_links_to_is_heading_of_its_page(page: Path) -> None:
    targets = [target for target in re.findall(r"\]\(([^)\s]*#[^)\s]+)\)", prose_of(page)) if "://" not in target]
    missing = [
        target
        for target in targets
        if target.split("#", 1)[1] not in anchors(page.parent / target.split("#", 1)[0] if target[0] != "#" else page)
    ]
    assert targets and missing == []


def test_every_figure_the_page_links_exists_in_assets() -> None:
    figures = [target for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", PAGE.read_text("utf-8"))]
    assert sorted(set(figures)) == [
        "../assets/jit/loop.png",
        "../assets/jit/loop_simple.png",
        "../assets/jit/option_life.png",
        "../assets/jit/pieces.png",
    ]
    assert all((PAGE.parent / figure).is_file() for figure in figures)


def python_of(text: str) -> str:
    """Return a text's Python code blocks, joined in order, as one program."""
    return "\n\n".join(re.findall(r"^```python\n(.*?)^```", text, re.DOTALL | re.MULTILINE))


def answer(team: str) -> ScriptedModel:
    """Return an LLM that answers one call of a closed question with a team."""
    return ScriptedModel([Turn(tool_calls=(("FinalAnswer", {"answer": team}),))])


def ticket(resolved: bool = True) -> SimpleNamespace:
    """Return a ticket, as the snippets read one."""
    return SimpleNamespace(id="t-1", thread_id="thread-1", text="I was charged twice.", resolved=resolved)


SOURCE = ROOT / "src" / "ai_functions" / "experimental" / "jit"
"""The package, whose messages the guide quotes."""


def message_parts(quote: str) -> list[str]:
    """Return the literal parts of a message as the guide quotes it, which its code holds as they are.

    A quote leaves out what the code fills in, with ``...``, and the numbers a run gives, and a message
    may be built from parts, such as a state, a colon, and a reason, so it is split there too. Parts of
    fewer than 6 characters say too little to look for.
    """
    parts = re.split(r"\.\.\.|…|\d+|: |; | \(|\(|\)", " ".join(quote.split()))
    return [part.strip(" ,.") for part in parts if len(part.strip(" ,.")) >= 6]


def test_every_message_the_guide_quotes_when_something_goes_wrong_is_in_the_package() -> None:
    guide = PAGE.read_text(encoding="utf-8")
    section = guide[guide.index("## When something goes wrong") : guide.index("## Commands")]
    # String literals that the code splits over lines are joined, so that a message reads whole.
    source = re.sub(
        r"([\"'])\s*\n\s*(?:rf|fr|f|r)?\1", "", "\n".join(path.read_text("utf-8") for path in SOURCE.rglob("*.py"))
    )
    quotes = [
        quote
        for entry in re.split(r"\n- ", section)
        if entry.count("**") >= 2
        for quote in re.findall(r'"([^"]+)"', entry.split("**")[1])
    ]
    missing = [(quote, part) for quote in quotes for part in message_parts(quote) if part not in source]
    assert len(quotes) > 30 and missing == []


def test_overview_gates_example_is_checked_gates_file_in_new_folder(tmp_path: Path) -> None:
    from ai_functions.experimental.jit.gates import load_gates
    from ai_functions.experimental.jit.init import Backend, init

    text = overview()
    gates, points = re.findall(r"```yaml\n(.*?)```", text, re.DOTALL)
    folder = tmp_path / "jit"
    init(folder, Backend("manual"))
    (folder / "gates.yaml").write_text(gates)
    (folder / "decision_points.yaml").write_text(points)
    loaded = load_gates(folder)
    assert loaded is not None
    [found] = [item.gate for item in loaded.gates]
    assert [option.reply for option in found.options] == ["Could you send me your order number?", None]


def test_overview_quick_start_runs_as_written_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "my_project" / "jit"
    assert main(["init", "my_project/jit", "--manual"]) == 0
    # The page's code runs as a file of its own, as a reader would save and run it.
    snippet = tmp_path / "quick_start.py"
    snippet.write_text(python_of(overview()), encoding="utf-8")
    program = runpy.run_path(str(snippet))
    route = program["route"]
    assert isinstance(route, JITFunction)
    # The models are the user's, so the test gives scripted ones, and runs the rest as the page has it.
    route.fn = route.fn.replace(model=answer("billing"))
    asyncio.run(program["handle"](ticket(), ScriptedModel([Turn(text="A refund is on its way.")])))  # type: ignore[operator]
    [record] = read_records(Store(folder).runs_dir)
    assert (record.task, record.session, record.reward) == ("t-1", "thread-1", 1.0)
    assert [call.answered_by for call in record.calls] == ["llm"]
    labels = [line.get("label") for line in record.decisions if line.get("answered_by") == "llm"]
    assert labels == ["billing"], "the function's answer is recorded as a label"
    assert list((Store(folder).data_dir / "route").glob("*.jsonl")), "and written as a label row"
    assert main(["run", "my_project/jit", "--once"]) == 0
    assert main(["status", "my_project/jit"]) == 0
