"""``jit init``, which makes a JIT folder from the package's templates, with one backend that it loads to check."""

from importlib import resources
from pathlib import Path

import pytest
import yaml

from ai_functions.experimental.jit.__main__ import main
from ai_functions.experimental.jit.config import Config, load_config
from ai_functions.experimental.jit.decision.acceptance import AcceptanceRules
from ai_functions.experimental.jit.decision.jobs import (
    BaseModelSettings,
    CostSettings,
    ManualTrainer,
    QualitySettings,
    Recipe,
    RecompileSettings,
)
from ai_functions.experimental.jit.decision.planner import CompileRules
from ai_functions.experimental.jit.decision.serving import LocalServing, load_serving
from ai_functions.experimental.jit.decision.ssh_serving import SSHServing
from ai_functions.experimental.jit.decision.ssh_trainer import SSHTrainer
from ai_functions.experimental.jit.decision.trainers import LocalTrainer, load_trainer
from ai_functions.experimental.jit.decision_points import load_decision_points
from ai_functions.experimental.jit.init import Backend, InitError, init

TEMPLATES = (
    "config.yaml",
    "recipe.yaml",
    "decision_points.yaml",
    "gitignore",
    "backend_local.yaml",
    "backend_ssh.yaml",
    "backend_manual.yaml",
    "job_readme.md",
)
HUB_MODEL = "StrandsAgents/strands-decider-2B-hobson-v21"


def hmf_folder(tmp_path: Path) -> Path:
    """Return a folder shaped as HMF's training/ folder, with its scripts/ and src/hmf/."""
    folder = tmp_path / "hmf" / "training"
    (folder / "scripts").mkdir(parents=True)
    (folder / "src" / "hmf").mkdir(parents=True)
    return folder


def test_templates_are_read_through_importlib_resources_and_shipped_in_wheel() -> None:
    package = resources.files("ai_functions.experimental.jit").joinpath("templates")
    assert all(package.joinpath(name).read_text(encoding="utf-8").strip() for name in TEMPLATES)
    wheel = pytest.importorskip("hatchling.builders.wheel")
    root = Path(__file__).resolve().parents[2]
    shipped = {item.distribution_path for item in wheel.WheelBuilder(str(root)).recurse_included_files()}
    assert {f"ai_functions/experimental/jit/templates/{name}" for name in TEMPLATES} <= shipped
    assert "ai_functions/experimental/jit/optimize/skill.md" in shipped, "jit optimize copies it into each update"


def comment_above(text: str, setting: str) -> str:
    """Return the comment lines right above a setting of a template, joined into one line."""
    lines = text.splitlines()
    at = next(number for number, line in enumerate(lines) if line.strip().startswith(f"{setting}:"))
    above: list[str] = []
    while at > 0 and lines[at - 1].strip().startswith("#"):
        at -= 1
        above.insert(0, lines[at].strip().lstrip("#").strip())
    return " ".join(above)


@pytest.mark.parametrize("name", ["backend_local.yaml", "backend_ssh.yaml"])
def test_backend_template_says_grace_period_serves_calls_already_sent(name: str) -> None:
    package = resources.files("ai_functions.experimental.jit").joinpath("templates")
    comment = comment_above(package.joinpath(name).read_text(encoding="utf-8"), "grace_seconds")
    assert "calls already sent to it get their answers" in comment and "typical run" not in comment


def test_recipe_template_compares_reward_of_explored_sessions_with_every_other_session() -> None:
    package = resources.files("ai_functions.experimental.jit").joinpath("templates")
    comment = comment_above(package.joinpath("recipe.yaml").read_text(encoding="utf-8"), "reward_margin")
    assert "explored sessions' runs" in comment and "every other session's runs" in comment
    assert "answered in" not in comment


def test_folder_gets_every_setting_at_its_default(tmp_path: Path) -> None:
    folder = tmp_path / "jit"
    init(folder, Backend("manual"))
    assert load_config(folder) == Config()
    config = (folder / "config.yaml").read_text()
    assert "  auto: true\n" in config and "can cost about max_dollars" in config, "automatic updates, and their cost"
    recipe = Recipe.load(folder / "recipe.yaml")
    assert recipe.base_model == BaseModelSettings(hub=HUB_MODEL)
    assert (recipe.compile, recipe.recompile, recipe.cost) == (CompileRules(), RecompileSettings(), CostSettings())
    assert recipe.quality == QualitySettings()
    assert recipe.acceptance == AcceptanceRules()
    assert load_decision_points(folder, Config()).points == {}
    assert (folder / ".gitignore").read_text().splitlines()[-2:] == ["backend.yaml", "state/"]


def test_local_backend_loads_with_every_setting_at_its_default(tmp_path: Path) -> None:
    hmf = hmf_folder(tmp_path)
    folder = tmp_path / "jit"
    init(folder, Backend("local", hmf_dir=str(hmf)))
    trainer, serving = load_trainer(folder / "backend.yaml"), load_serving(folder / "backend.yaml")
    assert isinstance(trainer, LocalTrainer) and trainer.hmf_dir == hmf.resolve()
    assert trainer.jobs_dir == (folder / "state" / "jobs").resolve() and trainer.max_jobs == 1
    assert isinstance(serving, LocalServing) and serving.grace_seconds == 60 and serving.start_timeout == 900


def test_ssh_backend_loads_with_its_machine_and_every_other_setting_at_its_default(tmp_path: Path) -> None:
    folder = tmp_path / "jit"
    init(folder, Backend("ssh", hmf_dir="/data/hmf", host="gpu-box", remote_root="/data/jit-jobs", image="hmf:latest"))
    trainer, serving = load_trainer(folder / "backend.yaml"), load_serving(folder / "backend.yaml")
    assert isinstance(trainer, SSHTrainer)
    assert (trainer.host, trainer.remote_root, trainer.hmf_dir, trainer.image) == (
        "gpu-box",
        "/data/jit-jobs",
        "/data/hmf/training",
        "hmf:latest",
    )
    assert (trainer.install, trainer.max_jobs, trainer.gpus_per_job) == ("pip install --quiet -e .", 8, 1)
    assert isinstance(serving, SSHServing) and serving.start_timeout == 1800


def test_manual_backend_loads_and_backend_file_is_copied_as_it_is(tmp_path: Path) -> None:
    init(tmp_path / "manual", Backend("manual"))
    assert isinstance(load_trainer(tmp_path / "manual" / "backend.yaml"), ManualTrainer)
    team = tmp_path / "team_backend.yaml"
    team.write_text("# our machine\nkind: manual\njobs_dir: state/jobs\n", encoding="utf-8")
    init(tmp_path / "copied", Backend("file", file=team))
    assert (tmp_path / "copied" / "backend.yaml").read_text() == team.read_text()


@pytest.mark.parametrize(
    ("backend", "message"),
    [
        (Backend("local"), "a local backend needs --hmf-dir"),
        (Backend("ssh", host="gpu-box", hmf_dir="/data/hmf"), "an ssh backend needs --remote-root, --image"),
        (Backend("file"), "a copied backend file needs --backend-file"),
    ],
)
def test_backend_without_setting_it_needs_is_refused(tmp_path: Path, backend: Backend, message: str) -> None:
    with pytest.raises(InitError, match=message):
        init(tmp_path / "jit", backend)
    assert not (tmp_path / "jit").exists()


def test_local_backend_whose_folder_is_not_hmf_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InitError, match="isn't HMF's training/ folder.*To get HMF, clone the Hybrid Model Factory"):
        init(tmp_path / "jit", Backend("local", hmf_dir=str(tmp_path)))
    assert not (tmp_path / "jit").exists()


def test_backend_file_that_does_not_load_is_refused_and_folder_is_left_as_it_was(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"kind": "ssh", "host": "gpu-box"}), encoding="utf-8")
    with pytest.raises(InitError, match="the backend file doesn't load"):
        init(tmp_path / "new", Backend("file", file=bad))
    assert not (tmp_path / "new").exists(), "a folder init made is removed"
    (tmp_path / "empty").mkdir()
    with pytest.raises(InitError, match="the backend file doesn't load"):
        init(tmp_path / "empty", Backend("file", file=bad))
    assert list((tmp_path / "empty").iterdir()) == [], "an empty folder is emptied again"


def test_folder_that_is_not_empty_is_refused(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("mine\n")
    with pytest.raises(InitError, match="isn't an empty folder"):
        init(tmp_path, Backend("manual"))
    assert [path.name for path in tmp_path.iterdir()] == ["notes.md"]


def test_init_command_needs_exactly_one_backend_and_only_its_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hmf = hmf_folder(tmp_path)
    assert main(["init", str(tmp_path / "none")]) == 2, "a backend is required"
    assert main(["init", str(tmp_path / "two"), "--manual", "--local", "--hmf-dir", str(hmf)]) == 2
    assert main(["init", str(tmp_path / "wrong"), "--local", "--hmf-dir", str(hmf), "--image", "hmf:latest"]) == 1
    assert "--image isn't a setting of a local backend" in capsys.readouterr().err
    assert main(["init", str(tmp_path / "ssh"), "--ssh", "gpu-box", "--hmf-dir", "/data/hmf"]) == 1
    assert "an ssh backend needs --remote-root, --image" in capsys.readouterr().err
    assert main(["init", str(tmp_path / "jit"), "--local", "--hmf-dir", str(hmf)]) == 0
    out = capsys.readouterr().out
    assert "from a local backend" in out and "python -m ai_functions.experimental.jit run" in out
    assert not any((tmp_path / name).exists() for name in ("none", "two", "wrong", "ssh"))
