import os
import subprocess
import sys
from pathlib import Path

import pytest

from understudy import config as C

ROOT = Path(__file__).resolve().parents[1]


def load_config(overrides=None):
    return C.load_config(overrides, ROOT / "configs")


@pytest.mark.parametrize("backbone", ["flux", "sd35"])
@pytest.mark.parametrize("preset", ["fast", "strong", "max"])
def test_shipped_configs_compose(backbone, preset):
    cfg = load_config([f"backbone={backbone}", f"preset={preset}"])
    assert cfg.backbone.name == backbone
    assert cfg.task == "ip"


def test_default_is_flux_fast():
    cfg = load_config()
    assert cfg.backbone.name == "flux"
    assert (cfg.rewrite.max_rounds, cfg.anchor.audit, cfg.anchor.max_retries) == (1, False, 0)
    assert cfg.anchor.t0 == 3


def test_presets_differ_only_in_rounds_and_anchor_audit():
    ds = {p: load_config([f"preset={p}"]).to_dict() for p in ("fast", "strong", "max")}
    got = {p: (d["rewrite"]["max_rounds"], d["anchor"]["audit"], d["anchor"]["max_retries"])
           for p, d in ds.items()}
    assert got == {"fast": (1, False, 0), "strong": (8, False, 0), "max": (8, True, 3)}
    for d in ds.values():
        d["rewrite"].pop("max_rounds")
        d["anchor"].pop("audit")
        d["anchor"].pop("max_retries")
    assert ds["fast"] == ds["strong"] == ds["max"]


def test_sd35_sets_backbone_and_anchor_start():
    cfg = load_config(["backbone=sd35", "preset=max"])
    assert cfg.backbone.num_inference_steps == 28
    assert cfg.anchor.t0 == 4
    assert cfg.rewrite.max_rounds == 8


def test_direct_overrides():
    cfg = load_config(["rewrite.max_rounds=4", "run.seeds=[1,2]"])
    assert cfg.rewrite.max_rounds == 4
    assert cfg.run.seeds == [1, 2]
    cfg = load_config(["task=nudity"])
    assert (cfg.task, cfg.rewrite.kind, cfg.rewrite.mixing_weight) == ("nudity", "concept", 1.0)


@pytest.mark.parametrize("task", ["identity", "nudity", "shocking"])
def test_extension_tasks_take_fast_only(task):
    cfg = load_config([f"task={task}"])
    assert (cfg.rewrite.max_rounds, cfg.anchor.audit) == (1, False)
    for preset in ("strong", "max"):
        with pytest.raises(ValueError, match="preset=fast only"):
            load_config([f"task={task}", f"preset={preset}"])
    with pytest.raises(ValueError, match="preset=fast only"):
        load_config([f"task={task}", "rewrite.max_rounds=2"])


@pytest.mark.parametrize(
    "override",
    ["anchor.max_retries=2", "audit.judge_step=20", "rewrite.max_rounds=-1"],
)
def test_invalid_combinations_are_rejected(override):
    with pytest.raises(ValueError):
        load_config([override])


@pytest.mark.parametrize("override", ["anchor.typo=1", "task=unknown", "rewrite.max_rounds=x"])
def test_unknown_keys_groups_and_types_are_rejected(override):
    with pytest.raises(Exception):  # noqa: B017  (Hydra raises several error types)
        load_config([override])


def test_generate_prints_composed_config():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate.py"), "preset=max", "--cfg", "job"],
        capture_output=True, text=True, check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    ).stdout
    assert "max_rounds: 8" in out


def test_missing_config_dir_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        C.load_config([], tmp_path)


def test_identity_uses_the_name_rewriter():
    cfg = load_config(["task=identity"])
    assert (cfg.rewrite.kind, cfg.rewrite.mixing_weight) == ("name", 0.7)


def test_extension_tasks_are_flux_only():
    with pytest.raises(ValueError):
        load_config(["task=nudity", "backbone=sd35"])


def test_extension_task_settings():
    nud = load_config(["task=nudity"])
    assert (nud.audit.stage0, nud.audit.q, nud.anchor.t0) == ("coverage", 0.05, 0)
    idt = load_config(["task=identity"])
    assert (idt.audit.stage0, idt.audit.q, idt.anchor.t0) == ("rule", 0.005, 3)
    sho = load_config(["task=shocking"])
    assert (sho.audit.stage0, sho.audit.q, sho.anchor.t0) == ("rule", 0.05, 3)
    with pytest.raises(ValueError):
        load_config(["audit.stage0=other"])
