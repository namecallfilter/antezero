"""eval_jokers.load_policy finds a checkpoint's HL-Gauss value grid: the run's config.json (beside the file, or above
ckpts/), else the checkpoint's stored value_range, else it fails."""
import json
import shutil

import pytest
import torch

from antezero_agent.eval_jokers import load_policy
from antezero_agent.models.policy import value_grid

from test_hl_gauss import GROUPS, HLG, tiny

LO, HI, BINS = -1.0, 40.0, 8


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A tiny HL-Gauss run (grid -1..40, not the default -2..78) with its checkpoint copied into ckpts/."""
    root = tmp_path_factory.mktemp("lp")
    tiny(root, "r", *HLG, updates=1)
    d = root / "r"
    (d / "ckpts").mkdir(exist_ok=True)
    shutil.copy(d / "ckpt.pt", d / "ckpts" / "ckpt_u00001.pt")
    return d


def assert_grid(model):
    edges, centers, _ = value_grid(LO, HI, BINS)
    assert torch.equal(model.v_edges.cpu(), edges) and torch.equal(model.v_centers.cpu(), centers)


def test_a_checkpoint_in_ckpts_uses_the_run_config_above_it(run):
    model, cfg = load_policy(run / "ckpts" / "ckpt_u00001.pt", GROUPS, "cpu")
    assert (cfg.value_min, cfg.value_max) == (LO, HI)
    assert_grid(model)


def test_without_a_run_config_the_checkpoint_value_range_is_used(run, tmp_path):
    lone = tmp_path / "ckpt_u00001.pt"
    shutil.copy(run / "ckpts" / "ckpt_u00001.pt", lone)
    model, _ = load_policy(lone, GROUPS, "cpu")
    assert_grid(model)


def test_neither_source_fails_loudly(run, tmp_path):
    ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    ck["config"] = {k: v for k, v in ck["config"].items() if k != "value_range"}
    torch.save(ck, tmp_path / "bare.pt")
    with pytest.raises(ValueError, match="neither"):
        load_policy(tmp_path / "bare.pt", GROUPS, "cpu")


def test_a_run_config_that_disagrees_with_the_checkpoint_fails(run, tmp_path):
    d = tmp_path / "x"
    (d / "ckpts").mkdir(parents=True)
    shutil.copy(run / "ckpts" / "ckpt_u00001.pt", d / "ckpts" / "c.pt")
    cfg = json.loads((run / "config.json").read_text())
    cfg["value_max"] = 78.0
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="disagrees"):
        load_policy(d / "ckpts" / "c.pt", GROUPS, "cpu")
