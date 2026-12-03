"""The HL-Gauss categorical value head (config value_bins)."""
import csv

import numpy as np
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models.policy import Policy
from antezero_agent.train import main

from test_rl_train import TINY

GROUPS = BalatroVecEnv(1, threads=1).groups
HLG = ["value_bins=8", "value_min=-1", "value_max=40"]


def policy(**kw):
    torch.manual_seed(0)
    return Policy(GROUPS, d=32, layers=1, heads=2, **kw)


def first_obs(n=4):
    env = BalatroVecEnv(n, threads=1)
    o, _ = env.reset(seeds=np.arange(n, dtype=np.uint64))
    return torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)


def tiny(tmp_path, name, *opts, updates=1):
    main([f"out_dir={tmp_path}", f"name={name}", *TINY, "start_frac=0", f"total_steps={updates * 8 * 16}",
          "eval_every=0", *opts])


def test_the_hl_gauss_target_is_a_distribution_centred_on_the_return():
    p = policy(value_bins=64, value_range=(-2.0, 78.0))
    t = torch.tensor([0.0, 3.3, 40.0, -10.0, 500.0])
    q = p.hl_gauss(t)
    assert torch.allclose(q.sum(-1), torch.ones(5))
    mean = (q * p.v_centers).sum(-1)
    assert torch.allclose(mean[1:3], t[1:3], atol=0.01)
    assert mean[3] < -1.0 and mean[4] > 77.0   # returns outside the range count as its ends


def test_a_fresh_hl_gauss_value_starts_near_zero_and_a_fitted_one_reads_the_return():
    p = policy(value_bins=64, value_range=(-2.0, 78.0))
    _, vout = p(first_obs())
    assert vout.shape == (4, 64) and p.value(vout).abs().max() < 0.2
    target = torch.full((4,), 12.5)
    assert torch.allclose(p.value(p.hl_gauss(target).log()), target, atol=0.01)


def test_a_tiny_run_trains_saves_and_loads_with_an_hl_gauss_value(tmp_path):
    tiny(tmp_path, "v", *HLG, updates=2)
    log = list(csv.DictReader(open(tmp_path / "v" / "log.csv")))
    assert [r["update"] for r in log] == ["1", "2"]
    assert all(np.isfinite(float(r["vl"])) and 0 <= float(r["ret_out_of_range"]) <= 1 for r in log)
    model, mc = models.load(tmp_path / "v", GROUPS)
    _, vout = model(first_obs())
    assert vout.shape == (4, 8) and models.value_spec(mc) == (8, (-1.0, 40.0))


def test_weights_for_another_value_head_are_refused_on_resume_and_init_from(tmp_path):
    tiny(tmp_path, "a", *HLG)
    config = (tmp_path / "a" / "config.json").read_bytes()
    other = ["value_bins=8", "value_min=-1", "value_max=400"]   # the same tensor shapes, other bins
    with pytest.raises(SystemExit, match="value head"):
        tiny(tmp_path, "a", *other, updates=2)
    assert (tmp_path / "a" / "config.json").read_bytes() == config, "a refused resume keeps the run's config"
    with pytest.raises(SystemExit, match="value head"):
        tiny(tmp_path, "b", *other, "init_from=a")
    assert not (tmp_path / "b" / "config.json").exists()


@pytest.mark.parametrize("lo, hi, bins", [
    ("-1e999", "78", 64), ("-2", "1e999", 64), ("1", "1.00000001", 64), ("1e38", "3e38", 64),
    ("-3e38", "3e38", 64),
    ("1.0000001192092896", "1.0000003576278687", 2),       # distinct edges, one center
    ("6.8663624751916035e-46", "2.1159606811304738e-45", 2),   # distinct edges, a sigma of 0
])
def test_a_value_range_without_distinct_float32_bins_is_refused(lo, hi, bins):
    with pytest.raises(SystemExit, match="value_min"):
        parse([f"value_bins={bins}", f"value_min={lo}", f"value_max={hi}", "embed_from="])
