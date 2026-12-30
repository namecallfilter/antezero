"""Tests for boss-history visibility (config boss_mode; models/layers.py BossHistoryEncoder /
SeenBossTokenEncoder / SeenBossConcatEncoder, models/policy.py, env.py boss_obs)."""
import csv

import pytest
import torch

from antezero_agent import models
from antezero_agent import speed as SP
from antezero_agent.config import parse
from antezero_agent.env import (BOSS_IDS, BOSS_KEYS, BOSS_OBS_LEN, BOSS_SLOT_F, FIGHT_LEN, IDS, N_BOSSES,
                                SEL_FEATURES, BalatroEnv, BalatroVecEnv, env_kwargs, filter_kwargs)
from antezero_agent.models.policy import Policy
from antezero_agent.train import main

from deck_rank_fixtures import GROUPS, RECIPE, SMALL, build
from test_joker_model import TINY

MODES = ("self", "seen_tok", "seen_concat")


def _env_obs(n=8, steps=20, boss_obs=True, fight_obs=False):
    """Real observations after random legal play, with masks and selection specs."""
    env = BalatroVecEnv(n, threads=1, boss_obs=boss_obs, fight_obs=fight_obs)
    o, info = env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        m = torch.from_numpy(info["action_mask"]).bool()
        a = torch.multinomial(m.float(), 1, generator=g).squeeze(1).numpy()
        o, *_, info = env.step(a)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    return x, info


def _perturb(m, seed=1, scale=0.05):
    """Every parameter + noise (as a trained checkpoint: zero-init outputs would hide wiring mistakes)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


# ---------------------------------------------------------------------------------------------------------- default
def test_default_explicit_and_model_config():
    torch.manual_seed(0)
    a = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True)
    torch.manual_seed(0)
    b = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, boss_mode="default")
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert a.boss_hist_enc is None and a.n_boss == 0
    assert filter_kwargs(a) == {}
    assert "boss_obs" not in env_kwargs(vars(parse(SMALL)))
    for mode in MODES:
        assert env_kwargs(vars(parse(SMALL + [f"boss_mode={mode}"])))["boss_obs"] is True
        assert models.model_config(parse(SMALL + [f"boss_mode={mode}"]))["boss_mode"] == mode
    assert "boss_mode" not in models.model_config(parse(SMALL))


def test_config_validation():
    for bad in (["boss_mode=invalid"], ["boss_mode=xattn"], ["boss_mode=compact_self"], ["boss_mode=compact_xattn"]):
        with pytest.raises(SystemExit):
            parse(SMALL + bad)
    for mode in MODES:
        parse(SMALL + [f"boss_mode={mode}", "critic_stream=1"])


# ----------------------------------------------------------------------------------------------------- env boss_obs
def test_env_boss_obs_shapes_and_alignment():
    assert N_BOSSES == 28 and BOSS_SLOT_F == 4 and BOSS_OBS_LEN == 112
    assert len(BOSS_IDS) == 28 and len(BOSS_KEYS) == 28
    assert BOSS_IDS == [IDS["blind"][k] + 1 for k in BOSS_KEYS]

    e1 = BalatroEnv(boss_obs=True)
    assert e1.sel_size == len(SEL_FEATURES) + BOSS_OBS_LEN
    o1, _ = e1.reset(seed=5)
    assert o1["selection"].shape == (e1.sel_size,)
    bo1 = o1["selection"][-BOSS_OBS_LEN:].reshape(N_BOSSES, BOSS_SLOT_F)
    cur_idx = int(bo1[:, 2].argmax())
    assert bo1[:, 2].sum() == 1.0
    assert int(o1["scalars"][27]) == BOSS_IDS[cur_idx]

    e2 = BalatroVecEnv(4, threads=1, fight_obs=True, boss_obs=True)
    assert e2.sel_size == len(SEL_FEATURES) + FIGHT_LEN + BOSS_OBS_LEN
    o2, _ = e2.reset()
    assert o2["selection"].shape == (4, e2.sel_size)
    bo2 = o2["selection"][:, -BOSS_OBS_LEN:].reshape(4, N_BOSSES, BOSS_SLOT_F)
    assert (bo2[:, :, 2].sum(axis=1) == 1.0).all()


@pytest.mark.parametrize("mode,extra_slots", [("self", N_BOSSES), ("seen_tok", 1), ("seen_concat", 1)])
def test_boss_modes_warm_start_and_slot_counts(mode, extra_slots):
    x_boss, _ = _env_obs(6, 15, boss_obs=True)
    x_base = x_boss[:, :-BOSS_OBS_LEN]
    m0, _ = build(SMALL + RECIPE)
    m1, _ = build(SMALL + RECIPE + [f"boss_mode={mode}"])
    assert filter_kwargs(m1).get("boss_obs") is True
    missing = models.Net(m1, None, None).load_weights(_perturb(m0).state_dict())
    assert missing and all(k.startswith("boss_hist_") for k in missing)
    assert m1.n_slots() == m0.n_slots() + extra_slots
    assert torch.equal(m1.row_lens(x_boss), m0.row_lens(x_base) + extra_slots)
    m1.eval()
    out = m1(x_boss, extra=True)
    assert all(torch.isfinite(t).all() for t in out[:4])


def test_boss_encoder_reuses_boss_embedding():
    torch.manual_seed(0)
    d, h, B = 32, 4, 3
    m = Policy(GROUPS, d=d, layers=2, heads=h, boss_mode="self").eval()
    bf = torch.rand(B, N_BOSSES, BOSS_SLOT_F)
    with torch.no_grad():
        t0 = m.boss_hist_enc(bf, m.boss.weight[m.boss_hist_ids])
        m.boss.weight[BOSS_IDS[0]].add_(torch.randn(d))
        t1 = m.boss_hist_enc(bf, m.boss.weight[m.boss_hist_ids])
    assert t0.shape == (B, N_BOSSES, d)
    assert (t0[:, 0] - t1[:, 0]).abs().max() > 1e-2
    assert torch.equal(t0[:, 1:], t1[:, 1:])


# ------------------------------------------------------------------------ gradients, act, roundtrip, compile
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bf16", [False, True])
def test_backward_finite_grads_on_every_param(mode, bf16):
    x, _ = _env_obs(6, 15, boss_obs=True)
    # Mark at least one seen boss so seen_tok / seen_concat proj.weight gets nonzero grad
    x = x.clone()
    bf = x[:, -BOSS_OBS_LEN:].reshape(6, N_BOSSES, BOSS_SLOT_F)
    bf[:, 0, 1] = 1.0
    bf[:, 0, 2] = 0.0
    x[:, -BOSS_OBS_LEN:] = bf.reshape(6, -1)
    m, _ = build(SMALL + RECIPE + [f"boss_mode={mode}"])
    _perturb(m).train()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        o = m(x, extra=True)
        loss = o[0].float().sum() + o[1].float().sum() + o[2].float().pow(2).sum() + o[3].float().pow(2).sum()
    loss.backward()
    for n, p in m.named_parameters():
        if n.startswith("boss_hist_") or n == "boss.weight":
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n
        elif p.grad is not None:
            assert torch.isfinite(p.grad).all(), n


@pytest.mark.parametrize("mode", MODES)
def test_act_and_evaluate_actions(mode):
    x, info = _env_obs(8, 10, boss_obs=True)
    m, _ = build(SMALL + [a for a in RECIPE if a != "joker_filters=1"] + [f"boss_mode={mode}"])
    _perturb(m).eval()
    mask = torch.from_numpy(info["action_mask"]).bool()
    spec_t = torch.from_numpy(info["sel_spec"]).long()
    hctx_np = info["hand_ctx"]
    torch.manual_seed(1)
    a, lp, v, pk, sp, pm = m.act(x, mask, spec_t, torch.from_numpy(hctx_np), hctx_np)
    lp2, _, ent = m.evaluate_actions(x, mask, a, sp, pk, pm)
    assert torch.allclose(lp, lp2, atol=1e-4) and torch.isfinite(ent)


@pytest.mark.parametrize("mode", MODES)
def test_checkpoint_roundtrip(tmp_path, mode):
    cfg = parse(SMALL + ["deck_seal_tokens=1", f"boss_mode={mode}"])
    mc = models.model_config(cfg)
    m = _perturb(models._make(mc, GROUPS)).eval()
    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "model.pt")
    m2, mc2 = models.load(tmp_path / "model.pt", GROUPS)
    assert mc2["boss_mode"] == mode
    x, _ = _env_obs(6, 15, boss_obs=True)
    with torch.no_grad():
        a, b = m(x, extra=True), m2.eval()(x, extra=True)
    for i in (0, 1, 2, 3, 5, 6):
        assert torch.equal(a[i], b[i])


@pytest.mark.parametrize("mode", MODES)
def test_torch_compile_fullgraph(mode):
    x, _ = _env_obs(6, 15, boss_obs=True)
    m, _ = build(SMALL + RECIPE + [f"boss_mode={mode}"])
    _perturb(m).train()
    L = int(m.row_lens(x).max())
    eager = m._rows(x, True, L)
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    torch._dynamo.reset()
    comp = torch.compile(m._rows, backend=backend, fullgraph=True)(x, True, L)
    for a, b in zip(eager, comp):
        if isinstance(a, torch.Tensor):
            assert torch.allclose(a, b, atol=1e-4)
    (comp[0].sum() + comp[1].sum() + comp[6].sum()).backward()
    p = m.boss_hist_enc.scal.weight if mode == "self" else m.boss_hist_enc.proj.weight
    assert p.grad is not None


@pytest.mark.parametrize("mode", MODES)
def test_ppo_smoke(tmp_path, mode):
    """Two PPO updates (Muon + Adam) with the mode on, then a resume to a third."""
    args = [f"out_dir={tmp_path}", "name=996", *TINY, "start_frac=0", "value_bins=21", "deck_seal_tokens=1",
            f"boss_mode={mode}"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "996"
    assert [r["update"] for r in csv.DictReader(open(run / "log.csv"))] == ["1", "2"]
    ck = torch.load(run / "ckpt.pt", weights_only=True)
    assert ck["config"]["boss_mode"] == mode and any(k.startswith("boss_hist_enc.") for k in ck["model"])
    main([*args, f"total_steps={3 * 8 * 16}"])
    assert [r["update"] for r in csv.DictReader(open(run / "log.csv"))] == ["1", "2", "3"]
