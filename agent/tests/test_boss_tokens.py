"""Tests for the 28-slot previous-boss visibility (config boss_mode; models/layers.py BossHistoryEncoder /
BossCrossAttention, models/policy.py, env.py boss_obs)."""
import csv

import pytest
import torch

from antezero_agent import models
from antezero_agent import speed as SP
from antezero_agent.config import parse
from antezero_agent.env import (BOSS_IDS, BOSS_KEYS, BOSS_OBS_LEN, BOSS_SLOT_F, FIGHT_LEN, IDS, N_BOSSES,
                                SEL_FEATURES, BalatroEnv, BalatroVecEnv, env_kwargs, filter_kwargs)
from antezero_agent.models.layers import BossCrossAttention, BossHistoryEncoder
from antezero_agent.models.policy import Policy
from antezero_agent.train import main

from deck_rank_fixtures import GROUPS, RECIPE, SMALL, build
from test_joker_model import TINY

MODES = ("xattn", "self")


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
    b = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, boss_mode="default", boss_xattn_layers="0")
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert a.boss_hist_enc is None and a.boss_hist_xattn is None and a.n_boss == 0
    assert filter_kwargs(a) == {}
    assert "boss_obs" not in env_kwargs(vars(parse(SMALL)))
    assert env_kwargs(vars(parse(SMALL + ["boss_mode=xattn"])))["boss_obs"] is True
    assert "boss_mode" not in models.model_config(parse(SMALL))
    assert models.model_config(parse(SMALL + ["boss_mode=xattn"]))["boss_mode"] == "xattn"
    assert "boss_xattn_layers" not in models.model_config(parse(SMALL + ["boss_mode=xattn"]))
    assert models.model_config(parse(SMALL + ["boss_mode=xattn", "boss_xattn_layers=1"]))["boss_xattn_layers"] == "1"


def test_config_validation():
    for bad in (["boss_mode=invalid"], ["boss_mode=xattn", "critic_stream=1"],
                ["boss_mode=xattn", "critic_expert=1"], ["boss_mode=xattn", "boss_xattn_layers=,"]):
        with pytest.raises(SystemExit):
            parse(SMALL + bad)
    parse(SMALL + ["boss_mode=self", "critic_stream=1"])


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


# --------------------------------------------------------------------------------------------- zero-init identity
@pytest.mark.parametrize("base", [SMALL + RECIPE, SMALL + ["pair_bias=1", "deck_seal_tokens=1"], SMALL,
                                  SMALL + ["deck_mode=xattn_13"],
                                  SMALL + ["target_token=1", "joker_experts=lora", "val_res=1"]])
def test_xattn_warm_start_is_exact_identity(base):
    """A trained default checkpoint loaded into boss_mode=xattn (the boss_hist_* parameters at their init)
    gives exactly the default model's outputs, in eval and train mode, with length bucketing too."""
    torch.set_num_threads(1)
    x_boss, _ = _env_obs(6, 15, boss_obs=True)
    x_base = x_boss[:, :-BOSS_OBS_LEN]
    m0, _ = build(base)
    _perturb(m0)
    m1, _ = build(base + ["boss_mode=xattn"])
    assert filter_kwargs(m1).get("boss_obs") is True
    net = models.Net(m1, None, None)
    missing = net.load_weights(m0.state_dict())
    assert missing and all(k.startswith("boss_hist_") for k in missing)
    for train in (False, True):
        m0.train(train), m1.train(train)
        for lb in (1, 3):
            m0.len_buckets = m1.len_buckets = lb
            with torch.no_grad():
                a, b = m0(x_base, extra=True), m1(x_boss, extra=True)
            for i in (0, 1, 2, 3, 5, 6):
                assert torch.equal(a[i], b[i]), (train, lb, i)
    assert torch.equal(m0.row_lens(x_base), m1.row_lens(x_boss)) and m0.n_slots() == m1.n_slots()


def test_self_warm_starts_and_adds_28_slots():
    x_boss, _ = _env_obs(6, 15, boss_obs=True)
    x_base = x_boss[:, :-BOSS_OBS_LEN]
    m0, _ = build(SMALL + RECIPE)
    m1, _ = build(SMALL + RECIPE + ["boss_mode=self"])
    missing = models.Net(m1, None, None).load_weights(_perturb(m0).state_dict())
    assert missing and all(k.startswith("boss_hist_") for k in missing)
    assert m1.n_slots() == m0.n_slots() + N_BOSSES
    assert torch.equal(m1.row_lens(x_boss), m0.row_lens(x_base) + N_BOSSES)
    m1.eval()
    out = m1(x_boss, extra=True)
    assert all(torch.isfinite(t).all() for t in out[:4])


# --------------------------------------------------------------------------------- encoder & cross-attention maths
def test_boss_encoder_reuses_boss_embedding_and_xattn_maths():
    torch.manual_seed(0)
    d, h, B, L = 32, 4, 3, 7
    m = Policy(GROUPS, d=d, layers=2, heads=h, boss_mode="xattn").eval()
    bf = torch.rand(B, N_BOSSES, BOSS_SLOT_F)
    with torch.no_grad():
        t0 = m.boss_hist_enc(bf, m.boss.weight[m.boss_hist_ids])
        m.boss.weight[BOSS_IDS[0]].add_(torch.randn(d))
        t1 = m.boss_hist_enc(bf, m.boss.weight[m.boss_hist_ids])
    assert t0.shape == (B, N_BOSSES, d)
    assert (t0[:, 0] - t1[:, 0]).abs().max() > 1e-2
    assert torch.equal(t0[:, 1:], t1[:, 1:])

    xa = _perturb(BossCrossAttention(d, h), scale=0.3)
    x = torch.randn(B, L, d)
    out = xa(x, t0)
    q = xa.norm_q(x).view(B, L, h, -1).transpose(1, 2)
    k, v = xa.kv_proj(t0).view(B, N_BOSSES, 2, h, -1).permute(2, 0, 3, 1, 4)
    a = (q @ k.transpose(-1, -2) / (d // h) ** 0.5).softmax(-1)
    ref = xa.out_proj((a @ v).transpose(1, 2).reshape(B, L, d))
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.equal(BossCrossAttention(d, h)(x, t0), torch.zeros(B, L, d))


# ------------------------------------------------------------------------ gradients, act, roundtrip, compile
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bf16", [False, True])
def test_backward_finite_grads_on_every_param(mode, bf16):
    x, _ = _env_obs(6, 15, boss_obs=True)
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
    cfg = parse(SMALL + ["deck_seal_tokens=1", f"boss_mode={mode}", "boss_xattn_layers=-1"])
    mc = models.model_config(cfg)
    m = _perturb(models._make(mc, GROUPS)).eval()
    if mode == "xattn":
        assert list(m.boss_hist_xattn.keys()) == ["1"]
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
    assert m.boss_hist_enc.scal.weight.grad is not None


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


@pytest.mark.parametrize("mode", ["compact_self", "compact_xattn"])
def test_compact_boss_modes(tmp_path, mode):
    """Rolemat-style compact [current, seen, unseen] boss pooling: 2 tokens in Ante 1, 3 once a boss is seen,
    finite forward/backward through boss_gate & slot_role, checkpoint roundtrip, and fullgraph compile."""
    x, _ = _env_obs(6, 15, boss_obs=True)
    # Mark row 0 as having 0 seen bosses (Ante 1), row 1 as having 2 seen bosses (Ante 3)
    m, _ = build(SMALL + RECIPE + [f"boss_mode={mode}"])
    end = x.shape[1] - m.n_priv - m.n_fight - m.n_boss - m.n_rule
    bf = x[:, end + m.n_fight:end + m.n_fight + m.n_boss].reshape(6, 28, 4).clone()
    bf[0, :, 1] = 0.0                                     # no seen bosses in row 0
    bf[1, :2, 1] = 1.0                                    # 2 seen bosses in row 1
    bf[1, :2, 0] = 0.0
    x = x.clone()
    x[:, end + m.n_fight:end + m.n_fight + m.n_boss] = bf.reshape(6, -1)

    m_base, _ = build(SMALL + RECIPE + ["boss_mode=default"])
    base_lens = m_base.row_lens(x[:, :-m.n_boss])
    comp_lens = m.row_lens(x)
    if mode == "compact_self":
        assert comp_lens[0] == base_lens[0] + 2           # current + unseen (seen empty)
        assert comp_lens[1] == base_lens[1] + 3           # current + seen + unseen
    else:
        assert torch.equal(comp_lens, base_lens)          # xattn does not change sequence length

    _perturb(m).train()
    L = int(m.row_lens(x).max())
    out = m._rows(x, True, L)
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
    (out[0].sum() + out[1].sum() + out[6].sum()).backward()
    assert m.boss_hist_enc.boss_gate.grad is not None and m.boss_hist_enc.boss_gate.grad.abs().sum() > 0
    assert m.boss_hist_enc.slot_role.grad is not None and m.boss_hist_enc.slot_role.grad.abs().sum() > 0

    # Checkpoint roundtrip
    cfg = parse(SMALL + ["deck_seal_tokens=1", f"boss_mode={mode}", "boss_xattn_layers=-1"])
    mc = models.model_config(cfg)
    m_rt = _perturb(models._make(mc, GROUPS)).eval()
    torch.save({"model": m_rt.state_dict(), "config": mc}, tmp_path / f"boss_{mode}.pt")
    m_rt2, mc2 = models.load(tmp_path / f"boss_{mode}.pt", GROUPS)
    assert mc2["boss_mode"] == mode
    with torch.no_grad():
        a, b = m_rt(x, extra=True), m_rt2.eval()(x, extra=True)
    for i in (0, 1, 2, 3, 5, 6):
        assert torch.equal(a[i], b[i])

    # Fullgraph compile
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    torch._dynamo.reset()
    eager = m._rows(x, True, L)
    comp = torch.compile(m._rows, backend=backend, fullgraph=True)(x, True, L)
    for a, b in zip(eager, comp):
        if isinstance(a, torch.Tensor):
            assert torch.allclose(a, b, atol=1e-4)


def test_compact_boss_mutual_exclusion_and_muon_exclusion():
    """CompactBossEncoder [current, seen, unseen] masks are mutually exclusive in Ante 1 (cur has spent=1)
    and Ante 8 (regular bosses have locked_by_min_ante=1), and slot_role/boss_gate stay out of Muon."""
    from antezero_agent.algorithms.optim import muon_params
    from antezero_agent.models.layers import CompactBossEncoder

    enc = CompactBossEncoder(32)
    emb = torch.randn(28, 32)
    # Row 0: Ante 1 where boss 5 is current (so spent_this_cycle=1, current_boss=1) and no other boss is spent
    # Row 1: Ante 8 showdown where boss 23 is current, bosses 0..6 are spent regular (locked=1, spent=1),
    #        bosses 7..22 are unseen regular (locked=1, spent=0), bosses 24..27 are live showdowns (live=1)
    bf = torch.zeros(2, 28, 4)
    bf[0, :, 0] = 1.0
    bf[0, 5, 0] = 0.0
    bf[0, 5, 1] = 1.0
    bf[0, 5, 2] = 1.0

    bf[1, :7, 1] = 1.0
    bf[1, :23, 3] = 1.0
    bf[1, 23, 1] = 1.0
    bf[1, 23, 2] = 1.0
    bf[1, 24:, 0] = 1.0

    tok, pres = enc(bf, emb)
    assert pres[0].tolist() == [True, False, True]    # Ante 1: current + unseen only (seen empty)
    assert pres[1].tolist() == [True, True, True]
    # Verify Ante 8 unseen does not include spent regular bosses (changing emb[0] must not affect unseen token)
    emb2 = emb.clone()
    emb2[0] += torch.arange(32, dtype=torch.float32) * 0.5
    tok2, _ = enc(bf, emb2)
    assert torch.allclose(tok[1, 2], tok2[1, 2])      # unseen token unchanged when spent boss 0 changes
    assert not torch.allclose(tok[1, 1], tok2[1, 1])  # seen token changes when spent boss 0 changes

    # Verify non-matrix 2D params are excluded from Muon
    cfg = parse(SMALL + ["boss_mode=compact_self", "rule_mode=self", "optimizer=muon"])
    m = models._make(models.model_config(cfg), GROUPS)
    mp = {id(p) for p in muon_params(m, cfg)}
    assert id(m.boss_hist_enc.slot_role) not in mp
    assert id(m.boss_hist_enc.boss_gate) not in mp
    assert id(m.rule_skip_zone) not in mp
