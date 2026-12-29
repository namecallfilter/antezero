"""Tests for unified live game-rule tokens (config rule_tokens=1; RuleTokenEncoder in models/layers.py,
Policy in models/policy.py, env.py rule_obs)."""
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.env import (BOSS_OBS_LEN, FIGHT_LEN, N_RULES, RULE_OBS_LEN, RULE_SLOT_F, SEL_FEATURES,
                                BalatroEnv, BalatroVecEnv, env_kwargs, filter_kwargs)
from antezero_agent.models.policy import N_RULE_SLOTS, Policy

from deck_rank_fixtures import GROUPS, RECIPE, SMALL, build


def _perturb(m, seed=1, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


def _single_obs(deck="b_plasma", stake=8, seed=7, rule_obs=True, boss_obs=False):
    env = BalatroEnv(deck=deck, stake=stake, rule_obs=rule_obs, boss_obs=boss_obs)
    o, _ = env.reset(seed=seed)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 0)[None]
    return x, o


def test_default_bit_identical_and_config_wiring():
    torch.manual_seed(0)
    a = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True)
    torch.manual_seed(0)
    b = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, rule_tokens=False)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert a.rule_enc is None and a.n_rule == 0
    assert "rule_obs" not in env_kwargs(vars(parse(SMALL)))
    assert env_kwargs(vars(parse(SMALL + ["rule_tokens=1"])))["rule_obs"] is True
    assert "rule_tokens" not in models.model_config(parse(SMALL))
    assert models.model_config(parse(SMALL + ["rule_tokens=1"]))["rule_tokens"] is True
    with pytest.raises(SystemExit):
        parse(SMALL + ["run_tokens=1", "rule_tokens=1"])


def test_env_rule_obs_shapes_and_values():
    assert N_RULES == 13 and RULE_SLOT_F == 5 and RULE_OBS_LEN == 65
    e = BalatroEnv(deck="b_plasma", stake=8, rule_obs=True)
    assert e.sel_size == len(SEL_FEATURES) + RULE_OBS_LEN
    o, _ = e.reset(seed=5)
    r = o["selection"][-RULE_OBS_LEN:].reshape(N_RULES, RULE_SLOT_F)
    assert r[:, 0].sum() == 9.0       # 7 numeric + plasma_scoring + stake_stickers
    assert r[6, 1] == 2.0             # ante_scaling = 2.0
    assert r[7, 0] == 1.0             # plasma_scoring active

    ev = BalatroVecEnv(4, threads=1, deck="b_ghost", stake=8, fight_obs=True, boss_obs=True, rule_obs=True)
    assert ev.sel_size == len(SEL_FEATURES) + FIGHT_LEN + BOSS_OBS_LEN + RULE_OBS_LEN
    ov, _ = ev.reset()
    rv = ov["selection"][:, -RULE_OBS_LEN:].reshape(4, N_RULES, RULE_SLOT_F)
    assert (rv[:, 5, 3] == 2.0).all()  # Ghost spectral_rate = 2.0


def test_row_lens_and_packed_rule_sensitivity():
    torch.manual_seed(0)
    m0 = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True)
    m1 = _perturb(Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, rule_tokens=True)).eval()
    assert m1.n_slots() == m0.n_slots() + N_RULE_SLOTS
    assert filter_kwargs(m1).get("rule_obs") is True

    x_pl, o_pl = _single_obs(deck="b_plasma", stake=8, seed=3)
    x_bl, o_bl = _single_obs(deck="b_blue", stake=8, seed=3)
    x_rw, o_rw = _single_obs(deck="b_red", stake=1, seed=3)

    for x, o, expected_rules in ((x_pl, o_pl, 9), (x_bl, o_bl, 8), (x_rw, o_rw, 7)):
        has_skip = int((o["blind_tags"][0] > 0) or (o["blind_tags"][1] > 0))
        x_base = x[:, :-RULE_OBS_LEN]
        assert int((m1.row_lens(x) - m0.row_lens(x_base)).item()) == expected_rules + 1 + has_skip

    # Perturbing Plasma rule embedding (slot 7) changes Plasma output, NOT Blue output.
    delta = torch.randn(32, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        pl0, bl0 = m1(x_pl)[0].clone(), m1(x_bl)[0].clone()
        m1.rule_enc.rule_emb.weight[7].add_(delta)
        pl1, bl1 = m1(x_pl)[0], m1(x_bl)[0]
    assert (pl1 - pl0).abs().max() > 1e-3
    assert torch.equal(bl1, bl0)

    # Perturbing Plasma's dedicated learned deck_emb changes Plasma output, NOT Blue output.
    pl_back = int(o_pl["scalars"][38])
    with torch.no_grad():
        pl0, bl0 = m1(x_pl)[0].clone(), m1(x_bl)[0].clone()
        m1.deck_emb.weight[pl_back].add_(delta)
        pl1, bl1 = m1(x_pl)[0], m1(x_bl)[0]
    assert (pl1 - pl0).abs().max() > 1e-3
    assert torch.equal(bl1, bl0)


@pytest.mark.parametrize("flags", [
    SMALL + RECIPE + ["rule_tokens=1"],
    SMALL + ["deck_mode=self_13", "boss_mode=self", "rule_tokens=1", "pair_bias=1"],
    SMALL + ["deck_mode=xattn_13", "boss_mode=xattn", "rule_tokens=1", "pair_bias=1", "rel_attr_bias=1"],
    SMALL + ["rule_tokens=1", "target_token=1", "readout_tokens=2"],
])
def test_combinations_forward_bucketing_and_gradients(flags):
    boss_obs = any(f.startswith("boss_mode=") and not f.endswith("default") for f in flags)
    m, _ = build(flags)
    env = BalatroVecEnv(4, threads=1, deck="b_plasma", stake=8, boss_obs=boss_obs, rule_obs=True)
    o, _ = env.reset()
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    m.train()
    for lb in (1, 2):
        m.len_buckets = lb
        logits, v = m(x)
        assert torch.isfinite(logits).all() and torch.isfinite(v).all()
    m.zero_grad()
    logits, v = m(x)
    (logits.sum() + v.sum()).backward()
    for p in (m.rule_enc.rule_emb.weight, m.rule_enc.val_emb.weight, m.rule_enc.zone,
              m.rule_deck_zone, m.rule_skip_zone, m.deck_emb.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_warm_start_from_default_checkpoint():
    m0, _ = build(SMALL + RECIPE)
    m1, _ = build(SMALL + RECIPE + ["rule_tokens=1"])
    missing = models.Net(m1, None, None).load_weights(_perturb(m0).state_dict())
    assert missing and all(k.startswith(("rule_", "deck_emb")) for k in missing)
    x, _ = _single_obs(deck="b_plasma", stake=8, seed=5)
    m1.eval()
    logits, v = m1(x)
    assert torch.isfinite(logits).all() and torch.isfinite(v).all()


def test_rolemat_encodes_decks_when_rule_tokens_enabled():
    from antezero_agent.models import entity_rl as ERL
    m, _ = build(SMALL + ["rule_tokens=1"])
    cfg = parse(SMALL + ["rule_tokens=1", "ent_enc=rolemat", "ent_role_fix=1"])
    enc = ERL.attach(m, cfg)
    assert "b_plasma" in enc.keys and "b_green" in enc.keys and "b_ghost" in enc.keys and "b_blue" in enc.keys
    x, _ = _single_obs(deck="b_plasma", stake=8, seed=5)
    m.eval()
    logits, v = m(x)
    assert torch.isfinite(logits).all() and torch.isfinite(v).all()


def test_rule_mode_xattn_and_all_xattn(tmp_path):
    """rule_mode=xattn keeps main sequence length unchanged, composes with deck_mode=xattn_13_mix +
    boss_mode=compact_xattn, passes backward + checkpoint roundtrip + fullgraph compile."""
    from antezero_agent import speed as SP
    x = torch.cat([_single_obs(deck=d, stake=8, seed=7 + i, rule_obs=True, boss_obs=True)[0]
                   for i, d in enumerate(["b_blue", "b_green", "b_ghost", "b_plasma"])], dim=0)

    cfg = parse(SMALL + ["deck_mode=xattn_13_mix", "rule_mode=xattn", "boss_mode=compact_xattn",
                         "rule_xattn_layers=0,-1", "boss_xattn_layers=-1"])
    mc = models.model_config(cfg)
    assert mc["rule_mode"] == "xattn" and mc["rule_tokens"] is True and mc["boss_mode"] == "compact_xattn"
    m = models._make(mc, GROUPS)
    assert list(m.rule_xattn.keys()) == ["0", "1"] and list(m.boss_hist_xattn.keys()) == ["1"]

    with torch.no_grad():
        for xa in (*m.deck_rank_xattn.values(), *m.boss_hist_xattn.values(), *m.rule_xattn.values()):
            xa.out_proj.weight.normal_(0, 0.05)

    m.train()
    L = int(m.row_lens(x).max())
    out = m._rows(x, True, L)
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
    (out[0].sum() + out[1].sum() + out[6].sum()).backward()
    assert m.rule_enc.rule_emb.weight.grad is not None and m.rule_enc.rule_emb.weight.grad.abs().sum() > 0
    assert m.boss_hist_enc.boss_gate.grad is not None and m.boss_hist_enc.boss_gate.grad.abs().sum() > 0
    assert m.deck_rank_enc.scal.weight.grad is not None and m.deck_rank_enc.scal.weight.grad.abs().sum() > 0

    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "all_xattn.pt")
    m2, mc2 = models.load(tmp_path / "all_xattn.pt", GROUPS)
    assert mc2["rule_mode"] == "xattn" and mc2["boss_mode"] == "compact_xattn"
    with torch.no_grad():
        a, b = m.eval()(x, extra=True), m2.eval()(x, extra=True)
    for i in (0, 1, 2, 3, 5, 6):
        assert torch.equal(a[i], b[i])

    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    torch._dynamo.reset()
    eager = m._rows(x, True, L)
    comp = torch.compile(m._rows, backend=backend, fullgraph=True)(x, True, L)
    for a, b in zip(eager, comp):
        if isinstance(a, torch.Tensor):
            assert torch.allclose(a, b, atol=1e-4)


def test_unified_ctx_xattn(tmp_path):
    """ctx_xattn=1 merges deck_13 + rules + compact_bosses into ONE shared boolean-masked CrossAttention."""
    from antezero_agent import speed as SP
    x = torch.cat([_single_obs(deck=d, stake=8, seed=11 + i, rule_obs=True, boss_obs=True)[0]
                   for i, d in enumerate(["b_blue", "b_green", "b_ghost", "b_plasma"])], dim=0)

    cfg = parse(SMALL + ["deck_mode=xattn_13_mix", "rule_mode=xattn", "boss_mode=compact_xattn",
                         "ctx_xattn=1", "ctx_xattn_layers=0"])
    mc = models.model_config(cfg)
    assert mc["ctx_xattn"] is True and mc["ctx_xattn_layers"] == "0"
    m = models._make(mc, GROUPS)
    assert m.deck_rank_xattn is None and m.rule_xattn is None and m.boss_hist_xattn is None
    assert list(m.ctx_xattn.keys()) == ["0"]

    with torch.no_grad():
        for xa in m.ctx_xattn.values():
            xa.out_proj.weight.normal_(0, 0.05)

    m.train()
    L = int(m.row_lens(x).max())
    out = m._rows(x, True, L)
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
    (out[0].sum() + out[1].sum() + out[6].sum()).backward()
    assert m.rule_enc.rule_emb.weight.grad is not None and m.rule_enc.rule_emb.weight.grad.abs().sum() > 0
    assert m.boss_hist_enc.boss_gate.grad is not None and m.boss_hist_enc.boss_gate.grad.abs().sum() > 0
    assert m.deck_rank_enc.scal.weight.grad is not None and m.deck_rank_enc.scal.weight.grad.abs().sum() > 0

    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "ctx_xattn.pt")
    m2, mc2 = models.load(tmp_path / "ctx_xattn.pt", GROUPS)
    assert mc2["ctx_xattn"] is True
    with torch.no_grad():
        a, b = m.eval()(x, extra=True), m2.eval()(x, extra=True)
    for i in (0, 1, 2, 3, 5, 6):
        assert torch.equal(a[i], b[i])

    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    torch._dynamo.reset()
    eager = m._rows(x, True, L)
    comp = torch.compile(m._rows, backend=backend, fullgraph=True)(x, True, L)
    for a, b in zip(eager, comp):
        if isinstance(a, torch.Tensor):
            assert torch.allclose(a, b, atol=1e-4)


def test_fast_deck_rank_and_xattn_no_special_cards(tmp_path):
    """deck_rank_fast=1 uses Rust pre-aggregated (13, 24) obs via FastDeckRankEncoder, and deck_mode=xattn_13*
    with deck_seal_tokens=0 emits 0 draw-pile tokens into the main sequence (never falls into else:)."""
    from antezero_agent import speed as SP
    env = BalatroEnv(deck="b_plasma", stake=8, rule_obs=True, boss_obs=True, deck_rank_obs=True)
    o, _ = env.reset(seed=13)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 0)[None].repeat(4, 1)

    cfg = parse(SMALL + ["deck_mode=xattn_13", "deck_rank_fast=1", "rule_mode=xattn", "boss_mode=compact_xattn",
                         "ctx_xattn=1", "ctx_xattn_layers=0"])
    mc = models.model_config(cfg)
    assert mc["deck_rank_fast"] is True
    m = models._make(mc, GROUPS)
    assert m.deck_xattn_only is True and m.deck_rank_fast is True and m.n_deck_rank == 13 * 24

    with torch.no_grad():
        for xa in m.ctx_xattn.values():
            xa.out_proj.weight.normal_(0, 0.05)

    m.train()
    L = int(m.row_lens(x).max())
    out = m._rows(x, True, L)
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
    (out[0].sum() + out[1].sum() + out[6].sum()).backward()
    assert m.deck_rank_enc.mlp[0].weight.grad is not None and m.deck_rank_enc.mlp[0].weight.grad.abs().sum() > 0

    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "fast_dr.pt")
    m2, mc2 = models.load(tmp_path / "fast_dr.pt", GROUPS)
    assert mc2["deck_rank_fast"] is True
    with torch.no_grad():
        a, b = m.eval()(x, extra=True), m2.eval()(x, extra=True)
    for i in (0, 1, 2, 3, 5, 6):
        assert torch.equal(a[i], b[i])

    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    torch._dynamo.reset()
    eager = m._rows(x, True, L)
    comp = torch.compile(m._rows, backend=backend, fullgraph=True)(x, True, L)
    for a, b in zip(eager, comp):
        if isinstance(a, torch.Tensor):
            assert torch.allclose(a, b, atol=1e-4)


def test_audit_regressions():
    """Regression tests for audit findings: rule_mode without deck_emb, tgt_start_frac annealing,
    collector _make_pins with deck_rank_obs-only, and deck_xattn_only with ctx_xattn=0."""
    from antezero_agent.algorithms.collector import _make_pins
    from antezero_agent.env import BalatroVecEnv

    # 1. Policy with rule_mode=xattn and deck_emb=False (all_stakes=0) must build deck_emb and forward cleanly
    env = BalatroEnv(deck="b_blue", stake=8, rule_obs=True)
    o, _ = env.reset(seed=7)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 0)[None]
    m = Policy(GROUPS, d=32, layers=2, heads=2, deck_emb=False, rule_mode="xattn")
    assert m.deck_emb is not None
    out = m(x)
    assert torch.isfinite(out[0]).all()

    # 2. tgt_start_frac_at anneals via start_frac_end when tgt_start_frac_end=-1, or its own override
    cfg_inh = parse(SMALL + ["value_bins=21", "anneal=1", "anneal_end=100", "start_frac=0.2", "start_frac_end=0.0",
                             "start_frac_anneal_updates=1000", "tgt_start_pool=pools/doc_human_gold_v1",
                             "tgt_start_frac=0.2"])
    assert cfg_inh.tgt_start_frac_at(0) == pytest.approx(0.2)
    assert cfg_inh.tgt_start_frac_at(500) == pytest.approx(0.1)
    assert cfg_inh.tgt_start_frac_at(1000) == pytest.approx(0.0)
    cfg_ovr = parse(SMALL + ["value_bins=21", "anneal=1", "anneal_end=100", "start_frac=0.2", "start_frac_end=0.0",
                             "start_frac_anneal_updates=1000", "tgt_start_pool=pools/doc_human_gold_v1",
                             "tgt_start_frac=0.2", "tgt_start_frac_end=0.1"])
    assert cfg_ovr.tgt_start_frac_at(1000) == pytest.approx(0.1)

    # 3. _make_pins binds _selx when ONLY deck_rank_obs=True (strip pin_memory on CPU-only hosts)
    ve = BalatroVecEnv(2, threads=1, deck_rank_obs=True)
    orig_zeros = torch.zeros
    if not torch.cuda.is_available():
        torch.zeros = lambda *a, **kw: orig_zeros(*a, **{k: v for k, v in kw.items() if k != "pin_memory"})
    try:
        pins = _make_pins(ve)
    finally:
        torch.zeros = orig_zeros
    assert ve._selx is pins[6] and ve._sel.shape[1] != ve._selx.shape[1]

    # 4. deck_mode=xattn_13 with ctx_xattn=0 + rule_mode=self runs cleanly without q_rank corruption
    env2 = BalatroEnv(deck="b_blue", stake=8, rule_obs=True, deck_rank_obs=True)
    o2, _ = env2.reset(seed=9)
    x2 = torch.cat([torch.from_numpy(env2.obs_buffer), torch.from_numpy(o2["selection"])], 0)[None]
    m2 = Policy(GROUPS, d=32, layers=2, heads=2, deck_mode="xattn_13", deck_rank_fast=True,
                rule_mode="self", ctx_xattn=False)
    assert torch.isfinite(m2(x2)[0]).all()
