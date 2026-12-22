"""Tests for the draw-pile rank tokens (config deck_mode; models/layers.py DeckRankEncoder / DeckCrossAttention,
models/policy.py)."""
import csv

import pytest
import torch

from antezero_agent import models
from antezero_agent import speed as SP
from antezero_agent.config import parse
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models.layers import DeckCrossAttention, DeckRankEncoder, draw_rank_relations
from antezero_agent.models.policy import Policy
from antezero_agent.train import main

from deck_rank_fixtures import (C_BASE, G, GOLDEN, GOLDEN_CONFIGS, GOLDEN_TORCH, GROUPS, M, RECIPE, SMALL, build,
                                deck_states, snapshot)
from test_joker_model import TINY

CPU = torch.device("cpu")
MODES = ("xattn_13", "xattn_13_mix", "self_13")
RED, PLAIN = 2, 0   # (seal sim ids: s_red, s_none)


def _env_obs(n=8, steps=25):
    """Real observations after random legal play (hand cards on the table), with masks and selection specs."""
    env = BalatroVecEnv(n, threads=1)
    o, info = env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        m = torch.from_numpy(info["action_mask"]).bool()
        a = torch.multinomial(m.float(), 1, generator=g).squeeze(1).numpy()
        o, *_, info = env.step(a)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    return x, info


def _inputs():
    """deck_states (edited draw piles) + real mid-game observations (hand cards)."""
    x, _ = _env_obs(6, 25)
    ds = deck_states(6)   # (no selection features: zeros)
    return torch.cat([torch.cat([ds, ds.new_zeros(6, x.shape[1] - ds.shape[1])], 1), x], 0)


def _perturb(m, seed=1, scale=0.05):
    """Every parameter + noise (as a trained checkpoint: zero-init outputs would hide wiring mistakes)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


def _deck(rows):
    """One observation whose draw pile is exactly `rows` [(center, rank, suit, edition, seal)] (chips: the rank's)."""
    x = deck_states(1)
    o, r, c = G["deck"]
    d = torch.zeros(r, c)
    for i, (cid, rank, suit, ed, seal) in enumerate(rows):
        d[i, 0], d[i, 1], d[i, 2], d[i, 3], d[i, 4], d[i, 5] = 1, cid, rank, suit, ed, seal
        d[i, 16], d[i, 29] = min(rank, 10) if rank < 14 else 11, float(cid != M["m_stone"])
    x[:, o:o + r * c] = d.reshape(1, -1)
    return x


# ---------------------------------------------------------------------------------------------------------- default
@pytest.mark.parametrize("name", list(GOLDEN_CONFIGS))
def test_default_is_bit_identical_to_the_code_before_deck_mode(name):
    """The golden snapshot was written by deck_rank_fixtures.py with the code before deck_mode existed: the same
    state-dict keys / shapes / values, the same RNG draws during construction, bit-equal outputs and gradients."""
    if torch.__version__ != GOLDEN_TORCH:
        pytest.skip(f"golden written with torch {GOLDEN_TORCH} (this is {torch.__version__})")
    gold = torch.load(GOLDEN, weights_only=False)[name]
    s = snapshot(GOLDEN_CONFIGS[name])
    assert s["sd"].keys() == gold["sd"].keys()
    assert s["sd"] == gold["sd"]
    assert torch.equal(s["after"], gold["after"])
    for a, b in zip(s["out"], gold["out"]):
        assert torch.equal(a, b)
    assert s["grads"] == gold["grads"]
    assert torch.equal(s["row_lens"], gold["row_lens"]) and s["n_slots"] == gold["n_slots"]


def test_default_explicit_and_model_config():
    torch.manual_seed(0)
    a = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True)
    torch.manual_seed(0)
    b = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, deck_mode="default", deck_xattn_layers="0")
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert a.deck_rank_enc is None and a.deck_rank_xattn is None
    assert "deck_mode" not in models.model_config(parse(SMALL))
    assert models.model_config(parse(SMALL + ["deck_mode=xattn_13"]))["deck_mode"] == "xattn_13"
    assert "deck_xattn_layers" not in models.model_config(parse(SMALL + ["deck_mode=xattn_13"]))
    assert models.model_config(parse(SMALL + ["deck_mode=xattn_13", "deck_xattn_layers=1"]))["deck_xattn_layers"] == "1"


def test_config_validation():
    for bad in (["deck_mode=xattn"], ["deck_mode=xattn_13", "critic_stream=1"],
                ["deck_mode=xattn_13_mix", "critic_expert=1"], ["deck_mode=xattn_13", "deck_xattn_layers=,"]):
        with pytest.raises(SystemExit):
            parse(SMALL + bad)
    parse(SMALL + ["deck_mode=self_13", "critic_stream=1"])   # (self_13 is only sequence slots: any encoder)


# --------------------------------------------------------------------------------------------- zero-init identity
@pytest.mark.parametrize("mode", ["xattn_13", "xattn_13_mix"])
@pytest.mark.parametrize("base", [SMALL + RECIPE, SMALL + ["pair_bias=1", "deck_seal_tokens=1"], SMALL,
                                  SMALL + ["target_token=1", "joker_experts=lora", "val_res=1"]])
def test_xattn_warm_start_is_exact_identity(mode, base):
    """A trained default checkpoint loaded into xattn_13 / xattn_13_mix (the deck_rank_* parameters at their init)
    gives exactly the default model's outputs, in eval and train mode, with length bucketing too."""
    torch.set_num_threads(1)
    x = _inputs()
    m0, _ = build(base)
    _perturb(m0)
    m1, _ = build(base + [f"deck_mode={mode}"])
    net = models.Net(m1, None, None)
    missing = net.load_weights(m0.state_dict())
    assert missing and all(k.startswith("deck_rank_") for k in missing)
    for train in (False, True):
        m0.train(train), m1.train(train)
        for lb in (1, 3):
            m0.len_buckets = m1.len_buckets = lb
            with torch.no_grad():
                a, b = m0(x, extra=True), m1(x, extra=True)
            for i in (0, 1, 2, 3, 5, 6):
                assert torch.equal(a[i], b[i]), (train, lb, i)
    assert torch.equal(m0.row_lens(x), m1.row_lens(x)) and m0.n_slots() == m1.n_slots()


def test_self_13_warm_starts_and_changes_only_the_draw_pile_slots():
    x = _inputs()
    m0, _ = build(SMALL + RECIPE)
    m1, _ = build(SMALL + RECIPE + ["deck_mode=self_13"])
    missing = models.Net(m1, None, None).load_weights(_perturb(m0).state_dict())
    assert missing and all(k.startswith("deck_rank_") for k in missing)
    assert m1.n_slots() == m0.n_slots() - 4 + 13
    lens0 = m0.row_lens(x)
    pres = G["deck"]
    fd = x[:, pres[0]:pres[0] + pres[1] * pres[2]].reshape(-1, pres[1], pres[2])
    n_seal = sum(((fd[..., 0] > 0) & (fd[..., 5].long() == s)).any(1).long() for s in range(1, 5))
    assert torch.equal(m1.row_lens(x), lens0 - n_seal + 13)
    m1.eval()
    out = m1(x, extra=True)
    assert all(torch.isfinite(t).all() for t in out[:4])


# ------------------------------------------------------------------------------------- shapes, masks, Stone, bias
def test_rank_encoder_counts_empty_ranks_and_stone_cards():
    torch.manual_seed(0)
    m = Policy(GROUPS, d=32, layers=2, heads=2, deck_mode="xattn_13")
    enc = m.deck_rank_enc
    x = deck_states(6)
    o, r, c = G["deck"]
    fd = x[:, o:o + r * c].reshape(6, r, c)
    present, ranked, ri = DeckRankEncoder.ranked(fd)
    # row 2: the 8s removed (48 cards), 2 of the rest made Stone cards (they keep a rank id; has_rank 0): 46 ranked
    assert int(present[2].sum()) == 48 and int(ranked[2].sum()) == 46
    cnt = torch.zeros(6, 13).scatter_add_(1, ri, ranked.float())
    assert cnt[2, 8 - 2] == 0 and cnt[0].tolist() == [4.0] * 13
    assert cnt[3, 13 - 2] == 100 and cnt[3].sum() == 100 and cnt[5].sum() == 0
    with torch.no_grad():
        dr = m.deck_ranks(fd)
    assert dr.shape == (6, 13, 32) and torch.isfinite(dr).all()
    # the empty rank is a token like any other (its is_empty scalar on), and an empty pile still gives 13 tokens
    assert dr[2, 6].abs().sum() > 0 and dr[5].abs().sum(-1).min() > 0
    # a Stone card's rank id / suit / chips do not reach any rank token (only deck_len, here unchanged)
    fd2 = fd.clone()
    fd2[2, 0, 2], fd2[2, 0, 3], fd2[2, 0, 16] = 9, 3, 77
    with torch.no_grad():
        assert torch.equal(m.deck_ranks(fd2)[2], dr[2])
    # but removing a Stone card changes deck_len, so every rank's probability features
    fd3 = fd.clone()
    fd3[2, 0] = 0
    with torch.no_grad():
        assert not torch.allclose(m.deck_ranks(fd3)[2], dr[2])
    assert enc.SCAL == 7


def test_draw_rank_relations():
    q = torch.tensor([[0, 1, 2, 14, 8]])
    rels, nc = draw_rank_relations(q)
    assert rels.shape == (1, 5, 13, 3) and nc.tolist() == [[1, 1, 0, 0, 0]]
    assert rels[0, :2].sum() == 0   # (rankless queries: no relation, the noncard bias instead)
    nz = lambda l, k: rels[0, l, :, k].nonzero().flatten().tolist()   # noqa: E731  (draw-rank indices: rank - 2)
    assert nz(2, 0) == [0] and nz(2, 1) == [1, 12] and nz(2, 2) == [2]   # 2: same 2; 3 and A (A-2); 4 (not K)
    assert nz(3, 0) == [12] and nz(3, 1) == [0, 11] and nz(3, 2) == [1, 10]   # A: 2 (A-2) and K; 3 (A-3) and Q
    assert nz(4, 0) == [6] and nz(4, 1) == [5, 7] and nz(4, 2) == [4, 8]


def test_cross_attention_maths_and_no_mask():
    """DeckCrossAttention equals the plain formula, attends to every rank (empty ones too), and is exactly 0 at init."""
    torch.manual_seed(0)
    d, h, B, L = 32, 4, 3, 7
    xa = _perturb(DeckCrossAttention(d, h), scale=0.3)
    x, dr = torch.randn(B, L, d), torch.randn(B, 13, d)
    q_rank = torch.randint(0, 15, (B, L))
    rels, nc = draw_rank_relations(q_rank)
    out = xa(x, dr, rels, nc)
    q = xa.norm_q(x).view(B, L, h, -1).transpose(1, 2)
    k, v = xa.kv_proj(dr).view(B, 13, 2, h, -1).permute(2, 0, 3, 1, 4)
    bias = (torch.einsum("blrk,kh->bhlr", rels, xa.rel_b.view(3, h))
            + nc[:, None, :, None] * xa.nc_b.view(h, 13)[None, :, None, :])
    a = (q @ k.transpose(-1, -2) / (d // h) ** 0.5 + bias).softmax(-1)
    ref = xa.out_proj((a @ v).transpose(1, 2).reshape(B, L, d))
    assert torch.allclose(out, ref, atol=1e-5)
    assert (a > 0).all()   # (no rank is masked: count 0 ranks stay visible)
    # zero-init: exactly 0 out, whatever the inputs
    assert torch.equal(DeckCrossAttention(d, h)(x, dr, rels, nc), torch.zeros(B, L, d))


def test_self_13_slots_carry_ranks_into_pair_bias():
    torch.manual_seed(0)
    m = Policy(GROUPS, d=32, layers=1, heads=2, deck_mode="self_13", pair_bias=True, deck_seal_tokens=True).eval()
    seen = {}
    orig = m.pair_bias_mod.forward

    def spy(t_gi, t_rank, *a):
        seen["t_rank"], seen["t_gi"] = t_rank, t_gi
        return orig(t_gi, t_rank, *a)
    m.pair_bias_mod.forward = spy
    x = deck_states(6)
    with torch.no_grad():
        m(x)
    tr = seen["t_rank"]
    # the 13 draw-rank slots are the last 13 real tokens of each row (no target / extra readouts): ranks 2..14
    lens = m.row_lens(x)
    for b in range(6):
        assert tr[b, lens[b] - 13:lens[b]].tolist() == list(range(2, 15))
        assert (seen["t_gi"][b, lens[b] - 13:lens[b]] == 9).all()


# ----------------------------------------------------------------------------- conjunctions and stress decks
def test_conjunction_sensitivity():
    """1 Red-Seal Steel K + 1 plain Glass K vs 1 Red-Seal Glass K + 1 plain Steel K: the same marginal histogram
    (the deck token cannot tell them apart), different rank tokens."""
    K, S = 13, 1
    a = _deck([(M["m_steel"], K, S, 0, RED), (M["m_glass"], K, S, 0, PLAIN)])
    b = _deck([(M["m_glass"], K, S, 0, RED), (M["m_steel"], K, S, 0, PLAIN)])
    torch.manual_seed(0)
    m = Policy(GROUPS, d=32, layers=2, heads=2, deck_mode="xattn_13").eval()
    fa, fb = m.part(a, "deck"), m.part(b, "deck")
    assert torch.equal(m.deck_counts(fa), m.deck_counts(fb))
    with torch.no_grad():
        da, db = m.deck_ranks(fa), m.deck_ranks(fb)
    assert (da[0, K - 2] - db[0, K - 2]).abs().max() > 1e-3
    assert torch.equal(da[0, :K - 2], db[0, :K - 2]) and torch.equal(da[0, K - 1:], db[0, K - 1:])
    # three-way: Red Steel K + Lucky K (Hearts) + Purple Glass K (Diamonds) vs the seals swapped
    c = _deck([(M["m_steel"], K, 1, 0, RED), (M["m_lucky"], K, 2, 0, PLAIN), (M["m_glass"], K, 4, 0, 4)])
    e = _deck([(M["m_steel"], K, 1, 0, 4), (M["m_lucky"], K, 2, 0, PLAIN), (M["m_glass"], K, 4, 0, RED)])
    assert torch.equal(m.deck_counts(m.part(c, "deck")), m.deck_counts(m.part(e, "deck")))
    with torch.no_grad():
        assert (m.deck_ranks(m.part(c, "deck"))[0, K - 2] - m.deck_ranks(m.part(e, "deck"))[0, K - 2]).abs().max() > 1e-3


@pytest.mark.parametrize("mode", MODES)
def test_stress_decks_bounded(mode):
    """100 Red-Seal Steel Kings and 75 random sealed cards: the same shapes as a fresh deck, finite, bounded pools."""
    torch.manual_seed(0)
    m = _perturb(Policy(GROUPS, d=32, layers=2, heads=2, deck_mode=mode, deck_seal_tokens=True)).eval()
    x = deck_states(6)
    fd = m.part(x, "deck")
    present, ranked, ri = DeckRankEncoder.ranked(fd)
    with torch.no_grad():
        ids = fd[..., 1:6].long()
        attr = m.center(ids[..., 0].clamp(0, 300)) + m.suit(ids[..., 2]) + m.edition(ids[..., 3]) + m.seal(ids[..., 4])
        num = torch.stack([torch.sign(fd[..., 16]) * torch.log1p(fd[..., 16].abs()), fd[..., 6]], -1)
        e = m.deck_rank_enc.mlp(attr + m.deck_rank_enc.card_num(num)) * ranked[..., None]
        n = present.float().sum(1).clamp(min=1)
        pool = torch.zeros(6, 13, 32).scatter_add_(1, ri[..., None].expand(-1, -1, 32), e) * (13 / n)[:, None, None]
        bound = 13 * e.norm(dim=-1).amax(1)
        assert (pool.norm(dim=-1).amax(1) <= bound + 1e-5).all()
        # the encoder's factorised computation (mlp[0] on the tables, mlp[2] after pooling) is this formula
        tables = (m.center.weight, m.suit.weight, m.edition.weight, m.seal.weight)
        p, cnt, sc, nn_ = m.deck_rank_enc.pooled(fd, tables)
        assert torch.allclose(p, pool, atol=1e-5) and torch.equal(nn_[:, 0], n)
        assert torch.equal(sc.sum(-1), cnt)   # (every ranked card here has a suit 1..4)
        dr = m.deck_ranks(fd)
        out = m(x, extra=True)
    assert dr.shape == (6, 13, 32) and torch.isfinite(dr).all() and dr.abs().max() < 50
    assert all(torch.isfinite(t).all() for t in out[:4])
    if mode == "self_13":
        assert (m.row_lens(x) == m.row_lens(x)[0]).all()   # (the draw pile never changes the sequence length)


# ------------------------------------------------------------------------ gradients, act, roundtrip, compile
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bf16", [False, True])
def test_backward_finite_grads_on_every_param(mode, bf16):
    x = _inputs()
    m, _ = build(SMALL + RECIPE + [f"deck_mode={mode}"])
    _perturb(m).train()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        o = m(x, extra=True)
        loss = o[0].float().sum() + o[1].float().sum() + o[2].float().pow(2).sum() + o[3].float().pow(2).sum()
    loss.backward()
    for n, p in m.named_parameters():
        if n.startswith("deck_rank_"):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n
        elif p.grad is not None:
            assert torch.isfinite(p.grad).all(), n


@pytest.mark.parametrize("mode", MODES)
def test_act_and_evaluate_actions(mode):
    x, info = _env_obs(8, 10)   # (an env without joker filters: the recipe without them)
    m, _ = build(SMALL + [a for a in RECIPE if a != "joker_filters=1"] + [f"deck_mode={mode}"])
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
    cfg = parse(SMALL + ["deck_seal_tokens=1", f"deck_mode={mode}", "deck_xattn_layers=-1"])
    mc = models.model_config(cfg)
    m = _perturb(models._make(mc, GROUPS)).eval()
    if mode != "self_13":
        assert list(m.deck_rank_xattn.keys()) == ["1"]
    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "model.pt")
    m2, mc2 = models.load(tmp_path / "model.pt", GROUPS)
    assert mc2["deck_mode"] == mode
    x = _inputs()
    with torch.no_grad():
        a, b = m(x, extra=True), m2.eval()(x, extra=True)
    for i in (0, 1, 2, 3, 5, 6):
        assert torch.equal(a[i], b[i])


@pytest.mark.parametrize("mode", MODES)
def test_torch_compile_fullgraph(mode):
    x = _inputs()
    m, _ = build(SMALL + RECIPE + [f"deck_mode={mode}"])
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
    assert m.deck_rank_enc.mlp[0].weight.grad is not None


@pytest.mark.parametrize("mode", MODES)
def test_ppo_smoke(tmp_path, mode):
    """Two PPO updates (Muon + Adam) with the mode on, then a resume to a third."""
    args = [f"out_dir={tmp_path}", "name=995", *TINY, "start_frac=0", "value_bins=21", "deck_seal_tokens=1",
            f"deck_mode={mode}"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "995"
    assert [r["update"] for r in csv.DictReader(open(run / "log.csv"))] == ["1", "2"]
    ck = torch.load(run / "ckpt.pt", weights_only=True)
    assert ck["config"]["deck_mode"] == mode and any(k.startswith("deck_rank_enc.") for k in ck["model"])
    main([*args, f"total_steps={3 * 8 * 16}"])
    assert [r["update"] for r in csv.DictReader(open(run / "log.csv"))] == ["1", "2", "3"]


def test_c_base_is_the_plain_center():
    assert C_BASE == Policy.__init__.__globals__["C_BASE"]
