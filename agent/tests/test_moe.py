"""Tests for joker_experts=moe (models/layers.py TokenMoE, models/policy.py, algorithms/ppo.py)."""
import csv
import math

import pytest
import torch

from antezero_agent import models
from antezero_agent import speed as SP
from antezero_agent.algorithms.optim import muon_params
from antezero_agent.config import parse
from antezero_agent.models.layers import FastEncoderLayer, TokenMoE
from antezero_agent.models.policy import J_FIRST, Policy
from antezero_agent.train import main

from test_joker_model import TINY, _sample_obs

MOE = dict(joker_experts="moe", moe_experts=8, moe_top_k=2, moe_d_ff=16)


def _obs_with_jokers(n=6):
    groups, x = _sample_obs(n)
    j_off = dict((g, o) for g, o, _, _ in groups)["jokers"]
    cf = dict((g, c) for g, _, _, c in groups)["jokers"]
    for r in range(n):   # rows hold different jokers (0..2 of them)
        for s in range(r % 3):
            x[r, j_off + s * cf] = 1.0
            x[r, j_off + s * cf + 1] = float(J_FIRST + 3 * r + s)
    return groups, x


def _pair(groups, **kw):
    torch.manual_seed(0)
    base = Policy(groups, d=32, layers=2, heads=2)
    torch.manual_seed(0)
    moe = Policy(groups, d=32, layers=2, heads=2, **{**MOE, **kw})
    return base, moe


def _ref(moe, enc_l, z, keep, layer):
    """Naive per-token reference of TokenMoE.apply_mlp without capacity: shared + sum of gated top-k experts."""
    probs, idx, g = moe.gates(z, layer, (keep, None, None))
    out = enc_l.linear2(torch.relu(enc_l.linear1(z))).reshape(-1, z.shape[-1]).clone()
    zf = z.reshape(-1, z.shape[-1])
    for t in range(zf.shape[0]):
        if keep.reshape(-1)[t]:
            for j in range(moe.k):
                e = int(idx[t, j])
                out[t] += g[t, j] * (torch.relu(zf[t] @ moe.W1[layer, e]) @ moe.W2[layer, e])
    return out.view_as(z), probs, idx, g


def test_defaults_off_and_model_config():
    cfg = parse([])
    assert cfg.joker_experts == "none"
    assert (cfg.moe_experts, cfg.moe_top_k, cfg.moe_d_ff, cfg.moe_capacity_factor) == (16, 2, 64, 2.0)
    assert (cfg.moe_router, cfg.moe_balance, cfg.moe_bias_rate, cfg.moe_aux_coef) == ("plain", "bias", 1e-3, 1e-2)
    assert not any(k.startswith("moe_") for k in models.model_config(cfg))
    assert not any(k.startswith("moe_") for k in models.model_config(parse(["target_token=1"])))
    mc = models.model_config(parse(["joker_experts=moe", "moe_router=joker", "moe_experts=4"]))
    assert mc["moe_router"] == "joker" and mc["moe_experts"] == 4 and set(models.MOE_KEYS) <= set(mc)
    assert cfg.moe_impl == "routed" and models.model_config(parse(["joker_experts=moe"]))["moe_impl"] == "routed"
    for bad in (["moe_top_k=0"], ["moe_top_k=17"], ["moe_router=x"], ["moe_balance=x"], ["moe_capacity_factor=-1"],
                ["moe_impl=x"]):
        with pytest.raises(SystemExit):
            parse(["joker_experts=moe", *bad]).check()


@pytest.mark.parametrize("router", ["plain", "joker"])
def test_moe_at_init_equals_plain_model(router):
    groups, x = _obs_with_jokers()
    base, moe = _pair(groups, moe_router=router)
    for k, v in base.state_dict().items():   # (the MoE is created last: the same draws for everything else)
        assert torch.equal(v, moe.state_dict()[k])
    assert moe.jexp.W2.abs().max() == 0
    for mode in (False, True):
        base.train(mode), moe.train(mode)
        with torch.no_grad():
            lb, vb = base(x)
            lm, vm = moe(x)
        assert torch.equal(lb, lm) and torch.equal(vb, vm)


@pytest.mark.parametrize("impl", ["dense", "routed"])
@pytest.mark.parametrize("E", [4, 16, 64])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_shapes_gates_and_reference(E, k, impl):
    torch.manual_seed(E * 10 + k)
    d, Bn, L = 16, 3, 7
    moe = TokenMoE(d, 2, [0, 1], n_experts=E, top_k=k, d_ff=8, capacity_factor=0, impl=impl)
    with torch.no_grad():
        moe.W2.normal_(0, 0.1)
    enc_l = FastEncoderLayer(d, 2)
    z = torch.randn(Bn, L, d)
    keep = torch.ones(Bn, L, dtype=torch.bool)
    keep[1, 5:] = False
    keep[2, 3:] = False
    out = moe.apply_mlp(enc_l, z, 1, (keep, None, None))
    assert out.shape == (Bn, L, d)
    ref, probs, idx, g = _ref(moe, enc_l, z, keep, 1)
    assert torch.allclose(out, ref, atol=1e-5)
    assert idx.shape == g.shape == (Bn * L, k) and probs.shape == (Bn * L, E)
    assert (g > 0).all() and (g <= 1).all()
    if k > 1:
        assert torch.allclose(g.sum(-1), torch.ones(Bn * L))
    else:
        assert torch.allclose(g[:, 0], probs.max(-1).values)
    if k < E:
        assert len({tuple(r) for r in idx.sort(-1).values.tolist()}) > 1   # (routes differ by token)
    # padding tokens get the shared MLP only
    shared = enc_l.linear2(torch.relu(enc_l.linear1(z)))
    assert torch.equal(out[~keep], shared[~keep])


@pytest.mark.parametrize("impl", ["dense", "routed"])
def test_capacity_drops_from_that_expert_only(impl):
    torch.manual_seed(1)
    d, E, k, Bn, L = 16, 4, 2, 2, 20
    moe = TokenMoE(d, 1, [0], n_experts=E, top_k=k, d_ff=8, capacity_factor=1.0, impl=impl)
    with torch.no_grad():
        moe.W2.normal_(0, 0.1)
        moe.Wr.zero_()
        moe.Wr[0, 0, 0] = 5.0   # every token (z[..., 0] = 1) prefers expert 0
    enc_l = FastEncoderLayer(d, 2)
    z = torch.randn(Bn, L, d) * 0.1
    z[..., 0] = 1.0
    keep = torch.ones(Bn, L, dtype=torch.bool)
    keep[1, 15:] = False
    n_real = int(keep.sum())
    cap = math.ceil(1.0 * k * n_real / E)
    probs, idx, g = moe.gates(z, 0, (keep, None, None))
    assert (idx[:, 0] == 0).all()
    row_tok, row_ok, row_asg, tile_e, tile_ok, cnt_all, cnt, dest = moe.route(idx, keep.reshape(-1), keep.sum())
    assert int((dest < row_ok.shape[0]).sum()) == int(cnt.sum())
    assert int(cnt_all[0]) == n_real and int(cnt[0]) == cap and int(cnt_all.sum()) == n_real * k
    assert int(row_ok.sum()) == int(cnt.sum())
    # reference: each expert keeps its first `cap` real tokens in token order; a dropped selection loses only that
    # expert's output (the token keeps the shared MLP and its other expert)
    moe.train()
    out = moe.apply_mlp(enc_l, z, 0, (keep, None, None))
    ref = enc_l.linear2(torch.relu(enc_l.linear1(z))).reshape(-1, d).clone()
    zf, seen = z.reshape(-1, d), [0] * E
    for t in range(Bn * L):
        if not keep.reshape(-1)[t]:
            continue
        for j in range(k):
            e = int(idx[t, j])
            seen[e] += 1
            if seen[e] <= cap:
                ref[t] += g[t, j] * (torch.relu(zf[t] @ moe.W1[0, e]) @ moe.W2[0, e])
    assert torch.allclose(out.reshape(-1, d), ref, atol=1e-5)
    n_drop = sum(max(0, s - cap) for s in seen)
    assert n_drop >= n_real - cap
    assert int(moe.acc[0, E]) == n_drop and int(moe.acc[0, E + 1]) == n_real
    moe.after_step()
    st = moe.norms()
    assert st["moe_drop_l0"] == pytest.approx(n_drop / (n_real * k))
    assert st["moe_load_max_l0"] == pytest.approx(0.5)


def _impl_pair(dev, cf, router="plain", E=16, k=2, d=32, seed=5):
    torch.manual_seed(seed)
    a = TokenMoE(d, 2, [0, 1], n_experts=E, top_k=k, d_ff=16, capacity_factor=cf, router=router, impl="dense")
    with torch.no_grad():
        a.W2.normal_(0, 0.1)
        a.bias.normal_(0, 0.3)
        if router == "joker":
            a.Wj.normal_(0, 0.1), a.Wc.normal_(0, 0.1)
    b = TokenMoE(d, 2, [0, 1], n_experts=E, top_k=k, d_ff=16, capacity_factor=cf, router=router, impl="routed")
    b.load_state_dict(a.state_dict())
    return a.to(dev), b.to(dev)


DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture
def no_tf32():
    """fp32 references in full precision (train.main, run by other tests, turns TF32 matmuls on)."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = old


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("cf", [0.0, 0.6, 2.0])
@pytest.mark.parametrize("router", ["plain", "joker"])
def test_dense_equals_routed(dev, cf, router, no_tf32):
    """moe_impl dense and routed: the same outputs, gradients, loads, drops and stats (cf 0.6: many drops), in
    fp32 and (CUDA) under bf16 autocast."""
    d, Bn, L = 32, 37, 23
    for amp in ([False, True] if dev == "cuda" else [False]):
        a, b = _impl_pair(dev, cf, router, d=d)
        enc_l = FastEncoderLayer(d, 2).to(dev)
        torch.manual_seed(7)
        z = torch.randn(Bn, L, d, device=dev)
        keep = torch.rand(Bn, L, device=dev) < 0.7
        keep[:, 0] = True
        ctx = (keep, torch.randn(Bn, L, d, device=dev), torch.randn(Bn, d, device=dev))
        outs = []
        for m in (a, b):
            m.train()
            zz = z.clone().requires_grad_(True)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                o = m.apply_mlp(enc_l, zz, 1, ctx)
            (o.float() * torch.linspace(-1, 1, d, device=dev)).sum().backward()
            outs.append((o.float(), zz.grad, m.W1.grad, m.W2.grad, m.Wr.grad, m.acc.clone()))
        tol = dict(atol=3e-2, rtol=3e-2) if amp else dict(atol=1e-5, rtol=1e-4)
        for x, y in zip(outs[0][:5], outs[1][:5]):
            assert torch.allclose(x, y, **tol), (amp, (x - y).abs().max())
        assert torch.equal(outs[0][5], outs[1][5])   # loads, drops, real tokens, top-1 gate sums
        if cf == 0.6:
            assert outs[0][5][1, 16] > 0   # (some selections were dropped)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
def test_topk_idx_matches_topk(k):
    from antezero_agent.models.layers import _topk_idx
    torch.manual_seed(k)
    s = torch.randn(500, 16)
    assert torch.equal(_topk_idx(s, k), s.topk(k, -1).indices)


def test_bias_balancer_converges_to_uniform():
    torch.manual_seed(2)
    d, E, k = 16, 8, 2
    moe = TokenMoE(d, 1, [0], n_experts=E, top_k=k, d_ff=8, capacity_factor=0, balance="bias", bias_rate=0.01)
    moe.train()
    with torch.no_grad():
        moe.Wr[0, 0] += 0.8   # skewed: tokens with a positive mean coordinate favour expert 0 and 1
        moe.Wr[0, 1] += 0.5
    enc_l = FastEncoderLayer(d, 2)
    keep = torch.ones(8, 16, dtype=torch.bool)

    def max_share(steps):
        moe.norms()
        for _ in range(steps):
            with torch.no_grad():
                moe.apply_mlp(enc_l, torch.randn(8, 16, d) + 0.5, 0, (keep, None, None))
            moe.after_step()
        return moe.norms()

    first = max_share(1)
    assert first["moe_load_max_l0"] > 0.3   # (uniform: 1 / 8)
    max_share(400)
    last = max_share(50)
    assert last["moe_load_max_l0"] < 0.17 and last["moe_load_min_l0"] > 0.08
    assert last["moe_load_ent_l0"] > 0.98 * math.log(E)
    assert last["moe_bias_norm_l0"] > 0
    # the bias moves only the selection, never the gates
    z = torch.randn(4, 16, d)
    p, idx, g = moe.gates(z, 0, (keep[:4], None, None))
    top = p.gather(1, idx)
    assert torch.allclose(g, top / top.sum(-1, keepdim=True))


def test_aux_loss_reaches_router():
    torch.manual_seed(3)
    d, E = 16, 8
    moe = TokenMoE(d, 1, [0], n_experts=E, top_k=2, d_ff=8, balance="aux")
    moe.train()
    enc_l = FastEncoderLayer(d, 2)
    keep = torch.ones(4, 6, dtype=torch.bool)
    z = torch.randn(4, 6, d)
    moe.aux_w.fill_(0.0)
    (moe.apply_mlp(enc_l, z, 0, (keep, None, None)).sum() * 0).backward()
    assert moe.Wr.grad.abs().max() == 0   # (W2 = 0: no task gradient; aux weight 0)
    moe.zero_grad()
    moe.aux_w.fill_(0.1)
    (moe.apply_mlp(enc_l, z, 0, (keep, None, None)).sum() * 0).backward()
    assert moe.Wr.grad.abs().max() > 0
    moe.after_step()
    assert moe.norms()["moe_aux_l0"] >= 1.0 - 1e-6   # (Switch loss >= 1, = 1 when balanced)


def test_joker_router_at_init_equals_plain_router():
    groups, x = _obs_with_jokers()
    torch.manual_seed(0)
    plain = Policy(groups, d=32, layers=2, heads=2, **MOE)
    torch.manual_seed(0)
    jok = Policy(groups, d=32, layers=2, heads=2, **{**MOE, "moe_router": "joker"})
    assert jok.jexp.Wj.abs().max() == 0 and jok.jexp.Wc.abs().max() == 0
    with torch.no_grad():
        plain.jexp.W2.normal_(0, 0.1)
    missing = jok.load_state_dict(plain.state_dict(), strict=False).missing_keys
    assert sorted(missing) == ["jexp.Wc", "jexp.Wj"]
    with torch.no_grad():
        lp, vp = plain(x)
        lj, vj = jok(x)
    assert torch.equal(lp, lj) and torch.equal(vp, vj)
    # the joker terms change the routing once nonzero; only for rows with jokers (ctx) / joker tokens
    L = int(jok.row_lens(x).max())
    with torch.no_grad():
        jok.jexp.Wc.normal_(0, 1.0)
        _, vj2 = jok._rows(x, False, L)
        _, vp2 = plain._rows(x, False, L)
    diff = (vj2 - vp2).abs()   # (the value head: the action heads start at zero)
    assert diff[0] == 0 and diff[3] == 0   # rows 0 and 3 hold no jokers
    assert diff[1] > 0 and diff[2] > 0


def test_torch_compile_moe():
    groups, x = _obs_with_jokers()
    m = Policy(groups, d=32, layers=2, heads=2, **{**MOE, "moe_router": "joker"})
    with torch.no_grad():
        m.jexp.W2.normal_(0, 0.05)
        m.jexp.Wj.normal_(0, 0.1)
        m.jexp.Wc.normal_(0, 0.1)
    m.train()
    L = int(m.row_lens(x).max())
    eager_l, eager_v = m._rows(x, False, L)
    acc_eager = m.jexp.acc.clone()
    m.jexp.acc.zero_()
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    compiled = torch.compile(m._rows, backend=backend, fullgraph=True)
    comp_l, comp_v = compiled(x, False, L)
    assert torch.allclose(eager_l, comp_l, atol=1e-5) and torch.allclose(eager_v, comp_v, atol=1e-5)
    assert torch.allclose(m.jexp.acc, acc_eager)   # (the load statistics accumulate inside the compiled graph)
    (comp_l.sum() + comp_v.sum()).backward()
    for n in ("Wr", "W1", "W2", "Wj", "Wc"):
        g = getattr(m.jexp, n).grad
        assert g is not None and torch.isfinite(g).all() and g.abs().max() > 0, n


def test_optimizer_puts_moe_params_in_adam():
    groups, _ = _sample_obs(2)
    m = Policy(groups, d=32, layers=2, heads=2, **{**MOE, "moe_router": "joker"})
    mp = {id(p) for p in muon_params(m, parse([]))}
    for p in m.jexp.parameters():
        assert id(p) not in mp


def test_checkpoint_roundtrip_with_bias(tmp_path):
    groups, x = _obs_with_jokers()
    cfg = parse(["d_model=32", "layers=2", "heads=2", "joker_experts=moe", "moe_experts=8", "moe_d_ff=16",
                 "moe_router=joker", "joker_expert_layers=1"])
    m = models._make(models.model_config(cfg), groups)
    with torch.no_grad():
        m.jexp.W2.normal_(0, 0.1)
        m.jexp.Wc.normal_(0, 0.1)
        m.jexp.bias.normal_(0, 0.5)
    assert "jexp.bias" in m.state_dict()
    torch.save({"model": m.state_dict(), "config": models.model_config(cfg)}, tmp_path / "model.pt")
    m2, mc = models.load(tmp_path / "model.pt", groups)
    assert mc["moe_router"] == "joker" and m2.jexp.layers == [1] and m2.jexp.E == 8
    assert torch.equal(m2.jexp.bias, m.jexp.bias)
    m.eval(), m2.eval()
    with torch.no_grad():
        assert torch.equal(m(x)[0], m2(x)[0])


def test_ppo_smoke_moe_bias_and_resume(tmp_path):
    args = [f"out_dir={tmp_path}", "name=998", *TINY, "start_frac=0", "joker_experts=moe", "moe_experts=4",
            "moe_d_ff=8", "moe_router=joker", "moe_bias_rate=0.01"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "998"
    rows = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows] == ["1", "2"]
    for col in ("moe_load_ent_l0", "moe_load_max_l1", "moe_load_min_l0", "moe_drop_l0", "moe_gate1_l1",
                "moe_bias_norm_l0", "moe_load_l0_e3", "moe_load_l1_e0", "jexp_b_norm_l1"):
        assert col in rows[0] and rows[-1][col] != "nan", col
    assert float(rows[-1]["moe_bias_norm_l0"]) > 0
    ck = torch.load(run / "ckpt.pt", weights_only=True)
    bias = ck["model"]["jexp.bias"]
    assert bias.abs().max() > 0
    main([*args, f"total_steps={3 * 8 * 16}"])
    rows2 = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows2] == ["1", "2", "3"]


def test_ppo_smoke_moe_aux(tmp_path):
    args = [f"out_dir={tmp_path}", "name=997", *TINY, "start_frac=0", "joker_experts=moe", "moe_experts=4",
            "moe_d_ff=8", "moe_balance=aux", f"total_steps={8 * 16}"]
    main(args)
    rows = list(csv.DictReader(open(tmp_path / "997" / "log.csv")))
    assert float(rows[-1]["moe_aux_l0"]) >= 1.0 - 1e-6 and float(rows[-1]["moe_bias_norm_l0"]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (the Triton indexed-bmm op)")
@pytest.mark.parametrize("G", [1, 7, 8, 9, 203])
def test_indexed_bmm_grads_cuda(G, no_tf32):
    """The Triton indexed bmm (forward, dx, chunked dw) against torch.bmm on gathered weights: tiles grouped by
    expert with runs that cross dw chunk borders, and empty (skipped) tiles."""
    from antezero_agent.models.layers import _indexed_bmm
    torch.manual_seed(G)
    E, T, K, M = 16, 32, 128, 64
    te = torch.sort(torch.randint(0, E, (G,))).values.cuda()
    ok = torch.rand(G) > 0.2
    ok[0] = True
    ok = ok.cuda()
    for dt in (torch.float32, torch.bfloat16):
        x = (torch.randn(G, T, K, device="cuda") * ok[:, None, None]).to(dt).requires_grad_(True)
        w = torch.randn(E, K, M, device="cuda").to(dt).requires_grad_(True)
        y = _indexed_bmm(x, w, te, ok)
        dy = torch.randn_like(y)
        (y.float() * dy.float()).sum().backward()
        x2 = x.detach().float().requires_grad_(True)
        w2 = w.detach().float().requires_grad_(True)
        y2 = torch.bmm(x2, w2.index_select(0, te)) * ok[:, None, None]
        (y2 * dy.float()).sum().backward()
        tol = dict(atol=2e-3, rtol=2e-3) if dt == torch.float32 else dict(atol=0.5, rtol=5e-2)
        assert torch.allclose(y.float(), y2, **tol)
        assert torch.allclose(x.grad.float() * ok[:, None, None], x2.grad * ok[:, None, None], **tol)
        assert torch.allclose(w.grad.float(), w2.grad, **tol)
