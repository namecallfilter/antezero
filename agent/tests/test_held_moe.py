"""Tests for joker_experts=held (models/layers.py HeldMoE, models/policy.py, config.py, algorithms/ppo.py)."""
import csv

import pytest
import torch

from antezero_agent import models
from antezero_agent import speed as SP
from antezero_agent.algorithms.optim import build_optimizer, muon_params
from antezero_agent.config import parse
from antezero_agent.models.layers import FastEncoderLayer, HeldMoE
from antezero_agent.models.policy import J_FIRST, N_JOKER, Policy
from antezero_agent.train import main

from test_joker_model import TINY, _sample_obs

HELD = dict(joker_experts="held", held_d_ff=16)
GATES = ["softmax", "sum", "mean"]
DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture
def no_tf32():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = old


def _offs(groups):
    return {g: (o, c) for g, o, _, c in groups}


def _set_card(x, groups, group, row, slot, center):
    o, c = _offs(groups)[group]
    x[row, o + slot * c] = 1.0
    x[row, o + slot * c + 1] = float(center)


def _obs_with_jokers(n=6):
    """Rows 0..n-1 hold r % 3 jokers (row 0, 3: none); row 4 holds a joker twice."""
    groups, x = _sample_obs(n)
    for r in range(n):
        for s in range(r % 3):
            _set_card(x, groups, "jokers", r, s, J_FIRST + 3 * r + s)
    if n > 4:
        _set_card(x, groups, "jokers", 4, 2, J_FIRST + 3 * 4)   # (a duplicate of slot 0)
    return groups, x


def _pair(groups, **kw):
    torch.manual_seed(0)
    base = Policy(groups, d=32, layers=2, heads=2)
    torch.manual_seed(0)
    held = Policy(groups, d=32, layers=2, heads=2, **{**HELD, **kw})
    return base, held


def _held_sets(jid, ok, H):
    out = []
    for b in range(jid.shape[0]):
        s = []
        for j in range(jid.shape[1]):
            if ok[b, j] and int(jid[b, j]) not in s:
                s.append(int(jid[b, j]))
        out.append(s[:H])
    return out


def _admitted(sets, n_tok, C):
    """Slot-major admission of whole (state, joker) pairs while the running total of real tokens fits in C."""
    adm, tot = [set() for _ in sets], 0
    for h in range(max([len(s) for s in sets] + [0])):
        for b, s in enumerate(sets):
            if h < len(s):
                tot += int(n_tok[b])
                if tot <= C:
                    adm[b].add(s[h])
    return adm


def _ref(moe, enc_l, z, layer, jid, ok, keep, C=None):
    """Naive per-token reference of HeldMoE.apply_mlp, in fp32: shared + sum over the (admitted) held jokers."""
    z = z.float()
    sets = _held_sets(jid, ok, moe.H)
    adm = _admitted(sets, keep.sum(1), C) if C is not None else [set(s) for s in sets]
    out = enc_l.linear2(torch.relu(enc_l.linear1(z))).clone()
    Bn, L, _ = z.shape
    for b in range(Bn):
        S = sets[b]
        if not S:
            continue
        for t in range(L):
            if not keep[b, t]:
                continue
            if moe.gate == "softmax":
                g = torch.stack([z[b, t] @ moe.Wr[layer, j].float() for j in S]).softmax(0)
            elif moe.gate == "sum":
                g = torch.ones(len(S))
            else:
                g = torch.full((len(S),), 1.0 / len(S))
            for i, j in enumerate(S):
                if j in adm[b]:
                    e = torch.relu(z[b, t] @ moe.W1[layer, j].float()) @ moe.W2[layer, j].float()
                    out[b, t] = out[b, t] + g[i] * e
    return out


def _random_case(dev, Bn=9, L=13, J=8, d=32, seed=0, E=N_JOKER):
    g = torch.Generator().manual_seed(seed)
    jid = torch.randint(0, 12, (Bn, J), generator=g)   # (few distinct ids: many duplicates and shared experts)
    jid[0, 3] = -5   # (out of range, not ok)
    ok = (torch.rand(Bn, J, generator=g) < 0.6) & (jid >= 0) & (jid < E)
    ok[1] = False    # a state holding no jokers
    n = torch.randint(1, L + 1, (Bn,), generator=g)
    n[2] = L
    keep = torch.arange(L)[None] < n[:, None]   # (packed: real tokens first)
    z = torch.randn(Bn, L, d, generator=g)
    return jid.to(dev), ok.to(dev), keep.to(dev), z.to(dev)


def _make(gate, d=32, H=6, cap=0.0, dev="cpu", seed=3, recompute=True):
    torch.manual_seed(seed)
    m = HeldMoE(d, 2, [0, 1], N_JOKER, d_ff=16, gate=gate, held_max=H, capacity=cap, recompute=recompute)
    enc_l = FastEncoderLayer(d, 2)
    with torch.no_grad():
        m.W2.normal_(0, 0.1)
        if gate == "softmax":
            m.Wr.normal_(0, 0.3)
    return m.to(dev), enc_l.to(dev)


def test_defaults_off_and_model_config():
    cfg = parse([])
    assert cfg.joker_experts == "none"
    assert (cfg.held_gate, cfg.held_include_shop, cfg.held_d_ff, cfg.held_max, cfg.held_capacity) == (
        "softmax", False, 64, 0, 6.0)
    assert cfg.held_recompute
    assert not any(k.startswith("held_") for k in models.model_config(cfg))
    assert not any(k.startswith("held_") for k in models.model_config(parse(["joker_experts=moe"])))
    mc = models.model_config(parse(["joker_experts=held", "held_gate=sum", "held_include_shop=1"]))
    assert set(models.HELD_KEYS) <= set(mc) and mc["held_gate"] == "sum" and mc["held_include_shop"]
    for bad in (["held_gate=x"], ["held_d_ff=0"], ["held_max=-1"], ["held_capacity=-1"], ["joker_experts=x"]):
        with pytest.raises(SystemExit):
            parse(["joker_experts=held", *bad]).check()
    # the default model has no held-routing modules or parameters, and its outputs are unchanged by the code
    groups, x = _obs_with_jokers()
    torch.manual_seed(0)
    m = models._make(models.model_config(cfg), groups)
    assert m.jexp is None and m.held_moe is None and not any("jexp" in k for k in m.state_dict())


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("shop", [False, True])
def test_held_at_init_equals_plain_model(gate, shop):
    groups, x = _obs_with_jokers()
    _set_card(x, groups, "shop", 1, 0, J_FIRST + 40)
    base, held = _pair(groups, held_gate=gate, held_include_shop=shop)
    for k, v in base.state_dict().items():   # (the experts are created last: the same draws for everything else)
        assert torch.equal(v, held.state_dict()[k])
    assert held.jexp.W2.abs().max() == 0
    if gate == "softmax":
        assert held.jexp.Wr.abs().max() == 0
    for mode in (False, True):
        base.train(mode), held.train(mode)
        with torch.no_grad():
            lb, vb = base(x)
            lh, vh = held(x)
        assert torch.equal(lb, lh) and torch.equal(vb, vh)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("cap", [0.0, 0.5])
@pytest.mark.parametrize("recompute", [True, False])
def test_matches_reference_loop(dev, gate, cap, recompute, no_tf32):
    """apply_mlp against the per-token loop: outputs and gradients (z, W1, W2, Wr), fp32 on CPU / CUDA and (CUDA)
    under bf16 autocast; cap 0.5 drops some (state, joker) pairs."""
    m, enc_l = _make(gate, cap=cap, dev=dev, recompute=recompute)
    jid, ok, keep, z = _random_case(dev)
    Bn, L, d = z.shape
    C = None if cap == 0 else int(Bn * L * int(round(cap * 16)) // 16)
    names = ["W1", "W2"] + (["Wr"] if gate == "softmax" else [])
    w = torch.linspace(-1, 1, d, device=dev)
    for amp in ([False, True] if dev == "cuda" else [False]):
        m.zero_grad()
        m.train()
        zz = z.clone().requires_grad_(True)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            route = m.route(jid, ok, keep)
            out = m.apply_mlp(enc_l, zz, 1, route)
        (out.float() * w).sum().backward()
        got = [out.float(), zz.grad] + [getattr(m, n).grad.clone() for n in names]
        m.zero_grad()
        z2 = z.clone().requires_grad_(True)
        ref = _ref(m, enc_l, z2, 1, jid.cpu(), ok.cpu(), keep.cpu(), C)
        (ref * w).sum().backward()
        exp = [ref, z2.grad] + [getattr(m, n).grad.clone() for n in names]
        for n, a, b in zip(["out", "dz"] + names, got, exp):
            if amp:   # (bf16: the error relative to the norm; the bf16 shared MLP alone is ~2.7% off in dz)
                rel = float((a - b).norm() / b.norm().clamp(min=1e-12))
                assert rel < 5e-2, (n, rel)
            else:
                assert torch.allclose(a, b, atol=2e-5, rtol=1e-4), (n, (a - b).abs().max())
        # padding tokens and states without jokers: the shared MLP only, exactly
        shared = enc_l.linear2(torch.relu(enc_l.linear1(z)))
        if not amp:
            assert torch.equal(out[~keep], shared[~keep])
            assert torch.equal(out[1], shared[1])
    if C is not None:
        st = m.norms()
        assert st["held_routed_frac"] < 1.0
    m.acc.zero_()


def test_capacity_and_stats():
    m, enc_l = _make("softmax", H=6, cap=0.0)
    jid, ok, keep, z = _random_case("cpu")
    sets = _held_sets(jid, ok, 6)
    n_tok = keep.sum(1)
    want = sum(int(n_tok[b]) * len(s) for b, s in enumerate(sets))
    m.train()
    with torch.no_grad():
        m.apply_mlp(enc_l, z, 0, m.route(jid, ok, keep))
    st = m.norms()
    assert st["held_routed_frac"] == 1.0
    assert st["held_sel_per_tok"] == pytest.approx(want / int(n_tok.sum()))
    assert st["held_tok_frac"] == pytest.approx(sum(int(n_tok[b]) for b, s in enumerate(sets) if s) / int(n_tok.sum()))
    assert 0 < st["held_gate_ent_l0"] and st["held_gate_ent_l1"] != st["held_gate_ent_l1"]   # (l1: no forward: nan)
    assert st["jexp_b_norm_l0"] > 0
    # a small capacity: the kept selections match the slot-major admission of whole pairs
    m2, _ = _make("sum", H=6, cap=1.0)
    m2.train()
    with torch.no_grad():
        m2.apply_mlp(enc_l, z, 0, m2.route(jid, ok, keep))
    adm = _admitted(sets, n_tok, keep.numel())
    kept = sum(int(n_tok[b]) * len(a) for b, a in enumerate(adm))
    st2 = m2.norms()
    assert kept < want and st2["held_routed_frac"] == pytest.approx(kept / want)
    assert "held_gate_ent_l0" not in st2
    # held_max cuts the held set: those selections count as wanted, not kept
    m3, _ = _make("mean", H=1, cap=0.0)
    m3.train()
    with torch.no_grad():
        m3.apply_mlp(enc_l, z, 0, m3.route(jid, ok, keep))
    assert m3.norms()["held_routed_frac"] == pytest.approx(
        sum(int(n_tok[b]) * min(1, len(s)) for b, s in enumerate(sets)) / want)


def test_no_held_jokers_gives_shared_only_and_duplicates_route_once():
    groups, x = _obs_with_jokers()
    base, held = _pair(groups, held_gate="sum")
    with torch.no_grad():
        held.jexp.W2.normal_(0, 0.1)
    held.load_state_dict({**held.state_dict(), **base.state_dict()})
    base.eval(), held.eval()
    with torch.no_grad():
        lb, vb = base(x)
        lh, vh = held(x)
    # rows 0 and 3 hold no jokers: exactly the plain model; the others differ
    for r in (0, 3):
        assert torch.equal(vb[r], vh[r]) and torch.equal(lb[r], lh[r])
    assert all((vb[r] != vh[r]).any() for r in (1, 2, 4, 5))
    # row 4 holds joker J_FIRST + 12 twice (slots 0 and 2): with sum gates it routes once, as if held once
    jid, ok = held.held_candidates(x)
    eid, valid, n = held.jexp.held(jid, ok)
    assert int(ok[4].sum()) == 2 and int(n[4]) == 1 and int(valid[4].sum()) == 1
    # (same tokens, the duplicate's routing masked out by hand: the same output)
    o, c = _offs(groups)["jokers"]
    orig = held.held_candidates

    def no_dup(x_):
        j, k = orig(x_)
        k = k.clone()
        k[4, 2] = False
        return j, k
    with torch.no_grad():
        held.held_candidates = no_dup
        assert torch.equal(held(x)[1][4], vh[4])
        del held.held_candidates
        x2 = x.clone()
        _set_card(x2, groups, "jokers", 4, 2, J_FIRST + 77)   # a second distinct joker instead: routes 2
        assert int(held.jexp.held(*held.held_candidates(x2))[2][4]) == 2
    # debuffed jokers still route (the debuff column does not change the held set)
    x3 = x.clone()
    x3[:, o + 6] = 1.0
    assert torch.equal(held.jexp.held(*held.held_candidates(x3))[0], eid)
    st = held.joker_stats(x)
    assert st["held_n_mean"] == pytest.approx((0 + 1 + 2 + 0 + 1 + 2) / 6) and st["held_n_max"] == 2


def test_held_include_shop():
    groups, x = _obs_with_jokers()
    _set_card(x, groups, "shop", 0, 1, J_FIRST + 50)   # row 0: no jokers held, one in the shop
    _set_card(x, groups, "pack", 3, 0, J_FIRST + 51)   # row 3: one in an open pack
    _set_card(x, groups, "shop", 1, 0, J_FIRST + 3)    # row 1: the held joker also on offer (routes once)
    torch.manual_seed(0)
    a = Policy(groups, d=32, layers=2, heads=2, **HELD, held_gate="sum")
    torch.manual_seed(0)
    b = Policy(groups, d=32, layers=2, heads=2, **HELD, held_gate="sum", held_include_shop=True)
    assert a.jexp.H == 20 and b.jexp.H == 36
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        a.jexp.W2.normal_(0, 0.1)
        b.jexp.W2.copy_(a.jexp.W2)
    na = a.jexp.held(*a.held_candidates(x))[2]
    nb = b.jexp.held(*b.held_candidates(x))[2]
    assert na.tolist() == [0, 1, 2, 0, 1, 2] and nb.tolist() == [1, 1, 2, 1, 1, 2]
    a.eval(), b.eval()
    with torch.no_grad():
        va, vb = a(x)[1], b(x)[1]
    assert not torch.equal(va[0], vb[0]) and not torch.equal(va[3], vb[3])
    for r in (1, 2, 4, 5):
        assert torch.allclose(va[r], vb[r], atol=1e-6)


@pytest.mark.parametrize("gate", GATES)
def test_torch_compile_fullgraph(gate):
    groups, x = _obs_with_jokers()
    m = Policy(groups, d=32, layers=2, heads=2, **HELD, held_gate=gate)
    with torch.no_grad():
        m.jexp.W2.normal_(0, 0.05)
        if gate == "softmax":
            m.jexp.Wr.normal_(0, 0.3)
    m.train()
    L = int(m.row_lens(x).max())
    eager_l, eager_v = m._rows(x, False, L)
    acc, acc_e = m.jexp.acc.clone(), m.jexp.acc_ent.clone()
    m.jexp.acc.zero_(), m.jexp.acc_ent.zero_()
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    compiled = torch.compile(m._rows, backend=backend, fullgraph=True)
    comp_l, comp_v = compiled(x, False, L)
    assert torch.allclose(eager_l, comp_l, atol=1e-5) and torch.allclose(eager_v, comp_v, atol=1e-5)
    assert torch.allclose(m.jexp.acc, acc) and torch.allclose(m.jexp.acc_ent, acc_e, atol=1e-4)
    (comp_l.sum() + comp_v.sum()).backward()
    for n in ("W1", "W2") + (("Wr",) if gate == "softmax" else ()):
        g = getattr(m.jexp, n).grad
        assert g is not None and torch.isfinite(g).all() and g.abs().max() > 0, n
    # only held jokers' experts get gradients
    held_ids = {3 * r + s for r in range(6) for s in range(r % 3)}
    ge = m.jexp.W2.grad.abs().sum(dim=(0, 2, 3))
    others = torch.ones_like(ge, dtype=torch.bool)
    others[list(held_ids)] = False
    assert all(ge[e] > 0 for e in held_ids) and ge[others].abs().max() == 0


def test_optimizer_puts_held_params_in_adam():
    groups, _ = _sample_obs(2)
    cfg = parse(["d_model=32", "layers=2", "heads=2", "embed_from=", "joker_experts=held"])
    m = Policy(groups, d=32, layers=2, heads=2, **HELD)
    opt, _ = build_optimizer(m, cfg, torch.device("cpu"))
    mp = {id(p) for p in muon_params(m, cfg)}
    adam = {id(p) for g in opt.opts[1].param_groups for p in g["params"]}
    for p in m.jexp.parameters():
        assert id(p) not in mp and id(p) in adam


def test_checkpoint_roundtrip(tmp_path):
    groups, x = _obs_with_jokers()
    cfg = parse(["d_model=32", "layers=2", "heads=2", "joker_experts=held", "held_d_ff=8", "held_gate=softmax",
                 "held_include_shop=1", "held_max=5", "held_capacity=3", "joker_expert_layers=1"])
    m = models._make(models.model_config(cfg), groups)
    with torch.no_grad():
        m.jexp.W2.normal_(0, 0.1)
        m.jexp.Wr.normal_(0, 0.3)
    torch.save({"model": m.state_dict(), "config": models.model_config(cfg)}, tmp_path / "model.pt")
    m2, mc = models.load(tmp_path / "model.pt", groups)
    assert mc["held_gate"] == "softmax" and m2.jexp.layers == [1] and m2.jexp.H == 5 and m2.jexp.d_ff == 8
    assert m2.jexp.capq == 48 and m2.held_groups == ("jokers", "shop", "pack")
    m.eval(), m2.eval()
    with torch.no_grad():
        assert torch.equal(m(x)[0], m2(x)[0]) and torch.equal(m(x)[1], m2(x)[1])


def test_ppo_smoke_held_and_resume(tmp_path):
    args = [f"out_dir={tmp_path}", "name=996", *TINY, "start_frac=0", "joker_experts=held", "held_d_ff=8"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "996"
    rows = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows] == ["1", "2"]
    for col in ("held_n_mean", "held_n_max", "held_routed_frac", "held_sel_per_tok", "held_tok_frac",
                "held_gate_ent_l0", "held_gate_ent_l1", "jexp_b_norm_l0", "jexp_b_norm_l1"):
        assert col in rows[0], col
    ck = torch.load(run / "ckpt.pt", weights_only=True)
    assert "jexp.Wr" in ck["model"] and ck["config"]["joker_experts"] == "held"
    main([*args, f"total_steps={3 * 8 * 16}"])
    rows2 = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows2] == ["1", "2", "3"]
