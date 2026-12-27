"""Tests for d192 support, target_token, and joker_experts=lora (models/policy.py, models/layers.py, config.py)."""
import csv
from pathlib import Path

import pytest
import torch

from antezero_agent import models
from antezero_agent.algorithms.optim import build_optimizer, muon_params
from antezero_agent.config import parse
from antezero_agent.env import SEL_FEATURES, _layout, make_vec_env
from antezero_agent.models.layers import JokerLoRA, JokerMLP
from antezero_agent.models.policy import J_FIRST, N_JOKER, Policy, expert_layers, target_offset
from antezero_agent.train import main

TINY = ["num_envs=8", "num_steps=16", "minibatch_size=64", "microbatch_size=32", "d_model=32", "layers=2", "heads=2",
        "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=2", "seed=1"]


def _sample_obs(n=4, with_target_col=False):
    """Real observations from make_vec_env (with or without the width-1 target group from jt-env)."""
    groups, obs_dim = _layout()
    env = make_vec_env(parse([f"num_envs={n}", "minibatch_size=4", "embed_from=", "start_frac=0",
                              "env_threads=1", "seed=1"]))
    env.reset()
    obs_t = torch.from_numpy(env._obs.copy())
    sel_t = torch.from_numpy(env._sel.copy())
    off = target_offset(groups)
    if with_target_col:
        if off is None:
            x = torch.cat([obs_t, torch.zeros(n, 1), sel_t], dim=1)
            groups = list(groups) + [("target", obs_dim, 1, 1)]
        else:
            x = torch.cat([obs_t, sel_t], dim=1)
    else:
        if off is not None:
            groups = [g for g in groups if not (g[1] == off and g[2] * g[3] == 1)]
            obs_t = obs_t[:, :off]
        x = torch.cat([obs_t, sel_t], dim=1)
    return groups, x


def test_d192_config_and_embeddings():
    cfg = parse(["d_model=192", "layers=6", "heads=6"])
    assert (cfg.d_model, cfg.layers, cfg.heads) == (192, 6, 6)
    assert Path(cfg.embed_from).name == "text_embeddings_192_v2.pt"
    assert Path(cfg.embed_from).exists()

    groups, _ = _layout()
    m = Policy(groups, d=192, layers=6, heads=6)
    emb = models.copy_text_embeddings(m, cfg.embed_from, "cpu")
    assert len(emb) == 7
    for p in emb:
        assert p.shape[1] == 192
        assert torch.isfinite(p).all()
    # Non-zero rows have norm sqrt(192); row 0 of center is zero padding.
    norms = m.center.weight.norm(dim=-1)
    assert norms[0].item() == 0.0
    assert torch.allclose(norms[1:], torch.full((300,), 192 ** 0.5), atol=1e-3)


def test_defaults_bitwise_identical_and_old_ckpt_compat(tmp_path):
    cfg = parse([])
    assert cfg.target_token is False
    assert cfg.joker_experts == "none"
    assert cfg.joker_lora_rank == 16
    assert cfg.joker_expert_layers == "all"
    assert cfg.joker_expert_cap == 16
    mc = models.model_config(cfg)
    assert set(mc) == {"arch", "d_model", "layers", "heads", "deck_emb", "value_bins", "value_range"}

    groups, x = _sample_obs(4)
    torch.manual_seed(0)
    m1 = Policy(groups, d=32, layers=2, heads=2)
    torch.manual_seed(0)
    m2 = Policy(groups, d=32, layers=2, heads=2, target_token=False, joker_experts="none")
    assert list(m1.state_dict()) == list(m2.state_dict())
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k])
    assert m1.joker_stats(x) == {}

    with torch.no_grad():
        l1, v1 = m1(x)
        l2, v2 = m2(x)
    assert torch.equal(l1, l2) and torch.equal(v1, v2)

    # Save an old-format checkpoint (no joker keys) and load into both default and joker-enabled models.
    ckpt = tmp_path / "old.pt"
    old_mc = {"arch": "policy", "d_model": 32, "layers": 2, "heads": 2, "deck_emb": False}
    torch.save({"model": m1.state_dict(), "config": old_mc}, ckpt)
    loaded, _ = models.load(ckpt, groups, "cpu")
    with torch.no_grad():
        l3, v3 = loaded(x)
    assert torch.equal(l1, l3) and torch.equal(v1, v3)

    m_jt = Policy(groups, d=32, layers=2, heads=2, target_token=True, joker_experts="lora", joker_lora_rank=4)
    net = models.Net(m_jt, m_jt.pick_cards, m_jt.pick_cards)
    net.init_from(ckpt, groups, "cpu")
    assert m_jt.jexp.B1.abs().max().item() == 0.0
    assert m_jt.jexp.B2.abs().max().item() == 0.0


def test_target_token_reads_obs_group_and_handles_missing():
    # Without width-1 target group (old layout has 153-wide 'target', which must be ignored).
    groups_old, x_old = _sample_obs(4, with_target_col=False)
    assert target_offset(groups_old) is None
    m_old = Policy(groups_old, d=32, layers=2, heads=2, target_token=True)
    assert (m_old.target_ids(x_old) == 0).all()
    logits_old, v_old = m_old(x_old)
    assert torch.isfinite(logits_old).all() and torch.isfinite(v_old).all()

    # With width-1 target group appended last (jt-env contract).
    groups_new, x_new = _sample_obs(4, with_target_col=True)
    off = target_offset(groups_new)
    assert off == groups_new[-1][1]
    m_new = Policy(groups_new, d=32, layers=2, heads=2, target_token=True)
    x_tgt = x_new.clone()
    x_tgt[0, off] = 0
    x_tgt[1, off] = J_FIRST + 0
    x_tgt[2, off] = J_FIRST + 5
    x_tgt[3, off] = J_FIRST + 10
    assert m_new.target_ids(x_tgt).tolist() == [0, J_FIRST, J_FIRST + 5, J_FIRST + 10]

    l_null, v_null = m_new(x_new)
    l_tgt, v_tgt = m_new(x_tgt)
    assert torch.equal(v_null[0], v_tgt[0])          # row 0 still has target=0
    assert not torch.allclose(v_null[1:], v_tgt[1:])  # targeted rows differ (policy heads are zero-init)

    (l_tgt.sum() + v_tgt.sum()).backward()
    assert m_new.target_type.grad is not None and m_new.target_type.grad.norm() > 0
    assert m_new.target_null.grad is not None and m_new.target_null.grad.norm() > 0
    assert m_new.center.weight.grad[J_FIRST + 5].norm() > 0


@pytest.mark.parametrize("target_token", [False, True])
def test_joker_lora_zero_init_equivalence(target_token):
    groups, x = _sample_obs(4, with_target_col=True)
    off = target_offset(groups)
    # Put jokers in jokers/shop/pack slots and set target ids so routing is active.
    j_off, _, cf = dict((n, (o, r, c)) for n, o, r, c in groups)["jokers"]
    x[:, j_off] = 1.0
    x[:, j_off + 1] = float(J_FIRST + 3)
    x[:, off] = torch.tensor([0.0, float(J_FIRST), float(J_FIRST + 7), float(J_FIRST + 12)])

    torch.manual_seed(42)
    base = Policy(groups, d=32, layers=2, heads=2, target_token=target_token, joker_experts="none")
    torch.manual_seed(42)
    lora = Policy(groups, d=32, layers=2, heads=2, target_token=target_token, joker_experts="lora",
                  joker_lora_rank=4, joker_expert_layers="all")

    with torch.no_grad():
        lb, vb = base(x)
        ll, vl = lora(x)
        eb = base(x, extra=True)
        el = lora(x, extra=True)
    assert torch.allclose(lb, ll, atol=1e-6)
    assert torch.allclose(vb, vl, atol=1e-6)
    assert torch.allclose(eb[2], el[2], atol=1e-6)


def test_joker_lora_routing_matches_reference_and_sparse_grads():
    torch.manual_seed(7)
    d, rank, E = 16, 4, 8
    lora = JokerLoRA(d=d, n_layers=2, layers=[0, 1], n_experts=E, rank=rank, cap=0)
    with torch.no_grad():
        lora.B1.normal_(0, 0.2)
        lora.B2.normal_(0, 0.2)

    # Batch with >TILE tokens on expert 2 to exercise multi-tile packing, plus empty experts and -1 non-routed tokens.
    B, L = 12, 10
    x = torch.randn(B, L, d, requires_grad=True)
    y0 = torch.randn(B, L, 4 * d)
    toks, eids = [], []
    # Assign experts to specific (row, pos) pairs: expert 2 gets 40 tokens (> TILE=32), expert 5 gets 3, rest -1.
    assigned = {}
    for b in range(B):
        for p in range(4):
            flat = b * L + p
            if b * 4 + p < 40:
                e = 2
            elif b * 4 + p < 43:
                e = 5
            else:
                e = -1
            toks.append(flat)
            eids.append(e)
            if e >= 0:
                assigned[flat] = e

    tok_t = torch.tensor(toks, dtype=torch.long)
    eid_t = torch.tensor(eids, dtype=torch.long)
    route = lora.route(tok_t, eid_t, B)
    assert route[3].item() == 0   # 0 dropped
    out = lora.add(y0.clone(), x, layer=0, which=0, route=route)

    # Naive per-token reference.
    ref = y0.clone().reshape(B * L, 4 * d)
    xf = x.reshape(B * L, d)
    for flat, e in assigned.items():
        ref[flat] = ref[flat] + (xf[flat] @ lora.A1[0, e]) @ lora.B1[0, e]
    ref = ref.view(B, L, 4 * d)
    assert torch.allclose(out, ref, atol=1e-5)

    # Unrouted tokens are untouched.
    for flat in range(B * L):
        if flat not in assigned:
            assert torch.equal(out.reshape(B * L, -1)[flat], y0.reshape(B * L, -1)[flat])

    # Gradients flow only to experts 2 and 5 on layer 0.
    out.sum().backward()
    for e in range(E):
        g_norm = lora.B1.grad[0, e].norm().item()
        if e in (2, 5):
            assert g_norm > 0
        else:
            assert g_norm == 0.0
    assert lora.B1.grad[1].abs().max().item() == 0.0


def test_expert_layers_spec():
    assert expert_layers("all", 6) == [0, 1, 2, 3, 4, 5]
    assert expert_layers("3,4,5", 6) == [3, 4, 5]
    assert expert_layers("-2,-1", 6) == [4, 5]
    with pytest.raises(ValueError):
        expert_layers(" , ", 6)


def test_optimizer_puts_joker_params_in_adam_not_muon():
    groups, _ = _layout()
    cfg = parse(["d_model=32", "layers=2", "heads=2", "embed_from=", "target_token=1", "joker_experts=lora",
                 "joker_lora_rank=4"])
    m = Policy(groups, d=32, layers=2, heads=2, target_token=True, joker_experts="lora", joker_lora_rank=4)
    opt, _ = build_optimizer(m, cfg, torch.device("cpu"))
    muon_ids = {id(p) for p in muon_params(m, cfg)}
    joker_params = [m.target_type, m.target_null, m.jexp.A1, m.jexp.B1, m.jexp.A2, m.jexp.B2]
    for p in joker_params:
        assert id(p) not in muon_ids
    # Optimizer has Muon (opts[0]) and Adam (opts[1]).
    assert len(opt.opts) == 2
    adam_ids = {id(p) for g in opt.opts[1].param_groups for p in g["params"]}
    for p in joker_params:
        assert id(p) in adam_ids


def test_joker_stats_logging():
    groups, x = _sample_obs(4, with_target_col=True)
    off = target_offset(groups)
    j_off = dict((n, o) for n, o, _, _ in groups)["jokers"]
    x[:, j_off] = 1.0
    x[:, j_off + 1] = float(J_FIRST + 1)
    x[0, off] = float(J_FIRST + 2)
    x[1, off] = float(J_FIRST + 3)

    m = Policy(groups, d=32, layers=3, heads=2, target_token=True, joker_experts="lora",
               joker_lora_rank=4, joker_expert_layers="1,2")
    st = m.joker_stats(x)
    assert st["jt_target_frac"] == pytest.approx(0.5)
    assert st["jexp_routed_mean"] == pytest.approx(1.5)
    assert st["jexp_routed_max"] == 2
    assert 0.0 < st["jexp_routed_frac"] < 1.0
    assert st["jexp_b_norm_l1"] == 0.0 and st["jexp_b_norm_l2"] == 0.0
    assert "jexp_b_norm_l0" not in st

    with torch.no_grad():
        m.jexp.B1[0].fill_(1.0)
    assert m.joker_stats(x)["jexp_b_norm_l1"] > 0.0


def test_torch_compile_joker_lora():
    from antezero_agent import speed as SP
    groups, x = _sample_obs(4, with_target_col=True)
    off = target_offset(groups)
    j_off = dict((n, o) for n, o, _, _ in groups)["jokers"]
    x[:, j_off] = 1.0
    x[:, j_off + 1] = float(J_FIRST + 4)
    x[:, off] = float(J_FIRST + 1)

    m = Policy(groups, d=32, layers=2, heads=2, target_token=True, joker_experts="lora", joker_lora_rank=4)
    with torch.no_grad():
        m.jexp.B1.normal_(0, 0.05)
        m.jexp.B2.normal_(0, 0.05)

    L = int(m.row_lens(x).max())
    eager_l, eager_v = m._rows(x, False, L)
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    compiled = torch.compile(m._rows, backend=backend, fullgraph=True)
    comp_l, comp_v = compiled(x, False, L)
    assert torch.allclose(eager_l, comp_l, atol=1e-5)
    assert torch.allclose(eager_v, comp_v, atol=1e-5)
    (comp_l.sum() + comp_v.sum()).backward()
    assert m.jexp.B1.grad is not None and torch.isfinite(m.jexp.B1.grad).all()


def test_ppo_smoke_joker_lora_and_resume(tmp_path):
    args = [f"out_dir={tmp_path}", "name=999", *TINY, "start_frac=0",
            "target_token=1", "joker_experts=lora", "joker_lora_rank=4"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "999"
    rows = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows] == ["1", "2"]
    for col in ("jt_target_frac", "jexp_routed_mean", "jexp_routed_max", "jexp_routed_frac",
                "jexp_b_norm_l0", "jexp_b_norm_l1"):
        assert col in rows[0]
        assert rows[-1][col] != "nan"
    # Resume works with joker keys in checkpoint config.
    main([*args, f"total_steps={3 * 8 * 16}"])
    rows2 = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows2] == ["1", "2", "3"]


def test_joker_mlp_zero_init_exactness_and_adam_routing(tmp_path):
    from antezero_agent import speed as SP
    groups, x = _sample_obs(4, with_target_col=True)
    off = target_offset(groups)
    j_off = dict((n, o) for n, o, _, _ in groups)["jokers"]
    x[:, j_off] = 1.0
    x[:, j_off + 1] = float(J_FIRST + 3)
    x[0, off] = float(J_FIRST + 7)
    x[2, off] = float(J_FIRST + 12)

    # Zero-init equivalence vs joker_experts=none.
    torch.manual_seed(0)
    m_base = Policy(groups, d=32, layers=2, heads=2, target_token=True, joker_experts="none")
    torch.manual_seed(0)
    m_mlp = Policy(groups, d=32, layers=2, heads=2, target_token=True, joker_experts="mlp", joker_mlp_dim=64)
    assert isinstance(m_mlp.jexp, JokerMLP) and m_mlp.jexp.d_ff == 64
    assert m_mlp.jexp.W2.abs().max().item() == 0.0
    with torch.no_grad():
        lb, vb = m_base(x)
        lm, vm = m_mlp(x)
    assert torch.allclose(lb, lm, atol=1e-6) and torch.allclose(vb, vm, atol=1e-6)

    # Exactness vs naive per-token loop on JokerMLP.apply_mlp.
    with torch.no_grad():
        m_mlp.jexp.W2.normal_(0, 0.05)
    enc_l = m_mlp.enc.layers[0]
    B, L, d = 3, 10, 32
    z = torch.randn(B, L, d)
    eid = torch.full((B, L), -1, dtype=torch.long)
    eid[0, 1] = 3; eid[0, 5] = 7; eid[1, 2] = 3; eid[2, 9] = 12
    tok = torch.arange(B * L).view(B, L)
    route = m_mlp.jexp.route(tok.reshape(-1), eid.reshape(-1), B, n_tok=B * L)
    out = m_mlp.jexp.apply_mlp(enc_l, z, 0, route)
    ref = enc_l.linear2(torch.relu(enc_l.linear1(z)))
    for b in range(B):
        for t in range(L):
            e = int(eid[b, t])
            if e >= 0:
                ref[b, t] = ref[b, t] + torch.relu(z[b, t] @ m_mlp.jexp.W1[0, e]) @ m_mlp.jexp.W2[0, e]
    assert torch.allclose(out, ref, atol=1e-5)

    # Muon takes only 2D params; 4D W1/W2 go to Adam.
    mp = set(id(p) for p in muon_params(m_mlp, parse([])))
    assert id(m_mlp.jexp.W1) not in mp and id(m_mlp.jexp.W2) not in mp

    # Sparse grads: only routed jokers (3, 7, 12) get non-zero W2 grads.
    m_mlp.zero_grad()
    L_x = int(m_mlp.row_lens(x).max())
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    compiled = torch.compile(m_mlp._rows, backend=backend, fullgraph=True)
    cl, cv = compiled(x, False, L_x)
    (cl.sum() + cv.sum()).backward()
    g_per_e = m_mlp.jexp.W2.grad.abs().sum(dim=(0, 2, 3))
    for e in (3, 7, 12):
        assert g_per_e[e].item() > 0.0
    assert g_per_e[0].item() == 0.0 and g_per_e[50].item() == 0.0


def test_deck_seal_tokens_bounded_and_compile():
    from antezero_agent import speed as SP
    groups, x = _sample_obs(4, with_target_col=True)
    d_off, d_rows, d_cols = dict((n, (o, r, c)) for n, o, r, c in groups)["deck"]
    # Make 60 enhanced + sealed cards in the draw pile across all 4 rows.
    x_many = x.clone()
    deck = x_many[:, d_off:d_off + d_rows * d_cols].view(4, d_rows, d_cols)
    deck[:, :60, 0] = 1.0
    deck[:, :60, 1] = 2.0        # enhanced (not C_BASE)
    deck[:, :60, 4] = 1.0        # editioned
    deck[:, :20, 5] = 0.0        # unsealed
    deck[:, 20:35, 5] = 1.0      # gold seal
    deck[:, 35:50, 5] = 2.0      # red seal
    deck[:, 50:60, 5] = 4.0      # purple seal (no blue seal)
    deck[:, 60:, 0] = 0.0

    m_old = Policy(groups, d=32, layers=2, heads=2, deck_seal_tokens=False)
    m_new = Policy(groups, d=32, layers=2, heads=2, deck_seal_tokens=True)
    assert m_new.n_slots() == m_old.n_slots() - d_rows + 4
    # Old model creates 60 special tokens; new model creates only 3 sealed tokens (+ unsealed at slot 3).
    assert (m_old.row_lens(x_many) - m_new.row_lens(x_many) == 57).all()

    L = int(m_new.row_lens(x_many).max())
    el, ev = m_new._rows(x_many, False, L)
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    cl, cv = torch.compile(m_new._rows, backend=backend, fullgraph=True)(x_many, False, L)
    assert torch.allclose(el, cl, atol=1e-5) and torch.allclose(ev, cv, atol=1e-5)
    # Changing a sealed card's rank changes the output.
    x_alt = x_many.clone()
    x_alt[:, d_off:d_off + d_rows * d_cols].view(4, d_rows, d_cols)[:, 25, 2] = 13.0
    _, ev2 = m_new._rows(x_alt, False, L)
    assert not torch.allclose(ev, ev2)


@pytest.mark.parametrize("name", ["none", "lora", "seal"])
def test_target_token_packed_matches_appended(name):
    """The target token is a regular packed slot (counted in n_slots / row_lens, so length buckets include it). The
    outputs match those of the earlier version that appended it after the padded sequence (tests/data reference,
    made by that version), as attention is permutation-equivariant apart from the masked padding; also at any L."""
    ref = torch.load(Path(__file__).parent / "data" / "target_token_appended_ref.pt", weights_only=False)
    x, groups, r = ref["x"].to_dense(), ref["groups"], ref[name]
    torch.manual_seed(0)
    m = Policy(groups, d=32, layers=2, heads=2, target_token=True, **r["kw"]).eval()
    if m.jexp is not None:
        with torch.no_grad():
            m.jexp.B1.normal_(0, 0.05)
            m.jexp.B2.normal_(0, 0.05)
    if abs(float(sum(p.detach().double().sum() for p in m.parameters())) - r["init_sum"]) > 1e-6:
        pytest.skip("this torch draws different initial weights than the reference's")
    m_off = Policy(groups, d=32, layers=2, heads=2, target_token=False, **r["kw"])
    assert m.n_slots() == m_off.n_slots() + 1
    assert (m.row_lens(x) == m_off.row_lens(x) + 1).all()
    L = int(m.row_lens(x).max())
    # hand / joker states of absent cards read whatever token sits in their place (padding, or the readout once past
    # L): don't-cares that change with L, so only present cards are compared
    present = [None, None, m.part(x, "hand")[..., 0] > 0, None, m.part(x, "jokers")[..., 0] > 0]
    with torch.no_grad():
        for out in (m(x, extra=True), m._rows(x, True, L), m._rows(x, True, L + 5)):
            got = [o for o in out[:4]] + [out[5]]
            for g, e, keep in zip(got, r["out"], present):
                if keep is not None:
                    g, e = g[keep], e[keep]
                assert torch.allclose(g, e, atol=1e-5, rtol=1e-5)
