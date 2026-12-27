"""Tests for readout_tokens / readout_mode / readout_readonly (models/policy.py, models/layers.py, config.py)."""
import csv

import pytest
import torch

from antezero_agent import models
from antezero_agent import speed as SP
from antezero_agent.algorithms.optim import build_optimizer, muon_params
from antezero_agent.config import parse
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models import hand_select as HS
from antezero_agent.models.policy import Policy
from antezero_agent.train import main

from test_joker_model import TINY

D = 32


def _obs(n=12, steps=25):
    """Varied real observations (random legal play) with masks and selection specs."""
    env = BalatroVecEnv(n, threads=1)
    o, info = env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        m = torch.from_numpy(info["action_mask"]).bool()
        a = torch.multinomial(m.float(), 1, generator=g).squeeze(1).numpy()
        o, *_, info = env.step(a)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    return env.groups, x, info


def _perturbed(groups, seed=0, **kw):
    torch.manual_seed(seed)
    m = Policy(groups, d=D, layers=2, heads=2, **kw).eval()
    with torch.no_grad():
        for p in m.parameters():   # (zero-init heads would hide wiring mistakes)
            p.add_(torch.randn_like(p) * 0.05)
    return m


def test_defaults_build_the_single_readout_model():
    groups, x, _ = _obs(4, 3)
    torch.manual_seed(0)
    a = Policy(groups, d=D, layers=2, heads=2)
    torch.manual_seed(0)
    b = Policy(groups, d=D, layers=2, heads=2, readout_tokens=1, readout_mode="shared", readout_readonly=False)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert not hasattr(a, "readout_x") and a.ro_proj is None
    cfg = parse(["d_model=32", "layers=2", "heads=2"])
    assert not any(k.startswith(("readout", "value_readouts")) for k in models.model_config(cfg))
    out = a.eval()(x, extra=True)
    assert len(out) == 7 and torch.equal(out[6], out[3][:, 0])


@pytest.mark.parametrize("kw,kv,kp", [(dict(readout_tokens=3), 3, 3),
                                      (dict(readout_tokens=6, readout_mode="split", value_readouts=3), 3, 3),
                                      (dict(readout_tokens=6, readout_mode="split"), 3, 3),
                                      (dict(readout_tokens=4, readout_mode="split", value_readouts=1), 1, 3),
                                      (dict(readout_tokens=2, readout_mode="split"), 1, 1)])
def test_shapes(kw, kv, kp):
    groups, x, _ = _obs(4, 3)
    m = Policy(groups, d=D, layers=2, heads=2, value_bins=11, value_range=(-1, 3), **kw).eval()
    K = kw["readout_tokens"]
    assert m.readout_x.shape == (K - 1, D)
    assert m.v[0].in_features == kv * D and m.v[0].out_features == kv * D and m.v[2].in_features == kv * D
    assert m.glob_head.in_features == kp * D and m.jmove_gate.in_features == kp * D
    assert (m.ro_proj is None) == (kp == 1) and (kp == 1 or m.ro_proj.in_features == kp * D)
    assert m.sel_q[0].in_features == 2 * D
    assert torch.equal(m.glob_head.weight, torch.zeros_like(m.glob_head.weight))
    assert torch.equal(m.jmove_gate.weight, torch.zeros_like(m.jmove_gate.weight))
    assert len({tuple(r.tolist()) for r in m.readout_x}) == K - 1 and m.readout_x.abs().max() > 0
    assert m.n_slots() == Policy(groups, d=D, layers=2, heads=2).n_slots() + K - 1
    out = m(x, extra=True)
    assert out[0].shape == (4, len(m.actions)) and out[1].shape == (4, 11) and out[6].shape == (4, kp * D)
    assert out[3].shape == (4, len(m.sel_verbs), D)
    # a fresh HL-Gauss head reads a value near 0
    assert m.value(out[1]).abs().max() < 0.1
    for bad in (dict(readout_tokens=0), dict(readout_mode="x"), dict(readout_tokens=1, readout_mode="split"),
                dict(readout_tokens=3, readout_mode="split", value_readouts=3)):
        with pytest.raises(ValueError):
            Policy(groups, d=D, layers=2, heads=2, **bad)


@pytest.mark.parametrize("kw", [dict(readout_tokens=3), dict(readout_tokens=6, readout_mode="split", value_readouts=3),
                                dict(readout_tokens=3, readout_readonly=True),
                                dict(readout_tokens=3, target_token=True, joker_experts="mlp", joker_mlp_dim=16),
                                dict(readout_tokens=3, joker_experts="held", held_d_ff=8),
                                dict(readout_tokens=3, deck_seal_tokens=True)])
def test_packing_bucketing_and_readout_positions(kw):
    """Packed / bucketed forwards equal the unpacked one, and the extra readouts sit where inv says."""
    groups, x, info = _obs()
    mask = torch.from_numpy(info["action_mask"]).bool()
    m = _perturbed(groups, **kw)
    lens = m.row_lens(x)
    with torch.no_grad():
        ro_v = m.sel_vtok == 0   # (absent cards' states / logits read whatever token sits in their place: only
        # the legal actions' logits and the readout-scored verbs' states are compared)

        def same(r, g):
            for a, b in ((r[0][mask], g[0][mask]), (r[1], g[1]), (r[6], g[6]), (r[3][:, ro_v], g[3][:, ro_v])):
                assert torch.allclose(a, b, atol=1e-5)
        ref = m._rows(x, True, m.n_slots())
        for L in (int(lens.max()), int(lens.max()) + 3):
            same(ref, m._rows(x, True, L))
        m.len_buckets, m.len_round = 3, 8
        same(ref, m(x, extra=True))
    # the readouts: slot 0 and the last K - 1 slots, always present
    base = {k: v for k, v in kw.items() if not k.startswith(("readout", "value_readouts"))}
    assert m.n_slots() - m.base_slots == m.n_xro
    assert (lens == Policy(groups, d=D, layers=2, heads=2, **base).row_lens(x) + m.n_xro).all()


def test_card_slot_logits_and_action_mapping_survive_permuting_extra_readouts():
    """Card-slot logits are still read from their card's token, global logits / value from the readouts: permuting
    the extra readout vectors together with the head columns that read them leaves every output unchanged, and
    card logits do not depend on which readout is which head's input."""
    groups, x, _ = _obs()
    m = _perturbed(groups, readout_tokens=4)
    perm = torch.tensor([2, 0, 1])   # (the extra readouts 1..3; readout 0 stays)
    full = torch.cat([torch.zeros(1, dtype=torch.long), perm + 1])
    m2 = _perturbed(groups, readout_tokens=4)
    with torch.no_grad():
        m2.readout_x.copy_(m.readout_x[perm])

        def cols(w):   # (columns of a K d-wide input, permuted like the readouts)
            return w.view(w.shape[0], 4, D)[:, full].reshape(w.shape[0], 4 * D)
        for lin in (m2.glob_head, m2.jmove_gate, m2.ro_proj, m2.v[0]):
            src = dict(m.named_modules())[[n for n, q in m2.named_modules() if q is lin][0]]
            lin.weight.copy_(cols(src.weight))
        a, b = m(x, extra=True), m2(x, extra=True)
    for i in (0, 1, 2, 3, 5):
        assert torch.allclose(a[i], b[i], atol=1e-5), i
    # card-slot actions: their logit is the verb head on that card's token (not the readouts)
    with torch.no_grad():
        m3 = _perturbed(groups, readout_tokens=4)
        m3.glob_head.weight.add_(1.0), m3.v[0].weight.add_(1.0)
        c = m3(x, extra=True)
    card = m.verb >= 0
    assert torch.allclose(a[0][:, card], c[0][:, card], atol=1e-5)
    assert not torch.allclose(a[0][:, ~card], c[0][:, ~card])
    # readout-scored selection verbs read the projected policy readouts; card-token verbs read their own card
    ro_v = m.sel_vtok == 0
    assert torch.allclose(a[3][:, ro_v], m.ro_proj(a[6])[:, None].expand(-1, int(ro_v.sum()), -1), atol=1e-5)
    assert not torch.allclose(a[3][:, ~ro_v], m.ro_proj(a[6])[:, None].expand(-1, int((~ro_v).sum()), -1))


def test_split_heads_read_their_own_readouts():
    groups, x, _ = _obs(6, 10)
    m = _perturbed(groups, readout_tokens=6, readout_mode="split", value_readouts=3)
    x = x.requires_grad_(False)
    m.train()
    out = m(x, extra=True)
    # value only through readouts 0..2, policy only through 3..5 (the token states differ, so check the gather)
    assert m.ro_v_slots.tolist() == [0, m.base_slots, m.base_slots + 1]
    assert m.ro_p_slots.tolist() == [m.base_slots + 2, m.base_slots + 3, m.base_slots + 4]
    m.zero_grad()
    out[1].sum().backward(retain_graph=True)
    assert m.glob_head.weight.grad is None and m.v[0].weight.grad.abs().max() > 0
    m.zero_grad()
    out[0].sum().backward()
    assert m.v[0].weight.grad is None and m.glob_head.weight.grad.abs().max() > 0


def test_readout_readonly_mask():
    """With readout_readonly no non-readout token's state depends on a readout token; readouts still read all."""
    groups, x, info = _obs(6, 10)
    m = _perturbed(groups, readout_tokens=3, readout_readonly=True)
    with torch.no_grad():
        a = m(x, extra=True)
        m.readout.add_(torch.randn_like(m.readout))
        m.readout_x.add_(torch.randn_like(m.readout_x))
        b = m(x, extra=True)
    hp = m.part(x, "hand")[..., 0] > 0   # (absent cards' states read token 0, a readout)
    jp = m.part(x, "jokers")[..., 0] > 0
    assert hp.any() and torch.equal(a[2][hp], b[2][hp]) and torch.equal(a[5][jp], b[5][jp])   # card states: unaffected
    card = m.verb >= 0
    mask = torch.from_numpy(info["action_mask"]).bool()
    assert torch.equal(a[0][mask & card], b[0][mask & card])
    assert not torch.allclose(a[0][:, ~card], b[0][:, ~card]) and not torch.allclose(a[1], b[1])
    # the mask itself, on the packed sequence
    L = int(m.row_lens(x).max())
    S = m.n_slots()
    keep_mask = m.ro_slot_mask
    assert keep_mask.sum() == 3 and keep_mask[0] and keep_mask[S - 2:].all()
    # without readonly the readouts do change the card tokens
    m2 = _perturbed(groups, readout_tokens=3)
    with torch.no_grad():
        a = m2(x, extra=True)
        m2.readout_x.add_(torch.randn_like(m2.readout_x))
        b = m2(x, extra=True)
    assert not torch.allclose(a[2][hp], b[2][hp])
    assert L <= S


def test_readonly_with_a_single_readout():
    groups, x, _ = _obs(4, 5)
    m = _perturbed(groups, readout_readonly=True)
    out = m(x, extra=True)
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()


@pytest.mark.parametrize("kw", [dict(readout_tokens=6, readout_mode="split", value_readouts=3),
                                dict(readout_tokens=3, readout_readonly=True)])
def test_torch_compile_fullgraph(kw):
    groups, x, info = _obs(6, 10)
    m = _perturbed(groups, **kw).train()
    L = int(m.row_lens(x).max())
    eager = m._rows(x, True, L)
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    torch._dynamo.reset()   # (other tests' _rows compiles count toward the recompile limit)
    compiled = torch.compile(m._rows, backend=backend, fullgraph=True)
    comp = compiled(x, True, L)
    for a, b in zip(eager, comp):
        if isinstance(a, torch.Tensor):
            assert torch.allclose(a, b, atol=1e-5)
    (comp[0].sum() + comp[1].sum() + comp[6].sum()).backward()
    assert m.readout_x.grad is not None and m.readout_x.grad.abs().max() > 0


def test_act_post_and_evaluate_actions():
    """act (eager and the fused _act_post), and evaluate_actions on its samples, with K = 6 split."""
    groups, x, info = _obs(8, 10)
    m = _perturbed(groups, readout_tokens=6, readout_mode="split", value_readouts=3)
    mask = torch.from_numpy(info["action_mask"]).bool()
    spec_t = torch.from_numpy(info["sel_spec"]).long()
    hctx_np = info["hand_ctx"]
    hctx_t = torch.from_numpy(hctx_np)
    torch.manual_seed(1)
    eager = m.act(x, mask, spec_t, hctx_t, hctx_np)
    m.act_post_fn = m._act_post
    torch.manual_seed(1)
    fused = m.act(x, mask, spec_t, hctx_t, hctx_np)
    for a, b in zip(eager, fused):
        assert torch.equal(a, b)
    a, lp, v, pk, sp, pm = eager
    lp2, _, ent = m.evaluate_actions(x, mask, a, sp, pk, pm)
    assert torch.allclose(lp, lp2, atol=1e-4) and torch.isfinite(ent)
    assert HS is not None


def test_optimizer_and_checkpoint_roundtrip(tmp_path):
    groups, x, _ = _obs(4, 5)
    cfg = parse(["d_model=32", "layers=2", "heads=2", "readout_tokens=6", "readout_mode=split", "value_readouts=3"])
    mc = models.model_config(cfg)
    assert mc["readout_tokens"] == 6 and mc["readout_mode"] == "split" and mc["value_readouts"] == 3
    m = models._make(mc, groups).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    opt, _ = build_optimizer(m, parse(["d_model=32", "layers=2", "heads=2"]), torch.device("cpu"))
    assert id(m.readout_x) not in {id(p) for p in muon_params(m, cfg)}
    assert id(m.ro_proj.weight) in {id(p) for p in muon_params(m, cfg)}
    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "model.pt")
    m2, _ = models.load(tmp_path / "model.pt", groups)
    m2.eval()
    with torch.no_grad():
        a, b = m(x, extra=True), m2(x, extra=True)
    for i in (0, 1, 2, 3, 5, 6):
        assert torch.equal(a[i], b[i])
    for bad in (["readout_tokens=0"], ["readout_mode=x"], ["readout_tokens=1", "readout_mode=split"],
                ["readout_tokens=4", "readout_mode=split", "value_readouts=4"]):
        with pytest.raises(SystemExit):
            parse(bad)


@pytest.mark.parametrize("extra", [["readout_tokens=3"], ["readout_tokens=6", "readout_mode=split", "value_readouts=3"]])
def test_ppo_smoke_and_resume(tmp_path, extra):
    args = [f"out_dir={tmp_path}", "name=995", *TINY, "start_frac=0", "value_bins=21", *extra]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "995"
    rows = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows] == ["1", "2"]
    ck = torch.load(run / "ckpt.pt", weights_only=True)
    assert "readout_x" in ck["model"] and ck["config"]["readout_tokens"] == int(extra[0].split("=")[1])
    main([*args, f"total_steps={3 * 8 * 16}"])
    rows2 = list(csv.DictReader(open(run / "log.csv")))
    assert [r["update"] for r in rows2] == ["1", "2", "3"]
