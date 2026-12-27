"""The anneal with three value heads (anneal_src_split=deckfix: src, deckfix, win) and with a critic stream whose own
heads give the values while the shared heads stay an auxiliary trunk loss (critic_trunk_aux)."""
import csv

import numpy as np
import torch

from antezero_agent import models
from antezero_agent.algorithms.anneal import AnnealBuffer, combine_adv
from antezero_agent.config import parse
from antezero_agent.models import Net
from antezero_agent.train import main
from test_anneal import TINY
from test_critic_stream import POLICY_OUTS, _obs

CPU = torch.device("cpu")
# the experiment's source / target in miniature (scripts/run_anneal_*.sh)
SRC = ["reward_mode=best_score", "endless_ante=16", "all_stakes=1", "stakes=1", "value_bins=64", "value_min=-1",
       "value_max=31", "reward_deckfix=2.0", "start_pool=pools/human_wrg_v1", "start_frac=0.2",
       "start_filter=stake=1", "anneal_src_split=deckfix"]
TGT = ["anneal=1", "tgt_stakes=8", "tgt_start_pool=pools/doc_human_gold_v1", "tgt_start_frac=0.2",
       "tgt_start_filter=", "anneal_adv=blend", "anneal_endless=prob"]


def test_split_source_heads_add_up_to_the_one_head_gae():
    """GAE is linear in rewards and values: the src + deckfix heads' advantages / returns sum to the single source
    head's on the whole reward (values summed), and the win head is untouched."""
    torch.manual_seed(0)
    T, E = 9, 6
    one = AnnealBuffer(T, E, 4, 3, CPU, CPU)
    two = AnnealBuffer(T, E, 4, 3, CPU, CPU, n_src=2, deckfix_w=2.0)
    r, rdf = torch.randn(T, E), torch.rand(T, E) * (torch.rand(T, E) < 0.3)
    d = (torch.rand(T, E) < 0.15).float()
    v3 = torch.randn(T, E, 3)
    for b in (one, two):
        b.r.copy_(r), b.d.copy_(d), b.r01.copy_((torch.rand(T, E) < 0.05).float()), b.m01.fill_(1.0)
    two.r01.copy_(one.r01)
    two.rdf.copy_(rdf)
    two.v.copy_(v3)
    one.v.copy_(torch.stack([v3[..., 0] + v3[..., 1], v3[..., 2]], -1))
    ids = torch.tensor([1, 4])
    for b in (one, two):
        b.store_boot(3, ids, torch.zeros(2, 4))
    bv = torch.randn(2, 2)
    last3 = torch.randn(E, 3)
    b1 = one.gae_heads(torch.stack([last3[:, 0] + last3[:, 1], last3[:, 2]], -1), bv.sum(1), (1.0, 1.0), 0.95)
    b2 = two.gae_heads(last3, bv, (1.0, 1.0), 0.95)
    assert torch.allclose(b2.adv[:, :2].sum(1), b1.adv[:, 0], atol=1e-5)
    assert torch.allclose(b2.ret[:, :2].sum(1), b1.ret[:, 0], atol=1e-5)
    assert torch.allclose(b2.adv[:, 2], b1.adv[:, 1])
    # the deckfix head's rewards are the deck-fixing part only
    assert torch.allclose(b2.ret[:, 1] - b2.adv[:, 1], v3[..., 1].reshape(-1))
    # the policy's advantage: norm(A_src + A_deckfix) blended with norm(A_win)
    a = torch.randn(50, 3)
    valid = torch.ones(50, 3, dtype=torch.bool)
    valid[::7, 2] = False
    for alpha in (0.0, 0.3, 1.0):
        want = combine_adv(torch.stack([a[:, 0] + a[:, 1], a[:, 2]], 1), valid[:, [0, 2]], alpha, "blend")
        assert torch.allclose(combine_adv(a, valid, alpha, "blend"), want)


def _model(groups, **kw):
    mc = {"arch": "policy", "d_model": 32, "layers": 3, "heads": 4, "deck_emb": True, "value_bins": 64,
          "value_range": (-1.0, 31.0), "value_aux": [(51, -0.25, 12.25), (51, -0.01, 1.01)]}
    torch.manual_seed(0)
    return models._make({**mc, **kw}, groups).eval()


def test_trunk_aux_critic_heads():
    groups, x, _ = _obs()
    base = _model(groups)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    m = _model(groups, critic_stream=True, critic_fork=2, critic_ffn_dim=32, critic_stopgrad=True,
               critic_trunk_aux=True)
    missing = Net(m, None, None).load_weights(base.state_dict())
    assert any(k.startswith("cv.") for k in missing) and any(k.startswith("cstream.") for k in missing)
    assert set(m.value_heads_out()) == {"src", "deckfix", "win"}
    with torch.no_grad():
        ob, oc = base(x, extra=True), m(x, extra=True)
        for i in POLICY_OUTS:
            assert torch.allclose(ob[i], oc[i], atol=1e-5), i
        assert oc[1].shape[1] == 2 * ob[1].shape[1]
        # at init (copy): the critic's heads value every state as the shared heads do
        assert torch.allclose(m.value(oc[1]), base.value(ob[1]), atol=1e-4)
        assert torch.allclose(oc[1][:, m.v_width:], ob[1], atol=1e-5)   # (the shared heads, on the actor's readout)
        off = m(x, critic=False)[1]
        assert torch.equal(off[:, :m.v_width], off[:, m.v_width:])
    # the loss is the critic's + the shared heads'; with stopgrad only the shared part reaches the trunk
    m.train()
    tgt = torch.rand(x.shape[0], 3) * torch.tensor([10.0, 4.0, 1.0])
    _, v = m(x)
    lc = m._value_loss1(v[:, :m.v_width], tgt)
    lt = m._value_loss1(v[:, m.v_width:], tgt)
    assert torch.allclose(m.value_loss(v, tgt), lc + lt)
    lc.sum().backward(retain_graph=True)
    for n, p in m.named_parameters():
        if not n.startswith(("cstream.", "cv.")):
            assert p.grad is None or torch.count_nonzero(p.grad) == 0, n
    m.zero_grad()
    lt.sum().backward()
    assert m.enc.layers[0].linear1.weight.grad.abs().sum() > 0 and m.v[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None or not p.grad.any() for n, p in m.named_parameters() if n.startswith(("cstream.", "cv.")))


def test_config_of_the_experiment():
    c = parse([*TINY, *SRC, *TGT, "critic_stream=1", "critic_trunk_aux=1"])
    mc = models.model_config(c)
    assert mc["value_aux"] == [(51, -0.25, 12.25), (51, -0.01, 1.01)] and mc["critic_trunk_aux"]


def _rows(p):
    return list(csv.DictReader(open(p)))


def test_tiny_runs_of_both_arms(tmp_path):
    """Both arms in miniature (3 heads; B: critic stream + trunk aux, values from the value pass)."""
    base = [f"out_dir={tmp_path}", *TINY, "layers=2", *SRC, *TGT, "anneal_start=0", "anneal_end=2", "num_envs=16",
            "num_steps=32", "minibatch_size=128", f"total_steps={3 * 16 * 32}"]
    for name, extra in (("a", []), ("b", ["critic_stream=1", "critic_fork=8", "critic_ffn_dim=32", "critic_stopgrad=1",
                                          "critic_trunk_aux=1"])):
        main([*base, f"name={name}", *extra])
        rows = _rows(tmp_path / name / "log.csv")
        assert [float(r["alpha"]) for r in rows] == [0.0, 0.5, 1.0]
        for r in rows:
            for k in ("vl_src", "vl_deckfix", "vl_win", "ev_src", "ev_deckfix", "ev_win"):
                assert k in r and r[k] != "", k
            assert np.isfinite(float(r["vl_deckfix"])) and np.isfinite(float(r["vl_win"]))
        assert all((r["t_value_pass"] not in ("", "nan")) == (name == "b") for r in rows)


def test_separate_critic(tmp_path):
    """critic_separate: a second network of the actor's architecture gives the values; the policy is unchanged, the
    critic's loss reaches no actor parameter, a checkpoint without it loads (it starts as the actor), save / load."""
    groups, x, _ = _obs()
    base = _model(groups)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    m = _model(groups, critic_separate=True)
    assert m.sep is not None and m.sep.sep is None and m.sep.cstream is None
    n_actor = sum(p.numel() for k, p in m.named_parameters() if not k.startswith("sep."))
    assert sum(p.numel() for p in m.sep.parameters()) == n_actor   # (the same architecture)
    missing = Net(m, None, None).load_weights(base.state_dict())
    assert missing and all(k.startswith("sep.") for k in missing)
    assert all(not any(p is q for q in m.sep.parameters()) for p in m.parameters() if p not in set(m.sep.parameters()))
    with torch.no_grad():
        ob, oc = base(x, extra=True), m(x, extra=True)
        for i in POLICY_OUTS:
            assert torch.equal(ob[i], oc[i]), i
        assert torch.allclose(m.value(oc[1]), base.value(ob[1]), atol=1e-5)   # (copied from the actor)
        assert torch.allclose(m.critic_values(x), m.value(oc[1]), atol=1e-5)
        m.sep.v[2].weight.normal_()   # (a trained critic: only the values change)
        oc2 = m(x, extra=True)
        assert torch.equal(oc2[0], ob[0]) and not torch.allclose(m.value(oc2[1]), base.value(ob[1]), atol=1e-3)
        assert torch.equal(oc2[1][:, m.v_width:], ob[1])
    m.train()
    tgt = torch.rand(x.shape[0], 3) * torch.tensor([10.0, 4.0, 1.0])
    _, v = m(x)
    m._value_loss1(v[:, :m.v_width], tgt).sum().backward()
    for k, p in m.named_parameters():
        if not k.startswith("sep."):
            assert p.grad is None or torch.count_nonzero(p.grad) == 0, k
    assert m.sep.enc.layers[0].linear1.weight.grad.abs().sum() > 0
    mc = {"arch": "policy", "d_model": 32, "layers": 3, "heads": 4, "deck_emb": True, "value_bins": 64,
          "value_range": (-1.0, 31.0), "value_aux": [(51, -0.25, 12.25), (51, -0.01, 1.01)], "critic_separate": True}
    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "model.pt")
    m2, _ = models.load(tmp_path / "model.pt", groups)
    with torch.no_grad():
        assert torch.equal(m2.eval()(x)[1], m.eval()(x)[1])


def test_tiny_run_separate_critic(tmp_path):
    base = [f"out_dir={tmp_path}", *TINY, "layers=2", *SRC, *TGT, "anneal_start=0", "anneal_end=2", "num_envs=16",
            "num_steps=32", "minibatch_size=128", f"total_steps={3 * 16 * 32}", "name=c", "critic_separate=1"]
    main(base)
    rows = _rows(tmp_path / "c" / "log.csv")
    assert len(rows) == 3 and all(r["t_value_pass"] not in ("", "nan") for r in rows)
    assert all(np.isfinite(float(r["vl_win"])) for r in rows)
    ck = torch.load(tmp_path / "c" / "ckpt.pt", weights_only=False)
    assert any(k.startswith("sep.") for k in ck["model"]) and ck["config"]["critic_separate"]
