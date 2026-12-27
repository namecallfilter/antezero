"""Tests for the critic stream (critic_stream=1; models/critic_stream.py) and PPO's value pass."""
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from antezero_agent import models
from antezero_agent.algorithms.ppo import PPO
from antezero_agent.algorithms.rollout import RolloutBuffer
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models import Net
from antezero_agent.models.critic_stream import CriticStream
from antezero_agent.models.policy import Policy
from antezero_agent.speed import toolchain_problem

D, LAYERS, HEADS = 32, 3, 4
POLICY_OUTS = (0, 2, 3, 5, 6)   # forward(extra=True): logits, hand_h, sel_h, joker_h, ro (1: value, 4: hand info)
_OBS = {}


def _obs(n=12, steps=40):
    """Varied real observations (random legal play), with masks."""
    if n not in _OBS:
        env = BalatroVecEnv(n, threads=1, obs_hide_face_down=True)
        o, info = env.reset()
        g = torch.Generator().manual_seed(0)
        for _ in range(steps):
            m = torch.from_numpy(info["action_mask"]).bool()
            a = torch.multinomial(m.float(), 1, generator=g).squeeze(1).numpy()
            o, *_, info = env.step(a)
        x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
        _OBS[n] = env.groups, x, torch.from_numpy(info["action_mask"]).bool()
    return _OBS[n]


def _base(groups, seed=0, **kw):
    torch.manual_seed(seed)
    m = Policy(groups, d=D, layers=LAYERS, heads=HEADS, value_bins=11, value_range=(0.0, 1.0), **kw).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():   # (zero-init heads would hide wiring mistakes)
            if not n.startswith("cstream."):
                p.add_(torch.randn_like(p) * 0.05)
    return m


def _pair(groups, base_kw=None, **kw):
    """(a model without a critic stream, the same weights with one: added by load_weights, as from a checkpoint)."""
    base = _base(groups, **(base_kw or {}))
    crit = Policy(groups, d=D, layers=LAYERS, heads=HEADS, value_bins=11, value_range=(0.0, 1.0), critic_stream=True,
                  **(base_kw or {}), **kw).eval()
    missing = Net(crit, None, None).load_weights(base.state_dict())
    assert missing and all(k.startswith("cstream.") for k in missing)
    return base, crit


CONFIGS = [dict(critic_fork=f, critic_ffn_dim=fd, critic_attn_map=am, critic_stopgrad=sg, critic_sdpa=sd)
           for f in (1, 3) for fd in (D, 4 * D) for am in ("shared", "own") for sg in (True, False)
           for sd in (("fused", "split", "materialize") if am == "shared" else ("fused",))]


@pytest.mark.parametrize("kw", CONFIGS, ids=lambda k: "-".join(str(v) for v in k.values()))
def test_policy_unchanged_and_copy_init_values_as_the_actor(kw):
    groups, x, _ = _obs()
    base, crit = _pair(groups, **kw)
    with torch.no_grad():
        ob, oc = base(x, extra=True), crit(x, extra=True)
    for i in POLICY_OUTS:
        if kw["critic_sdpa"] != "split" and kw["critic_attn_map"] == "shared":   # (the actor's attention output from
            # the fused call / the materialised probabilities: equal to rounding; split and own: the encoder's own call)
            assert torch.allclose(ob[i], oc[i], atol=1e-5, rtol=1e-5), i
        else:
            assert torch.equal(ob[i], oc[i]), i
    # copy init: h_c == h_a at every critic layer, so the critic's value is the actor-stream value head's
    assert torch.allclose(ob[1], oc[1], atol=1e-5), (ob[1] - oc[1]).abs().max()


def test_fused_policy_outputs_bit_identical_on_this_backend_report():
    """(Informational: whether the fused call's actor half is bit-identical here; the allclose test above is the
    requirement for fused. split / materialize are exact.)"""
    groups, x, _ = _obs()
    base, crit = _pair(groups, critic_sdpa="fused", critic_stopgrad=False)
    with torch.no_grad():
        ob, oc = base(x, extra=True), crit(x, extra=True)
    print("fused bit-identical:", all(torch.equal(ob[i], oc[i]) for i in POLICY_OUTS))


def test_policy_unchanged_in_training_mode_with_grad():
    groups, x, _ = _obs()
    for sd in ("split",):
        base, crit = _pair(groups, critic_sdpa=sd, critic_stopgrad=True)
        base.train(), crit.train()
        ob, oc = base(x, extra=True), crit(x, extra=True)
        for i in POLICY_OUTS:
            assert torch.equal(ob[i], oc[i]), (sd, i)


def test_critic_off_is_exactly_the_model_without_it():
    groups, x, _ = _obs()
    base, crit = _pair(groups)
    with torch.no_grad():
        crit.cstream.layers[0].linear2.weight.normal_()   # (a trained critic: off, nothing of it is read)
        ob, oc = base(x, extra=True), crit(x, extra=True, critic=False)
    for i in range(7):
        if i != 4:
            assert torch.equal(ob[i], oc[i]), i


def test_act_does_not_run_the_critic_stream(monkeypatch):
    groups, x, mask = _obs()
    _, crit = _pair(groups)
    calls = []
    orig = crit.cstream.encode
    monkeypatch.setattr(crit.cstream, "encode", lambda *a, **k: calls.append(k.get("run")) or orig(*a, **k))
    spec = torch.zeros(x.shape[0], 8, 3, dtype=torch.long)
    hctx = torch.zeros(x.shape[0], 64, dtype=torch.int32)
    try:
        crit.act(x, mask & ~_card_verbs(crit), spec, hctx)
    except Exception:   # noqa: BLE001  (the card picker's inputs are synthetic; only the encoder call matters)
        pass
    assert calls and not any(calls)
    crit(x)
    assert calls[-1] is True


def _card_verbs(m):
    return (m.sel_vmap >= 0)[None, :]


@pytest.mark.parametrize("kw", [dict(critic_attn_map="shared", critic_sdpa=s) for s in ("fused", "split", "materialize")]
                         + [dict(critic_attn_map="own")])
@pytest.mark.parametrize("ffn", [D, 4 * D])
def test_stopgrad_sends_no_value_gradient_into_the_actor(kw, ffn):
    groups, x, _ = _obs()
    _, crit = _pair(groups, critic_stopgrad=True, critic_ffn_dim=ffn, **kw)
    crit.train()
    _, v = crit(x)
    crit.value_loss(v, torch.rand(x.shape[0])).sum().backward()
    actor = [(n, p) for n, p in crit.named_parameters() if not models.is_value_param(n, crit)]
    assert actor
    for n, p in actor:
        assert p.grad is None or torch.count_nonzero(p.grad) == 0, n
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in crit.named_parameters()
               if n.startswith("cstream."))


def test_without_stopgrad_the_value_gradient_reaches_the_trunk():
    groups, x, _ = _obs()
    for sd in ("fused", "split", "materialize"):
        _, crit = _pair(groups, critic_stopgrad=False, critic_sdpa=sd)
        crit.train()
        _, v = crit(x)
        crit.value_loss(v, torch.rand(x.shape[0])).sum().backward()
        a = crit.enc.layers[-1].self_attn
        assert a.in_proj_weight.grad is not None and a.in_proj_weight.grad[:2 * D].abs().sum() > 0, sd   # (Q / K)
        assert crit.enc.layers[0].linear1.weight.grad.abs().sum() > 0


def _qkv(Bn=5, h=3, L=9, dh=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k, va, vc = (torch.randn(Bn, h, L, dh, generator=g, dtype=torch.float64) for _ in range(4))
    lens = torch.tensor([9, 4, 1, 7, 6])[:Bn]
    keep = torch.arange(L)[None] < lens[:, None]
    return q, k, va, vc, keep


@pytest.mark.parametrize("mask_kind", ["padding", "full"])
@pytest.mark.parametrize("stopgrad", [False, True])
def test_fused_sdpa_equals_materialised_probabilities(mask_kind, stopgrad):
    """One SDPA call on [V_a, V_c] (fused) == P V_a, P V_c with P = softmax(Q K^T / sqrt(dh)) materialised, with
    padding (some rows of 1 real key) and a full (B, 1, L, L) mask; gradients too (stopgrad: none into Q / K from the
    critic's half)."""
    q, k, va, vc, keep = _qkv()
    if mask_kind == "padding":
        mask = keep[:, None, None, :]
    else:   # (queries x keys: like readout_readonly / value_token masks, each query keeps >= 1 key)
        g = torch.Generator().manual_seed(1)
        mask = (keep[:, None, :] & (torch.rand(5, 9, 9, generator=g) < 0.7)) | torch.eye(9, dtype=torch.bool)[None]
        mask = mask[:, None]
    cs = CriticStream(24, 2, 3, fork=1, stopgrad=stopgrad).double()
    outs, grads = {}, {}
    for mode in ("fused", "split", "materialize"):
        cs.sdpa = mode
        t = [z.clone().requires_grad_() for z in (q, k, va, vc)]
        oa, oc = cs._attend(*t, mask)
        w = torch.linspace(-1, 1, oa.numel(), dtype=torch.float64).view_as(oa)
        ((oa * w).sum() + (oc * w.flip(-1)).sum()).backward()
        outs[mode], grads[mode] = (oa.detach(), oc.detach()), [z.grad for z in t]
    for mode in ("fused", "split"):
        for a, b in zip(outs[mode], outs["materialize"]):
            assert torch.allclose(a, b, atol=1e-10)
        for a, b in zip(grads[mode], grads["materialize"]):
            assert torch.allclose(a, b, atol=1e-9)
    # stopgrad: the Q / K gradient is the actor half's alone
    if stopgrad:
        t = [z.clone().requires_grad_() for z in (q, k, va)]
        oa = F.scaled_dot_product_attention(*t, attn_mask=mask)
        w = torch.linspace(-1, 1, oa.numel(), dtype=torch.float64).view_as(oa)
        (oa * w).sum().backward()
        assert torch.allclose(grads["fused"][0], t[0].grad, atol=1e-10)
        assert torch.allclose(grads["fused"][1], t[1].grad, atol=1e-10)


def test_fused_no_grad_with_stopgrad_is_one_call(monkeypatch):
    q, k, va, vc, keep = _qkv()
    cs = CriticStream(24, 2, 3, fork=1, stopgrad=True, sdpa="fused").double()
    n = []
    orig = F.scaled_dot_product_attention
    monkeypatch.setattr(F, "scaled_dot_product_attention", lambda *a, **kw: n.append(a[2].shape[-1]) or orig(*a, **kw))
    with torch.no_grad():
        cs._attend(q, k, va, vc, keep[:, None, None, :])
    assert n == [16]


def test_fresh_init_and_ffn_add_rules():
    groups, x, _ = _obs()
    base, crit = _pair(groups, critic_stream_init="fresh")
    with torch.no_grad():
        ob, oc = base(x), crit(x)
    assert torch.allclose(ob[0], oc[0], atol=1e-5) and not torch.allclose(ob[1], oc[1], atol=1e-4)
    for cl in crit.cstream.layers:
        assert not cl.out_proj.weight.any() and not cl.linear2.weight.any()
    assert crit.cstream.ffn_add   # (auto: critic_ffn_dim d != 4 d)
    _, c4 = _pair(groups, critic_ffn_dim=4 * D)
    assert not c4.cstream.ffn_add and torch.equal(c4.cstream.layers[-1].linear2.weight, c4.enc.layers[-1].linear2.weight)
    with pytest.raises(ValueError):
        Policy(groups, d=D, layers=LAYERS, heads=HEADS, critic_stream=True, critic_ffn_add="0")


def test_readout_split_reads_the_value_readouts_from_the_stream():
    """With several readout tokens (readout_mode split), the value head reads the stream at the value readouts'
    positions (the last layer's rows gather)."""
    groups, x, _ = _obs()
    kw = dict(readout_tokens=3, readout_mode="split", value_readouts=2)
    base, crit = _pair(groups, base_kw=kw)
    with torch.no_grad():
        ob, oc = base(x, extra=True), crit(x, extra=True)
    for i in POLICY_OUTS:
        assert torch.allclose(ob[i], oc[i], atol=1e-5), i
    assert torch.allclose(ob[1], oc[1], atol=1e-5)


def test_checkpoint_without_a_critic_stream_loads_and_saves(tmp_path):
    groups, x, _ = _obs()
    base, crit = _pair(groups, critic_fork=2)
    mc = {"arch": "policy", "d_model": D, "layers": LAYERS, "heads": HEADS, "deck_emb": False, "value_bins": 11,
          "value_range": (0.0, 1.0), "critic_stream": True, "critic_fork": 2}
    torch.save({"model": crit.state_dict(), "config": mc}, tmp_path / "model.pt")
    m2, _ = models.load(tmp_path / "model.pt", groups)
    with torch.no_grad():
        assert torch.equal(m2.eval()(x)[1], crit(x)[1])


def test_value_pass_fills_the_buffer_with_the_critic_values():
    groups, x, _ = _obs()
    _, crit = _pair(groups)
    with torch.no_grad():
        crit.cstream.layers[-1].linear2.weight.normal_()   # (so critic and actor-stream values differ)
    T, E = 3, 4
    ppo = PPO.__new__(PPO)
    ppo.model, ppo.dev, ppo.amp = crit, torch.device("cpu"), False
    ppo.cfg = type("C", (), {"value_pass_batch": 5})()
    ppo.buffer = RolloutBuffer(T, E, x.shape[1], 10, ppo.dev, ppo.dev)
    ppo.buffer.x.copy_(x.view(T, E, -1))
    assert ppo.needs_value_pass()
    crit.train()
    ppo.value_pass()
    assert crit.training
    with torch.no_grad():
        want = crit.eval().value(crit(x)[1])
    assert torch.allclose(ppo.buffer.v.view(-1), want, atol=1e-6)
    crit.critic_rollout = True
    assert not ppo.needs_value_pass()


def test_config_checks():
    from antezero_agent.config import parse
    c = parse(["critic_stream=1", "critic_fork=4", "critic_ffn_dim=384"])
    mc = models.model_config(c)
    assert mc["critic_stream"] and mc["critic_fork"] == 4 and mc["critic_ffn_dim"] == 384
    for bad in (["critic_stream=1", "critic_fork=0"], ["critic_stream=1", "critic_attn_map=x"],
                ["critic_stream=1", "critic_expert=1"], ["critic_stream=1", "critic_ffn_add=0"]):
        with pytest.raises(SystemExit):
            parse(bad)


# (inductor on CUDA in training; where inductor can't build its kernels, aot_eager still checks dynamo tracing and the
# AOT autograd graph. AZ_COMPILE_BACKEND overrides the choice)
BACKEND = os.environ.get("AZ_COMPILE_BACKEND") or ("aot_eager" if toolchain_problem() else "inductor")


def test_compiled_rows_match_eager():
    if os.environ.get("AZ_SKIP_COMPILE_TEST"):
        pytest.skip("AZ_SKIP_COMPILE_TEST")
    groups, x, _ = _obs()
    _, crit = _pair(groups, critic_stopgrad=True)
    with torch.no_grad():
        want = crit(x, extra=True)
        cf = torch.compile(crit._rows, dynamic=True, backend=BACKEND)
        got = cf(x, True, None, True)
        got_off = cf(x, True, None, False)
    assert torch.allclose(want[1], got[1], atol=1e-4) and torch.allclose(want[0], got[0], atol=1e-4)
    assert torch.allclose(want[0], got_off[0], atol=1e-4)
    crit.train()
    cf_t = torch.compile(crit._rows, dynamic=True, backend=BACKEND)
    out = cf_t(x, True, None, True)
    crit.value_loss(out[1], torch.rand(x.shape[0])).sum().backward()
    assert crit.cstream.layers[0].v_proj.weight.grad is not None
    for n, p in crit.named_parameters():   # (compiled: exact zeros, eager: None)
        if not models.is_value_param(n, crit):
            assert p.grad is None or torch.count_nonzero(p.grad) == 0, n


CK = Path(os.environ.get("AZ_117E_CKPT", "/nonexistent"))


@pytest.mark.skipif(not CK.exists(), reason="AZ_117E_CKPT: 117e's ckpt_u10000.pt")
def test_117e_checkpoint_gets_a_critic_stream():
    groups, x, _ = _obs()
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    base = models._make(ck["config"], groups).eval()
    base.load_state_dict(ck["model"])
    for kw in (dict(critic_fork=8), dict(critic_fork=4), dict(critic_fork=8, critic_ffn_dim=1536, critic_attn_map="own")):
        m = models._make({**ck["config"], "critic_stream": True, **kw}, groups).eval()
        missing = Net(m, None, None).load_weights(ck["model"])
        assert missing and all(k.startswith("cstream.") for k in missing)
        with torch.no_grad():
            ob, oc = base(x, extra=True), m(x, extra=True)
        for i in POLICY_OUTS:
            assert torch.allclose(ob[i], oc[i], atol=1e-4), (kw, i)
        assert torch.allclose(base.value(ob[1]), m.value(oc[1]), atol=1e-4), kw
        n = sum(p.numel() for k, p in m.named_parameters() if k.startswith("cstream."))
        print(kw, f"critic stream params {n / 1e6:.2f}M")


def test_warm_start_keeps_the_optimizer_state_of_the_actor():
    """A critic stream added at warm start: the checkpoint's optimizer state is loaded for every parameter it had
    (they are a prefix of each group: the stream is registered last); the stream's start with none."""
    from antezero_agent.algorithms.optim import build_optimizer
    from antezero_agent.config import parse
    groups, x, _ = _obs()
    cfg = parse(["fast_opt=0"])
    base, crit = _pair(groups)
    base.train()
    opt0, _ = build_optimizer(base, cfg, torch.device("cpu"))
    _, v = base(x)
    base.value_loss(v, torch.rand(x.shape[0])).sum().backward()
    opt0.step()
    opt1, _ = build_optimizer(crit, cfg, torch.device("cpu"))
    assert opt1.load_state_dict_prefix(opt0.state_dict())
    old = dict(base.named_parameters())
    for o0, o1 in zip(opt0.opts, opt1.opts):
        for p1 in [p for g in o1.param_groups for p in g["params"]]:
            name = next(n for n, q in crit.named_parameters() if q is p1)
            if name.startswith("cstream."):
                assert p1 not in o1.state
            elif old[name] in o0.state:
                for k, t in o0.state[old[name]].items():
                    assert torch.equal(torch.as_tensor(t), torch.as_tensor(o1.state[p1][k])), (name, k)
    _, v = crit.train()(x)
    crit.value_loss(v, torch.rand(x.shape[0])).sum().backward()
    opt1.step()   # (steps with the mixed state)
    _, opt_bad = base, build_optimizer(_base(groups, readout_tokens=2), cfg, torch.device("cpu"))[0]
    assert not opt_bad.load_state_dict_prefix([{"state": {}, "param_groups": []}] * len(opt_bad.opts))
