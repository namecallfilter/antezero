"""Tests for the critic expert (critic_expert / critic_kv_stopgrad / critic_privileged; models/critic.py)."""
import numpy as np
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models import Net
from antezero_agent.models.policy import Policy

D = 32
POLICY_OUTS = (0, 2, 3, 5, 6)   # forward(extra=True): logits, hand_h, sel_h, joker_h, ro (1: value, 4: hand info)


def _obs(n=12, steps=40, priv=False):
    """Varied real observations (random legal play) (+ the env's privileged columns)."""
    env = BalatroVecEnv(n, threads=1, obs_hide_face_down=True)
    o, info = env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        m = torch.from_numpy(info["action_mask"]).bool()
        a = torch.multinomial(m.float(), 1, generator=g).squeeze(1).numpy()
        o, *_, info = env.step(a)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    if priv:
        p = np.zeros((n, env._core.privileged_len), np.float32)
        env._core.privileged_all(p)
        x = torch.cat([x, torch.from_numpy(p)], 1)
    return env.groups, x


def _model(groups, seed=0, **kw):
    torch.manual_seed(seed)
    m = Policy(groups, d=D, layers=2, heads=2, value_bins=11, value_range=(0.0, 1.0), **kw).eval()
    with torch.no_grad():
        for p in m.parameters():   # (zero-init heads would hide wiring mistakes)
            p.add_(torch.randn_like(p) * 0.05)
    return m


def _base_and_critic(groups, **kw):
    base = _model(groups)
    crit = Policy(groups, d=D, layers=2, heads=2, value_bins=11, value_range=(0.0, 1.0), critic_expert=True,
                  **kw).eval()
    Net(crit, None, None).load_weights(base.state_dict())
    return base, crit


def test_privileged_columns_from_the_env():
    groups, x = _obs(8, 60, priv=True)
    p = x[:, 8283 + 44:]
    assert p.shape[1] == 16 * 39 + 2
    rows = p[:, :16 * 39].reshape(-1, 16, 39)
    in_blind = p[:, 16 * 39] > 0
    assert (rows[~in_blind] == 0).all()                    # the pile is shown only while a blind is played
    assert (p[:, 16 * 39 + 1] > 0).all()                   # the next boss, always
    if in_blind.any():
        assert (rows[in_blind][:, 0, 0] > 0).all()         # (a played blind has a draw pile)


MODES = [dict(critic_ffn=f, critic_attn=a) for f in ("replace", "add") for a in ("shared", "own_qo", "own")]


@pytest.mark.parametrize("kw", [{}, dict(critic_kv_stopgrad=True)] + MODES)
def test_policy_unchanged_and_init_copies_the_value_head(kw):
    groups, x = _obs()
    base, crit = _base_and_critic(groups, **kw)
    with torch.no_grad():
        ob, oc = base(x, extra=True), crit(x, extra=True)
    for i in POLICY_OUTS:
        assert torch.equal(ob[i], oc[i]), i
    # copied from the actor: the value token's state is the readout's, so the value is the checkpoint's
    assert torch.allclose(ob[1], oc[1], atol=1e-5)


def test_fresh_ffn_init_changes_only_the_value():
    groups, x = _obs()
    base, crit = _base_and_critic(groups, critic_ffn_init="fresh")
    with torch.no_grad():
        ob, oc = base(x, extra=True), crit(x, extra=True)
    for i in POLICY_OUTS:
        assert torch.equal(ob[i], oc[i]), i
    assert not torch.allclose(ob[1], oc[1], atol=1e-4)
    assert not torch.equal(crit.critic.linear1[0].weight, base.enc.layers[0].linear1.weight)
    assert torch.equal(crit.critic.norm1[0].weight, base.enc.layers[0].norm1.weight)


def test_privileged_tokens_are_invisible_to_the_policy():
    groups, x = _obs(priv=True)
    base, crit = _base_and_critic(groups, critic_privileged=True)
    with torch.no_grad():
        crit.critic.draw_pos.add_(torch.randn_like(crit.critic.draw_pos))
        oc = crit(x, extra=True)
        ob = base(x[:, :8283 + 44], extra=True)
        x2 = x.clone()
        n = crit.n_priv
        x2[:, -n:-2] = torch.randint(0, 5, x2[:, -n:-2].shape).float()   # other draw piles
        x2[:, -n + 1::39][:, :16] = 1.0
        x2[:, -1] = torch.randint(1, 30, (x.shape[0],)).float()           # another next boss
        oc2 = crit(x2, extra=True)
    for i in POLICY_OUTS:
        assert torch.equal(ob[i], oc[i]), i
        assert torch.equal(oc[i], oc2[i]), i
    assert not torch.allclose(oc[1], oc2[1])


def test_len_buckets_give_the_same_outputs():
    groups, x = _obs(priv=True)
    _, crit = _base_and_critic(groups, critic_privileged=True)
    with torch.no_grad():
        a = crit(x, extra=True)
        crit.len_buckets, crit.len_round = 3, 4
        b = crit(x, extra=True)
    for i in (0, 1, 6):   # (hand_h / sel_h / joker_h rows of absent cards read padding, which L changes)
        assert torch.allclose(a[i], b[i], atol=1e-5), i


def _value_grads(crit, x):
    crit.train()
    _, v = crit(x)
    crit.value_loss(v, torch.rand(x.shape[0])).mean().backward()
    return {n: p.grad for n, p in crit.named_parameters()}


@pytest.mark.parametrize("priv", [False, True])
def test_stopgrad_sends_no_value_gradient_into_the_policy(priv):
    groups, x = _obs(priv=priv)
    _, crit = _base_and_critic(groups, critic_kv_stopgrad=True, critic_privileged=priv)
    g = _value_grads(crit, x)
    for n, gr in g.items():
        if models.is_value_param(n, crit):
            continue
        assert gr is None or not gr.abs().any(), n
    assert g["critic.linear1.0.weight"].abs().any() and g["critic.token"].abs().any()
    if priv:
        assert g["critic.draw_pos"].abs().any()


def test_without_stopgrad_the_value_trains_the_trunk():
    groups, x = _obs()
    _, crit = _base_and_critic(groups)
    g = _value_grads(crit, x)
    assert g["enc.layers.0.self_attn.in_proj_weight"].abs().any()
    assert g["enc.layers.0.linear1.weight"].abs().any()    # (through the game tokens' keys / values)
    assert g["critic.linear1.1.weight"].abs().any()


def test_config_and_checkpoint_round_trip(tmp_path):
    cfg = parse(["d_model=32", "layers=2", "heads=2", "critic_expert=1", "critic_kv_stopgrad=1",
                 "critic_privileged=1", "critic_priv_draw=8"])
    mc = models.model_config(cfg)
    assert mc["critic_expert"] and mc["critic_priv_draw"] == 8
    groups, _ = _obs(2, 1)
    m = models._make(mc, groups)
    assert m.critic is not None and m.critic.priv_draw == 8 and m.n_priv == 16 * 39 + 2
    torch.save({"model": m.state_dict(), "config": mc}, tmp_path / "model.pt")
    m2, _ = models.load(tmp_path, groups)
    assert all(torch.equal(m.state_dict()[k], m2.state_dict()[k]) for k in m.state_dict())
    with pytest.raises(SystemExit):
        parse(["critic_kv_stopgrad=1"])
    with pytest.raises(SystemExit):
        parse(["critic_expert=1", "readout_tokens=2", "readout_mode=value_token"])


@pytest.mark.parametrize("attn", ["own_qo", "own"])
@pytest.mark.parametrize("priv", [False, True])
def test_fully_separate_critic_shares_nothing_with_the_actor(attn, priv):
    """stopgrad + own attention + replace: the actor gets exactly zero gradient (not even a zero tensor through a
    shared weight: every actor parameter's grad stays None) and the critic shares no parameter with it."""
    groups, x = _obs(priv=priv)
    _, crit = _base_and_critic(groups, critic_kv_stopgrad=True, critic_privileged=priv, critic_attn=attn,
                               critic_ffn="replace")
    g = _value_grads(crit, x)
    for n, gr in g.items():
        if not models.is_value_param(n, crit):
            assert gr is None, n
    crit_ids = {id(p) for p in crit.critic.parameters()} | {id(p) for p in crit.v.parameters()}
    actor_ids = {id(p) for n, p in crit.named_parameters() if not models.is_value_param(n, crit)}
    assert not crit_ids & actor_ids
    assert g["critic.q_proj.0.weight"].abs().any() and g["critic.o_proj.1.weight"].abs().any()
    if attn == "own":
        assert g["critic.kv_proj.0.weight"].abs().any()


@pytest.mark.parametrize("ffn", ["replace", "add"])
def test_value_gradient_into_the_actor_ffns_without_stopgrad(ffn):
    groups, x = _obs()
    _, crit = _base_and_critic(groups, critic_ffn=ffn, critic_attn="own_qo")
    g = _value_grads(crit, x)
    # without stopgrad the value reaches the actor's FFNs through the next layers' game keys / values in both modes
    # (so not the last layer's); add also runs the value token through them, so the last layer's FFN trains too
    assert g["enc.layers.0.linear2.weight"].abs().any()
    last = g["enc.layers.1.linear2.weight"]
    assert (last is not None and last.abs().any()) == (ffn == "add")
    assert g["critic.linear2.0.weight"].abs().any()
