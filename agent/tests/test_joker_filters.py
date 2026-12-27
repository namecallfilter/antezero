"""Joker-trigger filters (joker_filters): the action ids, the env's hand context, the model's zero-init equivalence
and a rollout whose filtered picks the env always accepts."""
import numpy as np
import torch

from antezero_agent.algorithms.collector import obs_tensor, policy_inputs
from antezero_agent.env import ACTIONS, HS_CTX, BalatroVecEnv
from antezero_agent.models.policy import Policy, action_table

TRIGGER = [ACTIONS.index(f"TRIGGER_JOKER_{i}") for i in range(20)]
JOKER_COLS = (20, 21)   # the joker rows' triggerable / in-filter columns


def _env(n=16, filters=True, seed=0):
    kw = dict(joker_filters=True, joker_filter_sels=512) if filters else {}
    return BalatroVecEnv(n, threads=4, seed_start=seed, **kw)


def _inputs(env, o, info):
    dev = torch.device("cpu")
    return policy_inputs(obs_tensor(env, dev), o, info, dev)


def test_trigger_ids_keep_their_place():
    # The ids RLBalatro names JOKER_FRONT_i, scored by the same verb head column as before.
    assert TRIGGER == list(range(TRIGGER[0], TRIGGER[0] + 20))
    verb, slot, _ = action_table()
    assert {verb[a] for a in TRIGGER} == {9} and [slot[a] for a in TRIGGER] == list(range(20))


def test_hand_context_width():
    assert _env(2, filters=False)._hctx.shape == (2, HS_CTX)
    assert _env(2)._hctx.shape == (2, HS_CTX + 3 + 2 * 512)


def _models(groups):
    torch.manual_seed(0)
    off = Policy(groups, d=32, layers=1, heads=2)
    on = Policy(groups, d=32, layers=1, heads=2, joker_filters=True)
    assert off.state_dict().keys() == on.state_dict().keys(), "no new parameters"
    on.load_state_dict(off.state_dict())
    return off.eval(), on.eval()


def test_zero_init_equivalence():
    env = _env(32)
    off, on = _models(env.groups)
    o, info = env.reset()
    for _ in range(40):
        x, mask, spec_t, hctx_t, _ = _inputs(env, o, info)
        jr = off.part(x, "jokers")
        # The joker columns are written (triggerable bits are common), and the zero input columns of `num` hide them.
        cols = jr[..., list(JOKER_COLS)]
        assert torch.equal(cols, cols.clamp(0, 1))
        x0 = x.clone()
        off_cols = x0[:, off.g["jokers"][0]:off.g["jokers"][0] + 20 * off.cf].view(-1, 20, off.cf)
        off_cols[..., list(JOKER_COLS)] = 0
        with torch.no_grad():
            lo, _ = off(x0)
            ln, _ = on(x)
            assert torch.allclose(lo, ln, atol=1e-6), "the filter columns change the logits"
            out = on(x, extra=True)
            plain = mask.clone()
            plain[:, TRIGGER] = False
            lp_off, _ = off.action_dist(out[0], out[6], plain)
            lp_on, _ = on.action_dist(out[0], out[6], plain)
            assert torch.equal(lp_off, lp_on), "without a legal filter the distributions are the same"
            # With filters legal, P(filter) = sigmoid(gate bias) for the zero gate, the rest as before.
            rows = mask[:, TRIGGER].any(1) & (plain.any(1))
            if rows.any():
                lp, _ = on.action_dist(out[0], out[6], mask)
                p_gate = lp[rows][:, TRIGGER].exp().sum(1)
                assert torch.allclose(p_gate, torch.sigmoid(torch.tensor(-4.0)).expand_as(p_gate), atol=1e-5)
                rest = (lp[rows].exp() * plain[rows]) / (1 - p_gate[:, None])
                assert torch.allclose(rest, lp_off[rows].exp() * plain[rows], atol=1e-5)
        with torch.no_grad():
            a, _, _, pk, _, _ = off.act(x, plain, spec_t, hctx_t)
        o, _, _, _, info = env.step((a.numpy().astype(np.int32), pk.numpy().astype(np.int32)))


def test_rollout_under_filters_is_legal():
    """A model that uses the filters often: every step it takes, filtered picks included, the env accepts."""
    env = _env(64, seed=7)
    torch.manual_seed(1)
    model = Policy(env.groups, d=32, layers=1, heads=2, joker_filters=True, joker_filter_gate_bias=2.0).eval()
    o, info = env.reset()
    n_filter = n_filtered = 0
    for _ in range(400):
        x, mask, spec_t, hctx_t, hctx_np = _inputs(env, o, info)
        active = hctx_np[:, HS_CTX] != 0
        with torch.no_grad():
            a, _, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np)
        a = a.numpy()
        n_filter += int(np.isin(a, TRIGGER).sum())
        n_filtered += int((active & ~np.isin(a, TRIGGER)).sum())
        o, _, _, _, info = env.step((a.astype(np.int32), pk.numpy().astype(np.int32)))
        assert not info["illegal"].any(), "the env refused a step the model's masks allowed"
    assert n_filter > 150 and n_filtered > 150, (n_filter, n_filtered)


def test_the_ensemble_eval_picks_under_the_filter():
    """eval_bench's ensemble picks a model's cards as the model's own greedy act does, filter included."""
    from antezero_agent.eval_bench import _pick_for
    env = _env(64, seed=7)
    torch.manual_seed(1)
    model = Policy(env.groups, d=32, layers=1, heads=2, joker_filters=True, joker_filter_gate_bias=2.0).eval()
    o, info = env.reset()
    n_filtered = 0
    for _ in range(150):
        x, mask, spec_t, hctx_t, hctx_np = _inputs(env, o, info)
        with torch.no_grad():
            a, _, _, pk, spec, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, greedy=True)
            got = _pick_for(model, model(x, extra=True), a, spec_t, hctx_t, hctx_np, False)
            assert torch.equal(got, pk)
            n_filtered += int(((hctx_np[:, HS_CTX] != 0) & (spec[:, 2] > 0).numpy()).sum())
            a, _, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np)   # (sampled play opens filters more often)
        o, _, _, _, info = env.step((a.numpy().astype(np.int32), pk.numpy().astype(np.int32)))
    assert n_filtered > 30, n_filtered
