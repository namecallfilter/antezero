"""ent_exclude: the entropy bonus renormalised over the legal non-excluded actions (models/policy.py
Policy._entropy_excl), no pick entropy on rows that took an excluded action, and the exact old entropy without it."""
import pytest
import torch

from antezero_agent.config import parse
from antezero_agent.env import ACTIONS, BalatroVecEnv
from antezero_agent.models.policy import Policy

REORDER = ACTIONS.index("REORDER_JOKERS")
TRIGGER = [ACTIONS.index(f"TRIGGER_JOKER_{i}") for i in range(20)]
B, A = 64, len(ACTIONS)


@pytest.fixture(scope="module")
def groups():
    return BalatroVecEnv(1, threads=1).groups


def _model(groups, filters):
    torch.manual_seed(0)
    m = Policy(groups, d=32, layers=1, heads=2, joker_filters=filters)
    with torch.no_grad():   # (a gate that is not all zeros)
        m.jmove_gate.weight.normal_(0, 0.5), m.jmove_gate.bias.fill_(0.3)
    return m


def _inputs(seed=1, jm=True):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, A, generator=g) * 2
    ro = torch.randn(B, 32, generator=g)
    mask = torch.rand(B, A, generator=g) < 0.3
    mask[:, REORDER] = True
    if not jm:
        mask[:, TRIGGER] = False
    return logits, ro, mask


@pytest.mark.parametrize("filters", [False, True])
@pytest.mark.parametrize("kinds", ["reorder_jokers", "reorder_jokers,trigger_joker", "trigger_joker", "play,buy",
                                   "reorder_jokers,joker_right,trigger_joker,joker_back"])
def test_excluded_logits_get_exactly_zero_gradient(groups, filters, kinds):
    m = _model(groups, filters)
    excl = m.set_ent_exclude(kinds)
    assert excl and set(excl) == {a for a in ACTIONS if m.ent_excl[ACTIONS.index(a)]}
    logits, ro, mask = _inputs()
    logits.requires_grad_(True)
    _, ent = m.action_dist(logits, ro, mask)
    assert torch.isfinite(ent).all() and (ent >= -1e-6).all()
    ent.sum().backward()
    g = logits.grad
    assert torch.equal(g[:, m.ent_excl], torch.zeros_like(g[:, m.ent_excl]))
    assert g[:, ~m.ent_excl].abs().sum() > 0   # (the others still get one)
    if m.ent_excl[m.jmove_mask].all():   # (every jmove action out: the gate is out of the entropy too)
        assert m.jmove_gate.weight.grad is None or not m.jmove_gate.weight.grad.any()


def test_value_is_the_renormalised_distributions_entropy(groups):
    # Without joker_filters the gate structure is an exact factorisation, so the entropy is that of p restricted
    # to the legal non-excluded actions and renormalised.
    m = _model(groups, False)
    m.set_ent_exclude("reorder_jokers")
    logits, ro, mask = _inputs()
    lp_all, ent = m.action_dist(logits, ro, mask)
    keep = mask & ~m.ent_excl
    p = lp_all.exp() * keep
    q = p / p.sum(1, keepdim=True)
    ref = -(q * q.clamp(min=1e-30).log()).sum(1)
    torch.testing.assert_close(ent, ref, rtol=1e-4, atol=1e-5)


def test_filters_gate_keeps_its_probability(groups):
    # joker_filters: P(filter) = sigmoid(gate + bias) whatever the other logits, and so in the renormalised entropy;
    # the other actions share the rest. Check against that closed form.
    m = _model(groups, True)
    m.set_ent_exclude("reorder_jokers")
    logits, ro, mask = _inputs()
    _, ent = m.action_dist(logits, ro, mask)
    keep = mask & ~m.ent_excl
    oth, jm = keep & ~m.jmove_mask, keep & m.jmove_mask
    s = torch.sigmoid(m.jmove_gate(ro).squeeze(1) + m.filter_bias)
    s = torch.where(jm.any(1), s, torch.zeros_like(s))
    po = torch.softmax(logits.masked_fill(~oth, -1e9), 1)
    pj = torch.softmax(logits.masked_fill(~jm, -1e9), 1)
    h = lambda p: -(p * p.clamp(min=1e-30).log()).sum(1)   # noqa: E731
    hb = -(s * s.clamp(min=1e-30).log() + (1 - s) * (1 - s).clamp(min=1e-30).log())
    ref = hb + (1 - s) * h(po) + s * h(pj) * jm.any(1)
    torch.testing.assert_close(ent, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("filters", [False, True])
def test_empty_exclusion_is_the_old_entropy_bit_for_bit(groups, filters):
    m = _model(groups, filters)
    logits, ro, mask = _inputs()
    lp0, ent0 = m.action_dist(logits, ro, mask)
    assert m.set_ent_exclude("") == [] and m.ent_excl is None
    lp1, ent1 = m.action_dist(logits, ro, mask)
    assert torch.equal(lp0, lp1) and torch.equal(ent0, ent1)
    m.set_ent_exclude("reorder_jokers")   # (set, then cleared again)
    m.set_ent_exclude("")
    assert torch.equal(m.action_dist(logits, ro, mask)[1], ent0)
    # with the exclusion on: the log-probs are unchanged, and rows where no excluded action is legal keep their entropy
    m.set_ent_exclude("reorder_jokers")
    mask2 = mask.clone()
    mask2[: B // 2, REORDER] = False
    lp_a, ent_a = m.action_dist(logits, ro, mask2)
    m.set_ent_exclude("")
    lp_b, ent_b = m.action_dist(logits, ro, mask2)
    assert torch.equal(lp_a, lp_b) and torch.equal(ent_a[: B // 2], ent_b[: B // 2])
    assert not torch.equal(ent_a[B // 2:], ent_b[B // 2:])


@pytest.mark.parametrize("filters", [False, True])
def test_rows_with_only_excluded_actions(groups, filters):
    m = _model(groups, filters)
    m.set_ent_exclude("reorder_jokers,trigger_joker")
    logits, ro, mask = _inputs()
    mask[:8] = False
    mask[:8, REORDER] = True                 # only the reorder
    mask[4:8, TRIGGER[:3]] = True            # the reorder and filter triggers, both excluded
    mask[8:12] = False
    mask[8:12, REORDER] = True
    mask[8:12, ACTIONS.index("END_SHOP")] = True   # one non-excluded action: entropy 0 too
    logits.requires_grad_(True)
    _, ent = m.action_dist(logits, ro, mask)
    assert torch.equal(ent[:12], torch.zeros(12))
    ent.sum().backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[:12].any()
    # only filter triggers legal besides the excluded reorder (filters off: a plain jmove sub-distribution)
    m.set_ent_exclude("reorder_jokers")
    mask3 = torch.zeros(4, A, dtype=torch.bool)
    mask3[:, REORDER] = True
    mask3[:, TRIGGER[:4]] = True
    lg = logits.detach()[:4].clone().requires_grad_(True)
    _, e3 = m.action_dist(lg, ro[:4], mask3)
    assert torch.isfinite(e3).all() and (e3 > 0).all()
    e3.sum().backward()
    assert not lg.grad[:, REORDER].any() and torch.isfinite(lg.grad).all()


def test_pick_entropy_zeroed_on_excluded_rows(groups):
    env = BalatroVecEnv(8, threads=2)
    o, info = env.reset()
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    mask = torch.from_numpy(info["action_mask"]).clone()
    mask[:, REORDER] = True
    a = torch.full((8,), ACTIONS.index("SELECT_BLIND"))
    a[:3] = REORDER
    mask[torch.arange(8), a] = True
    sp = torch.full((8, 4), -1, dtype=torch.long)
    pk = torch.full((8, 5), -1, dtype=torch.long)
    pm = torch.zeros(8, 5, dtype=torch.int32)

    def fake_pick(*args, **kw):
        return None, torch.zeros(8), torch.ones(8)

    m = _model(groups, False).eval()
    with torch.no_grad():
        _, _, e_full = m.evaluate_actions(x, mask, a, sp, pk, pm, pick_fn=fake_pick)
        ent_a = m.action_dist(m(x, extra=True)[0], m(x, extra=True)[6], mask)[1]
        assert torch.allclose(e_full, ent_a.sum() + 8)
        m.set_ent_exclude("reorder_jokers")
        _, _, e_ex = m.evaluate_actions(x, mask, a, sp, pk, pm, pick_fn=fake_pick)
        ent_x = m.action_dist(m(x, extra=True)[0], m(x, extra=True)[6], mask)[1]
        assert torch.allclose(e_ex, ent_x.sum() + 5)   # (the 3 reorder rows: no pick entropy)


def test_config_checks_the_kinds():
    assert parse(["ent_exclude=reorder_jokers"]).ent_exclude == "reorder_jokers"
    with pytest.raises(SystemExit):
        parse(["ent_exclude=reorder_joker"])
