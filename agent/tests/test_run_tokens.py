"""Tests for run-entity tokens (config run_tokens=1): dedicated tokens for deck, stake, small/big skip tags,
and redeemed vouchers (reusing self.deck_emb, self.stake_emb, self.tag, and self.center)."""
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.env import BalatroEnv, BalatroVecEnv, BOSS_OBS_LEN, IDS, VOUCHER_KEYS
from antezero_agent.models.policy import N_RUN_SLOTS, N_VOUCHERS, Policy, VOUCHER_CENTER_IDS, VOUCHER_CTX_OFF

from deck_rank_fixtures import GROUPS, RECIPE, SMALL, build


def _perturb(m, seed=1, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


def _single_obs(deck="b_red", stake=1, seed=7, boss_obs=False):
    env = BalatroEnv(deck=deck, stake=stake, boss_obs=boss_obs)
    o, _ = env.reset(seed=seed)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 0)[None]
    return x, o


def test_default_bit_identical_and_model_config():
    torch.manual_seed(0)
    a = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True)
    torch.manual_seed(0)
    b = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, run_tokens=False)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert "run_tokens" not in models.model_config(parse(SMALL))
    assert models.model_config(parse(SMALL + ["run_tokens=1"]))["run_tokens"] is True


def test_run_tokens_creates_deck_and_stake_emb_always():
    m = Policy(GROUPS, d=32, layers=2, heads=2, deck_emb=False, run_tokens=True)
    assert m.deck_emb is not None and m.stake_emb is not None
    assert m.n_slots() == Policy(GROUPS, d=32, layers=2, heads=2).n_slots() + N_RUN_SLOTS


def test_row_lens_counts_deck_stake_skip_tags_and_starting_vouchers():
    m0 = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True)
    m1 = Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, run_tokens=True)
    # Red (0 starting vouchers), Nebula (1: Telescope), Magic (1: Crystal Ball), Zodiac (3: Overstock + Merchants)
    for deck, expected_vouchers in (("b_red", 0), ("b_nebula", 1), ("b_magic", 1), ("b_zodiac", 3)):
        x, o = _single_obs(deck=deck, stake=8, seed=11)
        n_v = int((o["round_ctx"][VOUCHER_CTX_OFF:VOUCHER_CTX_OFF + N_VOUCHERS] > 0.5).sum())
        n_skip = int(o["blind_tags"][0] > 0) + int(o["blind_tags"][1] > 0)
        assert n_v == expected_vouchers
        diff = int((m1.row_lens(x) - m0.row_lens(x)).item())
        assert diff == 2 + n_skip + expected_vouchers


def test_reuses_center_deck_stake_and_tag_embeddings():
    torch.manual_seed(0)
    m = _perturb(Policy(GROUPS, d=32, layers=2, heads=2, deck_seal_tokens=True, run_tokens=True)).eval()
    x_neb, o_neb = _single_obs(deck="b_nebula", stake=8, seed=3)   # owns v_telescope
    x_red, _ = _single_obs(deck="b_red", stake=8, seed=3)          # owns 0 vouchers

    g = torch.Generator().manual_seed(42)
    delta = torch.randn(32, generator=g)

    # Perturbing v_telescope's center embedding changes Nebula's output, not Red's.
    tele_idx = VOUCHER_KEYS.index("v_telescope")
    tele_cid = VOUCHER_CENTER_IDS[tele_idx]
    assert tele_cid == IDS["center"]["v_telescope"] + 1
    with torch.no_grad():
        neb0, red0 = m(x_neb)[0].clone(), m(x_red)[0].clone()
        m.center.weight[tele_cid].add_(delta)
        neb1, red1 = m(x_neb)[0], m(x_red)[0]
    assert (neb1 - neb0).abs().max() > 1e-3
    assert torch.equal(red1, red0)

    # Perturbing Nebula's deck embedding changes Nebula's output, not Red's.
    neb_back = int(o_neb["scalars"][38])
    with torch.no_grad():
        neb0, red0 = m(x_neb)[0].clone(), m(x_red)[0].clone()
        m.deck_emb.weight[neb_back].add_(delta)
        neb1, red1 = m(x_neb)[0], m(x_red)[0]
    assert (neb1 - neb0).abs().max() > 1e-3
    assert torch.equal(red1, red0)

    # Perturbing stake=8 embedding changes stake=8 output, not stake=1 output.
    x_w, _ = _single_obs(deck="b_red", stake=1, seed=3)
    with torch.no_grad():
        g0, w0 = m(x_red)[0].clone(), m(x_w)[0].clone()
        m.stake_emb.weight[8].add_(delta)
        g1, w1 = m(x_red)[0], m(x_w)[0]
    assert (g1 - g0).abs().max() > 1e-3
    assert torch.equal(w1, w0)

    # Perturbing Small Blind skip tag embedding changes output when that skip tag is present.
    small_tag = int(o_neb["blind_tags"][0])
    assert small_tag > 0
    with torch.no_grad():
        neb0 = m(x_neb)[0].clone()
        m.tag.weight[small_tag].add_(delta)
        neb1 = m(x_neb)[0]
    assert (neb1 - neb0).abs().max() > 1e-3


@pytest.mark.parametrize("flags", [
    SMALL + RECIPE + ["run_tokens=1"],
    SMALL + ["deck_mode=self_13", "boss_mode=self", "run_tokens=1", "pair_bias=1"],
    SMALL + ["deck_mode=self_13", "boss_mode=seen_tok", "run_tokens=1", "pair_bias=1", "rel_attr_bias=1"],
    SMALL + ["run_tokens=1", "target_token=1", "readout_tokens=2"],
])
def test_combinations_forward_bucketing_and_gradients(flags):
    boss_obs = any(f.startswith("boss_mode=") and not f.endswith("default") for f in flags)
    m, _ = build(flags)
    env = BalatroVecEnv(4, threads=1, deck="b_zodiac", stake=8, boss_obs=boss_obs)
    o, _ = env.reset()
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    m.train()
    for lb in (1, 2):
        m.len_buckets = lb
        logits, v = m(x)
        assert torch.isfinite(logits).all() and torch.isfinite(v).all()
    m.zero_grad()
    logits, v = m(x)
    (logits.sum() + v.sum()).backward()
    for name in ("run_deck_zone", "run_stake_zone", "run_skip_zone", "run_voucher_zone"):
        p = getattr(m, name)
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_warm_start_from_default_checkpoint():
    m0, _ = build(SMALL + RECIPE)
    m1, _ = build(SMALL + RECIPE + ["run_tokens=1"])
    missing = models.Net(m1, None, None).load_weights(_perturb(m0).state_dict())
    assert missing and all(k.startswith(("run_", "deck_emb", "stake_emb")) for k in missing)
    x, _ = _single_obs(deck="b_zodiac", stake=8, seed=5)
    m1.eval()
    logits, v = m1(x)
    assert torch.isfinite(logits).all() and torch.isfinite(v).all()
