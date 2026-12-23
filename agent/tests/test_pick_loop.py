"""The init-fixed PickLoop card picker (pick_init_fix, pick_step_key) and its exact lookahead speed-up."""
import antezero_sim as az
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse

CPU = torch.device("cpu")
GROUPS, _ = az.balatro_obs_layout()
SMALL = ["d_model=32", "layers=2", "heads=2", "embed_from=", "start_pool=", "compile=0", "emb_fix=1"]


@pytest.mark.parametrize("bf16", [False, True])
def test_pick_loop_init_fix_step_key_and_parity(bf16):
    flags = ["pick_pair_exact=1", "pick_lookahead=1", "pick_chosen_emb=1",
             "pick_set_attn=1", "pick_step_key=1", "pick_init_fix=1"]
    cfg = parse(SMALL + flags)
    torch.manual_seed(0)
    m = models.build(cfg, GROUPS, CPU).model
    pl = m.pick_loop
    # Embeddings scaled to ~0.02 (not 0.5)
    assert float(pl.ae.weight.detach().std()) < 0.05
    assert float(pl.s_step.detach().std()) < 0.05
    assert float(pl.s_pos.detach().std()) < 0.05
    # Perturb zero-init weights so every pick_loop term is non-zero, then verify rollout vs teacher-forced parity
    with torch.no_grad():
        for p in (pl.sk_w, pl.pw.weight, pl.lw.weight, pl.ao.weight, pl.so.weight, pl.q_step.weight):
            p.normal_(0, 0.05)
    Bn, d = 4, 32
    hand_h = torch.randn(Bn, 24, d)
    joker_h = torch.randn(Bn, 20, d)
    ro = torch.randn(Bn, d)
    verb = torch.zeros(Bn, dtype=torch.long)   # PLAY_FLUSH (card selection)
    lo = torch.ones(Bn, dtype=torch.long)
    hi = torch.full((Bn,), 5, dtype=torch.long)
    elig = torch.full((Bn,), (1 << 8) - 1, dtype=torch.long)
    hf = torch.zeros(Bn, 24, 3, dtype=torch.long)
    hf[:, :8, 1] = torch.arange(2, 10)
    hf[:, :8, 2] = 1
    mods = torch.zeros(Bn, 3, dtype=torch.bool)
    m.eval()
    with torch.no_grad():
        pk, lp_roll, _ = m.pick_cards(hand_h, ro, verb, lo, hi, elig, hand_info=(hf, mods), joker_h=joker_h, greedy=True)
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        _, lp_train, ent = m.pick_cards(hand_h, ro, verb, lo, hi, elig, picks=pk, hand_info=(hf, mods), joker_h=joker_h)
        (lp_train.sum() + ent.sum()).backward()
    if not bf16:
        assert torch.allclose(lp_roll, lp_train.detach(), atol=1e-4)
    assert pl.sk_w.grad is not None and pl.sk_w.grad[0].abs().sum() > 0   # step k=0 gets gradient!
    # Checkpoint roundtrip
    mc = models.model_config(cfg)
    m2 = models._make(mc, GROUPS)
    m2.load_state_dict(m.state_dict())
    assert m2.pick_loop.step_key is True


def test_lookahead_from_state_matches_bruteforce():
    from antezero_agent.models.policy import HAND_CENTERS, Policy
    torch.manual_seed(7)
    N, M = 128, 24
    hf = torch.zeros(N, M, 3, dtype=torch.long)
    # Mix of regular cards, wilds, stones, and empty slots
    n_cards = torch.randint(4, 14, (N,))
    for i in range(N):
        k = int(n_cards[i])
        hf[i, :k, 1] = torch.randint(2, 15, (k,))
        hf[i, :k, 2] = torch.randint(1, 5, (k,))
        if k >= 2:
            if i % 3 == 0:
                hf[i, 0, 0] = HAND_CENTERS["m_wild"]
            if i % 4 == 0:
                hf[i, 1, 0] = HAND_CENTERS["m_stone"]
    mods = torch.randint(0, 2, (N, 3), dtype=torch.bool)
    prep = Policy._prep_hand_info((hf, mods))
    # Random chosen masks with 0..4 cards
    chosen = torch.zeros(N, M, dtype=torch.bool)
    for i in range(N):
        c_cnt = i % 5
        if c_cnt > 0:
            idx = torch.randperm(int(n_cards[i]))[:c_cnt]
            chosen[i, idx] = True
    ht_base, state = Policy._eval_hand_state(chosen, prep)
    ht_fast, ht_b_fast = Policy._lookahead_from_state(chosen, prep, state)
    assert torch.equal(ht_base, ht_b_fast)
    # Brute-force reference: evaluate chosen | eye(M) for all M candidates
    cand = chosen[:, None, :] | torch.eye(M, dtype=torch.bool)
    prep_rep = tuple(t[:, None].expand(-1, M, *t.shape[1:]).reshape(N * M, *t.shape[1:]) for t in prep)
    ht_ref = Policy._eval_hand(cand.reshape(N * M, M), prep_rep).view(N, M)
    assert torch.equal(ht_fast, ht_ref)
