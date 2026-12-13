"""Tests for PairwiseBias (pair_bias), unified attr-attr bias (rel_attr_bias), and init-fixed PickLoop (+ pick_step_key)."""
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.env import IDS
from antezero_agent.models.rel_bias import ATTR_IDX, PairwiseBias

from test_entity_encoder import GROUPS, out_sum, states

CPU = torch.device("cpu")
SMALL = ["d_model=32", "layers=2", "heads=2", "embed_from=", "start_pool=", "compile=0", "emb_fix=1",
         "ent_enc=rolemat", "ent_id_dropout=0", "ent_delta_wd=0", "ent_role_fix=1"]


def test_attr_tables_cover_all_families():
    pb = PairwiseBias(heads=2, pair_bias=True, rel_attr_bias=True)
    # Jokers
    assert pb.center_attr[IDS["center"]["j_fibonacci"] + 1, ATTR_IDX["rankclass:fib"]] == 1.0
    assert pb.center_attr[IDS["center"]["j_even_steven"] + 1, ATTR_IDX["rankclass:even"]] == 1.0
    assert pb.center_attr[IDS["center"]["j_odd_todd"] + 1, ATTR_IDX["rankclass:odd"]] == 1.0
    assert pb.center_attr[IDS["center"]["j_hack"] + 1, ATTR_IDX["rankclass:hack"]] == 1.0
    assert pb.center_attr[IDS["center"]["j_bloodstone"] + 1, ATTR_IDX["suit:Hearts"]] == 1.0
    assert pb.center_attr[IDS["center"]["j_idol"] + 1, ATTR_IDX["live:j_idol"]] == 1.0
    # To-Do List static hand:* bits must be cleared so only dynamic target hand lights up
    assert pb.center_attr[IDS["center"]["j_todo_list"] + 1, ATTR_IDX["hand:Flush"]] == 0.0
    # Tarot / Planet / Boss / Tag
    assert pb.center_attr[IDS["center"]["c_sun"] + 1, ATTR_IDX["suit:Hearts"]] == 1.0
    assert pb.center_attr[IDS["center"]["c_jupiter"] + 1, ATTR_IDX["hand:Flush"]] == 1.0
    assert pb.boss_attr[IDS["blind"]["bl_plant"] + 1, ATTR_IDX["rankclass:face"]] == 1.0
    assert pb.tag_attr[IDS["tag"]["tag_charm"] + 1, ATTR_IDX["entity_kind:tarot"]] == 1.0


@pytest.mark.parametrize("flags", [
    ["pair_bias=1"],
    ["pair_bias=1", "rel_attr_bias=1"],
])
@pytest.mark.parametrize("bf16", [False, True])
def test_rel_bias_grads_zero_init_and_roundtrip(flags, bf16):
    torch.manual_seed(0)
    m0 = models.build(parse(SMALL), GROUPS, CPU).model
    cfg = parse(SMALL + flags)
    m = models.build(cfg, GROUPS, CPU).model
    m.load_state_dict(m0.state_dict(), strict=False)
    x = states()
    # At init (zero weights), forward must match base model exactly
    m0.eval(); m.eval()
    with torch.no_grad():
        o0, o1 = m0(x), m(x)
    assert torch.allclose(o0[0], o1[0], atol=1e-5) and torch.allclose(o0[1], o1[1], atol=1e-5)
    # Gradients flow under fp32 and bf16
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        out_sum(m, x).backward()
    assert m.pair_bias_mod.rel_w.grad is not None and m.pair_bias_mod.rel_w.grad.abs().sum() > 0
    assert m.pair_bias_mod.gp_emb.weight.grad is not None and m.pair_bias_mod.gp_emb.weight.grad.abs().sum() > 0
    if "rel_attr_bias=1" in flags:
        assert m.pair_bias_mod.attr_w.grad is not None and m.pair_bias_mod.attr_w.grad.abs().sum() > 0
    # Checkpoint roundtrip
    mc = models.model_config(cfg)
    m2 = models._make(mc, GROUPS)
    m2.load_state_dict(m.state_dict())
    m.eval(); m2.eval()
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m2(x)[0], atol=1e-5)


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


@pytest.mark.parametrize("bf16", [False, True])
def test_val_res_grads_and_roundtrip(bf16):
    torch.manual_seed(0)
    m0 = models.build(parse(SMALL), GROUPS, CPU).model
    cfg = parse(SMALL + ["val_res=1"])
    torch.manual_seed(0)
    m = models.build(cfg, GROUPS, CPU).model
    assert not hasattr(m.enc.layers[0].self_attn, "v_res_logit")
    assert hasattr(m.enc.layers[1].self_attn, "v_res_logit")
    assert not hasattr(m0.enc.layers[1].self_attn, "v_res_logit")
    x = states()
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        out_sum(m, x).backward()
    g = m.enc.layers[1].self_attn.v_res_logit.grad
    assert g is not None and g.abs().sum() > 0
    mc = models.model_config(cfg)
    assert mc.get("val_res") is True
    m2 = models._make(mc, GROUPS)
    m2.load_state_dict(m.state_dict())
    m.eval(); m2.eval()
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m2(x)[0], atol=1e-5)
