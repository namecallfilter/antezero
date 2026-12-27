"""The card-pick masks of declared hands (models/hand_select.py) against the rule they stand for: a card may be
picked while the picks can still be completed to the declared hand within five cards."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from antezero_agent.env import ACTIONS, BalatroEnv
from antezero_agent.models import hand_select as HS

STRAIGHT_FLUSH = 3


def _has_straight_flush(cards, need, sets):
    ranks = sum(1 << (r - 2) for r in {r for r, _ in cards if r})
    return (any(sum(s >> q & 1 for _, s in cards) >= need for q in range(4))
            and any(m & ranks == m for m in sets))


def _completes(picked, rest, need, sets):
    return any(_has_straight_flush(picked + list(more), need, sets)
               for k in range(6 - len(picked)) for more in combinations(rest, k))


def test_straight_flush_picks_match_the_game_rule():
    """With Four Fingers the straight and the flush take four cards each and need not be the same four, so a play
    such as A K Q J of which three are spades, with a fourth spade, is a straight flush."""
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(400):
        n = int(rng.integers(6, 10))
        ff, sc = int(rng.integers(2)), int(rng.random() < 0.25)
        lo_rank = int(rng.integers(2, 9))
        cards = []
        for _ in range(n):
            kind = rng.random()
            rank = 0 if kind < 0.05 else int(rng.integers(lo_rank, min(14, lo_rank + 5) + 1))
            suit = 0 if kind < 0.05 else 15 if kind < 0.1 else 1 << int(rng.choice(4, p=[0.75, 0.15, 0.05, 0.05]))
            cards.append((rank, suit))
        picked = [int(i) for i in rng.choice(n, int(rng.integers(0, 5)), replace=False)]
        cases.append((cards, ff, sc, picked))
    ctx = np.zeros((len(cases), 32), np.int64)
    chosen = torch.zeros(len(cases), HS.MAX_HAND, dtype=torch.bool)
    for b, (cards, ff, sc, picked) in enumerate(cases):
        ctx[b, :len(cards)] = [r | s << 4 | 1 << 10 for r, s in cards]
        ctx[b, 24], ctx[b, 25], ctx[b, 28], ctx[b, 29] = len(cards), ff | sc << 1, 1, 5
        chosen[b, picked] = True
    masker = HS.HandMasker(torch.from_numpy(ctx), torch.full((len(cases),), STRAIGHT_FLUSH), boss=True, ctx_host=ctx)
    card_ok, stop_ok = masker.card_stop(chosen)
    reached = 0
    for b, (cards, ff, sc, picked) in enumerate(cases):
        need, sets = 5 - ff, HS.straight_mins()[ff * 2 + sc]
        have = [cards[i] for i in picked]
        want = [i not in picked and len(picked) < 5 and _completes(
            have + [cards[i]], [c for j, c in enumerate(cards) if j != i and j not in picked], need, sets)
            for i in range(len(cards))]
        assert card_ok[b, :len(cards)].tolist() == want, (cards, ff, sc, picked)
        assert not card_ok[b, len(cards):].any()
        assert bool(stop_ok[b]) == (len(picked) >= 1 and _has_straight_flush(have, need, sets)), (cards, ff, sc, picked)
        reached += any(want)
    assert reached > 50   # (the cases do reach hands that hold a straight flush)


def test_a_four_fingers_straight_flush_the_env_offers_can_be_picked():
    """A recorded Gold-stake game: with Four Fingers the env offers PLAY_STRAIGHT_FLUSH for a hand whose straight
    and flush share only three cards. The masks must lead to a play the env takes."""
    game = json.loads((Path(__file__).parent / "data" / "four_fingers_straight_flush.json").read_text())
    env = BalatroEnv(deck=game["deck"], stake=8, max_steps=3000, endless_ante=8, disable_softlocks=True,
                     obs_hide_face_down=True, reward_win_log=True, reward_skip_deferred=True)
    env.reset(seed=game["seed"])
    for a, *picks in game["steps"]:
        _, _, term, trunc, info = env.step((a, picks))
        assert not (info["illegal"] or term or trunc)
    play = ACTIONS.index("PLAY_STRAIGHT_FLUSH")
    assert env.action_masks()[play]
    ctx = env.hand_ctx()[None].astype(np.int64)
    masker = HS.HandMasker(torch.from_numpy(ctx), torch.tensor([STRAIGHT_FLUSH]), boss=True, ctx_host=ctx)
    chosen = torch.zeros(1, HS.MAX_HAND, dtype=torch.bool)
    picks = []
    for _ in range(5):
        card_ok, stop_ok = masker.card_stop(chosen)
        if stop_ok[0]:
            break
        assert card_ok.any()
        picks.append(int(card_ok[0].nonzero()[0]))
        chosen[0, picks[-1]] = True
    _, _, _, _, info = env.step((play, picks))
    assert not info["illegal"] and info["hs_declared"] == STRAIGHT_FLUSH


def test_hand_masker_straight_tab_and_act_post_match_eager():
    """Pre-fetched straight_tab and fused Policy._act_post produce identical outputs to the eager path."""
    from antezero_agent.env import BalatroVecEnv
    from antezero_agent.models.policy import Policy

    env = BalatroVecEnv(4, threads=1)
    o, info = env.reset()
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    mask = torch.from_numpy(info["action_mask"]).bool()
    spec_t = torch.from_numpy(info["sel_spec"]).long()
    hctx_np = info["hand_ctx"]
    hctx_t = torch.from_numpy(hctx_np)

    # 1. HandMasker with pre-fetched straight_tab matches ctx_host path
    tgt = torch.tensor([0, 3, 12, -1], dtype=torch.long)
    chosen = torch.zeros(4, HS.MAX_HAND, dtype=torch.bool)
    m_ref = HS.HandMasker(hctx_t, tgt, boss=True, ctx_host=hctx_np)
    st_tab = HS.straight_table(hctx_t.device, HS.straight_modes(hctx_np))
    m_tab = HS.HandMasker(hctx_t, tgt, boss=True, straight_tab=st_tab)
    c0, s0 = m_ref.card_stop(chosen)
    c1, s1 = m_tab.card_stop(chosen)
    assert torch.equal(c0, c1) and torch.equal(s0, s1)

    # 2. Policy.act with act_post_fn matches eager path bitwise under identical RNG seed
    model = Policy(env.groups, d=32, layers=1, heads=2).eval()
    torch.manual_seed(42)
    out_eager = model.act(x, mask, spec_t, hctx_t, hctx_np)
    model.act_post_fn = model._act_post
    torch.manual_seed(42)
    out_fused = model.act(x, mask, spec_t, hctx_t, hctx_np)
    for a, b in zip(out_eager, out_fused):
        assert torch.equal(a, b)

    # 3. Explicit custom pick_fn bypasses act_post_fn
    called = []
    def custom_pick(*args, **kwargs):
        called.append(True)
        return model.pick_cards(*args, **kwargs)
    model.act(x, mask, spec_t, hctx_t, hctx_np, pick_fn=custom_pick)
    assert called == [True]


def test_no_inductor_on_windows_without_a_gpu(monkeypatch):
    """A CUDA build of torch on Windows without a GPU: inductor would end the process, so compile=1 runs eager."""
    from types import SimpleNamespace

    from antezero_agent import models
    from antezero_agent import speed as SP

    monkeypatch.setattr(SP.sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert "access violation" in SP.toolchain_problem()
    model = SimpleNamespace(pick_cards=object(), rows_fn=None)
    cfg = SimpleNamespace(compile=True, len_buckets=1, len_round=0)
    assert models._compile(model, cfg, torch.device("cpu")) == (model.pick_cards, model.pick_cards)
    assert model.rows_fn is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert SP.inductor_crash() is None


def test_compiled_act_post_matches_eager_on_a_fixed_batch():
    """compile_act_post: Policy.act through the torch.compile'd _act_post (one full graph, dynamic shapes) samples the
    same actions / picks as the eager path under the same seed (compile=1 sets inductor's fallback_random, so both
    draw from the same RNG stream), with matching log-probs, and those log-probs are the teacher-forced ones."""
    from antezero_agent import speed as SP
    from antezero_agent.env import BalatroVecEnv
    from antezero_agent.models.policy import Policy

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "aot_eager" if SP.toolchain_problem() else "inductor"
    SP.configure()
    n = 64
    env = BalatroVecEnv(n, threads=2)
    o, info = env.reset()
    torch.manual_seed(0)
    model = Policy(env.groups, d=32, layers=1, heads=2).to(dev).eval()

    def inputs(o, info):
        x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1).to(dev)
        return (x, torch.from_numpy(info["action_mask"]).bool().to(dev), torch.from_numpy(info["sel_spec"]).long().to(dev),
                torch.from_numpy(info["hand_ctx"]).to(dev), info["hand_ctx"])

    compiled = torch.compile(model._act_post, dynamic=True, fullgraph=True, backend=backend)
    n_sel = 0
    for step in range(24):   # play on (eager policy) so the batch mixes shop, blind-select and hand-selection rows
        inp = inputs(o, info)
        model.act_post_fn = None
        torch.manual_seed(100 + step)
        ref = model.act(*inp)
        model.act_post_fn = compiled
        torch.manual_seed(100 + step)
        got = model.act(*inp)
        a, lp, v, pk, sp, pm = got
        for name, r, g in zip(("action", "picks", "specs", "pick masks"), (ref[0], ref[3], ref[4], ref[5]),
                              (a, pk, sp, pm)):
            assert torch.equal(r, g), f"step {step}: {name} differ"
        assert torch.allclose(ref[1], lp, atol=1e-4), f"step {step}: logp"
        assert torch.allclose(ref[2], v, atol=1e-5)
        lp_tf, _, _ = model.evaluate_actions(inp[0], inp[1], a, sp, pk, pm)
        assert torch.allclose(lp_tf, lp, atol=1e-4), f"step {step}: teacher-forced logp"
        n_sel += int((sp[:, 0] >= 0).sum())
        o, _, _, _, info = env.step(a.cpu().numpy(), np.ascontiguousarray(pk.cpu().numpy(), dtype=np.int32))
    assert n_sel > 100   # the card picker and hand masker were exercised
