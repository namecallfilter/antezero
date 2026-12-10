"""The reorder cost (config reorder_cost / reorder_cost_exempt / reorder_cost_unneeded, algorithms/reorder_cost.py):
who pays, and a tiny anneal run where the source reward the buffer stores carries it."""
import csv

import numpy as np
import pytest

from antezero_agent.algorithms import anneal as AN
from antezero_agent.algorithms import reorder_cost as RC
from antezero_agent.config import parse
from antezero_agent.env import CARD_FEATURES, IDS
from antezero_agent.train import main

CF = len(CARD_FEATURES)
BLUEPRINT, BRAINSTORM, JOKER = IDS["center"]["j_blueprint"] + 1, IDS["center"]["j_brainstorm"] + 1, IDS["center"]["j_joker"] + 1


def _jokers(rows):
    """(E, 20, CF) joker rows from [(center_id, debuffed), ...] per env."""
    j = np.zeros((len(rows), 20, CF), np.float32)
    for e, row in enumerate(rows):
        for s, (cid, deb) in enumerate(row):
            j[e, s, CARD_FEATURES.index("present")] = 1
            j[e, s, CARD_FEATURES.index("center_id")] = cid
            j[e, s, CARD_FEATURES.index("debuff")] = deb
    return j


def test_copier_held():
    j = _jokers([[(JOKER, 0)], [(JOKER, 0), (BLUEPRINT, 0)], [(BRAINSTORM, 0)], [(BLUEPRINT, 1)], []])
    assert RC.copier_held(j).tolist() == [False, True, True, False, False]


@pytest.mark.parametrize("exempt", [True, False])
def test_who_pays(exempt):
    cfg = parse(["reorder_cost=0.01", "reorder_cost_unneeded=0.1", f"reorder_cost_exempt={int(exempt)}"])
    rc = RC.ReorderCost(cfg)
    # env: 0 plain reorder, 1 reorder with Blueprint (matters), 2 reorder with Blueprint (unneeded), 3 unneeded
    # reorder, 4 not a reorder, 5 reorder with a debuffed Brainstorm, 6 an illegal reorder
    o = {"jokers": _jokers([[(JOKER, 0)], [(BLUEPRINT, 0)], [(BLUEPRINT, 0)], [], [(BLUEPRINT, 0)],
                            [(BRAINSTORM, 1)], []])}
    a = np.full(7, RC.REORDER)
    a[4] = 0
    info = {"reorder_unneeded": np.array([0, 0, 1, 1, 0, 0, 0], bool), "illegal": np.array([0, 0, 0, 0, 0, 0, 1], bool)}
    r = np.ones(7, np.float32)
    roll = RC.ReorderCost.new_counts()
    rc.charge(rc.pre(o, a), r, info, roll)
    pay = [0.01, 0.0 if exempt else 0.01, 0.11, 0.11, 0.0, 0.01, 0.0]
    np.testing.assert_allclose(r, 1 - np.array(pay, np.float32), rtol=0, atol=1e-7)
    assert roll["reorders_charged"] == (4 if exempt else 5) and roll["reorders_exempt"] == int(exempt)
    assert roll["reorder_cost"] == pytest.approx(sum(pay), abs=1e-6)


def test_off_by_default():
    rc = RC.ReorderCost(parse([]))
    assert not rc.on and rc.pre({"jokers": None}, np.zeros(2)) is None
    r = np.ones(2, np.float32)
    assert rc.charge(None, r, {}, {}) is r and (r == 1).all()


def test_config_rejects_grouped_and_negative():
    with pytest.raises(SystemExit):
        parse(["reorder_cost=-0.1"])
    with pytest.raises(SystemExit):
        parse(["reorder_cost=0.01", "grouped=1"])


TINY = ["num_envs=16", "num_steps=64", "minibatch_size=256", "microbatch_size=256", "d_model=32", "layers=1",
        "heads=2", "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=100",
        "seed=1", "eval_every=0"]
SRC = ["reward_mode=best_score", "endless_ante=16", "all_stakes=1", "stakes=1", "value_bins=64", "value_min=-1",
       "value_max=31", "reward_deckfix=2", "reorder_mask=1", "anneal=1", "anneal_start=0", "anneal_end=2000",
       "anneal_src_split=deckfix", "tgt_stakes=8", "tgt_start_frac=0", "start_pool=pools/human_wrg_v1",
       "start_frac=1"]


def test_tiny_anneal_run_pays_the_cost_into_the_source_reward(tmp_path, monkeypatch):
    """alpha ~ 0: the rewards the buffer stores (its source heads' r) are the env's minus the reorder cost, and
    log.csv carries the totals."""
    seen = {"charged": [], "stored": []}
    charge, store = RC.ReorderCost.charge, AN.AnnealBuffer.store_outcome

    def charge_rec(self, pre, r, info, roll):
        before = r.copy()
        out = charge(self, pre, r, info, roll)
        seen["charged"].append(before - r)
        return out

    def store_rec(self, t, r, done, sl=slice(None)):
        seen["stored"].append(r.copy())
        store(self, t, r, done, sl)

    monkeypatch.setattr(RC.ReorderCost, "charge", charge_rec)
    monkeypatch.setattr(AN.AnnealBuffer, "store_outcome", store_rec)
    # (a large cost and a uniform-ish policy, so a few reorders certainly pay)
    main([f"out_dir={tmp_path}", "name=1", *TINY, *SRC, "reorder_cost=0.5", "ent_exclude=reorder_jokers",
          f"total_steps={2 * 16 * 64}"])
    rows = list(csv.DictReader(open(tmp_path / "1" / "log.csv")))
    assert len(rows) == 2 and float(rows[0]["alpha"]) == 0.0
    paid = sum(float(r["reorder_cost"]) for r in rows)
    n = sum(int(float(r["reorders_charged"])) for r in rows)
    assert n > 0 and paid == pytest.approx(0.5 * n, rel=1e-5)
    charged = np.stack(seen["charged"])
    assert len(seen["stored"]) == len(charged) and charged.sum() == pytest.approx(paid, rel=1e-5)
    assert set(np.round(charged[charged > 0], 6)) == {0.5}
    for c in rows[0]:
        assert c in rows[1]
    assert np.isfinite(float(rows[-1]["ent"]))
