"""The entity encoder: spec tokens -> center rows, shared concept tables, per-id residual, held-out ids, caching."""
import antezero_sim as az
import numpy as np
import pytest
import torch

from antezero_agent import semantic_spec as S
from antezero_agent.env import IDS, BalatroEnv
from antezero_agent.models import _make
from antezero_agent.models.entity_encoder import (EntityEncoder, attach_entity_encoder, holds_any, pick_holdout,
                                                  RANK_ROW, SUIT_ROW)

GROUPS, OBS_SIZE = az.balatro_obs_layout()
G = {n: (o, r, c) for n, o, r, c in GROUPS}
ROW = {k: v + 1 for k, v in IDS["center"].items()}


def trunk(d=64):
    torch.manual_seed(0)
    mc = {"arch": "policy", "d_model": d, "layers": 1, "heads": 4, "deck_emb": True, "value_bins": 0,
          "value_range": None, "deck_seal_tokens": True}
    return _make(mc, GROUPS)


def states(n=4, jokers=("j_bloodstone", "j_cloud_9")):
    env = BalatroEnv()
    obs, _ = env.reset(seed=3)
    flat = np.zeros(OBS_SIZE, np.float32)
    for name, o, r, c in GROUPS:
        flat[o:o + r * c] = np.asarray(obs[name], np.float32).ravel()
    x = np.repeat(flat[None], n, 0)
    o, r, c = G["jokers"]
    J = x[:, o:o + r * c].reshape(n, r, c)
    for i, k in enumerate(jokers):
        J[:, i, 0], J[:, i, 1] = 1, ROW[k]
    x[:, o:o + r * c] = J.reshape(n, -1)
    return torch.from_numpy(x)


def out_sum(m, x):
    out = m(x)
    return sum(t.float().sum() for t in (out if isinstance(out, (tuple, list)) else [out])
               if isinstance(t, torch.Tensor) and t.is_floating_point())


def test_tokens_read_the_trunk_tables():
    m = trunk()
    enc = attach_entity_encoder(m, "set")
    fams = ("joker", "tarot", "spectral", "planet", "voucher", "booster")
    assert set(k for f in fams for k in S.load(f)) <= set(enc.keys)
    assert {k for k in enc.keys if k.startswith("m_")} == {k for k in IDS["center"] if k.startswith("m_")}
    # Cloud 9's per filter reads the trunk's rank table at rank 9; Bloodstone's condition reads suit Hearts
    C = enc.concept_table()
    assert C.shape[1] == 64
    rank_off = enc.own.num_embeddings + sum(getattr(m, n).num_embeddings for n in ("suit",))
    assert torch.equal(C[rank_off + RANK_ROW["9"]], m.rank.weight[9])
    assert torch.equal(C[enc.own.num_embeddings + SUIT_ROW["Hearts"]], m.suit.weight[2])


def test_shared_tables_get_gradients_from_both_paths():
    m = trunk()
    enc = attach_entity_encoder(m, "set")
    x = states()
    out_sum(m, x).backward()
    assert enc.own.weight.grad is not None and enc.own.weight.grad.abs().sum() > 0
    assert m.suit.weight.grad[SUIT_ROW["Hearts"]].abs().sum() > 0
    assert m.rank.weight.grad[9].abs().sum() > 0          # via Cloud 9's spec (and the cards in hand)
    assert enc.layers[0].qkv.weight.grad.abs().sum() > 0


def test_rows_start_from_the_spec_and_cache_in_eval():
    m = trunk()
    enc = attach_entity_encoder(m, "set")
    assert m.center.base.weight[ROW["j_bloodstone"]].abs().sum() == 0      # residual starts at 0
    m.eval()
    with torch.no_grad():
        t1 = enc.table()
        t2 = enc.table()
    assert t1 is t2                                                       # cached
    assert torch.allclose(t1[ROW["j_bloodstone"]], enc.encode()[enc.keys.index("j_bloodstone")], atol=1e-5)
    m.train()
    assert enc._cache is None


def test_holdout_and_id_dropout():
    m = trunk()
    enc = attach_entity_encoder(m, "set", id_dropout=0.5, holdout=["j_baron"])
    with torch.no_grad():
        m.center.base.weight.normal_()
    m.eval()
    t = enc.table()
    e = enc.encode()
    i_b, i_c = enc.keys.index("j_baron"), enc.keys.index("j_cloud_9")
    assert torch.allclose(t[ROW["j_baron"]], e[i_b], atol=1e-5)          # held out: spec only
    assert torch.allclose(t[ROW["j_cloud_9"]], e[i_c] + m.center.base.weight[ROW["j_cloud_9"]], atol=1e-5)
    m.train()
    torch.manual_seed(1)
    t = enc.table()
    dropped = [(t[ROW[k]] - e[enc.keys.index(k)]).abs().sum() < 1e-4 for k in enc.keys[:150]]
    assert 0.3 < np.mean(dropped) < 0.7


def test_id_only_holdout_maps_to_unk():
    m = trunk()
    assert attach_entity_encoder(m, "none", holdout=["j_baron"]) is None
    unk = m.center.num_embeddings - 1
    ids = torch.tensor([ROW["j_baron"], ROW["j_cloud_9"]])
    assert torch.equal(m.center(ids)[0], m.center.base.weight[unk])
    assert torch.equal(m.center(ids)[1], m.center.base.weight[ROW["j_cloud_9"]])


def test_graph_mode_trains():
    m = trunk()
    enc = attach_entity_encoder(m, "set+graph", id_dropout=0.1)
    assert enc.g_mask.shape == (len(enc.keys), len(enc.keys)) and enc.g_mask.diagonal().all()
    i, j = enc.keys.index("j_cloud_9"), enc.keys.index("j_steel_joker")
    assert enc.g_mask[i, j] and enc.g_bias[i, j] > 0
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x = states()
    target = torch.randn(())
    losses = []
    for _ in range(5):
        loss = (out_sum(m, x) / 1e3 - target) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert enc.graph[0].alpha.grad is not None
    assert losses[-1] < losses[0]


def test_pick_holdout_is_deterministic():
    x = states(8, ("j_bloodstone", "j_cloud_9", "j_baron")).numpy()
    a = pick_holdout(x, GROUPS, n=2, min_frac=0.5)
    assert a == pick_holdout(x, GROUPS, n=2, min_frac=0.5) and len(a) == 2
    assert set(a) <= {"j_bloodstone", "j_cloud_9", "j_baron"}
    assert holds_any(x, GROUPS, a).all()
