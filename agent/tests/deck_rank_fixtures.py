"""Fixtures for test_deck_rank.py: deterministic observations with varied draw piles, and the golden snapshot of
deck_mode=default (made with the code before deck_mode existed: `python tests/deck_rank_fixtures.py` from agent/
writes tests/data/deck_mode_default_golden.pt; only rerun it on purpose, the test checks the model against it)."""
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entity_encoder import GROUPS, G, states  # noqa: E402

from antezero_agent.env import IDS  # noqa: E402

CENTER = IDS["center"]
C_BASE = CENTER["c_base"] + 1
M = {k: CENTER[k] + 1 for k in ("m_bonus", "m_glass", "m_gold", "m_lucky", "m_mult", "m_steel", "m_stone", "m_wild")}
GOLDEN = Path(__file__).resolve().parent / "data" / "deck_mode_default_golden.pt"
GOLDEN_TORCH = "2.14.1+cu130"   # (the torch build that wrote it: bit-equality holds only within one build)
SMALL = ["d_model=32", "layers=2", "heads=2", "embed_from=", "start_pool=", "compile=0"]
# The arms' recipe (run_136j.sh's architecture flags) at a small width, and plainer variants.
RECIPE = ["emb_fix=1", "ent_enc=rolemat", "ent_id_dropout=0", "ent_delta_wd=0", "ent_role_fix=1",
          "pick_pair_exact=1", "pick_lookahead=1", "pick_chosen_emb=1", "pick_set_attn=1", "pick_step_key=1",
          "pick_init_fix=1", "reorder_mask=1", "deck_seal_tokens=1", "joker_filters=1", "value_bins=64",
          "value_min=-1", "value_max=31"]
GOLDEN_CONFIGS = {
    "plain": SMALL,
    "seal": SMALL + ["deck_seal_tokens=1"],
    "pair_bias": SMALL + ["pair_bias=1", "deck_seal_tokens=1"],
    "recipe": SMALL + RECIPE,
}


def deck_states(n=6):
    """n observations (n >= 6) of one game state with edited draw piles (row i: case i % 6):
    0: the fresh 52-card deck; 1: seals / enhancements / editions on some cards; 2: no 8s left (an empty rank)
    and 2 Stone cards; 3: 100 Red-Seal Steel Kings of Spades; 4: 75 random sealed / enhanced cards (Certificate-like);
    5: an empty draw pile."""
    x = states(n).clone()
    o, r, c = G["deck"]
    d = x[:, o:o + r * c].reshape(n, r, c).clone()
    g = torch.Generator().manual_seed(7)
    for i in range(n):
        case = i % 6
        if case == 1:
            for j, (cid, ed, seal) in enumerate([(M["m_steel"], 0, 2), (M["m_glass"], 1, 0), (M["m_lucky"], 0, 4),
                                                  (C_BASE, 3, 1), (M["m_wild"], 0, 3), (M["m_bonus"], 2, 2)]):
                d[i, 3 + 7 * j, 1], d[i, 3 + 7 * j, 4], d[i, 3 + 7 * j, 5] = cid, ed, seal
        elif case == 2:
            d[i, (d[i, :, 2] == 8)] = 0
            for j in (0, 5):   # (Stone cards keep their rank id; has_rank (column 29) is 0)
                d[i, j, 1], d[i, j, 16], d[i, j, 29] = M["m_stone"], 50, 0
        elif case == 3:
            d[i] = 0
            d[i, :100, 0], d[i, :100, 1], d[i, :100, 2], d[i, :100, 3] = 1, M["m_steel"], 13, 1
            d[i, :100, 5], d[i, :100, 16], d[i, :100, 29] = 2, 10, 1
        elif case == 4:
            d[i] = 0
            k = 75
            d[i, :k, 0] = 1
            d[i, :k, 1] = torch.tensor(list(M.values()) + [C_BASE])[torch.randint(0, 9, (k,), generator=g)].float()
            d[i, :k, 2] = torch.randint(2, 15, (k,), generator=g).float()
            d[i, :k, 3] = torch.randint(1, 5, (k,), generator=g).float()
            d[i, :k, 4] = torch.randint(0, 5, (k,), generator=g).float()
            d[i, :k, 5] = torch.randint(1, 5, (k,), generator=g).float()
            d[i, :k, 16] = d[i, :k, 2].clamp(max=10)
            d[i, :k, 29] = (d[i, :k, 1] != M["m_stone"]).float()
        elif case == 5:
            d[i] = 0
    x[:, o:o + r * c] = d.reshape(n, -1)
    return x


def build(args, seed=0):
    from antezero_agent import models
    from antezero_agent.config import parse
    torch.manual_seed(seed)
    m = models.build(parse(args), GROUPS, torch.device("cpu")).model
    after = torch.randn(8)   # (the RNG state after construction: the same draws were made)
    return m, after


def _h(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def snapshot(args):
    """{state-dict key: (shape, sha256)}, the RNG draw after construction, and the eval / train-mode forward
    outputs and the gradient sha of every parameter on deck_states(), single-threaded."""
    torch.set_num_threads(1)
    m, after = build(args)
    sd = {k: (tuple(v.shape), _h(v)) for k, v in m.state_dict().items()}
    x = deck_states(6)
    m.eval()
    with torch.no_grad():
        out = [t.detach().clone() if isinstance(t, torch.Tensor) else None for t in m(x, extra=True)[:4]]
    m.train()
    o = m(x, extra=True)
    (o[0].float().sum() + o[1].float().sum() + o[2].float().pow(2).sum()).backward()
    grads = {k: _h(p.grad) for k, p in m.named_parameters() if p.grad is not None}
    return {"sd": sd, "after": after, "out": out, "grads": grads, "row_lens": m.row_lens(x), "n_slots": m.n_slots()}


if __name__ == "__main__":
    GOLDEN.parent.mkdir(exist_ok=True)
    torch.save({k: snapshot(a) for k, a in GOLDEN_CONFIGS.items()}, GOLDEN)
    print(f"wrote {GOLDEN}")
