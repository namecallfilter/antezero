"""Flat backbones: the observation as one fixed-size vector (padded card slots up to fixed maxima) through an MLP or a
residual MLP ("resnet"), in place of the policy's entity Transformer.

The rest follows the Transformer policy (models/policy.py), so a comparison changes little but the backbone:

- the same featurization: a card row is the sum of its center / rank / suit / edition / seal embeddings, its numeric
  features, its group and slot embeddings (the policy's tables and text-embedding init), and the global, blind and
  deck vectors are the policy's;
- the same value head and hand-select picker (`act`, `evaluate_actions`, `pick_cards` and the compiled sites are
  shared).

The action logits come from one linear head on the trunk's output, one logit per action of the fixed action list
(BUY_3, SELL_JOKER_12, ...), under one softmax. The picker (play / discard / tarot targets / joker order) scores each
hand card or joker by its own embedding against a query from the trunk's output (+ the card the verb belongs to, for
USE_CONS_i / PICK_i), one card at a time.

The trunk sees, flattened, each card slot up to `slots` (default: hand 16, jokers 8, consumables 6, shop 8,
vouchers 4, boosters 4, pack 8, tags 6) projected to `slot_dim`, empty slots zero. The observation has more rows
(hand 24, jokers 20, consumables 10): cards past a group's maximum get logits and can be picked, but the trunk does
not see them.

The deck is described by the deck_stats rows (DeckStats: full-deck and remaining-deck counts, any deck size) plus the
policy's remaining-deck histogram. deck="detailed" also puts the first `deck_rows` special remaining cards
(enhanced, edition or seal: the cards the histograms describe only in part) into the trunk as slots, in the
observation's sorted order; deck="stats" histograms them with the rest.

- mlp: Linear -> LayerNorm -> GELU, `layers` times.
- resnet: a linear embedding, `layers` pre-LayerNorm residual blocks x + W2 GELU(W1 LN(x)) (hidden width
  `expand` x width), and a final LayerNorm: SimBa's block (Lee et al. 2024, arXiv 2410.09754; BroNet,
  Nauman et al. 2024, arXiv 2405.16158, is similar), the residual MLPs that scale with size in deep RL.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import symlog
from .policy import C_BASE, CARD_GROUPS, MAX_HAND, N_BLIND, N_CENTER, N_TAG, DeckStats, Policy

DEFAULT_SLOTS = "hand=16,jokers=8,consumables=6,shop=8,vouchers=4,boosters=4,pack=8,tags=6"
DECK_MODES = ("stats", "detailed")


def parse_slots(spec, groups=None):
    """'hand=16,jokers=8,...' over DEFAULT_SLOTS -> {group: max slots}; checked against the observation's rows."""
    out = {}
    for spec_ in (DEFAULT_SLOTS, spec or ""):
        for kv in filter(None, (t.strip() for t in spec_.split(","))):
            k, _, v = kv.partition("=")
            if k not in (*CARD_GROUPS, "tags") or not v.strip().isdigit():
                raise ValueError(f"flat_slots: bad entry {kv!r} (groups: {', '.join((*CARD_GROUPS, 'tags'))})")
            out[k] = int(v)
    if groups is not None:
        for k, n in out.items():
            if n > groups[k][1]:
                raise ValueError(f"flat_slots: {k}={n} is more than the observation's {groups[k][1]} rows")
    return out


class ResBlock(nn.Module):
    def __init__(self, w, expand):
        super().__init__()
        self.ln = nn.LayerNorm(w)
        self.fc1 = nn.Linear(w, expand * w)
        self.fc2 = nn.Linear(expand * w, w)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class FlatPolicy(Policy):
    """See the module docstring. `layers` is the trunk's depth (hidden layers, or residual blocks), `d` the width of
    the card / global vectors and of the heads (as the policy's d_model), `width` the trunk's."""

    residual = False

    def __init__(self, groups, d=256, layers=4, heads=8, deck_emb=False, deck_stats=True, width=1024, expand=4,
                 slot_dim=64, slots="", deck="stats", deck_rows=32):
        super().__init__(groups, d, 1, heads, deck_emb=deck_emb, deck_stats=False, action_head="softmax")
        del self.enc, self.readout
        if deck not in DECK_MODES:
            raise ValueError(f"flat_deck: {deck!r} is not one of {', '.join(DECK_MODES)}")
        self.deck_mode, self.deck_rows = deck, deck_rows if deck == "detailed" else 0
        self.caps = parse_slots(slots, self.g)
        self.dstats = DeckStats(self.g, d)
        cap_idx = [self.tok_off[name] - 4 + i for name in CARD_GROUPS for i in range(self.caps[name])]
        self.register_buffer("cap_idx", torch.tensor(cap_idx, dtype=torch.long), persistent=False)
        n_slots = len(cap_idx) + self.caps["tags"] + self.deck_rows
        self.slot_proj = nn.Linear(d, slot_dim, bias=False)  # empty slots stay 0
        n_in = 3 * d + n_slots * slot_dim
        if self.residual:
            self.inp = nn.Linear(n_in, width)
            self.trunk = nn.Sequential(*(ResBlock(width, expand) for _ in range(layers)), nn.LayerNorm(width))
        else:
            mods, w_in = [], n_in
            for _ in range(layers):
                mods += [nn.Linear(w_in, width), nn.LayerNorm(width), nn.GELU()]
                w_in = width
            self.inp = nn.Identity()
            self.trunk = nn.Sequential(*mods)
        self.out = nn.Linear(width, d)
        self.act_head = nn.Linear(width, len(self.actions))   # on the trunk's output, not the d-wide readout
        nn.init.zeros_(self.act_head.weight), nn.init.zeros_(self.act_head.bias)
        assert self.sel_verbs[0] == "PLAY"   # action_dist reads sel_h[:, 0] as the plain readout
        self.register_buffer("sel_card", torch.where(self.sel_vtok > 0, self.sel_vtok - 4, -1), persistent=False)
        self.n_in = n_in

    def forward(self, x, extra=False):
        rows = self._rows if self.rows_fn is None else self.rows_fn[self.training]
        return rows(x, extra)

    def row_lens(self, x):
        return torch.full((x.shape[0],), self.n_slots(), dtype=torch.long, device=x.device)

    def _card_tok(self, fc, gi, si):
        """The policy's card token: (B, R, CARD_F) rows, group index gi and slot index si (R,) -> (B, R, d)."""
        ids = fc.long()
        cid = ids[..., 1].clamp(0, N_CENTER)
        ct = (self.center(cid) + self.rank(ids[..., 2].clamp(0, 15))
              + self.suit(ids[..., 3].clamp(0, 5)) + self.edition(ids[..., 4].clamp(0, 5))
              + self.seal(ids[..., 5].clamp(0, 5)) + self.num(symlog(fc[..., 6:6 + self.n_num]))
              + self.group(gi) + self.slot(si))
        h_id = torch.where(cid == self.todo_feature, ids[..., 18] - 1, self.card_hand[cid])
        return ct + self.hand_emb(h_id.clamp(0, 12)) * (h_id >= 0)[..., None]

    def _rows(self, x, extra=False, L=None):
        Bn = x.shape[0]
        sc = self.part(x, "scalars")[:, 0]
        parts = [sc, self.part(x, "hand_levels").reshape(Bn, -1), self.part(x, "counts")[:, 0], x[:, -self.n_sel:]]
        h0 = self.glob[0](symlog(torch.cat(parts, 1)))
        h0 = h0 + self.glob_ctx(self.part(x, "round_ctx")[:, 0])
        glob = self.glob[2](self.glob[1](h0))
        bt = self.part(x, "blind_tags")[:, 0].long()
        blind = (self.blind(sc[:, 17].long().clamp(0, N_BLIND)) + self.boss(sc[:, 27].long().clamp(0, N_BLIND))
                 + self.tag(bt[:, 0].clamp(0, N_TAG)) + self.tag(bt[:, 1].clamp(0, N_TAG))
                 + self.boss(bt[:, 2].clamp(0, N_BLIND)))
        if self.deck_emb is not None:
            blind = blind + self.deck_emb(sc[:, 38].long().clamp(0, 19)) + self.stake_emb(sc[:, 37].long().clamp(0, 9))
        fdeck = self.part(x, "deck")
        ids_d = fdeck.long()
        special = (fdeck[..., 0] > 0) & ((ids_d[..., 1] != C_BASE) | (ids_d[..., 4] > 0) | (ids_d[..., 5] > 0))
        deck = self.deck(self.deck_counts(fdeck, keep=~special if self.deck_rows else None)) + self.dstats(x)

        f_cards = x[:, self.card_off:self.card_off + self.card_rows * self.cf].reshape(Bn, self.card_rows, self.cf)
        present = f_cards[..., 0] > 0
        ct = self._card_tok(f_cards, self.card_gi, self.card_si) * present[..., None]
        slots = [ct.index_select(1, self.cap_idx)]
        tg = self.part(x, "tags")[:, :self.caps["tags"], 0].long()
        slots.append((self.tag(tg.clamp(0, N_TAG)) + self.group.weight[len(CARD_GROUPS) + 1]) * (tg > 0)[..., None])
        if self.deck_rows:
            order = torch.argsort((~special).to(torch.int8), dim=1, stable=True)[:, :self.deck_rows]
            fd = fdeck.gather(1, order[..., None].expand(-1, -1, self.cf))
            gi = torch.full((self.deck_rows,), len(CARD_GROUPS) + 2, dtype=torch.long, device=x.device)
            dt = self._card_tok(fd, gi, torch.zeros_like(gi))
            slots.append(dt * special.gather(1, order)[..., None])
        z = self.slot_proj(torch.cat(slots, 1)).flatten(1)
        t = self.trunk(self.inp(torch.cat([glob, blind, deck, z], 1)))
        ro = self.norm(self.out(t))
        logits, v = self.act_head(t), self.v(ro).squeeze(-1)
        if not extra:
            return logits, v
        cn = self.norm(ct) * present[..., None]   # the picker's card states: the cards' own embeddings
        off, joff = self.tok_off["hand"] - 4, self.tok_off["jokers"] - 4
        hand_h, joker_h = cn[:, off:off + MAX_HAND], cn[:, joff:joff + self.g["jokers"][1]]
        has = (self.sel_card >= 0)[None, :, None]
        sel_h = ro[:, None] + cn[:, self.sel_card.clamp(min=0)] * has
        jc = self.part(x, "jokers")[..., 1].long()
        mods = (jc[..., None] == self.mod_centers).any(1)
        return logits, v, hand_h, sel_h, (self.part(x, "hand")[..., 1:4].long(), mods), joker_h


class ResNetPolicy(FlatPolicy):
    residual = True

