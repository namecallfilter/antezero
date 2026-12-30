"""The policy: an entity Transformer over every card on the table, with pointer-style action heads."""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import speed as SP
from ..env import (ACTIONS, BOSS_IDS, BOSS_OBS_LEN, BOSS_SLOT_F, DECK_RANK_F, DECK_RANK_OBS_LEN, FIGHT_LEN, IDS,
                   N_BOSSES, N_DECK_RANKS, N_RULES, ROUND_CTX_FEATURES, RULE_OBS_LEN, RULE_SLOT_F, SEL_FEATURES,
                   SEL_VERBS, VOUCHER_KEYS)
from . import hand_select as HS
from .layers import (N_COMPACT_BOSSES, N_DRAW_RANKS, BossCrossAttention, BossHistoryEncoder, CompactBossEncoder,
                     DeckCrossAttention, DeckRankEncoder, FastDeckRankEncoder, FastEncoder, FastEncoderLayer, HeldMoE,
                     JokerLoRA, JokerMLP, RuleTokenEncoder, SeenBossConcatEncoder, SeenBossTokenEncoder, TokenMoE,
                     ZeroLinear, draw_rank_relations, pad_inputs, symlog)

CARD_GROUPS = ["hand", "jokers", "consumables", "shop", "vouchers", "boosters", "pack"]
MAX_HAND = 24
CENTER = IDS["center"]
HAND_CENTERS = {k: CENTER[k] + 1 for k in ("m_wild", "m_stone", "j_four_fingers", "j_shortcut", "j_smeared")}
PLANET_HANDS = {"c_eris": 0, "c_ceres": 1, "c_planet_x": 2, "c_neptune": 3, "c_mars": 4, "c_earth": 5, "c_jupiter": 6,
                "c_saturn": 7, "c_venus": 8, "c_uranus": 9, "c_mercury": 10, "c_pluto": 11}
C_BASE = CENTER["c_base"] + 1
N_CENTER, N_BLIND, N_TAG = 300, 31, 25
_JOKER_IDS = sorted(v for k, v in CENTER.items() if k.startswith("j_"))
J_FIRST, N_JOKER = _JOKER_IDS[0] + 1, len(_JOKER_IDS)   # joker center features: J_FIRST .. J_FIRST + N_JOKER - 1
assert _JOKER_IDS == list(range(_JOKER_IDS[0], _JOKER_IDS[0] + N_JOKER))
JOKER_TOKEN_GROUPS = ("jokers", "shop", "pack")
DECK_MODES = ("default", "xattn_13", "xattn_13_mix", "self_13")   # card groups whose joker cards are routed to their joker's experts
BOSS_MODES = ("default", "xattn", "self", "compact_self", "compact_xattn", "seen_tok", "seen_concat")
RULE_MODES = ("default", "self", "xattn")
N_VOUCHERS = len(VOUCHER_KEYS)
VOUCHER_CENTER_IDS = [CENTER[k] + 1 for k in VOUCHER_KEYS]
VOUCHER_CTX_OFF = ROUND_CTX_FEATURES.index(f"voucher_{VOUCHER_KEYS[0]}")
assert ROUND_CTX_FEATURES[VOUCHER_CTX_OFF:VOUCHER_CTX_OFF + N_VOUCHERS] == [f"voucher_{k}" for k in VOUCHER_KEYS]
N_RUN_SLOTS = 4 + N_VOUCHERS   # deck (1) + stake (1) + small/big skip tags (2) + redeemed vouchers (32)
N_RULE_SLOTS = N_RULES + 2     # 13 semantic live game-rule slots + 1 deck token + 1 skip/tag token
ANAGLYPH_BACK_ID = CENTER["b_anaglyph"] + 1
_HAND_TABLES = {}


def _hand_tables(dev):
    t = _HAND_TABLES.get(dev)
    if t is not None:
        return t
    bits = torch.arange(8192)
    pres = torch.zeros((8192, 15), dtype=torch.bool)
    for r in range(2, 15):
        pres[:, r] = ((bits >> (r - 2)) & 1).bool()
    pres[:, 1] = pres[:, 14]
    straight_lut = torch.zeros((4, 8192), dtype=torch.long)
    for ff in (0, 1):
        need = 4 if ff else 5
        for sc in (0, 1):
            prev1 = prev2 = best = torch.zeros(8192, dtype=torch.long)
            for r in range(1, 15):
                c = pres[:, r].long() * (1 + torch.maximum(prev1, prev2 if sc else torch.zeros_like(prev1)))
                prev2, prev1 = prev1, c
                best = torch.maximum(best, c)
            straight_lut[ff * 2 + sc] = (best >= need).long()
    hand_lut = torch.full((2, 6, 6, 2, 2), 12, dtype=torch.long)
    for n_pos in (0, 1):
        for m1 in range(6):
            for m2 in range(6):
                for st in (0, 1):
                    for fl in (0, 1):
                        h = 11 if n_pos else 12
                        for cond, k in ((m1 >= 2, 10), ((m1 == 2) & (m2 == 2), 9), (m1 >= 3, 8), (st == 1, 7),
                                        (fl == 1, 6), ((m1 == 3) & (m2 == 2), 5), (m1 >= 4, 4), ((st == 1) & (fl == 1), 3),
                                        (m1 == 5, 2), ((m1 == 3) & (m2 == 2) & (fl == 1), 1), ((m1 == 5) & (fl == 1), 0)):
                            if cond:
                                h = k
                        hand_lut[n_pos, m1, m2, st, fl] = h
    rank_bit = torch.zeros(16, dtype=torch.long)
    for r in range(2, 15):
        rank_bit[r] = 1 << (r - 2)
    t = (straight_lut.to(dev), hand_lut.to(dev), rank_bit.to(dev))
    _HAND_TABLES[dev] = t
    return t


VERBS = [("BUY_USE_", "shop"), ("BUY_", "shop"), ("REDEEM_", "vouchers"), ("OPEN_", "boosters"), ("PICK_", "pack"),
         ("SELL_JOKER_", "jokers"), ("SELL_CONS_", "consumables"), ("USE_CONS_", "consumables"),
         ("JOKER_RIGHT_", "jokers"), ("TRIGGER_JOKER_", "jokers"), ("JOKER_BACK_", "jokers")]
# The joker-slot actions that share the two-level softmax under jmove_gate: of them only TRIGGER_JOKER_i is ever legal
# (joker_filters), so the gate is the joker-trigger filter's.
JOKER_MOVES = ("JOKER_RIGHT_", "TRIGGER_JOKER_", "JOKER_BACK_")


def target_offset(groups):
    """The observation offset of the target joker's id (the env's last width-1 group named target / target_joker /
    target_id: a joker center feature, as in card column 1; 0: no target), or None if the layout has none (the
    target is then 0). RLBalatro's 153-wide `target` group (always 0 here) is not it."""
    for name, off, r, c in reversed(list(groups)):
        if name in ("target", "target_joker", "target_id") and r * c == 1:
            return off
    return None


def expert_layers(spec, n_layers):
    """joker_expert_layers: "all", or a comma list of layer indices (negative: from the end)."""
    if spec in ("", "all"):
        return list(range(n_layers))
    out = sorted({int(t) % n_layers for t in str(spec).split(",") if t.strip()})
    if not out:
        raise ValueError(f"joker_expert_layers {spec!r}: no layers")
    return out


def action_table(actions=ACTIONS):
    """Per action: a card-slot verb `(verb index >= 0, slot)`, scored from that card's token, or a global action
    `(-1, global head index)`, scored from the readout token. Returns (verb, slot, global action names)."""
    verb, slot, glob = [], [], []
    for a in actions:
        for v, (p, g) in enumerate(VERBS):
            if a.startswith(p) and a[len(p):].isdigit():
                verb.append(v), slot.append(int(a[len(p):]))
                break
        else:
            verb.append(-1), slot.append(len(glob))
            glob.append(a)
    return verb, slot, glob


def value_grid(lo, hi, bins):
    """(edges, centers, sigma) of the HL-Gauss value head's `bins` bins over [lo, hi], in its float32 arithmetic:
    the bin edges, the bin centers and the target's standard deviation of 0.75 bin widths. None where the edges
    or the centers are not finite and distinct, or sigma is not finite and above 0."""
    edges = torch.linspace(lo, hi, bins + 1, dtype=torch.float32)
    centers = (edges[1:] + edges[:-1]) / 2
    sigma = torch.tensor(0.75 * (hi - lo) / bins, dtype=torch.float32)
    ok = (torch.isfinite(edges).all() and torch.isfinite(centers).all() and (edges.diff() > 0).all()
          and (centers.diff() > 0).all() and torch.isfinite(sigma) and sigma > 0)
    return (edges, centers, sigma.item()) if ok else None


class Policy(nn.Module):
    """See the module docstring. deck_emb: deck and stake id embeddings (for training on more than one deck / stake).

    Joker conditioning (both off by default, and then the model is exactly the one without them):
    - target_token: one more token, the target joker (target_offset): its center embedding (the table the joker
      cards use) + a learned type vector target_type, or a learned target_null with no target. It is a regular slot,
      the last one (n_slots / row_lens count it, always present), so it is packed and length-bucketed like every other
      token (attention has no positions, so where it lands does not matter).
    - joker_experts "lora": JokerLoRA adapters on the MLPs of joker_expert_layers, routed by joker id: every card
      token of a joker in the jokers / shop / pack groups (JOKER_TOKEN_GROUPS) and the target token go through
      the shared MLP + their joker's rank-joker_lora_rank adapters; every other token through the shared MLP only.
    - joker_experts "moe": a learned-router token MoE (TokenMoE) on the MLPs of joker_expert_layers: every real token
      gets the shared MLP + its top-moe_top_k of moe_experts routed MLPs; moe_router "joker" also routes on the
      token's own joker and the held jokers (see TokenMoE).
    - joker_experts "held": held-joker routing (HeldMoE) on the MLPs of joker_expert_layers: every real token of a
      state gets the shared MLP + the gated experts of all the jokers the state holds (held_include_shop: and the
      jokers on offer in the shop / an open pack); held_gate softmax | sum | mean, hidden held_d_ff, at most held_max
      held jokers per state (0: the joker slots, + shop + pack slots with held_include_shop), static capacity
      held_capacity (selections per padded token; 0: none dropped); held_recompute: checkpoint the experts.
    Readout tokens (default 1, and then the model is exactly the single-readout one):
    - readout_tokens K: K learned readout tokens. The first is the original `readout` at sequence slot 0; the K - 1
      extra ones (readout_x, small random, distinct) are always-present slots appended last (after the draw pile and
      the target token), so every other slot index (tok_off, atok, sel_vtok, the target slot) is unchanged; they are
      packed and length-bucketed like any token (row_lens / n_slots count them; attention has no positions).
    - readout_mode shared: the value head and the policy readers (glob_head, jmove_gate, the pointer query of verbs
      scored from the readout) all read the concatenation of the K readout states (K d wide). split: the first
      value_readouts (0: K // 2) feed only the value head, the rest only the policy readers.
    - Heads: v = Linear(Kv d, Kv d) - GELU - Linear(Kv d, bins); glob_head Linear(Kp d, ...) and jmove_gate
      Linear(Kp d, 1), zero-init. Pointer query: with Kp > 1 a learned ro_proj Linear(Kp d, d) maps the policy
      readout concat to d, and that vector stands in for the readout token's state in sel_h (the rows of verbs with
      sel_vtok 0), so sel_q keeps its input cat(d state, d verb embedding); card-token verbs (USE_CONS_ / PICK_) still
      read their card's token. forward(extra=True)'s 7th output is the policy readout concat (Kp d), which action_dist
      takes for the joker-move gate.
    - readout_readonly: an attention mask so no non-readout token attends to a readout token (readouts attend to
      everything).
    value_bins: 0 for a scalar value, else an HL-Gauss categorical value of that many bins over value_range (config
    value_bins).
    Joker-trigger filters (joker_filters; off by default, and then the model is exactly the one without): no new
    parameters. TRIGGER_JOKER_i is scored from joker i's token (verb_head, zero weight) under the jmove_gate two-level
    softmax, whose gate becomes a Bernoulli: P(filter) = sigmoid(jmove_gate(ro) + joker_filter_gate_bias), the other
    actions sharing the rest as before (so a checkpoint without filters plays as before with P(filter) =
    sigmoid(bias)). The joker rows' triggerable / in-filter columns (20, 21) enter through `num`'s zero input columns.
    Card picks under a filter are masked by HS.FilterMasker (the env's listed pick sets in the hand context).
    Draw-pile rank tokens (deck_mode; default: off, and then the model is exactly the one without): DeckRankEncoder
    pools the draw pile into 13 rank tokens dr (B, 13, d), ranks 2..14 (models/layers.py).
    - xattn_13: the sequence is unchanged; every layer of deck_xattn_layers ("all", or a comma list) adds a
      DeckCrossAttention of the table tokens into dr after its self-attention (zero-init output, so a checkpoint
      without it plays exactly as before), with a rank-relation bias from each card token's rank to the 13 ranks.
    - xattn_13_mix: as xattn_13, dr first through one FastEncoderLayer over the 13 tokens (rank-offset bias).
    - self_13: the 13 rank tokens are sequence slots in place of the draw-pile slots (the seal tokens, or the special
      cards); their t_rank is 2..14, so pair_bias's rank relations reach them; the deck token (slot 3) is then the
      histogram of the whole draw pile. Not an identity at the start (the draw-pile tokens differ)."""

    def __init__(self, groups, d=256, layers=6, heads=8, deck_emb=False, value_bins=0, value_range=None,
                 target_token=False, joker_experts="none", joker_lora_rank=16, joker_mlp_dim=0,
                 joker_expert_layers="all", joker_expert_cap=16, deck_seal_tokens=False, moe_experts=16, moe_top_k=2,
                 moe_d_ff=64, moe_capacity_factor=2.0, moe_router="plain", moe_balance="bias", moe_bias_rate=1e-3,
                 moe_aux_coef=1e-2, moe_impl="routed", held_gate="softmax", held_include_shop=False, held_d_ff=64,
                 held_max=0, held_capacity=6.0, held_recompute=True, readout_tokens=1, readout_mode="shared",
                 value_readouts=0, readout_readonly=False, joker_filters=False, joker_filter_sels=512,
                 joker_filter_gate_bias=-4.0, value_feats=False, value_mono=False, critic_expert=False,
                 critic_kv_stopgrad=False, critic_privileged=False, critic_priv_draw=16, critic_ffn_init="copy",
                 critic_ffn="replace", critic_attn="shared", critic_stream=False, critic_fork=8, critic_ffn_dim=0,
                 critic_attn_map="shared", critic_stopgrad=True, critic_stream_init="copy", critic_ffn_add="auto",
                 critic_sdpa="materialize", value_aux=(), critic_trunk_aux=False, critic_separate=False,
                 num_enc="linear", pair_bias=False, rel_attr_bias=False, val_res=False,
                 pick_pair_rank=0, pick_pair_exact=False, pick_chosen_emb=False, pick_lookahead=False,
                 pick_attn_dim=32, pick_set_attn=False, pick_gru=False, pick_step_key=False, pick_init_fix=False,
                 fight_obs=False, deck_mode="default", deck_xattn_layers="all", deck_rank_fast=False,
                 boss_mode="default", boss_xattn_layers="all", run_tokens=False, rule_tokens=False,
                 rule_mode="default", rule_xattn_layers="all", ctx_xattn=False, ctx_xattn_layers="0,2,4,6"):
        super().__init__()
        if deck_mode not in DECK_MODES:
            raise ValueError(f"deck_mode {deck_mode!r}: one of {', '.join(DECK_MODES)}")
        if boss_mode not in BOSS_MODES:
            raise ValueError(f"boss_mode {boss_mode!r}: one of {', '.join(BOSS_MODES)}")
        if rule_mode not in RULE_MODES:
            raise ValueError(f"rule_mode {rule_mode!r}: one of {', '.join(RULE_MODES)}")
        eff_rule_mode = "self" if (rule_mode == "default" and rule_tokens) else rule_mode
        if run_tokens and eff_rule_mode != "default":
            raise ValueError("run_tokens and rule_tokens / rule_mode are mutually exclusive")
        self.deck_mode = deck_mode
        self.self13 = deck_mode == "self_13"   # (the slot layout: 13 draw-rank slots in place of the draw-pile slots)
        self.deck_xattn_only = deck_mode.startswith("xattn") and not deck_seal_tokens
        self.deck_rank_fast = bool(deck_rank_fast) and deck_mode != "default"
        self.boss_mode = boss_mode
        self.boss_compact = boss_mode in ("compact_self", "compact_xattn")
        self.boss_self = boss_mode in ("self", "compact_self", "seen_tok", "seen_concat")
        self.boss_xattn_mode = boss_mode in ("xattn", "compact_xattn")
        self.n_boss_slots = (N_COMPACT_BOSSES if boss_mode == "compact_self"
                             else (1 if boss_mode in ("seen_tok", "seen_concat")
                                   else (N_BOSSES if boss_mode == "self" else 0)))
        self.run_tokens = bool(run_tokens)
        self.rule_mode = eff_rule_mode
        self.rule_tokens = eff_rule_mode != "default"
        self.rule_self = eff_rule_mode == "self"
        self.rule_xattn_mode = eff_rule_mode == "xattn"
        self.ctx_xattn_mode = bool(ctx_xattn)
        self.d = d
        K = int(readout_tokens)
        if K < 1 or readout_mode not in ("shared", "split", "value_token"):
            raise ValueError(f"readout_tokens {K} >= 1; readout_mode {readout_mode!r}: shared, split or value_token")
        self.value_token = readout_mode == "value_token"
        if self.value_token:
            if K != 2:
                raise ValueError(f"readout_mode value_token: readout_tokens 2 (got {K})")
            ro_v, ro_p = [1], [0]
        elif readout_mode == "split":
            kv = int(value_readouts) or K // 2
            if not 1 <= kv < K:
                raise ValueError(f"readout_mode split: 1 <= value_readouts ({kv}) < readout_tokens ({K})")
            ro_v, ro_p = list(range(kv)), list(range(kv, K))
        else:
            ro_v = ro_p = list(range(K))
        self.n_ro, self.n_xro, self.readout_readonly = K, K - 1, bool(readout_readonly)
        self.joker_filters, self.filter_sels = bool(joker_filters), int(joker_filter_sels)
        self.filter_bias = float(joker_filter_gate_bias)
        dv, dp = len(ro_v) * d, len(ro_p) * d
        self.actions, self.sel_verbs = ACTIONS, SEL_VERBS
        self.deck_emb = nn.Embedding(20, d) if (deck_emb or run_tokens or self.rule_tokens) else None
        self.stake_emb = nn.Embedding(10, d) if (deck_emb or run_tokens) else None
        self.g = {name: (off, r, c) for name, off, r, c in groups}
        self.n_sel = len(SEL_FEATURES)
        self.n_fight = FIGHT_LEN if fight_obs else 0   # (the boss-fight features after the selection's, fight_in)
        self.n_boss = BOSS_OBS_LEN if boss_mode != "default" else 0   # (the 28-boss cycle-status features)
        self.n_rule = RULE_OBS_LEN if self.rule_tokens else 0   # (the 13-rule live game-rules features)
        self.n_deck_rank = DECK_RANK_OBS_LEN if self.deck_rank_fast else 0   # (13x24 pre-aggregated draw-pile features)
        self.len_buckets, self.len_round = 1, 1
        self.rows_fn = None
        self.act_post_fn = None
        self.register_buffer("ent_excl", None, persistent=False)   # (set_ent_exclude: the actions the entropy bonus
        #                                                              leaves out, (A,) bool; None: none)
        self.center = nn.Embedding(N_CENTER + 1, d)
        self.rank = nn.Embedding(16, d)
        self.suit = nn.Embedding(6, d)
        self.edition = nn.Embedding(6, d)
        self.seal = nn.Embedding(6, d)
        self.cf = self.g["hand"][2]
        self.n_num = self.cf - 6
        self.num_enc = num_enc
        self.num = nn.Linear(14, d)
        pad_inputs(self.num, self.n_num)
        self.group = nn.Embedding(len(CARD_GROUPS) + 4, d)
        self.slot = nn.Embedding(24, d)
        n_glob = self.g["scalars"][2] + self.g["hand_levels"][1] * self.g["hand_levels"][2] + self.g["counts"][2] \
            + self.n_sel
        self.glob = nn.Sequential(nn.Linear(n_glob, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.glob_num = None
        self.glob_ctx_num = None
        if num_enc in ("periodic", "periodic_clean"):
            from .num_enc import PeriodicNumEncoder
            self.num = PeriodicNumEncoder(self.n_num, d, k=8, per_feat_dim=8, use_symlog=True)
            if num_enc == "periodic":
                self.glob_num = PeriodicNumEncoder(n_glob + self.g["round_ctx"][2], 2 * d, k=6, per_feat_dim=4, use_symlog=True)
            else:
                self.glob_num = PeriodicNumEncoder(n_glob, 2 * d, k=6, per_feat_dim=4, use_symlog=True)
                self.glob_ctx_num = PeriodicNumEncoder(self.g["round_ctx"][2], 2 * d, k=6, per_feat_dim=4, use_symlog=False)
        self.blind = nn.Embedding(N_BLIND + 1, d)
        self.boss = nn.Embedding(N_BLIND + 1, d)
        self.tag = nn.Embedding(N_TAG + 1, d)
        n_hist = 16 * 6 + N_CENTER + 1 + 6 + 6 + 2
        self.deck = nn.Sequential(nn.Linear(n_hist, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.readout = nn.Parameter(torch.zeros(d))
        self.enc = FastEncoder(FastEncoderLayer(d, heads), layers, val_res=val_res)
        self.norm = nn.LayerNorm(d)
        verb, slot, glob = action_table(self.actions)
        self.register_buffer("verb", torch.tensor(verb), persistent=False)
        self.register_buffer("aslot", torch.tensor(slot), persistent=False)
        self.n_glob_act = len(glob)
        self.verb_head = nn.Linear(d, len(VERBS))
        self.glob_head = nn.Linear(dp, self.n_glob_act)
        self.v = nn.Sequential(nn.Linear(dv, dv), nn.GELU(), nn.Linear(dv, max(1, value_bins)))
        self.v_shape = (value_bins,) if value_bins else ()
        self.v_bins = value_bins
        self.value_spec = (value_bins, tuple(value_range) if value_bins else None)
        if value_bins:
            lo, hi = value_range
            grid = value_grid(lo, hi, value_bins)
            if grid is None:
                raise ValueError(f"value_range {value_range}: no {value_bins} finite, distinct float32 bins")
            self.register_buffer("v_edges", grid[0], persistent=False)
            self.register_buffer("v_centers", grid[1], persistent=False)
            self.v_sigma = grid[2]
            # (a fresh head reads every value near 0, the return of a game that is lost at once)
            nn.init.orthogonal_(self.v[2].weight, gain=0.01)
            with torch.no_grad():
                self.v[2].bias.copy_(self.hl_gauss(torch.zeros(())).clamp(min=1e-6).log())
        # Extra value heads (value_aux, the anneal's 0/1 win head): the value function is one shared value readout
        # h = value_readout(readout state) (v[0], v[1]: Linear + GELU) feeding a thin HL-Gauss output layer per reward,
        # each with its own bin grid: v[2] the run's own reward (head 0), v_aux[k - 1] one more per (bins, lo, hi).
        # With any, the forward's value output is the heads' logits side by side (B, sum of bins), value() gives
        # (B, heads) and value_loss() takes and gives (B, heads). value_heads_out() names the output layers.
        self.v_aux = None
        self.n_vheads = 1
        if value_aux:
            if not value_bins or value_feats:
                raise ValueError("value_aux needs an HL-Gauss value head (value_bins) and no value_feats")
            self.v_aux = nn.ModuleList()
            grids = [(value_bins, (float(value_range[0]), float(value_range[1])))]
            for bins, lo, hi in value_aux:
                self.v_aux.append(nn.Linear(dv, int(bins)))
                grids.append((int(bins), (float(lo), float(hi))))
            self.n_vheads = len(grids)
            self.v_head_bins = [b for b, _ in grids]
            self.v_shape = (sum(self.v_head_bins),)
            self.v_head_grids = []
            for k, (bins, (lo, hi)) in enumerate(grids):
                grid = value_grid(lo, hi, bins)
                if grid is None:
                    raise ValueError(f"value_aux head {k}: no {bins} finite, distinct float32 bins over [{lo}, {hi}]")
                if k:
                    self.register_buffer(f"v_edges_{k}", grid[0], persistent=False)
                    self.register_buffer(f"v_centers_{k}", grid[1], persistent=False)
                    head = self.v_aux[k - 1]
                    nn.init.orthogonal_(head.weight, gain=0.01)
                    with torch.no_grad():
                        head.bias.copy_(self._hl_gauss(torch.zeros(()), grid[0], grid[2]).clamp(min=1e-6).log())
                self.v_head_grids.append(grid[2])
            self.value_aux = tuple((int(b), float(lo), float(hi)) for b, lo, hi in value_aux)
        self.tok_off = {}
        off = 4
        for name in CARD_GROUPS:
            self.tok_off[name] = off
            off += self.g[name][1]
        idx = [self.tok_off[VERBS[v][1]] + s if v >= 0 else 0 for v, s in zip(verb, slot)]
        self.register_buffer("atok", torch.tensor(idx), persistent=False)
        nn.init.zeros_(self.verb_head.weight), nn.init.zeros_(self.glob_head.weight)
        self.sel_verb = nn.Embedding(len(self.sel_verbs), d)
        self.sel_q = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.sel_k = nn.Linear(d, d)
        self.sel_cond = nn.Linear(d, d)
        self.sel_stop = nn.Parameter(torch.zeros(d))
        nn.init.zeros_(self.sel_q[2].weight)
        act = {a: i for i, a in enumerate(self.actions)}
        vmap = torch.full((len(self.actions),), -1, dtype=torch.long)
        vtok = torch.zeros(len(self.sel_verbs), dtype=torch.long)
        ht_, he_ = HS.verb_targets(self.sel_verbs)
        self.register_buffer("sel_ht", torch.tensor(ht_), persistent=False)
        for v, name in enumerate(self.sel_verbs):
            vmap[act[name]] = v
            if name.startswith("USE_CONS_"):
                vtok[v] = self.tok_off["consumables"] + int(name.split("_")[-1])
            elif name.startswith("PICK_"):
                vtok[v] = self.tok_off["pack"] + int(name.split("_")[-1])
        self.register_buffer("sel_vmap", vmap, persistent=False)
        self.register_buffer("sel_vtok", vtok, persistent=False)
        self.register_buffer("sel_he", torch.tensor(he_, dtype=torch.bool), persistent=False)
        self.sel_verb_reorder_jokers = self.sel_verbs.index("REORDER_JOKERS")
        self.register_buffer("jmove_mask", torch.tensor([a.startswith(JOKER_MOVES) for a in self.actions]),
                             persistent=False)
        self.count_emb = nn.Embedding(17, d)
        self.hand_emb = nn.Embedding(13, d)
        nn.init.zeros_(self.hand_emb.weight)
        self.jmove_gate = nn.Linear(dp, 1)
        nn.init.zeros_(self.jmove_gate.weight), nn.init.zeros_(self.jmove_gate.bias)
        card_hand = torch.full((N_CENTER + 1,), -1, dtype=torch.long)
        for k, h in PLANET_HANDS.items():
            card_hand[CENTER[k] + 1] = h
        self.register_buffer("card_hand", card_hand, persistent=False)
        self.todo_feature = CENTER["j_todo_list"] + 1
        self.card_off = self.g[CARD_GROUPS[0]][0]
        self.card_rows = sum(self.g[name][1] for name in CARD_GROUPS)
        self.register_buffer("card_gi", torch.cat([torch.full((self.g[name][1],), gi, dtype=torch.long)
                                                   for gi, name in enumerate(CARD_GROUPS)]), persistent=False)
        self.register_buffer("card_si", torch.cat([torch.arange(self.g[name][1], dtype=torch.long)
                                                   for name in CARD_GROUPS]), persistent=False)
        self.register_buffer("mod_centers", torch.tensor([HAND_CENTERS[k] for k in ("j_four_fingers", "j_shortcut",
                                                                                    "j_smeared")]), persistent=False)
        self.n_ctx = self.g["round_ctx"][2]
        self.glob_ctx = ZeroLinear(self.n_ctx, 2 * d)
        # (joker conditioning: created last, so the parameters above get the same random draws with it on or off)
        self.deck_seal_tokens = bool(deck_seal_tokens)
        self.target_token = bool(target_token)
        self.tgt_off = target_offset(groups)
        if self.target_token:
            self.target_type = nn.Parameter(torch.randn(d))
            self.target_null = nn.Parameter(torch.randn(d))
        if joker_experts not in ("none", "lora", "mlp", "moe", "held"):
            raise ValueError(f"joker_experts {joker_experts!r}: none, lora, mlp, moe, or held")
        self.jexp = None
        if joker_experts == "held":
            self.held_groups = ("jokers", "shop", "pack") if held_include_shop else ("jokers",)
            n_cand = sum(self.g[g][1] for g in self.held_groups)
            hm = n_cand if held_max <= 0 else min(int(held_max), n_cand)
            self.jexp = HeldMoE(d, layers, expert_layers(joker_expert_layers, layers), N_JOKER, held_d_ff, held_gate,
                                hm, held_capacity, held_recompute)
        elif joker_experts == "moe":
            self.jexp = TokenMoE(d, layers, expert_layers(joker_expert_layers, layers), moe_experts, moe_top_k,
                                 moe_d_ff, moe_capacity_factor, moe_router, moe_balance, moe_bias_rate, moe_aux_coef,
                                 moe_impl)
        elif joker_experts != "none":
            el = expert_layers(joker_expert_layers, layers)
            if joker_experts == "lora":
                self.jexp = JokerLoRA(d, layers, el, N_JOKER, joker_lora_rank, joker_expert_cap)
            else:
                self.jexp = JokerMLP(d, layers, el, N_JOKER, joker_mlp_dim, joker_expert_cap)
            self.register_buffer("jcand", torch.tensor([self.tok_off[g] - 4 + i for g in JOKER_TOKEN_GROUPS
                                                        for i in range(self.g[g][1])]), persistent=False)
        # (readout tokens: created after everything else, so K = 1 builds exactly the single-readout model)
        self.base_slots = self.n_slots() - self.n_xro   # the extra readouts' slots: base_slots .. base_slots + K - 2
        self.tgt_slot = self.base_slots - 1             # the target token's slot (target_token)
        if self.n_xro:
            self.readout_x = nn.Parameter(torch.randn(self.n_xro, d) * 0.02)
            slots = [0] + [self.base_slots + i for i in range(self.n_xro)]
            self.register_buffer("ro_v_slots", torch.tensor([slots[i] for i in ro_v]), persistent=False)
            self.register_buffer("ro_p_slots", torch.tensor([slots[i] for i in ro_p]), persistent=False)
        self.ro_proj = nn.Linear(dp, d) if len(ro_p) > 1 else None
        if self.readout_readonly:
            is_ro = torch.zeros(self.n_slots(), dtype=torch.bool)
            is_ro[0], is_ro[self.base_slots:] = True, True
            self.register_buffer("ro_slot_mask", is_ro, persistent=False)
        if self.value_token:   # (the value token's key: seen by its own query only)
            is_v = torch.zeros(self.n_slots(), dtype=torch.bool)
            is_v[self.base_slots] = True
            self.register_buffer("vt_slot_mask", is_v, persistent=False)
        # Injected value features (value_feats): a zero-initialised input to the value head's first layer, so a model
        # warm-started from one without them values every state as before. value_mono: a monotone path, non-negative
        # weights (softplus, starting near 0) on the features a better state can only raise, tilting the value
        # distribution toward its higher bins.
        self.vfeat = self.v_feat = None
        if value_feats:
            from .value_feats import ValueFeatures, scaling_table
            self.vfeat = ValueFeatures(groups, scaling_table(), CENTER)
            self.v_feat = nn.Linear(self.vfeat.dim, dv, bias=False)
            nn.init.zeros_(self.v_feat.weight)
            self.register_buffer("feat_mu", torch.zeros(self.vfeat.dim))
            self.register_buffer("feat_sd", torch.ones(self.vfeat.dim))
        self.v_mono = bool(value_mono)
        if self.v_mono:
            if not value_feats or not value_bins:
                raise ValueError("value_mono needs value_feats and an HL-Gauss value head (value_bins)")
            self.mono_w = nn.Parameter(torch.full((int(self.vfeat.mono.sum()),), -4.0))
            c = self.v_centers.float()
            self.register_buffer("tilt", (c - c.mean()) / c.std(), persistent=False)
        # The critic expert (critic_expert; models/critic.py): created last, so the model without it is unchanged.
        self.critic, self.n_priv = None, 0
        if critic_expert:
            if K != 1 or self.readout_readonly or value_feats:
                raise ValueError("critic_expert needs readout_tokens=1, readout_readonly=0 and value_feats=0")
            from .critic import CriticExpert
            self.critic = CriticExpert(d, layers, heads, self.cf, critic_kv_stopgrad, critic_privileged,
                                       critic_priv_draw, critic_ffn, critic_attn)
            self.critic.ffn_init = critic_ffn_init
            self.n_priv = self.critic.n_priv
        # The critic stream (critic_stream; models/critic_stream.py): created last, so the model without it is
        # unchanged. critic_rollout: whether act() runs it (default not: PPO's value pass gives the rollout's values).
        self.cstream, self.critic_rollout = None, False
        if critic_stream:
            if critic_expert:
                raise ValueError("critic_stream and critic_expert are exclusive")
            from .critic_stream import CriticStream
            self.cstream = CriticStream(d, layers, heads, critic_fork, critic_ffn_dim, critic_attn_map,
                                        critic_stopgrad, critic_stream_init, critic_ffn_add, critic_sdpa)
            self.cstream.copy_from_actor(self)
        # critic_trunk_aux: the critic's own copies of the value heads (cv.v, cv.v_aux) read the critic stream and give
        # the values; the shared heads (v, v_aux) read the actor's readout, an auxiliary loss only. The forward's value
        # output is then [critic heads' logits, shared heads' logits]; value() reads the first half, value_loss() is
        # the sum of both halves' losses (per head).
        self.cv = None
        if critic_trunk_aux:
            if self.cstream is None or not value_bins or value_feats:
                raise ValueError("critic_trunk_aux needs critic_stream, value_bins and no value_feats")
            import copy
            self.cv = nn.ModuleDict({"v": copy.deepcopy(self.v)})
            if self.v_aux is not None:
                self.cv["v_aux"] = copy.deepcopy(self.v_aux)
        self.v_width = sum(self.v_head_bins) if self.v_aux is not None else max(1, value_bins)
        # critic_separate: models._make attaches `sep`, a second Policy of the same architecture without any critic,
        # whose value heads give the values (the forward's value output is [its heads, the shared heads] as with
        # critic_trunk_aux). Nothing is shared with it.
        self.sep, self.critic_separate = None, bool(critic_separate)
        if critic_separate and (self.cstream is not None or not value_bins or value_feats or critic_expert):
            raise ValueError("critic_separate: value_bins, and not with critic_stream / critic_expert / value_feats")
        self.pair_bias_mod = None
        if pair_bias or rel_attr_bias:
            from .rel_bias import PairwiseBias
            self.pair_bias_mod = PairwiseBias(heads, pair_bias=pair_bias, rel_attr_bias=rel_attr_bias)
        self.pick_loop = None
        if pick_pair_rank or pick_pair_exact or pick_chosen_emb or pick_lookahead or pick_set_attn or pick_gru or pick_step_key:
            from .pick_loop import PickLoop
            self.pick_loop = PickLoop(d, pick_pair_rank, pick_pair_exact, pick_chosen_emb, pick_lookahead,
                                      pick_attn_dim, pick_set_attn, pick_gru, pick_step_key, pick_init_fix)
        # fight_obs (config boss_gauntlet): the boss-fight features (env.FIGHT_LEN columns after the selection
        # features: the winning ante's boss being fought, one-hot, and the gauntlet's fights left / 5) enter the
        # global token's first layer through fight_in, zero at the start (created last, drawing no random numbers),
        # so the model starts as the one without. The global token feeds every token, so the policy and the value
        # (its heads, the critic stream forked from the trunk, a separate critic's own fight_in) all read them.
        self.fight_in = ZeroLinear(self.n_fight, 2 * d) if self.n_fight else None
        # Draw-pile rank tokens (deck_mode): created last, so deck_mode=default builds exactly the model without.
        self.deck_rank_enc = self.deck_rank_xattn = None
        if deck_mode != "default":
            if deck_mode.startswith("xattn") and (critic_stream or critic_expert):
                raise ValueError(f"deck_mode {deck_mode}: not with critic_stream / critic_expert (their encoders)")
            if self.deck_rank_fast:
                self.deck_rank_enc = FastDeckRankEncoder(d, heads, DECK_RANK_F, mix=deck_mode == "xattn_13_mix")
            else:
                self.deck_rank_enc = DeckRankEncoder(d, heads, mix=deck_mode == "xattn_13_mix")
            if deck_mode.startswith("xattn") and not self.ctx_xattn_mode:
                self.deck_rank_xattn = nn.ModuleDict({str(i): DeckCrossAttention(d, heads)
                                                      for i in expert_layers(deck_xattn_layers, layers)})
        # Boss cycle-status tokens (boss_mode): created last, so boss_mode=default builds exactly the model without.
        self.boss_hist_enc = self.boss_hist_xattn = None
        if boss_mode != "default":
            if self.boss_xattn_mode and (critic_stream or critic_expert):
                raise ValueError(f"boss_mode {boss_mode}: not with critic_stream / critic_expert (their encoders)")
            self.register_buffer("boss_hist_ids", torch.tensor(BOSS_IDS, dtype=torch.long), persistent=False)
            if self.boss_compact:
                self.boss_hist_enc = CompactBossEncoder(d)
            elif boss_mode == "seen_tok":
                self.boss_hist_enc = SeenBossTokenEncoder(d)
            elif boss_mode == "seen_concat":
                self.boss_hist_enc = SeenBossConcatEncoder(d)
            else:
                self.boss_hist_enc = BossHistoryEncoder(d)
            if self.boss_xattn_mode and not self.ctx_xattn_mode:
                self.boss_hist_xattn = nn.ModuleDict({str(i): BossCrossAttention(d, heads)
                                                      for i in expert_layers(boss_xattn_layers, layers)})
        # Run-entity tokens (run_tokens): dedicated tokens for deck, stake, small/big skip tags, and redeemed vouchers
        # (reusing self.deck_emb, self.stake_emb, self.tag, and self.center), un-overloading the blind token.
        # Created last so run_tokens=False builds the exact model without them.
        if self.run_tokens:
            self.register_buffer("voucher_cids", torch.tensor(VOUCHER_CENTER_IDS, dtype=torch.long), persistent=False)
            self.run_deck_zone = nn.Parameter(torch.randn(d) * 0.02)
            self.run_stake_zone = nn.Parameter(torch.randn(d) * 0.02)
            self.run_skip_zone = nn.Parameter(torch.randn(2, d) * 0.02)
            self.run_voucher_zone = nn.Parameter(torch.randn(d) * 0.02)
        # Unified live game-rule tokens (rule_tokens / rule_mode): 7 always-present semantic numeric rules + 6 packed
        # active rules + 1 dedicated deck token (rolemat/center + learned deck_emb) + 1 combined skip/tag token (blind
        # 1/2 skip tags + held tags summary + Anaglyph embedding), un-overloading blind. Created last so
        # rule_tokens=False / rule_mode=default is bit-identical.
        self.rule_enc = self.rule_xattn = None
        if self.rule_tokens:
            if self.rule_xattn_mode and (critic_stream or critic_expert):
                raise ValueError(f"rule_mode {self.rule_mode}: not with critic_stream / critic_expert (their encoders)")
            self.rule_enc = RuleTokenEncoder(d, N_RULES, RULE_SLOT_F)
            self.rule_deck_zone = nn.Parameter(torch.randn(d) * 0.02)
            self.rule_skip_zone = nn.Parameter(torch.randn(3, d) * 0.02)   # [small_skip, big_skip, held_tags_summary]
            self.rule_anaglyph_emb = nn.Parameter(torch.randn(d) * 0.02)
            if self.rule_xattn_mode and not self.ctx_xattn_mode:
                self.rule_xattn = nn.ModuleDict({str(i): BossCrossAttention(d, heads)
                                                 for i in expert_layers(rule_xattn_layers, layers)})
        # Unified shared context cross-attention (ctx_xattn=1): ONE boolean-masked BossCrossAttention per selected layer
        # over the concatenation of all active xattn context banks (deck_13 + rules + bosses).
        self.ctx_xattn = None
        if self.ctx_xattn_mode:
            if critic_stream or critic_expert:
                raise ValueError("ctx_xattn: not with critic_stream / critic_expert (their encoders)")
            self.ctx_xattn = nn.ModuleDict({str(i): BossCrossAttention(d, heads)
                                            for i in expert_layers(ctx_xattn_layers, layers)})

    @property
    def moe(self):
        """The TokenMoE (joker_experts=moe), else None."""
        return self.jexp if isinstance(self.jexp, TokenMoE) else None

    @property
    def held_moe(self):
        """The HeldMoE (joker_experts=held), else None."""
        return self.jexp if isinstance(self.jexp, HeldMoE) else None

    def held_candidates(self, x):
        """The held-joker candidates of observations x: (joker ids (B, J) - J_FIRST, routable (B, J)) of the joker
        slots (+ shop and pack slots with held_include_shop), in that order."""
        f = torch.cat([self.part(x, g) for g in self.held_groups], 1)
        jid = f[..., 1].long() - J_FIRST
        return jid, (f[..., 0] > 0) & (jid >= 0) & (jid < N_JOKER)

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Weights saved when the round context had fewer columns load too: glob_ctx's new input columns start at
        zero, so the outputs are unchanged while those features are 0 (best_score outside reward_mode=best_score).
        Also preserves prefix rows when entity_encoder grows (e.g. adding decks under rule_tokens=1)."""
        w = state_dict.get("glob_ctx.weight")
        if w is not None and w.shape[1] < self.n_ctx:
            state_dict = {**state_dict, "glob_ctx.weight": F.pad(w, (0, self.n_ctx - w.shape[1]))}
        cur = None
        for k, v in list(state_dict.items()):
            if k.startswith("entity_encoder.") and isinstance(v, torch.Tensor):
                if cur is None:
                    cur = self.state_dict()
                dst = cur.get(k)
                if dst is not None and dst.ndim == v.ndim and dst.shape[1:] == v.shape[1:] and v.shape[0] < dst.shape[0]:
                    buf = dst.detach().clone()
                    buf[:v.shape[0]].copy_(v)
                    state_dict = {**state_dict, k: buf}
        return super().load_state_dict(state_dict, *args, **kwargs)

    def part(self, x, name):
        """Observation group `name` of x as (B, rows, cols)."""
        off, r, c = self.g[name]
        return x[:, off:off + r * c].reshape(-1, r, c)

    def deck_counts(self, f, keep=None):
        """Draw-pile cards f (B, 120, CARD_F) (those in keep) as a normalized rank x suit / center / edition / seal histogram."""
        ids, present = f[..., 1:6].long(), (f[..., 0] > 0).float()
        if keep is not None:
            present = present * keep.float()
        Bn = f.shape[0]
        k0 = ids[..., 1].clamp(0, 15) * 6 + ids[..., 2].clamp(0, 5)
        k1 = ids[..., 0].clamp(0, N_CENTER) + 96
        k2 = ids[..., 3].clamp(0, 5) + (96 + N_CENTER + 1)
        k3 = ids[..., 4].clamp(0, 5) + (96 + N_CENTER + 1 + 6)
        tot = 96 + (N_CENTER + 1) + 6 + 6
        hist = torch.zeros(Bn, tot + 2, device=f.device, dtype=f.dtype)
        hist[:, :tot].scatter_add_(1, torch.cat([k0, k1, k2, k3], 1), present.repeat(1, 4))
        hist[:, tot] = present.sum(1)
        hist[:, tot + 1] = (symlog(f[..., 16]) * present).sum(1)
        return hist / 13.0

    def deck_ranks(self, fdeck, cw=None):
        """The draw pile fdeck (B, 120, CARD_F) as 13 rank tokens (B, 13, d) (DeckRankEncoder), its cards' attributes
        embedded with the card tables (center: the entity encoder's table cw when there is one)."""
        tables = (cw if cw is not None else self.center.weight, self.suit.weight, self.edition.weight, self.seal.weight)
        return self.deck_rank_enc(fdeck, tables, self.rank.weight[2:2 + N_DRAW_RANKS])

    def row_lens(self, x):
        """(B,) each row's real tokens: 4 + present cards + tags + draw-pile tokens (+ the target token)."""
        Bn = x.shape[0]
        f_cards = x[:, self.card_off:self.card_off + self.card_rows * self.cf].reshape(Bn, self.card_rows, self.cf)
        n = 4 + (f_cards[..., 0] > 0).sum(1) + (self.part(x, "tags")[..., 0].long() > 0).sum(1)
        fdeck = self.part(x, "deck")
        ids_d = fdeck.long()
        if self.self13:
            n = n + N_DRAW_RANKS
        elif self.deck_seal_tokens:
            pres = fdeck[..., 0] > 0
            seals = ids_d[..., 5].clamp(0, 4)
            n = n + sum((pres & (seals == s)).any(1).long() for s in range(1, 5))
        elif self.deck_xattn_only:
            pass   # (draw pile is in cross-attention dr + deck histogram token; 0 extra main-sequence slots)
        else:
            n = n + ((fdeck[..., 0] > 0) & ((ids_d[..., 1] != C_BASE) | (ids_d[..., 4] > 0) | (ids_d[..., 5] > 0))).sum(1)
        end = x.shape[1] - self.n_priv - self.n_fight - self.n_boss - self.n_rule - self.n_deck_rank
        if self.run_tokens:
            bt = self.part(x, "blind_tags")[:, 0].long()
            rc = self.part(x, "round_ctx")[:, 0]
            n = (n + 2 + (bt[:, 0] > 0).long() + (bt[:, 1] > 0).long()
                 + (rc[:, VOUCHER_CTX_OFF:VOUCHER_CTX_OFF + N_VOUCHERS] > 0.5).sum(1))
        elif self.rule_self:
            rf = x[:, end + self.n_fight + self.n_boss:end + self.n_fight + self.n_boss + self.n_rule].reshape(
                Bn, N_RULES, RULE_SLOT_F)
            bt = self.part(x, "blind_tags")[:, 0].long()
            sc = self.part(x, "scalars")[:, 0]
            tg = self.part(x, "tags")[..., 0].long()
            has_skip_tok = (bt[:, 0] > 0) | (bt[:, 1] > 0) | (tg > 0).any(1) | (sc[:, 38].long() == ANAGLYPH_BACK_ID)
            n = n + (rf[..., 0] > 0.5).sum(1) + 1 + has_skip_tok.long()
        if self.boss_mode == "compact_self":
            bf = x[:, end + self.n_fight:end + self.n_fight + self.n_boss].reshape(Bn, N_BOSSES, BOSS_SLOT_F)
            is_cur = bf[..., 2] > 0.5
            is_spent = bf[..., 1] > 0.5
            is_seen = is_spent & ~is_cur
            is_unseen = ((bf[..., 0] > 0.5) | (bf[..., 3] > 0.5)) & ~is_spent & ~is_cur
            n_boss = is_cur.any(1).long() + is_seen.any(1).long() + is_unseen.any(1).long()
            n = n + n_boss
        elif self.boss_self:
            n = n + self.n_boss_slots
        return n + int(self.target_token) + self.n_xro

    def n_slots(self):
        """Token slots before packing: 4 + card rows + tags + draw-pile slots (+ boss slots) (+ run/rule slots)
        (+ the target token's) (+ the extra readout tokens', last)."""
        n_draw = N_DRAW_RANKS if self.self13 else (4 if self.deck_seal_tokens else (0 if self.deck_xattn_only else self.g["deck"][1]))
        return (4 + self.card_rows + self.g["tags"][1] + n_draw + self.n_boss_slots
                + (N_RUN_SLOTS if self.run_tokens else (N_RULE_SLOTS if self.rule_self else 0))
                + int(self.target_token) + self.n_xro)

    def forward(self, x, extra=False, critic=True):
        """critic: with a critic stream, whether to run it (False: the value output is the value head on the actor's
        stream, as without one)."""
        enc = getattr(self, "entity_encoder", None)
        cw = enc.table() if enc is not None else None
        if self.len_buckets <= 1 and self.len_round <= 1 and self.rows_fn is None:
            return self._rows(x, extra, None, critic) if cw is None else self._rows(x, extra, None, critic, cw)
        rows = self._rows if self.rows_fn is None else self.rows_fn[self.training]
        S = self.n_slots()
        lens = self.row_lens(x)
        if self.len_buckets <= 1:
            ln = int(lens.max())
            L = min(S, -(-ln // self.len_round) * self.len_round)
            return rows(x, extra, L, critic) if cw is None else rows(x, extra, L, critic, cw)
        plan = SP.bucket_plan(torch.bincount(lens, minlength=S + 1).tolist(), self.len_buckets, self.len_round, S)
        if len(plan) == 1:
            return rows(x, extra, plan[0][1], critic) if cw is None else rows(x, extra, plan[0][1], critic, cw)
        order = torch.argsort(lens, stable=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(order), device=order.device)
        outs, s0 = [], 0
        for nb, L in plan:
            idx = order[s0:s0 + nb]
            xb = x.index_select(0, idx)
            outs.append(rows(xb, extra, L, critic) if cw is None else rows(xb, extra, L, critic, cw))
            s0 += nb

        def merge(parts):
            if parts[0] is None:
                return None
            if isinstance(parts[0], torch.Tensor):
                return torch.cat(parts, 0).index_select(0, inv)
            return type(parts[0])(merge([p[i] for p in parts]) for i in range(len(parts[0])))
        return merge(outs)

    def _rows(self, x, extra=False, L=None, critic=True, cw=None):
        """The forward of rows x (B, D), each independent, packed to L tokens (default: the longest row's)."""
        Bn = x.shape[0]
        sc = self.part(x, "scalars")[:, 0]
        end = x.shape[1] - self.n_priv - self.n_fight - self.n_boss - self.n_rule - self.n_deck_rank   # (the selection features' end)
        parts = [sc, self.part(x, "hand_levels").reshape(Bn, -1), self.part(x, "counts")[:, 0], x[:, end - self.n_sel:end]]
        if self.glob_ctx_num is not None:
            h0 = self.glob_num(torch.cat(parts, 1)) + self.glob_ctx_num(self.part(x, "round_ctx")[:, 0])
        elif self.glob_num is not None:
            h0 = self.glob_num(torch.cat(parts + [self.part(x, "round_ctx")[:, 0]], 1))
        else:
            h0 = self.glob[0](symlog(torch.cat(parts, 1)))
            h0 = h0 + self.glob_ctx(self.part(x, "round_ctx")[:, 0])
        if self.fight_in is not None:
            h0 = h0 + self.fight_in(x[:, end:end + self.n_fight])
        glob = self.glob[2](self.glob[1](h0))
        bt = self.part(x, "blind_tags")[:, 0].long()
        if self.run_tokens or self.rule_tokens:
            blind = self.blind(sc[:, 17].long().clamp(0, N_BLIND)) + self.boss(sc[:, 27].long().clamp(0, N_BLIND))
        else:
            blind = (self.blind(sc[:, 17].long().clamp(0, N_BLIND)) + self.boss(sc[:, 27].long().clamp(0, N_BLIND))
                     + self.tag(bt[:, 0].clamp(0, N_TAG)) + self.tag(bt[:, 1].clamp(0, N_TAG))
                     + self.boss(bt[:, 2].clamp(0, N_BLIND)))
            if self.deck_emb is not None:
                blind = blind + self.deck_emb(sc[:, 38].long().clamp(0, 19)) + self.stake_emb(sc[:, 37].long().clamp(0, 9))
        fdeck = self.part(x, "deck")
        ids_d = fdeck.long()
        f_cards = x[:, self.card_off:self.card_off + self.card_rows * self.cf].reshape(Bn, self.card_rows, self.cf)
        cm = f_cards[..., 0] > 0
        tg = self.part(x, "tags")[..., 0].long()
        tm = tg > 0
        dr = None
        if self.deck_rank_enc is not None:
            if self.deck_rank_fast:
                dr_off = end + self.n_fight + self.n_boss + self.n_rule
                drf = x[:, dr_off:dr_off + self.n_deck_rank].reshape(Bn, N_DECK_RANKS, DECK_RANK_F)
                dr = self.deck_rank_enc(drf, self.rank.weight[2:2 + N_DRAW_RANKS])
            else:
                dr = self.deck_ranks(fdeck, cw)
        bh = bh_mask = None
        if self.boss_hist_enc is not None:
            bf = x[:, end + self.n_fight:end + self.n_fight + self.n_boss].reshape(Bn, N_BOSSES, BOSS_SLOT_F)
            if self.boss_compact:
                bh, bh_mask = self.boss_hist_enc(bf, self.boss.weight[self.boss_hist_ids])
            else:
                bh = self.boss_hist_enc(bf, self.boss.weight[self.boss_hist_ids])
        if self.self13:   # (the 13 draw-rank slots, always present; the deck token: the whole draw pile)
            deck = self.deck(self.deck_counts(fdeck))
            keep = torch.cat([torch.ones(Bn, 4, dtype=torch.bool, device=x.device), cm, tm,
                              torch.ones(Bn, N_DRAW_RANKS, dtype=torch.bool, device=x.device)], 1)
            all_cards = f_cards
        elif self.deck_seal_tokens:
            pres_d = fdeck[..., 0] > 0
            seals_d = ids_d[..., 5].clamp(0, 4)
            deck = self.deck(self.deck_counts(fdeck, keep=(pres_d & (seals_d == 0))))
            seal_keep = torch.stack([(pres_d & (seals_d == s)).any(1) for s in range(1, 5)], 1)
            seal_toks = torch.stack(
                [self.deck(self.deck_counts(fdeck, keep=(pres_d & (seals_d == s))))
                 + self.seal.weight[s] + self.group.weight[len(CARD_GROUPS) + 2] for s in range(1, 5)], 1)
            keep = torch.cat([torch.ones(Bn, 4, dtype=torch.bool, device=x.device), cm, tm, seal_keep], 1)
            all_cards = f_cards
        elif self.deck_xattn_only:
            deck = self.deck(self.deck_counts(fdeck))
            keep = torch.cat([torch.ones(Bn, 4, dtype=torch.bool, device=x.device), cm, tm], 1)
            all_cards = f_cards
        else:
            special = (fdeck[..., 0] > 0) & ((ids_d[..., 1] != C_BASE) | (ids_d[..., 4] > 0) | (ids_d[..., 5] > 0))
            deck = self.deck(self.deck_counts(fdeck, keep=~special))
            keep = torch.cat([torch.ones(Bn, 4, dtype=torch.bool, device=x.device), cm, tm, special], 1)
            all_cards = torch.cat([f_cards, fdeck], 1)
        if self.boss_self:   # boss-history slots: 3 compact, 1 seen_tok/seen_concat, or 28 full
            keep = torch.cat([keep, bh_mask if self.boss_compact else torch.ones(Bn, self.n_boss_slots, dtype=torch.bool, device=x.device)], 1)
        rf = rule_keep = None
        if self.rule_tokens:
            rf = x[:, end + self.n_fight + self.n_boss:end + self.n_fight + self.n_boss + self.n_rule].reshape(
                Bn, N_RULES, RULE_SLOT_F)
            has_skip_tok = ((bt[:, 0:1] > 0) | (bt[:, 1:2] > 0) | tm.any(1, keepdim=True)
                            | (sc[:, 38:39].long() == ANAGLYPH_BACK_ID))
            rule_keep = torch.cat([rf[..., 0] > 0.5, torch.ones(Bn, 1, dtype=torch.bool, device=x.device),
                                   has_skip_tok], 1)
        if self.run_tokens:   # deck (1) + stake (1) + skip tags (0..2) + redeemed vouchers (0..32)
            rc = self.part(x, "round_ctx")[:, 0]
            run_keep = torch.cat([torch.ones(Bn, 2, dtype=torch.bool, device=x.device),
                                  (bt[:, 0:1] > 0), (bt[:, 1:2] > 0),
                                  rc[:, VOUCHER_CTX_OFF:VOUCHER_CTX_OFF + N_VOUCHERS] > 0.5], 1)
            keep = torch.cat([keep, run_keep], 1)
        elif self.rule_self:   # 13 live game-rule slots + 1 deck token (always present) + 1 skip/tag/anaglyph slot
            keep = torch.cat([keep, rule_keep], 1)
        if self.target_token:   # the target token's slot: the last, always present
            keep = torch.cat([keep, torch.ones(Bn, 1, dtype=torch.bool, device=x.device)], 1)
        if self.n_xro:   # the extra readouts' slots: the last ones, always present
            keep = torch.cat([keep, torch.ones(Bn, self.n_xro, dtype=torch.bool, device=x.device)], 1)
        S = keep.shape[1]
        if L is None:
            L = int(keep.sum(1).max())
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :L]
        keep = keep.gather(1, order)
        inv = torch.zeros(Bn, S, dtype=torch.long, device=x.device)
        inv.scatter_(1, order, torch.arange(L, device=x.device).expand(Bn, L))
        tok = inv[:, self.atok]
        sub = order[:, 4:] - 4
        is_tag = (sub >= self.card_rows) & (sub < self.card_rows + tg.shape[1])
        if self.self13:
            r_idx = sub - self.card_rows - tg.shape[1]
            is_rank_deck = (r_idx >= 0) & (r_idx < N_DRAW_RANKS)
            c_idx = torch.where(sub < self.card_rows, sub, 0)
        elif self.deck_seal_tokens:
            is_seal_deck = (sub >= self.card_rows + tg.shape[1]) & (sub < self.card_rows + tg.shape[1] + 4)
            c_idx = torch.where(sub < self.card_rows, sub, 0)
        elif self.deck_xattn_only:
            c_idx = torch.where(sub < self.card_rows, sub, 0)
        else:
            c_idx = torch.where(sub < self.card_rows, sub,
                                torch.where(sub >= self.card_rows + tg.shape[1], sub - tg.shape[1], 0))
            if self.boss_self or self.run_tokens or self.rule_self or self.target_token or self.n_xro:   # (slots past the draw pile read card 0 and
                # are replaced below)
                c_idx = torch.where(c_idx < all_cards.shape[1], c_idx, 0)
        n_draw = N_DRAW_RANKS if self.self13 else (4 if self.deck_seal_tokens else (0 if self.deck_xattn_only else self.g["deck"][1]))
        if self.boss_self:
            b_idx = sub - (self.card_rows + tg.shape[1] + n_draw)
            is_boss_hist = (b_idx >= 0) & (b_idx < self.n_boss_slots)
        if self.run_tokens:
            run_off = self.card_rows + tg.shape[1] + n_draw + self.n_boss_slots
            run_idx = sub - run_off
            is_run = (run_idx >= 0) & (run_idx < N_RUN_SLOTS)
        elif self.rule_self:
            rule_off = self.card_rows + tg.shape[1] + n_draw + self.n_boss_slots
            rule_idx = sub - rule_off
            is_rule = (rule_idx >= 0) & (rule_idx < N_RULE_SLOTS)
        fc = all_cards.gather(1, c_idx[..., None].expand(-1, -1, self.cf))
        ids = fc.long()
        cid = ids[..., 1].clamp(0, N_CENTER)
        gi = torch.where(sub < self.card_rows, self.card_gi[c_idx.clamp(max=self.card_rows - 1)], len(CARD_GROUPS) + 2)
        c_emb = F.embedding(cid, cw) if cw is not None else self.center(cid)
        num_e = self.num(fc[..., 6:6 + self.n_num]) if self.num_enc in ("periodic", "periodic_clean") else self.num(symlog(fc[..., 6:6 + self.n_num]))
        ct = (c_emb + self.rank(ids[..., 2].clamp(0, 15))
              + self.suit(ids[..., 3].clamp(0, 5)) + self.edition(ids[..., 4].clamp(0, 5))
              + self.seal(ids[..., 5].clamp(0, 5)) + num_e
              + self.group(gi) + self.slot(self.card_si[c_idx.clamp(max=self.card_rows - 1)]))
        h_id = torch.where(cid == self.todo_feature, ids[..., 18] - 1, self.card_hand[cid])
        ct = ct + self.hand_emb(h_id.clamp(0, 12)) * (h_id >= 0)[..., None]
        t_idx = (sub - self.card_rows).clamp(0, tg.shape[1] - 1)
        tt = self.tag(tg.gather(1, t_idx).clamp(0, N_TAG)) + self.group.weight[len(CARD_GROUPS) + 1]
        ct = torch.where(is_tag[..., None], tt, ct)
        if self.self13:
            rt = dr.to(ct.dtype).gather(1, r_idx.clamp(0, N_DRAW_RANKS - 1)[..., None].expand(-1, -1, self.d))
            ct = torch.where(is_rank_deck[..., None], rt + self.group.weight[len(CARD_GROUPS) + 2], ct)
        elif self.deck_seal_tokens:
            s_idx = (sub - self.card_rows - tg.shape[1]).clamp(0, 3)
            st = seal_toks.gather(1, s_idx[..., None].expand(-1, -1, self.d))
            ct = torch.where(is_seal_deck[..., None], st, ct)
        if self.boss_self:
            bt_tok = bh.to(ct.dtype).gather(1, b_idx.clamp(0, self.n_boss_slots - 1)[..., None].expand(-1, -1, self.d))
            ct = torch.where(is_boss_hist[..., None], bt_tok, ct)
        rule_toks = None
        if self.run_tokens:
            d_tok = self.deck_emb(sc[:, 38].long().clamp(0, 19)) + self.run_deck_zone
            s_tok = self.stake_emb(sc[:, 37].long().clamp(0, 9)) + self.run_stake_zone
            sk0 = self.tag(bt[:, 0].clamp(0, N_TAG)) + self.run_skip_zone[0]
            sk1 = self.tag(bt[:, 1].clamp(0, N_TAG)) + self.run_skip_zone[1]
            v_emb = F.embedding(self.voucher_cids, cw) if cw is not None else self.center(self.voucher_cids)
            v_tok = (v_emb + self.run_voucher_zone)[None].expand(Bn, -1, -1)
            run_toks = torch.cat([d_tok[:, None], s_tok[:, None], sk0[:, None], sk1[:, None], v_tok], 1).to(ct.dtype)
            rt = run_toks.gather(1, run_idx.clamp(0, N_RUN_SLOTS - 1)[..., None].expand(-1, -1, self.d))
            ct = torch.where(is_run[..., None], rt, ct)
        elif self.rule_tokens:
            r_tok = self.rule_enc(rf)
            d_cid = sc[:, 38].long().clamp(0, 16)
            d_base = F.embedding(d_cid, cw) if cw is not None else self.center(d_cid)
            d_tok = F.layer_norm(d_base.float() + self.deck_emb(d_cid).float() + self.rule_deck_zone.float(), (self.d,))
            held_tag_sum = (self.tag(tg.clamp(0, N_TAG)).float() * tm[..., None].float()).sum(1)
            has_held = tm.any(1, keepdim=True).float()
            is_ana = (sc[:, 38:39].long() == ANAGLYPH_BACK_ID).float()
            sk = F.layer_norm(
                (self.tag(bt[:, 0].clamp(0, N_TAG)).float() + self.rule_skip_zone[0].float()) * (bt[:, 0:1] > 0).float()
                + (self.tag(bt[:, 1].clamp(0, N_TAG)).float() + self.rule_skip_zone[1].float()) * (bt[:, 1:2] > 0).float()
                + held_tag_sum + self.rule_skip_zone[2].float() * has_held
                + self.rule_anaglyph_emb.float() * is_ana,
                (self.d,),
            )
            rule_toks = torch.cat([r_tok, d_tok[:, None], sk[:, None]], 1).to(ct.dtype)
            if self.rule_self:
                rt = rule_toks.gather(1, rule_idx.clamp(0, N_RULE_SLOTS - 1)[..., None].expand(-1, -1, self.d))
                ct = torch.where(is_rule[..., None], rt, ct)
        if self.target_token:
            tid = self.target_ids(x)
            t_emb = F.embedding(tid, cw) if cw is not None else self.center(tid)
            te = torch.where((tid > 0)[:, None], t_emb + self.target_type, self.target_null)
            ct = torch.where((sub == self.tgt_slot - 4)[..., None], te[:, None].to(ct.dtype), ct)
        if self.n_xro:
            xi = sub - (self.base_slots - 4)
            xt = self.readout_x[xi.clamp(0, self.n_xro - 1)]
            ct = torch.where((xi >= 0)[..., None], xt.to(ct.dtype), ct)
        seq = torch.cat([self.readout.expand(Bn, -1)[:, None], glob[:, None], blind[:, None], deck[:, None], ct], 1)
        am = None
        if self.readout_readonly:   # (queries x keys: a readout key only for readout queries)
            isr = self.ro_slot_mask[order]
            am = (keep[:, None, :] & (isr[:, :, None] | ~isr[:, None, :]))[:, None]
        elif self.value_token:   # (the value token's key only for its own query)
            isv = self.vt_slot_mask[order]
            am = (keep[:, None, :] & (isv[:, :, None] | ~isv[:, None, :]))[:, None]
        if self.pair_bias_mod is not None:
            from .rel_bias import F_SELECTED
            is_card = sub < self.card_rows
            c_gi = torch.where(is_tag, len(CARD_GROUPS) + 1, gi)
            if self.boss_self:
                c_gi = torch.where(is_boss_hist, len(CARD_GROUPS) + 3, c_gi)
            if self.run_tokens:
                is_skip = is_run & ((run_idx == 2) | (run_idx == 3))
                c_gi = torch.where(is_run, len(CARD_GROUPS), c_gi)
                c_gi = torch.where(is_skip, len(CARD_GROUPS) + 1, c_gi)
            elif self.rule_self:
                is_skip = is_rule & (rule_idx >= N_RULES + 1)
                c_gi = torch.where(is_rule, len(CARD_GROUPS), c_gi)
                c_gi = torch.where(is_skip, len(CARD_GROUPS) + 1, c_gi)
            pre_gi = torch.tensor([11, 12, 13, 14], dtype=torch.long, device=x.device).expand(Bn, 4)
            t_gi = torch.cat([pre_gi, c_gi], 1)
            z4 = torch.zeros(Bn, 4, dtype=torch.long, device=x.device)
            c_rank = torch.where(is_card, ids[..., 2].clamp(0, 15), 0)
            if self.self13:   # (the draw-rank slots carry their rank, so the rank relations reach them)
                c_rank = torch.where(is_rank_deck, r_idx.clamp(0, N_DRAW_RANKS - 1) + 2, c_rank)
            c_suit = torch.where(is_card, torch.where(cid == HAND_CENTERS["m_wild"], 5, ids[..., 3].clamp(0, 5)), 0)
            t_rank = torch.cat([z4, c_rank], 1)
            t_suit = torch.cat([z4, c_suit], 1)
            c_sel = is_card & (gi == 0) & (fc[..., F_SELECTED] > 0.5)
            t_sel = torch.cat([torch.zeros(Bn, 4, dtype=torch.bool, device=x.device), c_sel], 1)
            c_si = self.card_si[c_idx.clamp(max=self.card_rows - 1)]
            c_jslot = torch.where(is_card & (gi == 1), c_si, -1)
            t_jslot = torch.cat([torch.full((Bn, 4), -1, dtype=torch.long, device=x.device), c_jslot], 1)
            attr_in = None
            if self.pair_bias_mod.use_attr:
                tag_id = tg.gather(1, t_idx).clamp(0, N_TAG)
                attr_in = (cid, ids[..., 2].clamp(0, 15), ids[..., 3].clamp(0, 5), ids[..., 4].clamp(0, 5),
                           ids[..., 5].clamp(0, 5), h_id, fc, is_card, is_tag, tag_id,
                           sc[:, 27].long().clamp(0, N_BLIND), bt[:, 2].clamp(0, N_BLIND))
            pb = self.pair_bias_mod(t_gi, t_rank, t_suit, t_sel, t_jslot, attr_in).to(seq.dtype)
            valid = keep[:, None, None, :] if am is None else am
            am = pb.masked_fill(~valid, float("-inf"))
        deck_x = None
        if self.deck_rank_xattn is not None:   # (the query tokens' ranks: cards with a rank; 0 for every other token)
            is_cardrow = sub < self.card_rows
            if not self.deck_seal_tokens and not self.deck_xattn_only:
                is_cardrow = is_cardrow | ((sub >= self.card_rows + tg.shape[1])   # (the special draw-pile cards)
                                           & (sub < self.card_rows + tg.shape[1] + self.g["deck"][1]))
            q_rank = torch.where(is_cardrow & (fc[..., 29] > 0.5), ids[..., 2].clamp(0, 15), 0)
            rels, noncard = draw_rank_relations(torch.cat([q_rank.new_zeros(Bn, 4), q_rank], 1))
            deck_x = (self.deck_rank_xattn, dr, rels, noncard)
        boss_x = (self.boss_hist_xattn, bh, bh_mask) if self.boss_hist_xattn is not None else None
        rule_x = (self.rule_xattn, rule_toks, rule_keep) if self.rule_xattn is not None else None
        if self.ctx_xattn is not None:
            ctx_parts, ctx_masks = [], []
            if self.deck_mode.startswith("xattn") and dr is not None:
                ctx_parts.append(dr.to(seq.dtype))
                ctx_masks.append(torch.ones(Bn, dr.shape[1], dtype=torch.bool, device=x.device))
            if self.rule_xattn_mode and rule_toks is not None:
                ctx_parts.append(rule_toks.to(seq.dtype))
                ctx_masks.append(rule_keep)
            if self.boss_xattn_mode and bh is not None:
                ctx_parts.append(bh.to(seq.dtype))
                ctx_masks.append(bh_mask if bh_mask is not None else torch.ones(Bn, bh.shape[1], dtype=torch.bool, device=x.device))
            if ctx_parts:
                rule_x = (self.ctx_xattn, torch.cat(ctx_parts, 1), torch.cat(ctx_masks, 1))
        vrows = None
        if self.cstream is not None:
            vrows = inv[:, self.ro_v_slots] if self.n_xro else None
            h = self._joker_encode(x, seq, keep, inv, all_cards, S, cid, sub, am, vrows=vrows, critic=critic)
        elif self.critic is not None:
            h = self._joker_encode(x, seq, keep, inv, all_cards, S, cid, sub, am)
        elif not self.target_token and self.jexp is None:
            if deck_x is None and boss_x is None and rule_x is None:
                h = self.norm(self.enc(seq, src_key_padding_mask=~keep) if am is None
                              else self.enc(seq, src_key_padding_mask=~keep, attn_mask=am))
            else:
                h = self.norm(self.enc(seq, src_key_padding_mask=~keep, attn_mask=am, deck=deck_x, boss=boss_x,
                                       rule=rule_x))
        else:
            h = self._joker_encode(x, seq, keep, inv, all_cards, S, cid, sub, am, deck=deck_x, boss=boss_x,
                                   rule=rule_x)
        hc = None
        if self.cstream is not None:
            h, hc = h
        if self.critic is not None:   # (the value token's state, from the critic expert)
            h, ro_v = h
            ro = h[:, 0]
        elif self.n_xro:
            ro_v = h.gather(1, inv[:, self.ro_v_slots, None].expand(-1, -1, h.shape[2])).flatten(1)
            ro = h.gather(1, inv[:, self.ro_p_slots, None].expand(-1, -1, h.shape[2])).flatten(1)
        else:
            ro = ro_v = h[:, 0]
        ro_v_a = ro_v
        if hc is not None:   # (the value readout state(s), from the critic stream)
            ro_v = hc.flatten(1)
        verb_logits = self.verb_head(h)
        card = verb_logits[torch.arange(Bn, device=x.device)[:, None], tok, self.verb.clamp(min=0)]
        glob_l = self.glob_head(ro)[:, self.aslot.clamp(max=self.n_glob_act - 1)]
        logits = torch.where(self.verb >= 0, card, glob_l)
        if self.sep is not None:   # (critic_separate: [the separate critic's heads, the shared heads])
            vt = self._heads(ro_v_a, self.v, self.v_aux, Bn)
            vc = self.sep._rows(x, False, L, True)[1] if critic else vt
            v = torch.cat([vc, vt], -1)
        elif self.cv is not None:   # (critic_trunk_aux: [the critic's heads on the stream, the shared heads])
            vt = self._heads(ro_v_a, self.v, self.v_aux, Bn)
            vc = vt if hc is None else self._heads(ro_v, self.cv["v"], self.cv["v_aux"] if self.v_aux is not None
                                                   else None, Bn)
            v = torch.cat([vc, vt], -1)
        elif self.v_aux is not None:
            v = self._heads(ro_v, self.v, self.v_aux, Bn)
        else:
            v = self.v(ro_v).view(Bn, *self.v_shape) if self.vfeat is None else self._value_feats(x, ro_v)
        if not extra:
            return logits, v
        off = self.tok_off["hand"]
        hpos = inv[:, off:off + MAX_HAND]
        hand_h = h.gather(1, hpos[..., None].expand(-1, -1, h.shape[2]))
        vpos = inv[:, self.sel_vtok]
        sel_h = h.gather(1, vpos[..., None].expand(-1, -1, h.shape[2]))
        if self.n_xro:   # (verbs scored from the readout: the policy readouts, projected to d with Kp > 1)
            pq = ro if self.ro_proj is None else self.ro_proj(ro)
            sel_h = torch.where((self.sel_vtok == 0)[None, :, None], pq[:, None].to(sel_h.dtype), sel_h)
        joff = self.tok_off["jokers"]
        jpos = inv[:, joff:joff + 20]
        joker_h = h.gather(1, jpos[..., None].expand(-1, -1, h.shape[2]))
        jc = self.part(x, "jokers")[..., 1].long()
        mods = (jc[..., None] == self.mod_centers).any(1)
        return logits, v, hand_h, sel_h, (self.part(x, "hand")[..., 1:4].long(), mods), joker_h, ro

    @property
    def _vsplit(self):
        """Whether the value output is [the critic's heads, the shared heads] (critic_trunk_aux / critic_separate)."""
        return self.cv is not None or self.sep is not None

    def critic_values(self, x):
        """The values (B,) / (B, heads) the critic gives x (PPO's value pass): critic_separate runs the separate
        network alone; otherwise the full forward."""
        if self.sep is not None:
            return self._value1(self.sep(x)[1])
        return self.value(self(x)[1])

    @torch.no_grad()
    def copy_separate_from_actor(self):
        """critic_separate made from a checkpoint without one: the separate network <- the actor's weights."""
        own = {k: t for k, t in self.state_dict().items() if not k.startswith(("sep.", "cstream.", "cv."))}
        self.sep.load_state_dict(own, strict=False)

    def _heads(self, ro_v, v, v_aux, Bn):
        """The value logits of value heads (v, v_aux) on the value readout state(s) ro_v."""
        if v_aux is None:
            return v(ro_v).view(Bn, *self.v_shape)
        hv = v[1](v[0](ro_v))
        return torch.cat([v[2](hv)] + [out(hv) for out in v_aux], -1)

    @torch.no_grad()
    def copy_critic_heads(self):
        """critic_trunk_aux: the critic's value heads <- the shared ones (a model without them, as loaded)."""
        self.cv["v"].load_state_dict(self.v.state_dict())
        if self.v_aux is not None:
            self.cv["v_aux"].load_state_dict(self.v_aux.state_dict())

    def _value_feats(self, x, ro_v):
        """The value head's output with the injected features (value_feats, value_mono)."""
        f = self.vfeat(x)
        fz = ((f - self.feat_mu) / self.feat_sd).to(ro_v.dtype)
        v = self.v[2](self.v[1](self.v[0](ro_v) + self.v_feat(fz)))
        if self.v_mono:
            lam = (F.softplus(self.mono_w) * f[:, self.vfeat.mono]).sum(1, keepdim=True)
            v = v.float() + lam * self.tilt
        return v.view(x.shape[0], *self.v_shape)

    def hl_gauss(self, target):
        """The HL-Gauss target distribution (..., bins) of returns `target` (...)."""
        return self._hl_gauss(target, self.v_edges, self.v_sigma)

    @staticmethod
    def _hl_gauss(target, edges, sigma):
        t = target.float().clamp(edges[0], edges[-1])[..., None]
        cdf = torch.special.ndtr((edges - t) / sigma)
        p = cdf[..., 1:] - cdf[..., :-1]
        return p / p.sum(-1, keepdim=True)

    def _head_grid(self, k):
        """(edges, centers, sigma) of value head k (value_aux)."""
        if k == 0:
            return self.v_edges, self.v_centers, self.v_sigma
        return getattr(self, f"v_edges_{k}"), getattr(self, f"v_centers_{k}"), self.v_head_grids[k]

    def value_readout(self, ro_v):
        """The shared value representation (B, dv) of the value readout state(s) ro_v, which every value head's output
        layer reads (value_aux)."""
        return self.v[1](self.v[0](ro_v))

    def value_heads_out(self):
        """The value heads' output layers by name (value_aux): {"src": v[2], "win": v_aux[0]}; with two aux heads (the
        anneal's anneal_src_split=deckfix) {"src": v[2], "deckfix": v_aux[0], "win": v_aux[1]}."""
        names = ["win"] if len(self.v_aux) == 1 else (
            ["deckfix", "win"] if len(self.v_aux) == 2 else
            ["deckfix", "win", "aux_win"] + [f"aux{k}" for k in range(3, len(self.v_aux))]
        )
        return {"src": self.v[2], **dict(zip(names, self.v_aux))}

    def value_heads(self, vout):
        """The forward's value output split per head (value_aux): a list of (B, bins_k) logits (critic_trunk_aux: the
        critic's heads)."""
        if self._vsplit:
            vout = vout[..., :self.v_width]
        return list(vout.split(self.v_head_bins, -1))

    def value(self, vout):
        """The values (B,) of the forward's value output; (B, heads) with value_aux (critic_trunk_aux: the critic's
        heads')."""
        if self._vsplit:
            vout = vout[..., :self.v_width]
        return self._value1(vout)

    def value_loss(self, vout, target):
        """Each row's value loss (B,) against returns `target` (B,): half the squared error, or the HL-Gauss
        cross-entropy. With value_aux: per head, (B, heads) against `target` (B, heads). critic_trunk_aux: the critic
        heads' loss + the shared heads' (the auxiliary trunk loss), per head."""
        if self._vsplit:
            return self._value_loss1(vout[..., :self.v_width], target) + self._value_loss1(vout[..., self.v_width:],
                                                                                            target)
        return self._value_loss1(vout, target)

    def _value1(self, vout):
        if not self.v_bins:
            return vout.float()
        if self.v_aux is not None:
            return torch.stack([(lg.float().softmax(-1) * self._head_grid(k)[1]).sum(-1)
                                for k, lg in enumerate(vout.split(self.v_head_bins, -1))], -1)
        return (vout.float().softmax(-1) * self.v_centers).sum(-1)

    def _value_loss1(self, vout, target):
        if not self.v_bins:
            return 0.5 * (vout - target) ** 2
        if self.v_aux is not None:
            out = []
            for k, lg in enumerate(vout.split(self.v_head_bins, -1)):
                edges, _, sigma = self._head_grid(k)
                out.append(-(self._hl_gauss(target[:, k], edges, sigma) * lg.float().log_softmax(-1)).sum(-1))
            return torch.stack(out, -1)
        return -(self.hl_gauss(target) * vout.float().log_softmax(-1)).sum(-1)

    def target_ids(self, x):
        """(B,) the target joker's center feature (0: none, also when the layout has no target group)."""
        if self.tgt_off is None:
            return torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return x[:, self.tgt_off].long().clamp(0, N_CENTER)

    def _joker_encode(self, x, seq, keep, inv, all_cards, S, cid, sub, attn_mask=None, vrows=None, critic=True,
                      deck=None, boss=None, rule=None):
        """The encoder with the joker experts (and / or the target token, packed in seq at slot tgt_slot)."""
        Bn = x.shape[0]
        route = None
        if self.moe is not None:
            route = self._moe_ctx(x, keep, cid, sub)
        elif self.held_moe is not None:
            route = self.jexp.route(*self.held_candidates(x), keep)
        elif self.jexp is not None:
            L = seq.shape[1]
            cc = all_cards[:, self.jcand]
            jid = cc[..., 1].long() - J_FIRST
            eid = torch.where((cc[..., 0] > 0) & (jid >= 0) & (jid < N_JOKER), jid, -1)
            pos = inv[:, 4 + self.jcand]
            if self.target_token:
                jt = self.target_ids(x) - J_FIRST
                eid = torch.cat([eid, torch.where((jt >= 0) & (jt < N_JOKER), jt, -1)[:, None]], 1)
                pos = torch.cat([pos, inv[:, self.tgt_slot:self.tgt_slot + 1]], 1)
            tok = pos + torch.arange(Bn, device=x.device)[:, None] * L
            route = self.jexp.route(tok.reshape(-1), eid.reshape(-1), Bn, n_tok=Bn * L)
        if self.cstream is not None:
            hg, hc = self.cstream.encode(self.enc, seq, keep, attn_mask, self.jexp, route, vrows, run=critic)
            return self.norm(hg), hc
        if self.critic is not None:
            priv = None
            if self.critic.privileged:
                priv = self.critic.priv_tokens(self, x[:, x.shape[1] - self.n_priv:])
            hg, hv = self.critic.encode(self.enc, seq, keep, attn_mask, self.jexp, route, priv)
            return self.norm(hg), hv
        if deck is not None or boss is not None or rule is not None:
            return self.norm(self.enc(seq, src_key_padding_mask=~keep, lora=self.jexp, route=route, attn_mask=attn_mask,
                                      deck=deck, boss=boss, rule=rule))
        if attn_mask is None:
            return self.norm(self.enc(seq, src_key_padding_mask=~keep, lora=self.jexp, route=route))
        return self.norm(self.enc(seq, src_key_padding_mask=~keep, lora=self.jexp, route=route, attn_mask=attn_mask))

    def _moe_ctx(self, x, keep, cid, sub):
        """TokenMoE's routing context: (keep (B, L), the tokens' own joker center embeddings (B, L, d; 0 for every
        token that is not a joker card), the mean center embedding of the held jokers (B, d)); the embeddings are
        detached. With the plain router only keep is used."""
        if self.moe.router != "joker":
            return keep, None, None
        Bn = x.shape[0]
        isj = (sub < self.card_rows) & (cid >= J_FIRST) & (cid < J_FIRST + N_JOKER) & keep[:, 4:]
        cw = self.center.weight.detach()
        jtok = F.embedding(cid, cw) * isj[..., None].to(cw.dtype)
        jtok = torch.cat([jtok.new_zeros(Bn, 4, self.d), jtok], 1)
        jf = self.part(x, "jokers")
        held = (jf[..., 0] > 0).to(cw.dtype)
        je = F.embedding(jf[..., 1].long().clamp(0, N_CENTER), cw)
        jctx = (je * held[..., None]).sum(1) / held.sum(1, keepdim=True).clamp(min=1)
        return keep, jtok, jctx

    def moe_step(self):
        """After each optimizer step: the MoE bias balancer's update (no-op without joker_experts=moe)."""
        if self.moe is not None:
            self.moe.after_step()

    def moe_aux_weight(self, w):
        """The gradient weight of the MoE aux loss per row (moe_aux_coef / minibatch rows; 0: off)."""
        if self.moe is not None and self.moe.balance == "aux":
            self.moe.aux_w.fill_(w)

    @torch.no_grad()
    def joker_stats(self, x):
        """Joker conditioning metrics on observations x: the share of rows with a target, routed tokens per row (mean,
        max and fraction of real tokens; compare mean/max with joker_expert_cap) and each adapted layer's adapter norm."""
        m = {}
        tid = self.target_ids(x)
        if self.target_token or self.jexp is not None:
            m["jt_target_frac"] = float((tid > 0).float().mean())
        if self.moe is not None:
            m.update(self.moe.norms())
        elif self.held_moe is not None:
            n = self.jexp.held(*self.held_candidates(x))[2]
            m["held_n_mean"], m["held_n_max"] = float(n.float().mean()), int(n.max())
            m.update(self.jexp.norms())
        elif self.jexp is not None:
            Bn = x.shape[0]
            f = x[:, self.card_off:self.card_off + self.card_rows * self.cf].reshape(Bn, self.card_rows, self.cf)
            cc = f[:, self.jcand]
            jid = cc[..., 1].long() - J_FIRST
            n = ((cc[..., 0] > 0) & (jid >= 0) & (jid < N_JOKER)).sum(1)
            if self.target_token:
                n = n + ((tid >= J_FIRST) & (tid < J_FIRST + N_JOKER)).long()
            tot = self.row_lens(x)
            m["jexp_routed_mean"], m["jexp_routed_max"] = float(n.float().mean()), int(n.max())
            m["jexp_routed_frac"] = float(n.sum() / tot.sum().clamp(min=1))
            m.update(self.jexp.norms())
        return m

    def action_dist(self, logits, ro, mask):
        """Action log-probs (B, A) and entropy (B,) under the legality mask; ro: the policy readout (forward's 7th
        output; a (B, verbs, d) sel_h reads its first row, the single readout token's state)."""
        if ro.dim() == 3:
            ro = ro[:, 0]
        m_jm = mask & self.jmove_mask
        m_other = mask & ~self.jmove_mask
        any_jm = m_jm.any(1, keepdim=True)
        gate_l = self.jmove_gate(ro).float()
        if self.joker_filters:   # (a Bernoulli gate: its logit against the other actions' logsumexp)
            other = logits.float().masked_fill(~m_other, -1e9).logsumexp(-1, keepdim=True)
            gate_l = gate_l + self.filter_bias + other
        gate_l = gate_l.masked_fill(~any_jm, -1e9)
        lp_top = F.log_softmax(torch.cat([logits.float().masked_fill(~m_other, -1e9), gate_l], 1), -1)
        lp_sub = F.log_softmax(logits.float().masked_fill(~m_jm, -1e9), -1)
        lp_all = torch.where(self.jmove_mask, lp_top[:, -1:] + lp_sub, lp_top[:, :-1]).masked_fill(~mask, -1e9)
        p_top, p_sub = lp_top.exp(), lp_sub.exp()
        ent = -(p_top * lp_top).sum(-1) + p_top[:, -1].detach() * (-(p_sub * lp_sub).sum(-1)) * any_jm.squeeze(1)
        if self.ent_excl is not None:
            ent = self._entropy_excl(logits, ro, mask & ~self.ent_excl)
        return lp_all, ent

    def set_ent_exclude(self, names):
        """The entropy bonus leaves out the actions of the kinds `names` (config ent_exclude: a comma list such as
        reorder_jokers; a kind as in the act/* metrics, every PLAY_* is play, joker_right covers JOKER_RIGHT_i). Empty:
        the entropy is the full distribution's, exactly as without. Returns the excluded action names."""
        kinds = [k.strip().lower() for k in names.split(",") if k.strip()] if isinstance(names, str) else list(names)
        if not kinds:
            self.ent_excl = None
            return []
        kind = ["play" if a.startswith("PLAY") else re.sub(r"_\d+$", "", a).lower() for a in self.actions]
        unknown = sorted(set(kinds) - set(kind))
        if unknown:
            raise ValueError(f"ent_exclude: unknown action kinds {unknown} (kinds: {', '.join(sorted(set(kind)))})")
        excl = torch.tensor([k in kinds for k in kind], device=self.jmove_mask.device)
        self.ent_excl = excl
        return [a for a, e in zip(self.actions, excl.tolist()) if e]

    def _entropy_excl(self, logits, ro, mask_e):
        """(B,) the entropy of the policy renormalised over the legal non-excluded actions mask_e, in action_dist's
        gate / sub-distribution structure with the excluded actions removed from the action set (so their logits
        do not enter it: its gradient w.r.t. them is exactly 0). Under joker_filters the gate keeps P(filter) =
        sigmoid(gate + bias) and the other actions share the rest renormalised over the non-excluded ones. Rows with
        no legal non-excluded action: 0."""
        m_jm = mask_e & self.jmove_mask
        m_other = mask_e & ~self.jmove_mask
        any_jm, any_other = m_jm.any(1, keepdim=True), m_other.any(1, keepdim=True)
        gate_l = self.jmove_gate(ro).float()
        if self.joker_filters:   # (no other action left: the gate alone, any finite logit)
            other = logits.float().masked_fill(~m_other, -1e9).logsumexp(-1, keepdim=True)
            gate_l = gate_l + self.filter_bias + torch.where(any_other, other, torch.zeros_like(other))
        gate_l = gate_l.masked_fill(~any_jm, -1e9)
        lp_top = F.log_softmax(torch.cat([logits.float().masked_fill(~m_other, -1e9), gate_l], 1), -1)
        lp_sub = F.log_softmax(logits.float().masked_fill(~m_jm, -1e9), -1)
        p_top, p_sub = lp_top.exp(), lp_sub.exp()
        ent = -(p_top * lp_top).sum(-1) + p_top[:, -1].detach() * (-(p_sub * lp_sub).sum(-1)) * any_jm.squeeze(1)
        return torch.where(mask_e.any(1), ent, torch.zeros_like(ent))

    @staticmethod
    def _prep_hand_info(hand_info):
        hf, mods = hand_info
        ff, shortcut, smeared = mods.unbind(1)
        wild = hf[..., 0] == HAND_CENTERS["m_wild"]
        stone = hf[..., 0] == HAND_CENTERS["m_stone"]
        r_idx = torch.where(stone, 0, hf[..., 1].clamp(0, 15))
        suit = hf[..., 2].clamp(0, 4)
        suit = torch.where(smeared[:, None], torch.where((suit == 2) | (suit == 4), 2, torch.where((suit == 1) | (suit == 3), 1, suit)), suit)
        s_idx = torch.where(stone | wild, 0, suit)
        need = torch.where(ff, 4, 5)
        ff_sc = ff.long() * 2 + shortcut.long()
        return r_idx, s_idx, wild, need, ff_sc

    @staticmethod
    def _eval_hand_state(chosen, prep):
        r_idx, s_idx, wild, need, ff_sc = prep
        straight_lut, hand_lut, rank_bit = _hand_tables(chosen.device)
        ch_l = chosen.long()
        cr = torch.zeros(chosen.shape[0], 16, dtype=torch.long, device=chosen.device)
        cr.scatter_add_(1, r_idx * ch_l, ch_l)
        cr[:, 0] = 0
        cs = torch.zeros(chosen.shape[0], 5, dtype=torch.long, device=chosen.device)
        cs.scatter_add_(1, s_idx * ch_l, ch_l)
        top2 = cr.topk(2, dim=1)
        m0, m1, argmax0 = top2.values[:, 0], top2.values[:, 1], top2.indices[:, 0]
        max_s = cs[:, 1:5].max(1).values
        wild_cnt = (wild & chosen).sum(1)
        flush = (max_s + wild_cnt) >= need
        rmask = ((cr > 0).long() * rank_bit).sum(1)
        straight = straight_lut[ff_sc, rmask]
        ht = hand_lut[chosen.any(1).long(), m0.clamp(max=5), m1.clamp(max=5), straight, flush.long()]
        return ht, (cr, m0, m1, argmax0, cs, max_s, wild_cnt, rmask, ht)

    @staticmethod
    def _eval_hand(chosen, prep):
        return Policy._eval_hand_state(chosen, prep)[0]

    @staticmethod
    def _lookahead_from_state(chosen, prep, state):
        """Exact 1-card lookahead hand types (N, M) and baseline hand type (N,) from _eval_hand_state."""
        r_idx, s_idx, wild, need, ff_sc = prep
        cr, m0, m1, argmax0, cs, max_s, wild_cnt, rmask, ht_base = state
        straight_lut, hand_lut, rank_bit = _hand_tables(chosen.device)
        has_r = r_idx > 0
        new_cnt = cr.gather(1, r_idx) + has_r.long()
        is_top = has_r & (r_idx == argmax0[:, None])
        m0_b, m1_b = m0[:, None], m1[:, None]
        m0_new = torch.where(has_r, torch.where(is_top, m0_b + 1, torch.maximum(m0_b, new_cnt)), m0_b).clamp(max=5)
        m1_new = torch.where(has_r, torch.where(is_top, m1_b, torch.maximum(m1_b, torch.minimum(m0_b, new_cnt))), m1_b).clamp(max=5)
        rmask_new = rmask[:, None] | rank_bit[r_idx]
        straight_new = straight_lut[ff_sc[:, None], rmask_new]
        s_new = cs.gather(1, s_idx) + (s_idx > 0).long()
        max_s_new = torch.where(s_idx > 0, torch.maximum(max_s[:, None], s_new), max_s[:, None])
        flush_new = (max_s_new + wild_cnt[:, None] + wild.long()) >= need[:, None]
        ht_new = hand_lut[1, m0_new, m1_new, straight_new, flush_new.long()]
        return torch.where(chosen, ht_base[:, None], ht_new), ht_base

    @staticmethod
    def _add_card_bias(lg, b):
        return lg if b is None else torch.cat([lg[..., :MAX_HAND] + b, lg[..., MAX_HAND:]], -1)

    def pick_cards(self, hand_h, ro, verb, lo, hi, elig, picks=None, hand_info=None, masker=None, pmask=None,
                   record=False, joker_h=None, greedy=False, fmask=None):
        """Card picks for the selection actions: a pointer head over the hand cards (joker slots for REORDER_JOKERS);
        greedy: each pick the most likely."""
        Bn, dev = hand_h.shape[0], hand_h.device
        active = (verb >= 0) & (hi >= 0)
        vh = ro[torch.arange(Bn, device=dev), verb.clamp(min=0)] if ro.dim() == 3 else ro
        q0 = self.sel_q(torch.cat([vh, self.sel_verb(verb.clamp(min=0))], 1))
        tgt = torch.where(verb >= 0, self.sel_ht[verb.clamp(min=0)], -1)
        q0 = q0 + self.hand_emb(tgt.clamp(0, 11)) * ((tgt >= 0) & (tgt < 12))[:, None]
        is_joker = (verb == self.sel_verb_reorder_jokers)[:, None, None]
        joker_h_24 = F.pad(joker_h, (0, 0, 0, MAX_HAND - joker_h.shape[1]))
        items_h = torch.where(is_joker, joker_h_24, hand_h)
        keys = self.sel_k(items_h)
        ok = ((elig[:, None] >> torch.arange(MAX_HAND, device=dev)) & 1).bool()
        use_he = (verb >= 0) & self.sel_he[verb.clamp(min=0)]
        scale = self.d ** -0.5
        prep = self._prep_hand_info(hand_info) if hand_info is not None else None
        pl = self.pick_loop
        if pl is not None:
            pctx = pl.setup(items_h, q0, ok, ~is_joker[:, 0, 0], prep)
        if picks is not None:
            is_card = active[:, None] & (picks >= 0)
            live = torch.zeros(Bn, 5, dtype=torch.bool, device=dev)
            live[:, 0] = active
            live[:, 1:] = is_card[:, :-1]
            c = torch.where(picks >= 0, picks, torch.full_like(picks, MAX_HAND))
            cc = picks.clamp(min=0, max=MAX_HAND - 1)
            oh = F.one_hot(cc, MAX_HAND).bool() & is_card[..., None]
            chosen = torch.zeros(Bn, 5, MAX_HAND, dtype=torch.bool, device=dev)
            chosen[:, 1:] = oh[:, :-1].cumsum(1) > 0
            count = is_card.long().cumsum(1) - is_card.long()
            picked_h = items_h.gather(1, cc[..., None].expand(-1, -1, items_h.shape[2])) * is_card[..., None]
            cond = torch.zeros_like(picked_h)
            cond[:, 1:] = picked_h[:, :-1].cumsum(1)
            q = q0[:, None, :] + self.sel_cond(cond)
            prep4 = hand_state = None
            if prep is not None:
                r_idx, s_idx, wild, need, ff_sc = prep
                prep4 = (r_idx[:, None].expand(-1, 4, -1).reshape(Bn * 4, MAX_HAND),
                         s_idx[:, None].expand(-1, 4, -1).reshape(Bn * 4, MAX_HAND),
                         wild[:, None].expand(-1, 4, -1).reshape(Bn * 4, MAX_HAND),
                         need[:, None].expand(-1, 4).reshape(Bn * 4),
                         ff_sc[:, None].expand(-1, 4).reshape(Bn * 4))
                ht = torch.full((Bn, 5), 12, dtype=torch.long, device=dev)
                ht14, hand_state = self._eval_hand_state(chosen[:, 1:].reshape(Bn * 4, MAX_HAND), prep4)
                ht[:, 1:] = ht14.reshape(Bn, 4)
                q = q + self.hand_emb(ht) * use_he[:, None, None]
            if pl is not None:
                gs = None
                if pl.gru:
                    g = pl.gru_init(Bn, dev)
                    gs = [g]
                    for k in range(4):
                        g = pl.gru_step(g, picked_h[:, k], is_card[:, k])
                        gs.append(g)
                    gs = torch.stack(gs, 1)
                q = pl.query(pctx, q, chosen, step=None, g=gs)
            lg = torch.cat([(keys[:, None, :, :] * q[:, :, None, :]).sum(-1),
                            (q * self.sel_stop).sum(-1, keepdim=True)], -1).float() * scale
            if pl is not None:
                lg = self._add_card_bias(
                    lg, pl.card_bias_learn(pctx, chosen, cc[:, :4], is_card[:, :4], q,
                                           self._lookahead_from_state, prep4, hand_state))
            if pmask is not None:
                al = HS.unpack_allow(pmask)
                allow_cards = al[..., :MAX_HAND]
                any_card = allow_cards.any(-1)
                allow_stop = al[..., MAX_HAND] | ~live
            else:
                allow_cards = ok[:, None, :] & ~chosen & (count < hi[:, None])[..., None]
                any_card = allow_cards.any(-1)
                allow_stop = (count >= lo[:, None]) | ~live | ~any_card
            allow = torch.cat([allow_cards, allow_stop[..., None]], -1)
            lp_all = F.log_softmax(lg.masked_fill(~allow, -1e9), -1)
            lp_sum = (lp_all.gather(2, c[..., None]).squeeze(2) * live).sum(1)
            p_all = lp_all.exp()
            p_stop = p_all[..., MAX_HAND].clamp(1e-7, 1.0 - 1e-7)
            p_cont = (1.0 - p_stop).clamp(1e-7, 1.0)
            ent_stop = -(p_stop * p_stop.log() + p_cont * p_cont.log())
            lp_cards = F.log_softmax(lg[..., :MAX_HAND].masked_fill(~allow_cards, -1e9), -1)
            ent_cards = -(lp_cards.exp() * lp_cards).sum(-1) * any_card
            ent_step = torch.where(allow_stop & any_card, ent_stop + p_cont.detach() * ent_cards, ent_cards)
            ent_mean = (ent_step * live).sum(1) / live.sum(1).clamp(min=1)
            return picks, lp_sum, ent_mean
        chosen = torch.zeros(Bn, MAX_HAND, dtype=torch.bool, device=dev)
        count = torch.zeros(Bn, dtype=torch.long, device=dev)
        cond = torch.zeros_like(q0)
        g_state = pl.gru_init(Bn, dev) if pl is not None and pl.gru else None
        p_acc = torch.zeros(Bn, MAX_HAND, device=dev) if pl is not None and pctx["P"] is not None else None
        picked_ks, picked_sv, picked_ok = [], [], []
        done = ~active
        outs = []
        lp_sum = torch.zeros(Bn, device=dev)
        ent_sum = torch.zeros(Bn, device=dev)
        n_live = torch.zeros(Bn, device=dev)
        rec = []
        for k in range(5):
            q = q0 + self.sel_cond(cond)
            hand_state = None
            if prep is not None:
                if k == 0:
                    he = self.hand_emb.weight[12]
                else:
                    ht_k, hand_state = self._eval_hand_state(chosen, prep)
                    he = self.hand_emb(ht_k)
                q = q + he * use_he[:, None]
            if pl is not None:
                q = pl.query(pctx, q, chosen, step=k, g=g_state)
            lg = torch.cat([(keys * q[:, None, :]).sum(-1), (q * self.sel_stop).sum(-1, keepdim=True)], 1).float() * scale
            if pl is not None:
                lg = self._add_card_bias(
                    lg, pl.card_bias_step(pctx, chosen, k, q, p_acc, picked_ks, picked_sv, picked_ok,
                                          self._lookahead_from_state, prep, hand_state))
            allow = torch.cat([ok & ~chosen & (count < hi)[:, None], (count >= lo)[:, None]], 1)
            if masker is not None:
                card_ok, stop_ok = masker.card_stop(chosen)
                allow = torch.where(masker.active[:, None], torch.cat([card_ok, stop_ok[:, None]], 1), allow)
            if fmask is not None:   # the joker-trigger filter's listed pick sets
                f_ok, f_stop = fmask.card_stop(chosen)
                allow = allow & torch.where(fmask.active[:, None], torch.cat([f_ok, f_stop[:, None]], 1), True)
            allow[:, MAX_HAND] |= done | ~allow[:, :MAX_HAND].any(1)
            if record:
                rec.append(HS.pack_allow(allow))
            lp_all = F.log_softmax(lg.masked_fill(~allow, -1e9), -1)
            probs = lp_all.exp()
            c = lp_all.argmax(1) if greedy else torch.multinomial(probs, 1, True).squeeze(1)
            live = ~done
            n_live = n_live + live.float()
            lp_sum = lp_sum + lp_all.gather(1, c[:, None]).squeeze(1) * live
            ent_sum = ent_sum - (probs * lp_all).sum(-1) * live
            card = live & (c < MAX_HAND)
            outs.append(torch.where(card, c, -1))
            if k < 4:
                cc = c.clamp(max=MAX_HAND - 1)
                new = F.one_hot(cc, MAX_HAND).bool() & card[:, None]
                chosen = chosen | new
                count = count + card.long()
                h_pick = items_h.gather(1, cc[:, None, None].expand(-1, 1, items_h.shape[2])).squeeze(1)
                if p_acc is not None:
                    p_acc = p_acc + pctx["P"].gather(2, cc[:, None, None].expand(-1, MAX_HAND, 1)).squeeze(2) * card[:, None]
                if pl is not None and pl.set_attn:
                    idx = cc[:, None, None].expand(-1, 1, pl.ds_set)
                    picked_ks.append(pctx["sK"].gather(1, idx).squeeze(1))
                    picked_sv.append(pctx["sV"].gather(1, idx).squeeze(1))
                    picked_ok.append(card)
                cond = cond + h_pick * card[:, None]
                if g_state is not None:
                    g_state = pl.gru_step(g_state, h_pick * card[:, None], card)
                done = done | (c == MAX_HAND)
        if record:
            return torch.stack(outs, 1), lp_sum, ent_sum / n_live.clamp(min=1), torch.stack(rec, 1)
        return torch.stack(outs, 1), lp_sum, ent_sum / n_live.clamp(min=1)

    def _act_post(self, logits, v, hand_h, sel_h, hf, mods, joker_h, ro, mask, spec_t, hctx_t, mt, mvalid, mbits,
                  mbT):
        """Post-encoder rollout sampling: action_dist + multinomial + HandMasker + pick_cards in one compilable graph."""
        lp_a, _ = self.action_dist(logits, ro, mask)
        a = torch.multinomial(lp_a.exp(), 1, True).squeeze(1)
        lp = lp_a.gather(1, a[:, None]).squeeze(1)
        vi = self.sel_vmap[a]
        lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
        tgt = torch.where((vi >= 0) & (hi_ >= 0), self.sel_ht[vi.clamp(min=0)], -1)
        msk = HS.HandMasker(hctx_t, tgt, boss=True, straight_tab=(mt, mvalid, mbits, mbT))
        fm = HS.FilterMasker(hctx_t, torch.where(hi_ >= 0, vi, -1), self.filter_sels) if self.joker_filters else None
        pk, lp_pk, _, pm_ = self.pick_cards(hand_h.float(), sel_h.float(), vi, lo_, hi_, el_, hand_info=(hf, mods),
                                            masker=msk, record=True, joker_h=joker_h.float(), fmask=fm)
        return a, lp + lp_pk, self.value(v), pk, torch.stack([vi, lo_, hi_, el_], 1), pm_

    @torch.no_grad()
    def act(self, x, mask, spec_t, hctx_t, hctx_np=None, amp=False, pick_fn=None, greedy=False):
        """Sample an action and its card picks (greedy: take the most likely action and, pick by pick, card). With
        act_post_fn set (compile_act_post=1), no pick_fn given and not greedy, everything after the encoder runs as one
        compiled graph (_act_post); same distribution as the eager path."""
        if self.act_post_fn is not None and pick_fn is None and not greedy:
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = self(x, extra=True, critic=self.critic_rollout)
                st_tab = HS.straight_table(x.device, HS.straight_modes(hctx_np))
                return self.act_post_fn(out[0], out[1], out[2], out[3], out[4][0], out[4][1], out[5], out[6],
                                        mask, spec_t, hctx_t, *st_tab)
        pick_fn = pick_fn or self.pick_cards
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = self(x, extra=True, critic=self.critic_rollout)
            logits, v = out[0], out[1]
            lp_a, _ = self.action_dist(logits, out[6], mask)
        a = lp_a.argmax(1) if greedy else torch.multinomial(lp_a.exp(), 1, True).squeeze(1)
        lp = lp_a.gather(1, a[:, None]).squeeze(1)
        vi = self.sel_vmap[a]
        lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
        tgt = torch.where((vi >= 0) & (hi_ >= 0), self.sel_ht[vi.clamp(min=0)], -1)
        msk = HS.HandMasker(hctx_t, tgt, boss=True, ctx_host=hctx_np)
        fm = HS.FilterMasker(hctx_t, torch.where(hi_ >= 0, vi, -1), self.filter_sels) if self.joker_filters else None
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            pk, lp_pk, _, pm_ = pick_fn(out[2].float(), out[3].float(), vi, lo_, hi_, el_, hand_info=out[4],
                                        masker=msk, record=True, joker_h=out[5].float(), greedy=greedy,
                                        **({"fmask": fm} if fm is not None else {}))
        lp = lp + lp_pk
        return a, lp, self.value(v), pk, torch.stack([vi, lo_, hi_, el_], 1), pm_

    def evaluate_actions(self, xb, mb_mask, mb_a, mb_sp, mb_pk, mb_pm, amp=False, pick_fn=None):
        """Teacher-forced (log-prob (B,), value output (for value_loss), summed entropy) of stored actions and picks
        (PPO's update)."""
        pick_fn = pick_fn or self.pick_cards
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = self(xb, extra=True)
            logits, v = out[0], out[1]
            lp_all, ent_a = self.action_dist(logits, out[6], mb_mask)
        v = v.float()
        lp = lp_all.gather(1, mb_a[:, None]).squeeze(1)
        ent_sum = ent_a.sum()
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            _, lp_pk, ent_pk = pick_fn(out[2].float(), out[3].float(), mb_sp[:, 0], mb_sp[:, 1], mb_sp[:, 2],
                                       mb_sp[:, 3], picks=mb_pk, hand_info=out[4], pmask=mb_pm,
                                       joker_h=out[5].float())
        if self.ent_excl is not None:   # (rows that took an excluded action: no pick entropy either)
            ent_pk = torch.where(self.ent_excl[mb_a], torch.zeros_like(ent_pk), ent_pk)
        return lp + lp_pk, v, ent_sum + ent_pk.sum()
