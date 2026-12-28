"""The envs: RLBalatro's exact observation and action layout on the antezero Rust engine (antezero_sim's
BalatroCoreEnv / BalatroCoreVecEnv), the names of its actions and observation columns, and start pools.

    env = make_vec_env(cfg)               # a run's training envs
    BalatroEnv(deck="b_red", stake=8)     # one game (replays, evaluation, tests)
"""
import dataclasses
import json
from pathlib import Path

import antezero_sim
import numpy as np


try:
    import gymnasium as gym
except ImportError:
    gym = None

IDS = json.loads((Path(__file__).with_name("ids.json")).read_text())

CARD_FEATURES = [
    "present", "center_id", "rank", "suit", "edition", "seal", "debuff", "face_down", "selected",
    "cost", "sell_cost", "eternal", "perishable", "rental", "mult", "x_mult", "chips", "extra0",
    "extra1", "times_played", "unused20", "unused21",
    "joker_value", "joker_count", "is_face", "suit_spades", "suit_hearts", "suit_clubs", "suit_diamonds",
    "has_rank", "forced", "fib", "even", "odd", "hack", "idol_match", "mail_match", "ancient_match",
    "castle_match",
]
DECKS = [
    "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost",
    "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic",
]
COUNT_NAMES = ["hand", "jokers", "consumables", "shop", "vouchers", "boosters", "pack", "deck", "tags", "discard"]
N_HAND = 24
HS_CTX = 32


def _layout():
    return antezero_sim.balatro_obs_layout()


JOKER_KEYS = list(antezero_sim.balatro_joker_keys())
JOKER_INDEX = {k: i for i, k in enumerate(JOKER_KEYS)}
DEFAULT_TARGET_JOKERS = list(antezero_sim.balatro_default_target_jokers())
LEGENDARY_KEYS = [k for k in antezero_sim.balatro_default_target_jokers(legendary=True) if k not in DEFAULT_TARGET_JOKERS]
VOUCHER_KEYS = list(antezero_sim.balatro_voucher_keys())
HANDS = list(antezero_sim.balatro_hands())
HAND_INDEX = {h: k for k, h in enumerate(HANDS)}
ROUND_CTX_FEATURES = (
    ["last_score", "last_chips", "last_mult", "last_blind_share"]  # blind share: ln(1 + score) - ln(blind chips)
    + [f"last_{h}" for h in HANDS]
    + [f"played_{h}" for h in HANDS]
    + [f"forbid_{h}" for h in HANDS]
    + ["chips_small", "chips_big", "chips_boss", "dollars_small", "dollars_big", "dollars_boss"]
    + [f"voucher_{v}" for v in VOUCHER_KEYS]
    + ["best_score"]  # ln(1 + the episode's best hand score), reward_mode=best_score only
)
SEL_FEATURES = (
    ["n_selected", "poker_hand", "level", "chips", "mult", "n_scoring", "boss_disallows", "chips_needed"]
    + [f"contains_{i}" for i in range(12)]
    + [f"scoring_{i}" for i in range(N_HAND)]
)
PLAY_HAND_ACTIONS = ["PLAY_" + h.upper().replace(" ", "_") for h in HANDS if h != "High Card"]
# The winning ante's bosses (step info `final_boss` indexes them): the five showdown bosses, then "combo" (Violet
# Vessel with Cerulean Bell, Crimson Heart and Verdant Leaf stacked on it; see BalatroVecEnv.fork_boss).
FINAL_BOSSES = list(antezero_sim.balatro_final_bosses())
FIGHT_LEN = int(antezero_sim.FIGHT_LEN)   # the boss-fight features (fight_obs): FINAL_BOSSES one-hot, fights left / 5
SHOWDOWN_BOSSES = FINAL_BOSSES[:-1]
N_BOSSES = int(antezero_sim.N_BOSSES)
BOSS_SLOT_F = int(antezero_sim.BOSS_SLOT_F)
BOSS_OBS_LEN = int(antezero_sim.BOSS_OBS_LEN)   # 28 bosses x 4 cycle-status floats (boss_obs)
BOSS_IDS = list(antezero_sim.balatro_boss_ids())
BOSS_KEYS = list(antezero_sim.balatro_boss_keys())
N_RULES = int(antezero_sim.N_RULES)
RULE_SLOT_F = int(antezero_sim.RULE_SLOT_F)
RULE_OBS_LEN = int(antezero_sim.RULE_OBS_LEN)   # 13 live game-rule slots x 5 floats (rule_obs)
N_DECK_RANKS = int(antezero_sim.N_DECK_RANKS)
DECK_RANK_F = int(antezero_sim.DECK_RANK_F)
DECK_RANK_OBS_LEN = int(antezero_sim.DECK_RANK_OBS_LEN)   # 13 ranks x 24 floats (deck_rank_obs)


def _action_names():
    J, C, S, V, B, P = 20, 10, 8, 4, 4, 8
    names = ["PLAY", "DISCARD", "SELECT_BLIND", "SKIP_BLIND", "REROLL_BOSS", "CASH_OUT", "END_SHOP", "REROLL"]
    names += [f"BUY_{i}" for i in range(S)] + [f"BUY_USE_{i}" for i in range(S)]
    names += [f"REDEEM_{i}" for i in range(V)] + [f"OPEN_{i}" for i in range(B)] + [f"PICK_{i}" for i in range(P)]
    names += ["SKIP_PACK"] + [f"SELL_JOKER_{i}" for i in range(J)] + [f"SELL_CONS_{i}" for i in range(C)]
    names += [f"USE_CONS_{i}" for i in range(C)] + [f"JOKER_RIGHT_{i}" for i in range(J - 1)]
    # TRIGGER_JOKER_i (RLBalatro's "joker to front" ids): add joker i to the joker-trigger filter (joker_filters)
    names += [f"TRIGGER_JOKER_{i}" for i in range(J)] + [f"JOKER_BACK_{i}" for i in range(J)]
    names += ["REORDER_JOKERS"] + PLAY_HAND_ACTIONS
    return names


ACTIONS = _action_names()
SEL_VERBS = (
    ["PLAY", "DISCARD"]
    + [f"USE_CONS_{i}" for i in range(10)]
    + [f"PICK_{i}" for i in range(8)]
    + ["REORDER_JOKERS"]
    + PLAY_HAND_ACTIONS
)
N_SEL_VERBS = len(SEL_VERBS)


def _split(buf, groups):
    out = {}
    for name, off, r, c in groups:
        a = buf[..., off : off + r * c]
        out[name] = a.reshape(buf.shape[:-1] + ((c,) if r == 1 else (r, c)))
    return out


class StartPool:
    """Mid-run states loaded from `.bal` scripts for starting episodes (`set_start`)."""

    def __init__(self):
        self._p = antezero_sim.StartPool()
        self._error = ""

    def __len__(self):
        return len(self._p)

    def error(self):
        """Why the last `add` left a count out ("" if none was)."""
        return self._error

    def add(self, script, ks):
        """Ids of the points after each action count of `ks`, -1 for a count the script does not reach (see
        `error`). The sim's `StartPool.add` refuses the whole batch on one bad count, so a refused batch is
        retried one count at a time."""
        ks_list = [int(x) for x in ([ks] if isinstance(ks, int) else ks)]
        script = str(script)
        self._error = ""
        try:
            ids = list(self._p.add(script, ks_list))
        except ValueError as e:
            self._error = str(e)
            ids = []
            for k in ks_list:
                try:
                    ids.append(int(self._p.add(script, [k])[0]))
                except ValueError as e1:
                    self._error = str(e1)
                    ids.append(-1)
        return int(ids[0]) if isinstance(ks, int) else np.asarray(ids, dtype=np.int32)

    def script(self, point_id):
        return self._p.script(int(point_id))

    def deck_stats(self, point_id):
        """Point `point_id`'s deck and round counters (`antezero_sim.StartPool.deck_stats`)."""
        return self._p.deck_stats(int(point_id))

    def close(self):
        self._p = None


class BalatroEnv(gym.Env if gym else object):
    """Single Balatro environment with RLBalatro's exact observation and action layout. `options` are
    antezero_sim.BalatroCoreEnv's. `max_free_actions` is accepted for RLBalatro's callers and ignored: the sim
    allows one joker reorder until another action."""

    metadata = {"render_modes": []}

    def __init__(self, *, max_free_actions=0, fight_obs=False, boss_obs=False, rule_obs=False, deck_rank_obs=False,
                 **options):
        """fight_obs / boss_obs / rule_obs / deck_rank_obs: optional suffixes appended to selection features."""
        self.groups, self.obs_size = _layout()
        self.actions = ACTIONS
        self.n_actions = len(self.actions)
        self.sel_verbs = SEL_VERBS
        self.fight_obs = bool(fight_obs)
        self.boss_obs = bool(boss_obs)
        self.rule_obs = bool(rule_obs)
        self.deck_rank_obs = bool(deck_rank_obs)
        self.sel_size = (len(SEL_FEATURES) + (FIGHT_LEN if self.fight_obs else 0)
                         + (BOSS_OBS_LEN if self.boss_obs else 0) + (RULE_OBS_LEN if self.rule_obs else 0)
                         + (DECK_RANK_OBS_LEN if self.deck_rank_obs else 0))
        self._core = antezero_sim.BalatroCoreEnv(**options)
        self._buf = np.zeros(self.obs_size, dtype=np.float32)
        self._selbuf = np.zeros(len(SEL_FEATURES), dtype=np.float32)
        self._mask = np.zeros(self.n_actions, dtype=np.uint8)
        self._specs = np.zeros((len(self.sel_verbs), 3), dtype=np.int32)
        self._hctx = np.zeros(self._core.hand_ctx_len, dtype=np.int32)
        self._seed_counter = 0

    @property
    def obs_buffer(self):
        return self._buf

    def set_deck(self, deck, stake):
        self._core.set_deck(deck, int(stake))

    def set_expert_schedule(self, schedule):
        self._core.set_expert_schedule(tuple(float(x) for x in schedule))

    def set_start(self, pool=None, i=-1, reseed=True):
        self._pool = pool
        self._core.set_start(pool._p if pool is not None else None, int(i) if pool is not None else -1, bool(reseed))

    def episode_start(self):
        return int(self._core.episode_start())

    def action_masks(self):
        return self._mask.view(bool)

    def sel_specs(self):
        return self._specs.copy()

    def hand_ctx(self):
        return self._hctx.copy()

    def _obs(self):
        d = _split(self._buf.copy(), self.groups)
        parts = [self._selbuf.copy()]
        if self.fight_obs:
            fight = np.zeros(FIGHT_LEN, dtype=np.float32)
            self._core.fight_obs_into(fight)
            parts.append(fight)
        if self.boss_obs:
            boss = np.zeros(BOSS_OBS_LEN, dtype=np.float32)
            self._core.boss_obs_into(boss)
            parts.append(boss)
        if self.rule_obs:
            rule = np.zeros(RULE_OBS_LEN, dtype=np.float32)
            self._core.rule_obs_into(rule)
            parts.append(rule)
        if self.deck_rank_obs:
            dr = np.zeros(DECK_RANK_OBS_LEN, dtype=np.float32)
            self._core.deck_rank_obs_into(dr)
            parts.append(dr)
        d["selection"] = np.concatenate(parts) if len(parts) > 1 else parts[0]
        return d

    def reset(self, seed=None, options=None):
        if options and "seed_str" in options:
            self._core.reset_into(None, str(options["seed_str"]), self._buf, self._selbuf, self._mask, self._specs, self._hctx)
        elif isinstance(seed, str):
            self._core.reset_into(None, seed, self._buf, self._selbuf, self._mask, self._specs, self._hctx)
        else:
            if seed is None:
                seed = self._seed_counter
                self._seed_counter += 1
            self._core.reset_into(int(seed), None, self._buf, self._selbuf, self._mask, self._specs, self._hctx)
        return self._obs(), {"action_mask": self.action_masks()}

    def step(self, action):
        a, cards = action if isinstance(action, tuple) else (action, ())
        picks = [int(c) for c in cards if int(c) >= 0]
        info = dict(self._core.step_into(int(a), picks, self._buf, self._selbuf, self._mask, self._specs, self._hctx))
        info["action_mask"] = self.action_masks()
        for k in ("illegal", "won", "dead_end", "challenge"):
            info[k] = bool(info[k])
        t = int(info["target"])
        info["targeted"] = t >= 0
        info["target_key"] = JOKER_KEYS[t] if t >= 0 else None
        info["taken"] = bool(info["target_taken"])
        info["sold"] = bool(info["target_sold"])
        info["sold_trig"] = bool(info["target_sold_trig"])
        info["sold_ante"] = int(info["target_sold_ante"])
        info["held_at_end"] = bool(info["target_held"])
        info["trigger_antes"] = int(info["target_trigger_antes"])
        info["reset_antes"] = int(info["target_reset_antes"])
        return self._obs(), float(info["reward"]), bool(info["terminated"]), bool(info["truncated"]), info

    def script(self):
        return self._core.script()

    def deck_stats(self):
        """The game's deck and round counters (`antezero_sim.BalatroCoreEnv.deck_stats`)."""
        return self._core.deck_stats()

    def deck_entropy(self):
        """The deck's card entropy (bits) now, and its lowest at a round start this episode."""
        return self._core.deck_entropy()

    def take_joker_activation(self):
        """As BalatroVecEnv.take_joker_activation, for this env."""
        return self._core.take_joker_activation()

    def close(self):
        self._core = None


def _is_str_seeds(seeds):
    """True when `seeds` is a non-empty sequence/array of string seeds (e.g. ['TEST0000', ...])."""
    if seeds is None or isinstance(seeds, (str, bytes)):
        return False
    if isinstance(seeds, np.ndarray):
        return seeds.dtype.kind in ("U", "S") or (seeds.dtype == object and seeds.size > 0 and isinstance(seeds.flat[0], str))
    return len(seeds) > 0 and isinstance(seeds[0], str)


class BalatroVecEnv:
    """N environments stepped in parallel in Rust with Rayon and auto-reset on episode end. `options` are
    antezero_sim.BalatroCoreEnv's; `max_free_actions` is ignored as in BalatroEnv."""

    def __init__(self, n, *, threads=None, seed_start=0, max_free_actions=0, fight_obs=False, boss_obs=False,
                 rule_obs=False, deck_rank_obs=False, **options):
        """fight_obs: obs["selection"] ends with the boss-fight features (FIGHT_LEN columns: in a round against the
        winning ante's boss, that boss one-hot over FINAL_BOSSES, then the boss gauntlet's fights left after it / 5;
        all 0 elsewhere), kept in step with the selection features by every call that writes them.
        boss_obs: obs["selection"] ends (after fight_obs if both are on) with the 28-boss cycle-status features
        (BOSS_OBS_LEN = 28 * 4 columns: [live_in_pool, spent_this_cycle, current_boss, locked_by_min_ante]).
        rule_obs: obs["selection"] ends (after boss_obs if both are on) with the 20-rule live game-rules features
        (RULE_OBS_LEN = 20 * 4 columns: [present, val0, val1, val2])."""
        self.n = int(n)
        self.num_envs = self.n
        self.threads = int(threads or 16)
        self.groups, self.obs_size = _layout()
        self.actions = ACTIONS
        self.n_actions = len(self.actions)
        self.sel_verbs = SEL_VERBS
        self._core = antezero_sim.BalatroCoreVecEnv(self.n, self.threads, **options)
        self._obs = np.zeros((self.n, self.obs_size), dtype=np.float32)
        self._sel = np.zeros((self.n, len(SEL_FEATURES)), dtype=np.float32)
        self.fight_obs = bool(fight_obs)
        self.boss_obs = bool(boss_obs)
        self.rule_obs = bool(rule_obs)
        self.deck_rank_obs = bool(deck_rank_obs)
        self._extra_sel = self.fight_obs or self.boss_obs or self.rule_obs or self.deck_rank_obs
        self.sel_size = (len(SEL_FEATURES) + (FIGHT_LEN if self.fight_obs else 0)
                         + (BOSS_OBS_LEN if self.boss_obs else 0) + (RULE_OBS_LEN if self.rule_obs else 0)
                         + (DECK_RANK_OBS_LEN if self.deck_rank_obs else 0))
        self._fight = np.zeros((self.n, FIGHT_LEN), dtype=np.float32) if self.fight_obs else None
        self._boss = np.zeros((self.n, BOSS_OBS_LEN), dtype=np.float32) if self.boss_obs else None
        self._rule = np.zeros((self.n, RULE_OBS_LEN), dtype=np.float32) if self.rule_obs else None
        self._deck_rank = np.zeros((self.n, DECK_RANK_OBS_LEN), dtype=np.float32) if self.deck_rank_obs else None
        self._selx = np.zeros((self.n, self.sel_size), dtype=np.float32) if self._extra_sel else None
        self._masks = np.zeros((self.n, self.n_actions), dtype=np.uint8)
        self._specs = np.zeros((self.n, len(self.sel_verbs), 3), dtype=np.int32)
        self._hctx = np.zeros((self.n, self._core.hand_ctx_len), dtype=np.int32)
        self._cards = np.full((self.n, 5), -1, dtype=np.int32)
        self.next_seed = int(seed_start)
        self.reset_seeds = np.zeros(self.n, dtype=np.uint64)
        self._seed_ar = np.arange(self.n, dtype=np.uint64)

    @property
    def obs_buffer(self):
        return self._obs

    @property
    def sel_buffer(self):
        """The selection features (n, sel_size) as obs["selection"] has them (with fight_obs and/or boss_obs)."""
        return self._selx if self._extra_sel else self._sel

    def set_deck(self, i, deck, stake):
        self._core.set_deck(int(i), deck, int(stake))

    def set_expert_schedule(self, schedule):
        self._core.set_expert_schedule(tuple(float(x) for x in schedule))

    def set_start(self, i, pool=None, k=-1, reseed=True):
        self._core.set_start(int(i), pool._p if pool is not None else None, int(k) if pool is not None else -1, bool(reseed))

    def _fight_now(self):
        """Refreshes the selection features with fight_obs and/or boss_obs after a write."""
        if not self._extra_sel:
            return
        off = self._sel.shape[1]
        self._selx[:, :off] = self._sel
        if self.fight_obs:
            self._core.fight_obs_all(self._fight)
            self._selx[:, off:off + FIGHT_LEN] = self._fight
            off += FIGHT_LEN
        if self.boss_obs:
            self._core.boss_obs_all(self._boss)
            self._selx[:, off:off + BOSS_OBS_LEN] = self._boss
            off += BOSS_OBS_LEN
        if self.rule_obs:
            self._core.rule_obs_all(self._rule)
            self._selx[:, off:off + RULE_OBS_LEN] = self._rule
            off += RULE_OBS_LEN
        if self.deck_rank_obs:
            self._core.deck_rank_obs_all(self._deck_rank)
            self._selx[:, off:off + DECK_RANK_OBS_LEN] = self._deck_rank

    def _obs_dict(self):
        obs = _split(self._obs, self.groups)
        obs["selection"] = self._selx if self._extra_sel else self._sel
        return obs

    def _infos_now(self, infos):
        infos["action_mask"] = self._masks.view(bool)
        infos["sel_spec"] = self._specs
        infos["hand_ctx"] = self._hctx
        return infos

    def reset(self, seeds=None):
        if seeds is None:
            seeds = np.arange(self.next_seed, self.next_seed + self.n, dtype=np.uint64)
            self.next_seed += self.n
        if _is_str_seeds(seeds):
            self._core.reset_all_str([str(s) for s in seeds], self._obs, self._sel, self._masks, self._specs,
                                     self._hctx)
        else:
            seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
            self._core.reset_all(seeds, self._obs, self._sel, self._masks, self._specs, self._hctx)
        self._fight_now()
        return self._obs_dict(), self._infos_now({})

    def step(self, actions, cards=None, reset_seeds=None):
        if isinstance(actions, tuple):
            actions, cards = actions
        a = np.ascontiguousarray(actions, dtype=np.int32)
        c = self._cards if cards is None else np.ascontiguousarray(cards, dtype=np.int32)
        if _is_str_seeds(reset_seeds):
            infos = dict(
                self._core.step_all_str(
                    a, c, [str(s) for s in reset_seeds], self._obs, self._sel, self._masks, self._specs, self._hctx
                )
            )
        else:
            if reset_seeds is None:
                np.add(self._seed_ar, self.next_seed, out=self.reset_seeds)
                self.next_seed += self.n
            else:
                self.reset_seeds[:] = reset_seeds
            infos = dict(
                self._core.step_all(
                    a, c, self.reset_seeds, self._obs, self._sel, self._masks, self._specs, self._hctx
                )
            )
        self._fight_now()
        infos = self._infos_now(infos)
        return (
            self._obs_dict(),
            infos["reward"].astype(np.float32),
            infos["terminated"].astype(bool),
            infos["truncated"].astype(bool),
            infos,
        )

    def reset_some(self, ids, seeds):
        """Start a new game in the envs `ids` only (each with the seed index or string seed at the same position of
        `seeds`, and as its set_deck / set_start say), writing their rows of the arrays; the other envs are left as
        they are."""
        ids_a = np.ascontiguousarray(ids, dtype=np.int64)
        if _is_str_seeds(seeds):
            self._core.reset_some_str(ids_a, [str(s) for s in seeds], self._obs, self._sel, self._masks, self._specs,
                                      self._hctx)
        else:
            self._core.reset_some(ids_a, np.ascontiguousarray(seeds, dtype=np.uint64),
                                  self._obs, self._sel, self._masks, self._specs, self._hctx)
        self._fight_now()

    def take_joker_activation(self):
        """int64 (150, 2) in JOKER_KEYS order: the antes each joker was held / triggered in over the finished antes
        of new runs since the last call (option joker_activation_stats; all 0 without it)."""
        return self._core.take_joker_activation()

    def step_some(self, ids, actions, cards):
        """One step in the envs `ids` only (no new game when one ends), writing their rows of the arrays; returns
        the step info with a row per listed env, in the order of `ids`."""
        info = dict(self._core.step_some(np.ascontiguousarray(ids, dtype=np.int64),
                                         np.ascontiguousarray(actions, dtype=np.int32),
                                         np.ascontiguousarray(cards, dtype=np.int32),
                                         self._obs, self._sel, self._masks, self._specs, self._hctx))
        self._fight_now()
        return info

    def boss_forks(self):
        """[(env, boss key)] of the envs holding a boss fork (option boss_forks: their game as it first reached the
        winning ante's boss blind select, and the boss it had there)."""
        return list(self._core.boss_forks())

    def drop_boss_forks(self, ids):
        self._core.drop_boss_forks([int(i) for i in ids])

    def fork_boss(self, ids, src, src_ids, bosses):
        """Start in each env of `ids` an episode on a copy of the boss fork of env src_ids[j] of `src` (another
        BalatroVecEnv) with the boss bosses[j] (a FINAL_BOSSES key), boss rerolls masked; it ends with that blind
        (won if beaten). Step such envs with step_some."""
        if src is self:
            raise ValueError("fork_boss: the forks come from another BalatroVecEnv")
        self._core.fork_boss([int(i) for i in ids], src._core, [int(i) for i in src_ids], list(bosses),
                             self._obs, self._sel, self._masks, self._specs, self._hctx)
        self._fight_now()

    def close(self):
        self._core = None


class SplitBalatroVecEnv:
    """Two half-size BalatroVecEnvs behind the same interface, for within-rollout double-buffering (overlap GPU
    model.act on one half with Rust env.step on the other, zero staleness)."""

    def __init__(self, n, **kwargs):
        self.n = int(n)
        assert self.n >= 2, "SplitBalatroVecEnv requires n >= 2"
        self.num_envs = self.n
        h = self.n // 2
        self.slices = (slice(0, h), slice(h, self.n))
        self.offsets = (0, h)
        seed_start = int(kwargs.pop("seed_start", 0))
        self.halves = (
            BalatroVecEnv(h, seed_start=seed_start, **kwargs),
            BalatroVecEnv(self.n - h, seed_start=seed_start + h, **kwargs),
        )
        self.threads = self.halves[0].threads
        self.groups = self.halves[0].groups
        self.obs_size = self.halves[0].obs_size
        self.sel_size = self.halves[0].sel_size
        self.actions = self.halves[0].actions
        self.n_actions = self.halves[0].n_actions
        self.sel_verbs = self.halves[0].sel_verbs
        self.next_seed = seed_start
        self.reset_seeds = np.zeros(self.n, dtype=np.uint64)

    def set_deck(self, i, deck, stake):
        h = self.offsets[1]
        if i < h:
            self.halves[0].set_deck(i, deck, stake)
        else:
            self.halves[1].set_deck(i - h, deck, stake)

    def set_expert_schedule(self, schedule):
        for half in self.halves:
            half.set_expert_schedule(schedule)

    def set_start(self, i, pool=None, k=-1, reseed=True):
        h = self.offsets[1]
        if i < h:
            self.halves[0].set_start(i, pool, k, reseed)
        else:
            self.halves[1].set_start(i - h, pool, k, reseed)

    def alloc_seeds(self, h):
        """Reserve the next batch of reset seeds for half h on the main thread (thread-safe for worker step_half)."""
        half = self.halves[h]
        seeds = np.arange(self.next_seed, self.next_seed + half.n, dtype=np.uint64)
        self.next_seed += half.n
        self.reset_seeds[self.slices[h]] = seeds
        return seeds

    def reset_halves(self, seeds=None):
        """Reset both halves and return [(o0, info0), (o1, info1)]."""
        if seeds is None:
            seeds = np.arange(self.next_seed, self.next_seed + self.n, dtype=np.uint64)
            self.next_seed += self.n
        seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
        return [half.reset(seeds[sl]) for half, sl in zip(self.halves, self.slices)]

    def step_half(self, h, actions, cards=None, reset_seeds=None):
        if reset_seeds is None:
            reset_seeds = self.alloc_seeds(h)
        return self.halves[h].step(actions, cards, reset_seeds=reset_seeds)

    def reset(self, seeds=None):
        res = self.reset_halves(seeds)
        o = {k: np.concatenate([res[0][0][k], res[1][0][k]], 0) for k in res[0][0]}
        info = {k: np.concatenate([res[0][1][k], res[1][1][k]], 0) for k in res[0][1]}
        return o, info

    def step(self, actions, cards=None, reset_seeds=None):
        if isinstance(actions, tuple):
            actions, cards = actions
        if reset_seeds is None:
            s0, s1 = self.alloc_seeds(0), self.alloc_seeds(1)
        else:
            self.reset_seeds[:] = reset_seeds
            s0, s1 = self.reset_seeds[self.slices[0]], self.reset_seeds[self.slices[1]]
        c0 = None if cards is None else cards[self.slices[0]]
        c1 = None if cards is None else cards[self.slices[1]]
        r0 = self.halves[0].step(actions[self.slices[0]], c0, reset_seeds=s0)
        r1 = self.halves[1].step(actions[self.slices[1]], c1, reset_seeds=s1)
        o = {k: np.concatenate([r0[0][k], r1[0][k]], 0) for k in r0[0]}
        rew = np.concatenate([r0[1], r1[1]], 0)
        term = np.concatenate([r0[2], r1[2]], 0)
        trunc = np.concatenate([r0[3], r1[3]], 0)
        info = {k: np.concatenate([r0[4][k], r1[4][k]], 0) for k in r0[4]}
        return o, rew, term, trunc, info

    def take_joker_activation(self):
        return sum(half.take_joker_activation() for half in self.halves)

    def close(self):
        for half in self.halves:
            half.close()


def env_kwargs(cfg):
    """The BalatroEnv / BalatroVecEnv settings of a run (a config dict; training, evaluation and replays use the
    same)."""
    options = dict(max_steps=cfg["max_steps"], max_free_actions=cfg["max_free_actions"],
                   endless_ante=cfg["endless_ante"], disable_softlocks=cfg["disable_softlocks"],
                   obs_hide_face_down=cfg["obs_hide_face_down"], reward_win_log=cfg["win_log"],
                   reward_skip_deferred=cfg["reward_skip_deferred"], reward_money=cfg["reward_mode"] == "money",
                   money_per_reward=cfg["money_per_reward"], reward_best_score=cfg["reward_mode"] == "best_score")
    options.update({k: cfg[k] for k in ("reward_blind", "reward_win", "reward_deckfix", "reorder_mask") if k in cfg})
    options.update({k: cfg[k] for k in ("reward_best_score_scale", "reward_win_bonus", "reward_endless_bonus")
                    if k in cfg})
    if cfg["reward_mode"] == "clears":   # (other modes leave both options at the env's defaults)
        options.update(reward_final_blind=True, reward_lose_partial=False)
    if cfg["reward_mode"] == "money_ante":   # the money earned over the ante, and nothing else
        options.update(reward_money=True, money_per_ante=True, reward_win=0.0, reward_win_log=False,
                       reward_lose_partial=False)
    if cfg.get("hide_final_boss"):   # (off: left out, the env is the one without)
        options.update(hide_final_boss=True)
    if cfg.get("boss_gauntlet"):   # the model's boss-fight inputs, in every env that plays it (not the gauntlet)
        options.update(fight_obs=True)
    if cfg.get("boss_mode", "default") != "default":   # the model's 28-boss cycle-status inputs
        options.update(boss_obs=True)
    if cfg.get("rule_tokens") or cfg.get("rule_mode", "default") != "default":   # live game-rules inputs
        options.update(rule_obs=True)
    if cfg.get("deck_rank_fast") and cfg.get("deck_mode", "default") != "default":
        options.update(deck_rank_obs=True)
    if cfg.get("joker_filters"):   # (off: the option is left out, the env is the one without)
        options.update(joker_filters=True, joker_filter_sels=int(cfg.get("joker_filter_sels", 512)))
    return options


def filter_kwargs(model):
    """The env options a model's inputs need: its joker-trigger filters, its boss-fight features (fight_obs), its
    28-boss cycle-status features (boss_obs); none for a model without them."""
    out = {}
    if getattr(model, "joker_filters", False):
        out.update(joker_filters=True, joker_filter_sels=model.filter_sels)
    if getattr(model, "n_fight", 0):
        out.update(fight_obs=True)
    if getattr(model, "n_boss", 0):
        out.update(boss_obs=True)
    if getattr(model, "n_rule", 0):
        out.update(rule_obs=True)
    if getattr(model, "n_deck_rank", 0):
        out.update(deck_rank_obs=True)
    return out


def load_target_weights(path):
    """The {joker_key: weight} of a target weights file (scripts/target_weights.py). Raises ValueError for an
    unknown key or a weight that is not a finite number >= 0."""
    w = json.loads(Path(path).read_text())
    if not isinstance(w, dict):
        raise ValueError(f"{path}: a JSON object of joker key to weight")
    out = {}
    for k, v in w.items():
        if k not in JOKER_INDEX:
            raise ValueError(f"{path}: unknown joker key {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < float("inf"):
            raise ValueError(f"{path}: weight of {k} must be a finite number >= 0, got {v!r}")
        out[k] = float(v)
    return out


def target_kwargs(cfg):
    """The target-joker curriculum settings of a run (a config dict). Kept separate from `env_kwargs` so natural-seed
    evaluation paths default to `target_frac=0.0`. A config without the later options gets their defaults, which
    leave the curriculum as it was (no trigger reward, uniform draw, flat sale penalty)."""
    weights = cfg.get("target_weights", "")
    return dict(
        target_frac=cfg.get("target_frac", 0.0),
        target_jokers=cfg.get("target_jokers", ""),
        target_legendary=cfg.get("target_legendary", False),
        target_sold_penalty=cfg.get("target_sold_penalty", 1.0),
        target_sell_reward_mode=cfg.get("target_sell_reward_mode", "flat"),
        target_sold_penalty_notrigger=cfg.get("target_sold_penalty_notrigger", 2.0),
        target_sold_trigger_reward=cfg.get("target_sold_trigger_reward", 1.0),
        target_trigger_reward=cfg.get("target_trigger_reward", 0.0),
        target_reset_penalty=cfg.get("target_reset_penalty", 0.0),
        target_sell_value_one=cfg.get("target_sell_value_one", False),
        target_eternal=cfg.get("target_eternal", False),
        target_weights=load_target_weights(weights) if weights else None,
    )


def gauntlet_kwargs(cfg):
    """The boss gauntlet settings of a run's training games (a config dict; off: none, the env is the one without).
    Kept separate from `env_kwargs` like `target_kwargs`, so evaluation, replays and other tools play the game's own
    boss only."""
    if not cfg.get("boss_gauntlet"):
        return {}
    return dict(boss_gauntlet=True, gauntlet_each=float(cfg["gauntlet_each"]),
                gauntlet_combo=float(cfg["gauntlet_combo"]))


def is_challenge(info, i):
    """Whether env i's game in a step's `info` is a challenge run (an env without the step info's flag plays none)."""
    return "challenge" in info and bool(info["challenge"][i])


def is_vanilla(info, i):
    """Whether env i's game in a step's `info` is a vanilla game: no target joker (target_frac) and no shop tilt
    (ban_jokers_frac: bans, boosts, perishable odds)."""
    return int(info["target"][i]) < 0 and not bool(info["shop_tilt"][i])


def challenge_kwargs(cfg):
    """The challenge settings of a run's training games (a config dict): the challenge for a share challenge_frac
    of the fresh runs (none: the options are left out, the env is the one without). Kept separate from `env_kwargs`
    like `target_kwargs`, so the greedy evaluation, replays and other tools play normal games."""
    ch = cfg.get("challenge", "none")
    if ch == "none":
        return {}
    return dict(challenge=ch, challenge_frac=float(cfg.get("challenge_frac", 1.0)))


def expert_kwargs(cfg):
    """The specialist/expert training curriculum settings (joker soft-bans, boosts, perishable tilt, and build-aligned
    deck-fixing rewards: reward_deck_target's new highs and reward_deck_beta's win-kept shaping). Kept separate from
    `env_kwargs` like `target_kwargs`, so greedy evaluation, replays and other tools play unbanned natural games."""
    out = {}
    ban = cfg.get("ban_jokers", "")
    boost = cfg.get("boost_jokers", "")
    other_pm = float(cfg.get("other_jokers_perishable_mult", 1.0))
    if ban or boost or other_pm != 1.0:
        out["ban_jokers_frac"] = float(cfg.get("ban_jokers_frac", 1.0))
    if ban:
        out["ban_jokers"] = str(ban)
        out["ban_jokers_keep_prob"] = float(cfg.get("ban_jokers_keep_prob", 0.0))
        out["ban_jokers_perishable_prob"] = float(cfg.get("ban_jokers_perishable_prob", 0.3))
    if boost:
        out["boost_jokers"] = str(boost)
        out["boost_jokers_mult"] = float(cfg.get("boost_jokers_mult", 1.0))
        rare_mult = float(cfg.get("boost_jokers_rare_mult", 0.0))
        if rare_mult > 0.0:
            out["boost_jokers_rare_mult"] = rare_mult
        out["boost_jokers_perishable_prob"] = float(cfg.get("boost_jokers_perishable_prob", 0.3))
    if other_pm != 1.0:
        out["other_jokers_perishable_mult"] = other_pm
    dt = cfg.get("deck_target", "none")
    rdt = float(cfg.get("reward_deck_target", 0.0))
    beta = float(cfg.get("reward_deck_beta", 0.0))
    if dt != "none" and (rdt > 0.0 or beta > 0.0):
        out["deck_target"] = str(dt)
        if rdt > 0.0:
            out["reward_deck_target"] = rdt
        if beta > 0.0:
            out["reward_deck_beta"] = beta
            out["deck_phi_good"] = float(cfg["deck_phi_good"])
    wht = cfg.get("win_hand_target", "none")
    rwh = float(cfg.get("reward_win_hand", 0.0))
    if wht != "none":
        out["win_hand_target"] = str(wht)
        if rwh > 0.0:
            out["reward_win_hand"] = rwh
    return out


def make_vec_env(cfg):
    """The training envs of a run (a Config): cfg.num_envs games, game seeds from cfg.seed * 1e9 on."""
    cfgd = dataclasses.asdict(cfg)
    cls = SplitBalatroVecEnv if getattr(cfg, "double_buffer", False) and cfg.num_envs >= 2 else BalatroVecEnv
    return cls(cfg.num_envs, deck=cfg.deck, stake=cfg.stake, threads=cfg.env_threads,
               seed_start=cfg.seed * 1_000_000_000, joker_activation_stats=cfgd.get("joker_activation_stats", False),
               **env_kwargs(cfgd), **target_kwargs(cfgd), **challenge_kwargs(cfgd), **gauntlet_kwargs(cfgd),
               **expert_kwargs(cfgd))
