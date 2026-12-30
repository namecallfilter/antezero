"""Training configuration: every setting with its default and what it does.

Override on the command line as key=value (values are Python literals: 1, 0.5, "x", None; anything else is taken as
a string), or from YAML files of key: value lines given before them:

    az-train name=az_0102
    az-train configs/baseline_1024x64.yaml name=az_0102 seed=1

Paths (start_pool, embed_from, init_from, out_dir) are used as given, relative to the working directory; the
defaults assume agent/. check() refuses a path that does not exist.

The older flags still work (L2DM/train/cloud/startup.sh uses them): `--name N`, `--preset run95` (d384 x 8, the
run95 / 0098 recipe), `--set k=v ...`, `--resume [path]`, and the `model.*` / `ppo.*` aliases below.
"""
import ast
import math
import re
import dataclasses
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

# The sim's DeckTarget and WinHandTarget names (sim/src/balatro/{deck_metrics,bal_config}.rs).
DECK_TARGETS = ("none", "low_ranks", "kings_steel", "suit", "straight", "four_kind", "enhanced", "four_kind_reach",
                "four_kind_dig", "straight_reach", "straight_count", "flush_count", "suit_share", "low_cards", "held_mult",
                "face_cards", "concentration", "big_hand")
WIN_HAND_TARGETS = ("none", "four_kind", "straight", "flush", "low_cards", "face_cards", "in_hand", "big_hand")


@dataclass
class Config:
    # ---- run ---------------------------------------------------------------------------------------------------------
    name: str = "run"                 # run directory: <out_dir>/<name> (config.json, log.csv, ckpt.pt, model.pt, ...)
    out_dir: str = "runs"             # where run directories go
    seed: int = 0                     # torch / numpy seed; also picks the block of game seeds (seed * 1e9 on)
    resume: bool = True               # continue from <out_dir>/<name>/ckpt.pt when it exists
    init_from: str = ""               # start from these weights (a model .pt, or a run name), with a fresh optimizer
    save_every: int = 100             # updates between ckpt.pt saves
    keep_ckpt_every: int = 1000       # updates between kept copies (ckpts/ckpt_uNNNNN.pt); 0: none
    eval_every: int = 1000            # updates between greedy evaluations (evaluation.py: eval.csv, W&B eval/*); 0: none
    eval_games: int = 8010            # games per greedy evaluation
    eval_extra: str = ""              # more greedy evaluations at each eval, each logged apart (eval_<name>.csv, W&B
                                      # eval_<name>/*): a comma list of s<k> (the 15 decks at stake k, normal games)
                                      # and jokerless_s<k> (the Jokerless challenge at stake k); eval_games games each,
                                      # the same seeds as the main one ("": none)
    eval_boss: bool = False           # final-boss eval in the main greedy evaluation (evaluation.BossForks): each game
                                      # that reaches the ante-8 boss blind select is also played from there against
                                      # every showdown boss and the combo boss (eval_boss.csv, W&B eval_boss/*)
    eval_boss_each: float = 0.2       # build score: weight of each showdown boss beaten (1/5: their mean)
    eval_boss_combo: float = 0.5      # build score: weight of the combo boss beaten
    total_steps: int = 1_966_080_000  # budget in environment steps (30,000 updates of 65,536 steps)
    stop_update: int = 0              # end the run after this update (0: off), with its checkpoint and its eval, as a
                                      # finish; schedule-neutral (the lr / entropy / anneal schedules still read
                                      # total_steps), so a run can stop early and later resume on the same schedules
    wandb: str = ""                   # Weights & Biases project ("" = off)
    wandb_entity: str = ""            # W&B entity ("" = your default)
    wandb_id: str = ""                # W&B run id ("" = balatro-<name>); set it to reuse a name whose run was deleted

    # ---- environment -------------------------------------------------------------------------------------------------
    num_envs: int = 512               # games played in parallel
    num_steps: int = 128              # steps per game per update (an update = num_envs * num_steps steps)
    env_threads: int = 32             # Rust worker threads stepping the games
    max_steps: int = 3000             # a game is truncated after this many steps
    max_free_actions: int = 10        # ignored (RLBalatro's cap on joker moves in a row): this sim's REORDER_JOKERS
                                      # is legal once until any other action
    endless_ante: int = 16            # > 8: after the ante-8 win play on (Endless Mode) until this ante's boss falls
    disable_softlocks: bool = True    # a pack where nothing can be picked can always be skipped (not in the real game)
    obs_hide_face_down: bool = False  # face-down cards (The House, The Wheel, ...) show nothing of themselves
    hide_final_boss: bool = False     # the ante-8 boss shows as an unknown showdown boss (REROLL_BOSS masked) until its
                                      # blind select (the env's hide_final_boss; training and evaluation)
    boss_gauntlet: bool = False       # training games that reach the ante-8 boss select play six fights from it
    #                                   (the env's boss_gauntlet, sim/src/balatro/gauntlet.rs): the other four showdown
    #                                   bosses and the combo in a seed-drawn order, then the game's own boss; each won
    #                                   fight pays its weight / the weights' total of the run's win (the 0/1 win too),
    #                                   and GAE's lambda trace is cut at each trial fight's end. The model reads the
    #                                   fight's boss and the fights left (fight_in). Needs hide_final_boss. Evaluation
    #                                   and challenge runs play the own boss only
    gauntlet_each: float = 0.2        # boss_gauntlet: the weight of each showdown boss beaten
    gauntlet_combo: float = 0.5       # boss_gauntlet: the weight of the combo beaten
    reorder_mask: bool = False        # mask REORDER_JOKERS where the joker order cannot change the next action
    joker_filters: bool = False       # joker-trigger filters: TRIGGER_JOKER_i adds joker i to a filter the next action
    #                                   must trigger all of (sim/src/balatro/joker_filter); joker rows get
    #                                   triggerable / in-filter columns. Off: the env and model are the ones without
    joker_filter_sels: int = 512      # joker_filters: the most pick sets the filter lists for the pick masks
    joker_filter_gate_bias: float = -4.0  # joker_filters: the filter gate's logit offset; P(use a filter) starts at
    #                                       sigmoid(bias) (-4: 1.8%) whatever the other actions' logits

    # ---- reward ------------------------------------------------------------------------------------------------------
    reward_mode: str = "blinds"       # blinds | clears | best_score | money | money_ante
    #                                   money_ante: only the money earned (income, spending not taken off; a sale
    #                                   counts only what its sell value gained), each step's dollars over
    #                                   money_per_reward x max(1, ante at the step's end); no win reward, no partial
    #                                   credit for a lost blind (early money pays the most)
    #                                   clears: reward_blind per blind cleared (the run's winning boss too), a skipped
    #                                   blind paid only with the next clear (+reward_blind each), reward_win for the
    #                                   win, no partial credit for a lost blind; needs win_log=0, reward_skip_deferred=1
    #                                   and endless_ante <= 8 (a fresh won run pays 24 * reward_blind + reward_win)
    reward_blind: float = 1.0         # blinds: reward per blind beaten
    reward_win: float = 10.0          # blinds / money: reward for winning when win_log=False
    win_log: bool = True              # blinds / money: a win pays log10(final round chips) instead of reward_win
    reward_skip_deferred: bool = True # blinds: a skipped blind's +1 is paid when the next blind is beaten
    money_per_reward: float = 15.0    # money / money_ante: dollars per unit of reward
    # Deck fixing, on top of any reward_mode: at each round start, reward_deckfix per bit the deck's card entropy
    # (rank + suit, Stone one category; standard deck log2 52 = 5.70) falls below its lowest this game. The lowest
    # starts at the deck the game began with (a start-pool deck included), so adding cards back is not punished
    # but pays nothing until the deck is fixed further. Logged as deck_bits (bits fixed per game). 0 = off.
    reward_deckfix: float = 0.0
    # Scale and bonuses, on top of any reward_mode (sim BalConfig; the defaults leave every reward bit for bit as
    # without them). reward_best_score_scale multiplies every best_score payment (a game's best_score return = the
    # scale x log10 of its best hand; 0.1: +1 per factor 1e10). reward_win_bonus is paid once, at the step that wins
    # the run (beats the ante-8 boss), Endless Mode or not (a start-pool game that starts past the win does not get
    # it). reward_endless_bonus is paid once, at the step that beats the boss of endless_ante (the second win), never
    # on an Endless loss. Both go to the source part of the reward (the src head with anneal_src_split=deckfix).
    reward_best_score_scale: float = 1.0  # > 0 and finite
    reward_win_bonus: float = 0.0         # >= 0 and finite
    reward_endless_bonus: float = 0.0     # >= 0 and finite; paid only with endless_ante > 8
    # Reorder cost (the trainer's, algorithms/reorder_cost.py; ppo / anneal only): reorder_cost is subtracted from the
    # reward of every REORDER_JOKERS step, reorder_cost_unneeded more from one the sim reports as reorder_unneeded
    # (its order cannot matter: none with reorder_mask). With reorder_cost_exempt, a reorder whose order can matter
    # (not reorder_unneeded) while a non-debuffed Blueprint or Brainstorm is held (the jokers before the step) pays
    # neither. It is part of the env reward the source critic learns, so with anneal it goes to the source head
    # (src: the reward minus its deck-fixing part) and is annealed out with it; the 0/1 win head never sees it.
    # Logged per update: reorder_cost (total paid), reorders_charged, reorders_exempt. 120-series scale (shaped return
    # ~6 per game, 15-25 reorders per game): 0.005 costs ~1-2% of a game's return.
    reorder_cost: float = 0.0
    reorder_cost_exempt: bool = True
    reorder_cost_unneeded: float = 0.0

    # ---- deck / stake (the curriculum) -------------------------------------------------------------------------------
    deck: str = "b_red"               # the deck of every game (unless all_stakes / all_white / curriculum)
    stake: int = 1                    # the stake (1 White .. 8 Gold) of every game (same)
    challenge: str = "none"           # none, or jokerless: the game's Jokerless challenge (c_jokerless_1: no joker
                                      # slots or shop jokers, banned cards / tags / showdown bosses) on the
                                      # Challenge Deck, at the game's drawn stake (the drawn deck is replaced)
    challenge_frac: float = 1.0       # with a challenge: the share of training games (fresh runs, drawn per game from
                                      # its seed) that are challenge runs; the rest are normal. Start-pool games
                                      # and the main greedy evaluation stay normal games (eval_extra jokerless_s<k>:
                                      # an evaluation on the challenge)
    all_stakes: bool = True           # every game on a random (deck, stake) of the 15 decks x 8 stakes
    stake_only: int = 8               # with all_stakes: only this stake (15 decks); 0: all stakes
    stakes: str = ""                  # with all_stakes: only these stakes (comma list, e.g. 1,2,3; every deck);
                                      # overrides stake_only
    # with all_stakes: the relative weight of each (deck, stake) combo for the next fresh game (one not started
    # from a start-pool point), as {deck: [8 weights, stakes 1..8]}. A "default" row is the row of every deck not
    # listed (0 if there is none). 0 = never played.
    # Replaces stake_only (ignored when set) and stakes (an error with it). {} = off: uniform over the combos.
    combo_weights: dict = field(default_factory=dict)
    all_white: bool = False           # every game on a random deck at White stake
    curriculum: bool = False          # start at (deck, stake); a passed combo unlocks its deck's next stake and the
                                      # next deck (at White stake)
    all_decks: bool = False           # curriculum: every deck unlocked at White stake from the start
    unlock_rate: float = 0.02         # curriculum: passed = recent win rate >= this over unlock_window games (0: a win)
    unlock_window: int = 200          # curriculum: games in that window
    curriculum_uniform: bool = False  # curriculum: unlocked combos uniformly (default: half the games on unpassed ones)

    # ---- start pool (mid-run states of recorded games) ---------------------------------------------------------------
    start_pool: str = "pools/human_gold_v2_ante6"   # pool directory (index.jsonl + recordings/)
    start_frac: float = 0.2           # share of games that start from a pool state (0: none)
    start_frac_end: float = -1.0      # >= 0: anneal the share linearly from start_frac to this (-1: no anneal)
    start_frac_anneal_updates: int = 0  # over this many updates (from update 0), then hold start_frac_end
    # ---- loss-replay seed queue (curriculum/loss_replay.py; loss_replay_frac=0: off, bit-identical) ----
    loss_replay_frac: float = 0.0     # target (or max, with target_qlen>0) share of fresh games replayed from lost seeds
    loss_replay_start: int = 2000     # update when losses begin enqueuing and replay share starts ramping
    loss_replay_anneal: int = 2000    # updates to ramp linearly from 0 to loss_replay_frac (0: step at start)
    loss_replay_target_qlen: int = 0  # >0: dynamically pop only when len(queue)>=target_qlen (capped by loss_replay_frac)
    loss_replay_cap: int = 200000     # max FIFO queue capacity
    loss_replay_max_attempts: int = 0 # 0: unlimited requeues; >0: stop requeuing after N failed attempts
    loss_replay_stake: int = 8        # stake to enqueue/replay (default 8 = Gold)
    start_filter: str = ""            # conditions on the states' tags, e.g. "ante>=3,jokers:j_baron"
    start_ante_min: int = 0           # only states at ante >= this
    start_ante_max: int = 99          # only states at ante <= this
    start_reseed: bool = True         # re-derive the run's random streams from the game's seed (else: as recorded)

    # ---- target joker curriculum -------------------------------------------------------------------------------------
    target_frac: float = 0.0          # share of fresh episodes given a target joker (0: off, bitwise identical)
    target_jokers: str = ""           # comma list or single joker key ("": all 145 non-legendary Buffoon-pack jokers,
    #                                   + the 5 legendaries with target_legendary)
    target_legendary: bool = False    # legendary targets: The Soul forced into slot 0 of the first Arcana pack makes
    #                                   the target; a legendary key in target_jokers needs it
    target_sold_penalty: float = 1.0  # reward penalty applied once if the target joker is sold (sell mode "flat")
    target_sell_reward_mode: str = "flat"  # "flat": -target_sold_penalty on the first sale; "trigger": that sale pays
    target_sold_penalty_notrigger: float = 2.0  #   +target_sold_trigger_reward if it fired the joker's sell ability
    target_sold_trigger_reward: float = 1.0     #   (Luchador in a boss, Diet Cola, Invisible >= 2 rounds), else
    #                                             -target_sold_penalty_notrigger
    target_trigger_reward: float = 0.0  # paid once per ante in which the target had a real effect (passive jokers: held
    #                                     at the ante's end); 0: off. The rule is in sim/src/joker/trigger.rs
    target_reset_penalty: float = 0.0  # taken once per ante in which the player reset the target's built value (Ride
    #                                    the Bus face card, Obelisk, Green Joker discarded to 0; never a round's own
    #                                    reset or decay); 0: off. The list is in sim/src/joker/trigger.rs
    target_sell_value_one: bool = False  # forced target jokers (Buffoon pack or forced Soul) get $1 sell value
    target_eternal: bool = False      # forced Buffoon-pack target jokers roll the 30% Eternal chance on Black+ stakes
    target_weights: str = ""          # JSON {joker_key: weight} for the target draw ("": uniform; missing keys get the
    #                                   median weight); made by scripts/target_weights.py
    joker_activation_stats: bool = True  # per joker: antes held / triggered (target trigger rule, metric only) in
    #                                      every new run, as jokers.csv antes_held / antes_trig and W&B jokers/*
    target_replays_per_joker: int = 0 # save targeted replays to <run>/target_replays/<joker>/ until each has N (0: off)
    target_replays_from: float = 0.95 # start saving targeted replays once steps >= target_replays_from * total_steps

    # ---- specialist / expert curriculum (all off by default; training envs only, never eval) -------------------------
    ban_jokers: str = ""              # comma list of joker keys banned/soft-banned from shop/pack pools ("": none)
    ban_jokers_frac: float = 1.0      # share of fresh runs with shop tilt active (seed-hashed; 1.0: all)
    ban_jokers_keep_prob: float = 0.0 # relative pool weight of ban_jokers: 0.0 = hard ban, (0, 1] = soft-ban weight
    ban_jokers_perishable_prob: float = 0.3  # perishable prob on soft-banned jokers (0..1; suppresses eternal)
    boost_jokers: str = ""            # comma list of favorite / synergy joker keys to boost in shop/packs ("": none)
    boost_jokers_mult: float = 1.0    # relative pool weight of boost_jokers (>= 1.0; e.g. 2.0)
    boost_jokers_rare_mult: float = 0.0  # optional pool weight override for Rare boost_jokers (0: use boost_jokers_mult; >= 1.0: override, e.g. 4.0)
    boost_jokers_perishable_prob: float = 0.3  # perishable prob on boost_jokers (0..0.7; e.g. 0.15 = half)
    other_jokers_perishable_mult: float = 1.0  # multiplier on vanilla 0.30 perishable prob for neutral jokers (e.g. 1.5)
    expert_anneal_start: int = 0      # independent slow anneal start update for expert game shares
    expert_anneal_end: int = 0        # <= expert_anneal_start: off (constant); > start: anneal to *_end
    ban_jokers_frac_end: float = -1.0 # >= 0: end value for ban_jokers_frac (-1: hold ban_jokers_frac)
    target_frac_end: float = -1.0     # >= 0: end value for target_frac (-1: hold target_frac)
    target_anneal_start: int = -1     # optional separate start update for target_frac (-1: use expert_anneal_start)
    target_anneal_end: int = -1       # optional separate end update for target_frac (-1: use expert_anneal_end)
    expert_anneal_shape: str = "linear"  # linear | cosine
    deck_target: str = "none"         # build-aligned deck-fixing target (DECK_TARGETS; sim deck_metrics.rs DeckTarget)
    reward_deck_target: float = 0.0   # potential-based reward per +1.0 new-high in deck_target_score (0: off)
    # Win-kept deck shaping (sim BalConfig::reward_deck_beta), on with a deck_target and reward_deck_beta > 0, from u0
    # and outside the anneal: Phi^ = clip((score - vanilla) / (deck_phi_good - vanilla), 0, 1), vanilla the score of a
    # fresh deck of the game's kind at Gold (the sim computes it per game; Phi^ = 0 if it already reaches good); each
    # round start pays beta * (Phi^_t - Phi^_{t-1}) (drops too), a game that ends without the win pays -beta * Phi^_last,
    # so a loss nets -beta * Phi^_0 and a win keeps beta * (Phi^_final - Phi^_0). The env's reward carries it (the src
    # head) and, with anneal, the 0/1 win head's reward adds it too (win_min / win_max must cover [-beta, 1 + beta]).
    reward_deck_beta: float = 0.0
    reward_deck_beta_end: float = -1.0  # >= 0: end value for 0/1 head deck shaping along expert_anneal (-1: hold)
    deck_phi_good: float = 1.0        # the deck_target score Phi^ maps to 1 (scripts/calibrate_deck_phi.py)
    # Optional target-hand win objective (on outside the anneal, on the 0/1 win head):
    # - win_hand_target: none | four_kind (4oaK/5oaK/Flush Five) | straight | flush; sets info["win_hand_hit"] when
    #   strictly >50% of the winning boss round's scored hand points come from matching hands.
    # - reward_win_hand: optional additive bonus on matching wins (added to src + 0/1 head).
    # - win_other_scale / win_other_scale_end: multiplier in [0, 1] on `win01` for NON-matching wins (e.g. 0.25 -> 0.80
    #   along expert_anneal gives a 4:1 preference for matching wins at u2k that anneals to 1.25:1 by u12k).
    win_hand_target: str = "none"     # none | four_kind | straight | flush
    reward_win_hand: float = 0.0      # additive bonus paid on win with majority target-hand points (0: off)
    win_other_scale: float = 1.0      # 0/1 win multiplier for non-matching wins (1.0: off; e.g. 0.25 = 4:1 ratio)
    win_other_scale_end: float = -1.0 # >= 0: end value for win_other_scale along expert_anneal (-1: hold)

    # ---- model -------------------------------------------------------------------------------------------------------
    model: str = "policy"             # the network (models.MODELS)
    d_model: int = 256                # token width
    layers: int = 6                   # Transformer layers
    heads: int = 8                    # attention heads
    embed_from: str = "data/text_embeddings_256_v2.pt"  # initial embedding tables (text embeddings of the cards;
                                      # "": none). d_model=192 / 384 switch the default to that file
    embed_freeze_updates: int = 0     # keep those tables frozen for this many updates (-1: always; 0: trainable)
    # Joker conditioning (models/policy.py; off by default). target_token: a token for the target joker (the obs
    # group `target` of width 1; none in the layout = no target). joker_experts lora: per-joker rank-joker_lora_rank
    # LoRA adapters on the MLPs of joker_expert_layers ("all" or e.g. "3,4,5"), routed by joker id (joker cards in
    # jokers / shop / pack + the target token); at most joker_expert_cap routed tokens per row on average in a
    # forward (0: no limit; extra tokens get only the shared MLP). Adapters are trained by Adam.
    target_token: bool = False
    joker_experts: str = "none"       # none | lora | mlp (residual DeepSeekMoE-style per-joker MLP) | moe (below)
    joker_lora_rank: int = 16
    joker_mlp_dim: int = 0            # hidden dim for joker_experts=mlp (0: full 4 * d_model)
    joker_expert_layers: str = "all"
    joker_expert_cap: int = 16
    # joker_experts=moe: a learned-router token MoE on the MLPs of joker_expert_layers (models/layers.py TokenMoE).
    # Every real token gets the always-on shared MLP + gate-weighted outputs of its top-moe_top_k of moe_experts
    # routed MLPs (hidden moe_d_ff; output matrices start at zero, so at init it is the plain model). Gates: softmax
    # over the experts, top-k kept and renormalised (k=1: the raw top-1 probability). moe_router plain: logits = Wr z;
    # joker: + Wj (the token's own joker's center embedding) + Wc (the held jokers' mean center embedding), both
    # zero-initialised, on detached embeddings. moe_balance bias: DeepSeek-V3 loss-free balancing, a per-expert bias
    # on the selection logits only, bias += moe_bias_rate * sign(mean load - load) after each optimizer step | aux:
    # the Switch load-balance loss times moe_aux_coef | none. moe_capacity_factor: an expert takes at most
    # ceil(factor * k * real tokens / experts) tokens per forward, the rest are dropped from it (0: no limit).
    moe_experts: int = 16
    moe_top_k: int = 2
    moe_d_ff: int = 64
    moe_capacity_factor: float = 2.0
    moe_router: str = "plain"         # plain | joker
    moe_balance: str = "bias"         # bias | aux | none
    moe_bias_rate: float = 1e-3
    moe_aux_coef: float = 1e-2
    moe_impl: str = "routed"          # routed (sparse, default) | dense (all experts, gate-masked; a reference)
    # joker_experts=held: held-joker routing (models/layers.py HeldMoE) on the MLPs of joker_expert_layers. Every real
    # token of a state gets the shared MLP + sum over the jokers the state holds (distinct ids; with held_include_shop
    # also the jokers on offer in the shop / an open pack) of gate_j * expert_j(z) (hidden held_d_ff; output matrices
    # start at zero). held_gate softmax: a per-layer zero-init router d -> jokers, logits restricted to the held set |
    # sum: 1 each | mean: 1 / |held|. held_max: most held jokers per state (static shapes; 0: the joker slots, + shop
    # and pack slots with held_include_shop). held_capacity: static cap of routed (token, joker) selections per padded
    # token of a forward (0: held_max, which never drops; whole (state, joker) pairs past it are dropped, slot-major).
    held_gate: str = "softmax"        # softmax | sum | mean
    held_include_shop: bool = False
    held_d_ff: int = 64
    held_max: int = 0
    held_capacity: float = 6.0
    held_recompute: bool = True       # activation-checkpoint the experts (less memory, ~1/3 more expert FLOPs)
    deck_seal_tokens: bool = False    # bounded draw-pile tokens: 1 histogram token per seal (0..4) instead of per special card
    # Draw-pile rank tokens (models/policy.py, DeckRankEncoder in models/layers.py): the draw pile pooled into 13 rank
    # tokens (ranks 2..14; per-card nonlinear embeddings of suit / enhancement / edition / seal / chips / debuff summed
    # per rank / deck_len, + per-rank count / suit scalars). default: off (the model without them, exactly).
    # xattn_13: the sequence is unchanged and the layers of deck_xattn_layers cross-attend into the rank tokens (zero-init
    # output; rank-relation bias from each card's rank). xattn_13_mix: + 1 self-attention + MLP layer over the 13 tokens
    # first. self_13: the 13 tokens are sequence slots in place of the draw-pile slots (seal tokens / special cards).
    deck_mode: str = "default"        # default | xattn_13 | xattn_13_mix | self_13
    deck_xattn_layers: str = "all"    # xattn_13*: the encoder layers with the cross-attention ("all" or e.g. "0,2,-1")
    deck_rank_fast: bool = False      # deck_mode != default: use Rust pre-aggregated (13, 24) per-rank obs (~100x faster)
    # 28-boss cycle-status tokens (models/policy.py, BossHistoryEncoder / BossCrossAttention in models/layers.py):
    # each of the 28 bosses encoded with the shared self.boss embedding + projection of 4 cycle-status scalars
    # (live_in_pool, spent_this_cycle, current_boss, locked_by_min_ante) + zone vector + LayerNorm. default: off
    # (bit-identical). xattn: sequence unchanged, layers of boss_xattn_layers cross-attend into the 28 boss tokens
    # (zero-init out_proj). self: 28 tokens appended to the main self-attention sequence.
    boss_mode: str = "default"        # default | xattn | self | compact_self | compact_xattn | seen_tok | seen_concat
    boss_xattn_layers: str = "all"    # *xattn: the encoder layers with the cross-attention ("all" or e.g. "0,2,-1")
    # Run-entity tokens (models/policy.py): dedicated tokens for deck, stake, small/big skip tags, and redeemed
    # vouchers (reusing self.deck_emb, self.stake_emb, self.tag, and self.center), un-overloading the blind token.
    run_tokens: bool = False
    # Unified live game-rule tokens (models/policy.py, RuleTokenEncoder in models/layers.py): 7 always-present
    # numeric rules + 6 packed active rules + 1 deck token + 1 skip/tag token. rule_tokens=1 aliases rule_mode=self.
    rule_tokens: bool = False
    rule_mode: str = "default"        # default | self | xattn
    rule_xattn_layers: str = "all"    # rule_mode=xattn: encoder layers with cross-attention ("all" or e.g. "0,2,-1")
    # Unified context cross-attention (ctx_xattn=1): concatenates all active xattn context banks (deck_mode=xattn_13*,
    # rule_mode=xattn, boss_mode=*xattn) into ONE shared KV bank with boolean mask on ctx_xattn_layers (e.g. "0,2,4,6").
    ctx_xattn: bool = False
    ctx_xattn_layers: str = "0,2,4,6"
    # Readout tokens (models/policy.py Policy): readout_tokens K learned readout tokens (1: the single-readout model).
    # readout_mode shared: the value head and the policy readers (global action logits, joker-move gate, pointer query
    # of readout-scored verbs) all read the concat of the K readout states; split: the first value_readouts (0: K // 2)
    # feed only the value head, the rest only the policy readers. readout_readonly: no non-readout token attends to a
    # readout token.
    readout_tokens: int = 1
    readout_mode: str = "shared"      # shared | split | value_token
    value_readouts: int = 0
    readout_readonly: bool = False
    # readout_mode value_token (readout_tokens 2): the first readout token feeds the policy readers only, as in the
    # single-readout model, and a second one the value head only; no other token attends to the value token, so the
    # policy's outputs do not depend on it. Warm-started from a model without it, it starts as a copy of the readout.
    value_feats: bool = False         # inject scalar features (models/value_feats.py: money, log money, interest step,
    #                                   scaling counters, hand levels, ante, blind, state) into the value head (zero
    #                                   weights at the start)
    value_mono: bool = False          # value_feats: + a monotone path on the features a better state can only raise
    # The critic expert (models/critic.py): a value token beside the encoder, attending to the game tokens with the
    # shared attention weights (no game token attends to it: the policy is unchanged) through its own FFN per layer.
    # critic_kv_stopgrad: no value gradient into the policy (game keys / values and shared attention weights detached).
    # critic_privileged: + hidden-information tokens only the value token sees (the next critic_priv_draw draw-pile
    # cards in draw order and the next ante's boss; the env's privileged_all columns appended to the input).
    # critic_ffn_init: the critic FFNs of a model loaded from one without them: copy (each layer's) or fresh.
    critic_expert: bool = False
    critic_kv_stopgrad: bool = False
    critic_privileged: bool = False
    critic_priv_draw: int = 16
    critic_ffn_init: str = "copy"
    # critic_ffn: the value token's FFN is the critic expert alone (replace) or the actor's FFN + the expert (add,
    # the expert's output starting at zero). critic_attn: the actor's Q/K/V/O (shared), its own Q and O over the
    # actor's keys / values (own_qo), or its own Q/K/V/O (own: + K/V projections of every game token).
    critic_ffn: str = "replace"
    critic_attn: str = "shared"
    # The critic stream (models/critic_stream.py): a second residual stream over every game token in the encoder's
    # last critic_fork layers, initialised from the actor's stream at the fork, that only the value head reads (the
    # policy is unchanged). critic_attn_map shared: it reuses the actor's attention probabilities with its own V / O
    # projections (own: its own Q / K / V / O); its own MLP of hidden critic_ffn_dim (0: d_model) per layer and own
    # norms. critic_stopgrad: no value gradient into any actor parameter. critic_stream_init copy | fresh and
    # critic_ffn_add (auto: on iff critic_ffn_dim != 4 d_model: + the actor's FFN output of the layer): see the module.
    # critic_sdpa fused | split | materialize: how the shared attention map is applied (fused: one SDPA call on
    # [V_a, V_c]). critic_rollout: run the stream during the rollout too (default: a batched no-grad value pass of
    # value_pass_batch rows before GAE gives the rollout's values).
    critic_stream: bool = False
    critic_fork: int = 8
    critic_ffn_dim: int = 0
    critic_attn_map: str = "shared"
    critic_stopgrad: bool = True
    critic_stream_init: str = "copy"
    critic_ffn_add: str = "auto"
    critic_sdpa: str = "materialize"   # (the fastest measured: one compiled softmax(Q K^T) + both P V products)
    critic_rollout: bool = False
    value_pass_batch: int = 8192
    # critic_trunk_aux: with a critic stream, the critic gets its own copies of the value heads (cv.*), which give the
    # values and advantages; the shared value readout heads (v, v_aux) stay on the actor's readout as an auxiliary
    # value loss (same vf_coef, the same targets), so the trunk gets the value signal it gets without a critic stream.
    critic_trunk_aux: bool = False
    # critic_separate: the values (and advantages) come from a second complete network of the actor's architecture
    # (sep.*: its own embeddings, encoder, heads; nothing shared, so the value loss sends no gradient to the actor),
    # not run during the rollout (PPO's value pass runs it alone). The actor's own value heads stay an auxiliary trunk
    # loss as with critic_trunk_aux.
    critic_separate: bool = False

    # ---- algorithm and optimizer -------------------------------------------------------------------------------------
    algo: str = "ppo"                 # the training algorithm (algorithms.ALGORITHMS)
    lr: float = 6e-4                  # peak learning rate
    lr_schedule: str = "exp"          # exp | log_rational (smooth log-space rational to lr_floor at budget, half-drop at lr_decay_updates) | const | linear
    lr_floor: float = 5e-5            # exp: the floor
    lr_decay_updates: int = 800       # exp: within lr_floor of the floor after this many updates
    optimizer: str = "muon"           # muon: Muon for the hidden matrices + Adam for the rest | adam
    muon_wd: float = 0.05             # Muon weight decay
    embed_adam: bool = True           # embedding tables in Adam, not Muon
    emb_fix: bool = False             # every nn.Embedding table (text init included) rescaled to std emb_std at
                                      # build, and all of them in their own Adam group (eps emb_eps, lr x
                                      # emb_lr_mult). Off: the old tables (std ~1) and groups, bit for bit
    emb_std: float = 0.02             # emb_fix: the tables' std (the trunk's weights are ~0.03 RMS)
    emb_eps: float = 1e-8             # emb_fix: Adam eps of the embedding group (the rest keep 1e-5)
    emb_lr_mult: float = 1.0          # emb_fix: the embedding group's lr = lr x this
    ent_enc: str = "none"             # linked entity embeddings (models/entity_rl.py): none | sum (A: sum of
    #                                   role (*) concept) | rolemat (B: rho(sum W_role concept)) | deepsets (C) | xfmr
    #                                   (D: clause-hierarchical attention + PMA); center rows = spec encoder + delta_id
    ent_id_dropout: float = 0.1       # ent_enc: DropoutNet row dropout of delta_id (training passes only)
    ent_delta_wd: float = 0.1         # ent_enc: delta_id shrinkage per step: lr x this x (mean usage / usage)
    ent_shrink_max: float = 20.0      # ent_enc: cap on the 1 / usage factor
    ent_rank: int = 16                # ent_enc=rolemat: rank of the per-role low-rank part
    ent_layers: int = 1               # ent_enc=xfmr: attention layers per level
    ent_heads: int = 4                # ent_enc=xfmr: heads
    ent_role_fix: bool = False        # ent_enc: store multiplicative role_emb at +-out_std (0.02) and rescale by 1/out_std in forward so Adam moves it at the same relative rate as concept_emb
    num_enc: str = "linear"           # numeric feature encoder: linear (default, bit-identical) | periodic (125b) | periodic_clean (no symlog on already-logged round_ctx)
    # Relational attention bias (models/rel_bias.py; off by default: bit-identical).
    pair_bias: bool = False           # PairwiseBias from 125b (same_rank, same_suit, rank_diff_1/2, both_sel, joker_left/adj, group pairs)
    rel_attr_bias: bool = False       # unified attr<->attr spec bias across joker/tarot/planet/spectral/card/boss/voucher/booster/tag (+ To-Do List hand + live card flags)
    val_res: bool = False             # ResFormer value residual: blend layer-0 V into deeper layers' attention V (off by default: bit-identical)
    # Card-pick loop extensions (models/pick_loop.py; off by default: bit-identical).
    pick_pair_rank: int = 0           # low-rank pairwise card compatibility matrix rank (0: off)
    pick_pair_exact: bool = False     # exact pair features (same rank/suit, straight diffs) weighted by q0
    pick_chosen_emb: bool = False     # query-to-cards attention with chosen/not-chosen embeddings
    pick_set_attn: bool = False       # candidate-to-chosen order-aware attention + q_step
    pick_gru: bool = False            # GRU over chosen cards in pick order
    pick_lookahead: bool = False      # 1-card poker-hand lookahead
    pick_step_key: bool = False       # zero-init per-step low-rank candidate key offset (active at k=0 too for Chad/Photograph)
    pick_init_fix: bool = False       # scale pick_loop embeddings (ae, s_step, s_pos) to 0.02 instead of 0.5
    pick_attn_dim: int = 32           # hidden width of pick_chosen_emb / pick_set_attn / pick_gru / pick_step_key
    target_kl: float = 0.0012         # KL controller target (0: off): scales the lr to keep the policy's step size
    kl_start: int = 2000              # the controller acts from this update on
    kl_high: float = 1.25             # lower the lr factor while KL > kl_high * target
    kl_low: float = 0.75              # raise it while KL < kl_low * target
    kl_step: float = 0.03             # by this fraction per update
    kl_max_factor: float = 2.0        # up to this factor
    kl_ema: float = 0.1               # EMA weight of the measured KL
    gamma: float = 1.0                # discount
    gae_lambda: float = 0.95          # GAE lambda
    # 0: a scalar value trained on half the squared error | > 1: an HL-Gauss categorical value head (Farebrother et
    # al. 2024) of this many bins over [value_min, value_max], trained on cross-entropy with a Gaussian of 0.75 bin
    # widths around the return (returns outside the range count as its ends). At the same vf_coef its value gradient
    # is smaller than the squared error's: it was tested with vf_coef 1.0.
    value_bins: int = 0
    value_min: float = -2.0
    value_max: float = 78.0
    clip: float = 0.2                 # PPO ratio clip
    epochs: int = 1                   # passes over each rollout
    minibatch_size: int = 4096        # rows per optimizer step
    microbatch_size: int = 2048       # rows per forward / backward (gradient accumulation; memory only)
    # Log rotating per-deck gradient cosine every GRAD_SPLIT_EVERY updates (between-deck pairs or deck-vs-rest +
    # within-deck split-half SNR baseline; 2 standalone microbatch passes, <0.25% overhead, 0 effect on training).
    deck_grad_cos: bool = False
    # SNR-triggered minibatch doubling (off at snr_mb_thresh <= 0): estimates gradient signal share sig@B from the
    # two-scale probes (microbatch_size vs minibatch_size on minibatch 0 every GRAD_SPLIT_EVERY updates). Once
    # update >= snr_mb_start and `snr_mb_window` probes accumulate at the current minibatch_size, doubles
    # minibatch_size (up to snr_mb_max, capped at num_envs * num_steps) when both the full window and its recent
    # half have sig@B < snr_mb_thresh.
    snr_mb_thresh: float = 0.0
    snr_mb_window: int = 100
    snr_mb_start: int = 3000
    snr_mb_max: int = 0
    ent_coef: float = 0.01            # entropy bonus (the start value when the entropy controller is on)
    # Entropy controller (off at ent_target 0): from update ent_start on, ent_coef is adapted to hold an EMA of the
    # policy entropy at ent_target, like SAC's automatic temperature: each update
    # log(ent_coef) += ent_gain * (ent_target - ema) / ent_target, kept within [ent_coef_min, ent_coef_max].
    # With the fixed bonus the entropy drifts up all run (0093: 0.74 at update 600, 1.04 at 10k), which also raises
    # the KL per unit of learning rate, so the KL controller keeps cutting it.
    ent_target: float = 0.0
    ent_start: int = 1000
    ent_gain: float = 0.02
    ent_ema: float = 0.1
    ent_coef_min: float = 1e-4
    ent_coef_max: float = 0.05
    # Entropy exclusion: a comma list of action kinds (as in the act/* metrics: reorder_jokers, play, buy, sell_joker,
    # joker_right ...; a kind covers its numbered actions) that get no entropy gradient. The bonus takes the entropy
    # of the policy renormalised over the legal non-excluded actions (the jmove gate / sub-distribution kept, the
    # excluded logits left out entirely), and no card-pick entropy on rows whose stored action is excluded (e.g. the
    # reorder permutation picks); rows with only excluded actions legal give 0. The logged `ent` and the entropy
    # controller (ent_target, and share_ctl's entropy term) read this same entropy, so an ent_target tuned on a run
    # without the exclusion may need retuning. Empty: the full entropy, bit for bit as before.
    ent_exclude: str = ""
    vf_coef: float = 0.5              # value loss weight
    max_grad_norm: float = 0.5        # gradient norm clip
    # Gradient-share controller (off by default): sets vf_coef and ent_coef from the trunk (Muon matrices) gradient
    # norms of the policy loss, the unscaled value loss and the unscaled entropy, measured on the first minibatch of
    # every share_every-th update, so that |vf_coef * grad vl| ~ share_vf_target * |grad pg| and
    # |ent_coef * grad ent| ~ share_ent_target * |grad pg| (EMAs of the log norms, weight share_ema). The first
    # measurement sets the coefficients; later ones move each by at most a factor 1 +- share_max_step. vf_coef stays
    # in [share_vf_min, share_vf_max], ent_coef in [ent_coef_min, ent_coef_max]; vf_coef / ent_coef above are the
    # start values, and the entropy controller (ent_target) is bypassed. Three extra forward / backward passes of a
    # minibatch per measurement (~5% at share_every 4 and 16 minibatches per update).
    share_ctl: bool = False
    share_vf_target: float = 0.5
    share_ent_target: float = 0.018
    share_every: int = 4
    share_ema: float = 0.1
    share_vf_ema: float = 0.0         # EMA weight of vf_coef's log gradient ratio (0: share_ema); smaller = longer
    share_ent_ema: float = 0.0        # EMA weight of ent_coef's log gradient ratio (0: share_ema); smaller = longer
                                      # average, so ent_coef follows the slow trend rather than minibatch noise
    share_max_step: float = 0.05
    share_vf_min: float = 0.005
    share_vf_max: float = 2.0
    share_ent_ctl: bool = True        # False: the controller sets only vf_coef; ent_coef stays fixed at ent_coef
    share_start: int = 0              # before this update the controller only measures (its EMAs warm up) and
                                      # vf_coef / ent_coef stay at the config values; the first move after it is
                                      # step-limited like any other (no jump)

    # ---- warm start ---------------------------------------------------------------------------------------------------
    # warm_start: a checkpoint (ckpt.pt / ckpts/ckpt_uN.pt) a run without its own ckpt.pt starts from as if resuming
    # it: weights, optimizer (when the parameters match), update / step counters (so the lr schedule and the
    # controllers go on from there) and the curriculum. The run directory and log are this run's own.
    warm_start: str = ""
    ckpt_backup_dir: str = ""         # each checkpoint save also copies ckpt.pt to <dir>/ckpt_uNNNNN.pt in a background
    #                                   thread (e.g. a big HDD); a resume falls back to the newest readable one there
    critic_init: str = ""             # value weights from a value-dominance critic file (A1 head / A2 frozen token)
    reset_value_head: bool = False    # init_from: drop the source's value head and skip the value-spec check
    freeze_policy: bool = False       # train only the value head (v.*, v_feat.*, mono_w, readout_x if value_token)

    # ---- grouped one-ante rollouts (algorithms/grouped.py; grouped=0 is the PPO above, unchanged) --------------------
    # Groups of group_size copies start from one state with one RNG and each plays to the end of that ante: the first
    # decision after the boss is beaten and cashed out (the shop's first state; the env cashes out by itself, there is
    # no cash-out decision), a death, or the ante-8 win. A copy's return is its in-segment reward plus the value of the
    # state it ends at (none for a death or a win); its steps' advantage is that return minus the mean return of the
    # group's other copies (RLOO, no division by the group's std; losses summed over steps). Groups are packed whole
    # into an update until it holds num_envs * num_steps rows.
    grouped: bool = False
    group_size: int = 16
    group_reseed: bool = True         # pool / own starts: the copies share a reseeded RNG (a seed per group); 0: the
    #                                   point's own random streams (a human start replays the human's RNG)
    group_store_rows: int = 0         # row capacity of the segment store (0: 2 batches + 128 rows per env)
    adv_mode: str = "rloo"            # rloo | gae (GAE within the segment, bootstrapped at its end) | mix
    adv_mix: float = 0.5              # mix: adv = adv_mix * rloo + (1 - adv_mix) * gae
    adv_norm: bool = True             # normalise advantages per minibatch (as PPO does; a scale over many groups)
    value_target: str = "gae"         # the value target of each step: gae (lambda-return within the segment) | mc
    #                                   (its reward to go in the segment + the end state's value)
    # start states: shares of human-pool starts (start_pool) / the agent's own recent boss cash-out states / fresh
    # ante-1 runs (the rest); pool and own starts pick their ante uniformly from start_antes first.
    start_human_frac: float = 0.4
    start_own_frac: float = 0.4
    start_antes: str = "1-8"          # antes the pool / own starts are spread over (a range a-b or a comma list)
    own_buffer: int = 512             # own boss cash-out states kept per ante (the newest)
    own_keep_prob: float = 1.0        # share of cash-out states put in the own buffer
    # Monte Carlo value targets. (a) the group's mean return is a free MC estimate of V(start), a value target at the
    # start state with weight mc_group_weight (equivalent rows). (b) for a share mc_frac of the groups, every cash-out
    # end state gets mc_conts continuations (seeds shared by the group, so the end states are compared on the same
    # futures), each to the game's end (mc_horizon 0) or mc_horizon more antes then the value of where it stops; their
    # mean is a value target at the end state with weight mc_cont_weight. Continuations sample at temperature 1 and
    # are not trained on.
    mc_group_weight: float = 1.0
    mc_frac: float = 0.0
    mc_conts: int = 8
    mc_horizon: int = 0
    mc_cont_weight: float = 0.25
    # Dominance penalty on V (algorithms/dominance.py): each update dom_states states of the rollout get twins that
    # are clearly no worse (more money, a scaling joker further in its better direction, a hand one level up); loss
    # dom_weight * mean over pairs of w_rel * max(0, V(base) - V(twin) + dom_margin). 0: off.
    dom_weight: float = 0.0
    dom_margin: float = 0.0
    dom_states: int = 256
    dom_rel_weights: dict = field(default_factory=lambda: {"money": 1.0, "scaling": 1.0, "level_top": 1.0,
                                                           "level_other": 1.0})
    dom_money: str = "1,3,5,10"       # the +$ edits (one drawn per base state)
    dom_scaling_steps: int = 1        # scaling edits: this many steps of the counter
    # Imitation (algorithms/imitation.py): a behaviour-cloning loss on the human recordings' states (start_pool's
    # recordings), blind play and shops alike, weight bc_weight decayed linearly to 0 over bc_decay_updates from the
    # first update of this run; bc_batch states per update. 0: off.
    bc_weight: float = 0.0
    bc_decay_updates: int = 2000
    bc_batch: int = 256
    fresh_lane: int = 64              # grouped: envs that play whole fresh games beside the groups (not trained on),
    #                                   for the fresh win / ante columns comparable to a normal run's

    # ---- anneal from a source training distribution to a target one (algorithms/anneal.py; anneal=0: unchanged) ----
    # The SOURCE is the run's ordinary settings: reward_mode and its keys (reward_blind, reward_win, win_log,
    # endless_ante, ...), the fresh-game combos (all_stakes + stakes / stake_only / combo_weights) and the start pool
    # (start_pool, start_frac / start_frac_end). The TARGET is the tgt_* keys below, and its reward is always the 0/1
    # win (1 for winning the run, 0 otherwise, discount tgt_gamma; the win ends a 0/1 game). alpha(update) goes from 0
    # (before anneal_start) to 1 (from anneal_end on), linearly or on a half cosine.
    # Per game, drawn at its start: its environment is the target's with probability alpha (else the source's):
    # that spec's start-pool share picks a pool start, else a fresh run on that spec's (deck, stake) distribution.
    # The value function has one HL-Gauss readout per reward on the shared trunk: v (the source reward, value_bins /
    # value_min / value_max) and v_aux.0 (the 0/1 win, win_bins over [win_min, win_max]); both are trained on every
    # game (the 0/1 head on its steps up to the win). Policy advantages (anneal_adv):
    #   blend: every step A = (1 - alpha) norm(A_src) + alpha norm(A_win), each head normalised per minibatch as PPO
    #          does; a step past the win (Endless Mode) has no A_win and takes norm(A_src) at full weight.
    #   per_game: each game also draws its reward at its start (the 0/1 win with probability alpha, independent of
    #          its environment draw), and its steps use that head's normalised advantage only.
    # A game whose reward ends at the win while the source plays on (Endless) is ended at the win by the trainer;
    # the source head bootstraps there from its own value of the state after the win (a truncation, not a terminal).
    anneal: bool = False
    anneal_start: int = 0             # alpha = 0 before this update
    anneal_end: int = 0               # alpha = 1 from this update on (anneal_start == anneal_end: a step)
    anneal_shape: str = "linear"      # linear | cosine
    anneal_adv: str = "blend"         # blend | per_game
    # Endless Mode anneal (a source in Endless Mode, endless_ante > 8; the target ends at the win): anneal_endless
    # prob: each game plays on past the win with probability 1 - alpha | cap: at most round((1 - alpha)
    # anneal_endless_cap_max) endless antes after the win | off: past the win until alpha is 1 | "": prob with an
    # Endless source, else off. A game stopped there is a truncation for the source head (it bootstraps from its value
    # of the stop state), never a terminal; the 0/1 head always ends at the win.
    anneal_endless: str = ""
    anneal_endless_cap_max: int = 4
    tgt_stakes: str = "8"             # target fresh games: these stakes (comma list), every deck uniformly
    tgt_combo_weights: dict = field(default_factory=dict)   # or {deck: [8 weights]} as combo_weights (replaces tgt_stakes)
    tgt_start_pool: str = ""          # target start pool ("": none)
    tgt_start_frac: float = 0.0       # share of target games that start from tgt_start_pool
    tgt_start_frac_end: float = -1.0  # >= 0: anneal tgt_start_frac to this over start_frac_anneal_updates (-1: inherit start_frac_end)
    tgt_gamma: float = 1.0            # discount of the 0/1 win return
    win_bins: int = 51                # the 0/1 win head's HL-Gauss bins over [win_min, win_max]
    win_min: float = -0.01
    win_max: float = 1.01
    win_critic: str = ""              # an A1 critic file (tools/distill_win_critic.py) for the 0/1 head's first weights
    win_critic_readout: bool = True   # win_critic: its first layer also into the shared value readout (v.0), so the
    #                                   0/1 head starts as the critic exactly; 0: its output layer only
    value_head_weights: dict = field(default_factory=dict)   # {src: w, deckfix: w, win: w} value-loss weight per head
    #                                   (default 1)
    # anneal_src_split deckfix: the source reward gets two heads, src (the reward minus the deck-fixing part) and
    # deckfix (reward_deckfix x the step's deck_drop, deckfix_bins over [deckfix_min, deckfix_max]); the source
    # advantage is the raw sum of their GAE advantages (so their relative scale stays), normalised, then blended with
    # the normalised 0/1 advantage. "": one source head (the whole source reward).
    anneal_src_split: str = ""
    deckfix_bins: int = 51
    deckfix_min: float = -0.25
    deckfix_max: float = 12.25
    # aux_win_head: keep `win` (v_aux) as pure P(win) on the real Ante 8 boss (won_now, [0, 1]), and route boss_gauntlet
    # trial-boss rewards + win-kept deck_shaping / win_hand_bonus into a separate `aux_win` head (v_aux[-1]), blended
    # into the advantage with relative weight aux_win_coef (w = [1 - alpha, alpha, alpha * aux_win_coef]).
    aux_win_head: bool = False
    aux_win_coef: float = 0.15
    aux_win_bins: int = 51
    aux_win_min: float = -0.01
    aux_win_max: float = 1.01
    tgt_start_filter: str = "inherit" # the target start pool's tag filter (inherit: start_filter)

    # ---- speed (none of these change the results beyond float rounding) ----------------------------------------------
    bf16: bool = True                 # bfloat16 autocast on GPU
    compile: bool = True              # torch.compile the policy's forward and card picker (falls back to eager)
    compile_mode: str = "default"     # torch.compile mode
    compile_act_post: bool = True     # compile=1: the rollout's sampling after the encoder (action dist, multinomial,
                                      # hand masker, card picks) as one compiled graph (0: only the card picker)
    len_buckets: int = 4              # pack rows into this many length buckets per forward (less padding)
    len_round: int = 0                # round packed lengths up to a multiple of this (0: 8 when bucketing / compiling)
    fast_opt: bool = True             # fused Adam, Muon stepping same-shape matrices together
    fp8: bool = False                 # float8 training (torchao Float8Linear, tensorwise dynamic scaling) of the encoder's
                                      # Linear layers only (attention in/out projections, MLP); heads, embeddings, value
                                      # head, optimizer states unchanged. Needs torchao and an fp8 GPU (sm_89+)
    buf_device: str = ""              # rollout buffer device ("": the model's; "cpu" saves GPU memory)
    pinned_gather: bool = False       # buf_device=cpu: gather minibatches through a pinned buffer
    double_buffer: bool = False       # split envs into two halves to overlap GPU model.act with CPU env.step
    gpu_train_lock: str = ""          # optional lockfile path: flock around algo.update so two runs alternate train/rollout

    def eval_extra_names(self):
        """The names of the extra greedy evaluations (eval_extra)."""
        return [n.strip() for n in self.eval_extra.split(",") if n.strip()]

    def check(self):
        def bad(msg):
            raise SystemExit(f"config: {msg}")
        if self.ent_enc not in ("none", "sum", "rolemat", "deepsets", "xfmr"):
            bad("ent_enc: one of none, sum, rolemat, deepsets, xfmr")
        if self.num_enc not in ("linear", "periodic", "periodic_clean"):
            bad("num_enc: one of linear, periodic, periodic_clean")
        if self.deck_mode not in ("default", "xattn_13", "xattn_13_mix", "self_13"):
            bad("deck_mode: one of default, xattn_13, xattn_13_mix, self_13")
        if self.deck_mode.startswith("xattn"):
            if self.critic_stream or self.critic_expert:
                bad(f"deck_mode {self.deck_mode}: not with critic_stream / critic_expert")
            try:
                from .models.policy import expert_layers
                expert_layers(self.deck_xattn_layers, self.layers)
            except ValueError as ex:
                bad(f"deck_xattn_layers {self.deck_xattn_layers!r}: {ex}")
        if self.rule_mode not in ("default", "self", "xattn"):
            bad("rule_mode: one of default, self, xattn")
        if self.run_tokens and (self.rule_tokens or self.rule_mode != "default"):
            bad("run_tokens and rule_tokens / rule_mode are mutually exclusive")
        if self.rule_mode == "xattn":
            if self.critic_stream or self.critic_expert:
                bad(f"rule_mode {self.rule_mode}: not with critic_stream / critic_expert")
            try:
                from .models.policy import expert_layers
                expert_layers(self.rule_xattn_layers, self.layers)
            except ValueError as ex:
                bad(f"rule_xattn_layers {self.rule_xattn_layers!r}: {ex}")
        if self.boss_mode not in ("default", "xattn", "self", "compact_self", "compact_xattn", "seen_tok", "seen_concat"):
            bad("boss_mode: one of default, xattn, self, compact_self, compact_xattn, seen_tok, seen_concat")
        if self.boss_mode in ("xattn", "compact_xattn"):
            if self.critic_stream or self.critic_expert:
                bad(f"boss_mode {self.boss_mode}: not with critic_stream / critic_expert")
            try:
                from .models.policy import expert_layers
                expert_layers(self.boss_xattn_layers, self.layers)
            except ValueError as ex:
                bad(f"boss_xattn_layers {self.boss_xattn_layers!r}: {ex}")
        if self.ctx_xattn:
            if self.critic_stream or self.critic_expert:
                bad("ctx_xattn: not with critic_stream / critic_expert")
            try:
                from .models.policy import expert_layers
                expert_layers(self.ctx_xattn_layers, self.layers)
            except ValueError as ex:
                bad(f"ctx_xattn_layers {self.ctx_xattn_layers!r}: {ex}")
        if self.pick_pair_rank < 0 or self.pick_attn_dim < 1:
            bad("pick_pair_rank >= 0; pick_attn_dim >= 1")
        if self.stop_update < 0:
            bad("stop_update >= 0")
        if self.reward_mode not in ("blinds", "clears", "best_score", "money", "money_ante"):
            bad("reward_mode: one of blinds, clears, best_score, money, money_ante")
        if self.reward_mode in ("money", "money_ante") and not 0 < self.money_per_reward < float("inf"):
            bad("money_per_reward: > 0 and finite")
        if self.reward_mode == "clears" and (self.win_log or not self.reward_skip_deferred or self.endless_ante > 8):
            bad("reward_mode clears: needs win_log=0, reward_skip_deferred=1 and endless_ante <= 8 (no Endless Mode)")
        if not (0 <= self.reward_deckfix < float("inf")):
            bad("reward_deckfix: >= 0 (reward per bit of deck entropy fixed)")
        if not (0 < self.reward_best_score_scale < float("inf")):
            bad("reward_best_score_scale: > 0 and finite")
        if not (0 <= self.reward_win_bonus < float("inf") and 0 <= self.reward_endless_bonus < float("inf")):
            bad("reward_win_bonus / reward_endless_bonus: >= 0 and finite")
        if not (0 <= self.reorder_cost < float("inf") and 0 <= self.reorder_cost_unneeded < float("inf")):
            bad("reorder_cost / reorder_cost_unneeded: finite and >= 0")
        if (self.reorder_cost or self.reorder_cost_unneeded) and (self.grouped or self.algo != "ppo"):
            bad("reorder_cost: the ppo collector only (not grouped=1)")
        if self.ent_exclude:
            from .env import ACTIONS
            kinds = {"play" if a.startswith("PLAY") else re.sub(r"_\d+$", "", a).lower() for a in ACTIONS}
            unknown = sorted({k.strip().lower() for k in self.ent_exclude.split(",") if k.strip()} - kinds)
            if unknown:
                bad(f"ent_exclude: unknown action kinds {unknown} (kinds: {', '.join(sorted(kinds))})")
        if sum(map(bool, (self.curriculum, self.all_white, self.all_stakes))) > 1:
            bad("curriculum, all_white and all_stakes are exclusive")
        if self.all_decks and not self.curriculum:
            bad("all_decks needs curriculum=1")
        if self.stakes and not self.all_stakes:
            bad("stakes needs all_stakes=1")
        if self.stakes and not all(p.strip().isdigit() and 1 <= int(p) <= 8 for p in self.stakes.split(",")):
            bad("stakes: a comma list of 1..8")
        if self.stake_only and not self.all_stakes:
            bad("stake_only needs all_stakes=1")
        if self.challenge not in ("none", "jokerless"):
            bad("challenge: none or jokerless")
        if not (0 <= self.challenge_frac <= 1):
            bad("challenge_frac: a share in [0, 1]")
        if self.joker_experts not in ("none", "lora", "mlp", "moe", "held"):
            bad("joker_experts: none, lora, mlp, moe, or held")
        if self.held_gate not in ("softmax", "sum", "mean") or self.held_d_ff < 1 or self.held_max < 0 \
                or self.held_capacity < 0:
            bad("held_gate: softmax, sum, or mean; held_d_ff >= 1, held_max >= 0, held_capacity >= 0")
        if not (self.moe_experts >= 1 and 1 <= self.moe_top_k <= self.moe_experts and self.moe_d_ff >= 1
                and self.moe_capacity_factor >= 0 and self.moe_bias_rate >= 0 and self.moe_aux_coef >= 0):
            bad("moe: experts >= 1, 1 <= top_k <= experts, d_ff >= 1, capacity_factor / bias_rate / aux_coef >= 0")
        if self.moe_router not in ("plain", "joker") or self.moe_balance not in ("bias", "aux", "none"):
            bad("moe_router: plain or joker; moe_balance: bias, aux, or none")
        if self.moe_impl not in ("dense", "routed"):
            bad("moe_impl: dense or routed")
        if self.readout_tokens < 1 or self.readout_mode not in ("shared", "split", "value_token") \
                or self.value_readouts < 0:
            bad("readout_tokens >= 1; readout_mode: shared, split or value_token; value_readouts >= 0")
        if self.readout_mode == "value_token" and (self.readout_tokens != 2 or self.readout_readonly):
            bad("readout_mode value_token: readout_tokens=2 and readout_readonly=0")
        if self.critic_expert and (self.readout_tokens != 1 or self.readout_readonly or self.value_feats):
            bad("critic_expert: readout_tokens=1, readout_readonly=0 and value_feats=0")
        if (self.critic_kv_stopgrad or self.critic_privileged) and not self.critic_expert:
            bad("critic_kv_stopgrad / critic_privileged need critic_expert=1")
        if self.critic_ffn_init not in ("copy", "fresh"):
            bad(f"critic_ffn_init {self.critic_ffn_init!r}: copy or fresh")
        if self.critic_ffn not in ("replace", "add") or self.critic_attn not in ("shared", "own_qo", "own"):
            bad(f"critic_ffn {self.critic_ffn!r}: replace | add; critic_attn {self.critic_attn!r}: shared | own_qo | own")
        if self.critic_stream:
            ffn = self.critic_ffn_dim or self.d_model
            add = ffn != 4 * self.d_model if self.critic_ffn_add == "auto" else self.critic_ffn_add == "1"
            if self.critic_expert or self.fp8:
                bad("critic_stream: not with critic_expert or fp8")
            if self.critic_fork < 1 or self.critic_ffn_dim < 0 or self.value_pass_batch < 1:
                bad("critic_fork >= 1 (>= layers: every layer); critic_ffn_dim >= 0; value_pass_batch >= 1")
            if self.critic_attn_map not in ("shared", "own") or self.critic_stream_init not in ("copy", "fresh") \
                    or self.critic_ffn_add not in ("auto", "0", "1") \
                    or self.critic_sdpa not in ("fused", "split", "materialize"):
                bad("critic_attn_map shared | own; critic_stream_init copy | fresh; critic_ffn_add auto | 0 | 1; "
                    "critic_sdpa fused | split | materialize")
            if not add and ffn != 4 * self.d_model and self.critic_stream_init == "copy":
                bad("critic_ffn_add=0 with critic_stream_init=copy needs critic_ffn_dim = 4 d_model")
            if self.critic_trunk_aux and not self.value_bins:
                bad("critic_trunk_aux needs an HL-Gauss value head (value_bins)")
            if self.critic_separate:
                bad("critic_stream and critic_separate are exclusive")
            if self.grouped and not self.critic_rollout:
                bad("critic_stream with grouped=1 needs critic_rollout=1 (the value pass is PPO's)")
        if self.critic_separate and (self.critic_expert or self.fp8 or self.grouped or not self.value_bins
                                     or self.value_feats):
            bad("critic_separate: an HL-Gauss value head (value_bins), not with critic_expert / fp8 / grouped / value_feats")
        if self.value_mono and not (self.value_feats and self.value_bins):
            bad("value_mono needs value_feats=1 and value_bins > 1")
        self._check_grouped(bad)
        if self.readout_mode == "split" and not 1 <= (self.value_readouts or self.readout_tokens // 2) < self.readout_tokens:
            bad("readout_mode split: 1 <= value_readouts (0: readout_tokens // 2) < readout_tokens")
        if self.joker_lora_rank < 1 or self.joker_mlp_dim < 0 or self.joker_expert_cap < 0:
            bad("joker_lora_rank >= 1, joker_mlp_dim >= 0, joker_expert_cap >= 0")
        if self.epochs < 1:
            bad("epochs: >= 1")
        if self.value_bins == 1 or self.value_bins < 0:
            bad("value_bins: 0 (scalar) or > 1")
        if self.value_bins:
            from .models.policy import value_grid   # (the value head's own bins; the import brings torch in)
            if value_grid(self.value_min, self.value_max, self.value_bins) is None:
                bad("value_min / value_max: finite, with value_bins distinct bins between them in float32")
        if self.eval_every < 0 or self.eval_games < 1:
            bad("eval_every: >= 0 (0: no evaluation); eval_games: >= 1")
        if not all(re.fullmatch(r"(jokerless_)?s[1-8]", n) for n in self.eval_extra_names()):
            bad("eval_extra: a comma list of s<k> / jokerless_s<k>, k a stake 1-8")
        if len(set(self.eval_extra_names())) < len(self.eval_extra_names()):
            bad("eval_extra: each evaluation once")
        if not (self.eval_boss_each >= 0 and self.eval_boss_combo >= 0):
            bad("eval_boss_each / eval_boss_combo: >= 0")
        if not (1 <= self.minibatch_size <= self.num_envs * self.num_steps):
            bad("minibatch_size: from 1 to an update's batch (num_envs * num_steps)")
        if self.num_envs * self.num_steps % self.minibatch_size == 1:
            bad("minibatch_size leaves a last minibatch of one row, whose advantages cannot be normalised")
        if self.microbatch_size < 0:
            bad("microbatch_size: >= 0 (0: the whole minibatch)")
        if self.snr_mb_thresh < 0 or self.snr_mb_thresh >= 1:
            bad("snr_mb_thresh: in [0, 1) (0: off)")
        if self.snr_mb_window < 2 or self.snr_mb_start < 0 or self.snr_mb_max < 0:
            bad("snr_mb_window >= 2, snr_mb_start >= 0, snr_mb_max >= 0")
        if self.double_buffer and self.num_envs < 2:
            bad("double_buffer needs num_envs >= 2")
        if self.boss_gauntlet:
            if not self.hide_final_boss and not self.aux_win_head:
                bad("boss_gauntlet needs hide_final_boss=1 (unless aux_win_head=1)")
            if self.grouped or self.double_buffer:
                bad("boss_gauntlet: not with grouped=1 or double_buffer=1")
            if not (self.gauntlet_each >= 0 and self.gauntlet_combo >= 0
                    and 5 * self.gauntlet_each + self.gauntlet_combo > 0
                    and math.isfinite(self.gauntlet_each) and math.isfinite(self.gauntlet_combo)):
                bad("gauntlet_each / gauntlet_combo: finite, >= 0, with a positive total")
        if self.share_ctl:
            if (self.share_every < 1 or not (0 < self.share_ema <= 1) or not (0 <= self.share_ent_ema <= 1)
                    or not (0 <= self.share_vf_ema <= 1)
                    or not (0 <= self.share_max_step < 1)):
                bad("share_ctl: share_every >= 1, share_ema in (0, 1], share_vf_ema / share_ent_ema in [0, 1], share_max_step in [0, 1)")
            if min(self.share_vf_target, self.share_ent_target) <= 0 or not 0 < self.share_vf_min <= self.share_vf_max:
                bad("share_ctl: positive targets, 0 < share_vf_min <= share_vf_max")
        if not (0 <= self.start_frac <= 1):
            bad("start_frac: a share in [0, 1]")
        if self.combo_weights:
            combo_weight_table(self.combo_weights)   # (raises on a bad table)
            if not self.all_stakes:
                bad("combo_weights needs all_stakes=1")
            if self.stakes:
                bad("combo_weights replaces stakes: give one of them")
        if self.start_frac_end >= 0 and not (0 <= self.start_frac_end <= 1):
            bad("start_frac_end: a share in [0, 1], or -1 for no anneal")
        if self.start_frac_end >= 0 and self.start_frac_anneal_updates <= 0:
            bad("start_frac_end needs start_frac_anneal_updates > 0")
        if not (0 <= self.loss_replay_frac <= 1):
            bad("loss_replay_frac: a share in [0, 1]")
        if self.loss_replay_start < 0 or self.loss_replay_anneal < 0 or self.loss_replay_cap <= 0 or self.loss_replay_target_qlen < 0:
            bad("loss_replay_start/anneal/target_qlen must be >= 0 and loss_replay_cap > 0")
        if not (0 <= self.target_frac <= 1):
            bad("target_frac: a share in [0, 1]")
        if not (0 <= self.target_sold_penalty < float("inf")):
            bad("target_sold_penalty: finite and >= 0")
        if self.target_sell_reward_mode not in ("flat", "trigger"):
            bad('target_sell_reward_mode: "flat" or "trigger"')
        if not (0 <= self.target_sold_penalty_notrigger < float("inf")):
            bad("target_sold_penalty_notrigger: finite and >= 0")
        if not (0 <= self.target_reset_penalty < float("inf")):
            bad("target_reset_penalty: finite and >= 0")
        for k in ("target_sold_trigger_reward", "target_trigger_reward"):
            if not abs(getattr(self, k)) < float("inf"):
                bad(f"{k}: finite")
        if self.target_weights:
            if not Path(self.target_weights).exists():
                bad(f"target_weights: {self.target_weights} does not exist (paths are relative to the working "
                    f"directory, {Path.cwd()})")
            from .env import load_target_weights
            try:
                load_target_weights(self.target_weights)
            except ValueError as e:
                bad(f"target_weights: {e}")
        if self.target_replays_per_joker < 0:
            bad("target_replays_per_joker: >= 0")
        if not (0 <= self.target_replays_from <= 1):
            bad("target_replays_from: a share in [0, 1]")
        if self.target_jokers:
            from .env import JOKER_INDEX, LEGENDARY_KEYS
            for p in self.target_jokers.split(","):
                k = p.strip()
                if k not in JOKER_INDEX:
                    bad(f"target_jokers: unknown joker key {k!r}")
                if k in LEGENDARY_KEYS and not self.target_legendary:
                    bad(f"target_jokers: {k} is legendary: it needs target_legendary=1")
        if self.ban_jokers:
            from .env import JOKER_INDEX
            for p in self.ban_jokers.split(","):
                k = p.strip()
                if k and k not in JOKER_INDEX:
                    bad(f"ban_jokers: unknown joker key {k!r}")
        if self.boost_jokers:
            from .env import JOKER_INDEX
            for p in self.boost_jokers.split(","):
                k = p.strip()
                if k and k not in JOKER_INDEX:
                    bad(f"boost_jokers: unknown joker key {k!r}")
        if not (0 <= self.ban_jokers_frac <= 1):
            bad("ban_jokers_frac: a share in [0, 1]")
        if not (0 <= self.ban_jokers_keep_prob <= 1):
            bad("ban_jokers_keep_prob: in [0, 1]")
        if not (0 <= self.ban_jokers_perishable_prob <= 1):
            bad("ban_jokers_perishable_prob: in [0, 1]")
        if not (1 <= self.boost_jokers_mult < float("inf")):
            bad("boost_jokers_mult: finite and >= 1")
        if not (self.boost_jokers_rare_mult == 0 or 1 <= self.boost_jokers_rare_mult < float("inf")):
            bad("boost_jokers_rare_mult: 0 or finite and >= 1")
        if not (0 <= self.boost_jokers_perishable_prob <= 0.7):
            bad("boost_jokers_perishable_prob: in [0, 0.7]")
        if not (0 <= self.other_jokers_perishable_mult < float("inf")):
            bad("other_jokers_perishable_mult: finite and >= 0")
        if self.expert_anneal_start < 0 or self.expert_anneal_end < 0:
            bad("expert_anneal_start / expert_anneal_end: >= 0")
        if self.target_anneal_start < -1 or self.target_anneal_end < -1:
            bad("target_anneal_start / target_anneal_end: >= 0 or -1")
        if self.ban_jokers_frac_end >= 0 and not (0 <= self.ban_jokers_frac_end <= 1):
            bad("ban_jokers_frac_end: in [0, 1] or -1")
        if self.target_frac_end >= 0 and not (0 <= self.target_frac_end <= 1):
            bad("target_frac_end: in [0, 1] or -1")
        if self.expert_anneal_shape not in ("linear", "cosine"):
            bad("expert_anneal_shape: linear or cosine")
        if self.deck_target not in DECK_TARGETS:
            bad("deck_target: " + " | ".join(DECK_TARGETS))
        if not (0 <= self.reward_deck_target < float("inf")):
            bad("reward_deck_target: finite and >= 0")
        if not (0 <= self.reward_deck_beta < float("inf")):
            bad("reward_deck_beta: finite and >= 0")
        if self.reward_deck_beta_end != -1.0 and not (0 <= self.reward_deck_beta_end < float("inf")):
            bad("reward_deck_beta_end: finite >= 0 or -1")
        if self.reward_deck_beta > 0 and self.deck_target != "none" and not math.isfinite(self.deck_phi_good):
            bad("deck_phi_good: finite")
        if self.win_hand_target not in WIN_HAND_TARGETS:
            bad("win_hand_target: " + " | ".join(WIN_HAND_TARGETS))
        if not (0 <= self.reward_win_hand < float("inf")):
            bad("reward_win_hand: finite and >= 0")
        if not (0 <= self.win_other_scale <= 1):
            bad("win_other_scale: in [0, 1]")
        if self.win_other_scale_end != -1.0 and not (0 <= self.win_other_scale_end <= 1):
            bad("win_other_scale_end: in [0, 1] or -1")
        if (self.win_other_scale < 1.0 or (0 <= self.win_other_scale_end < 1.0)) and self.win_hand_target == "none":
            bad("win_other_scale: requires win_hand_target != none")
        files = [("embed_from", self.embed_from)] if self.embed_from else []
        if not self.grouped and max(self.start_frac, self.start_frac_end) > 0:
            files.append(("start_pool", self.start_pool))
        if Path(self.init_from).suffix == ".pt":
            files.append(("init_from", self.init_from))
        for key, path in files:
            if not Path(path).exists():
                bad(f"{key}: {path} does not exist (paths are relative to the working directory, {Path.cwd()})")
        for p in (self.warm_start, self.critic_init):
            if p and not Path(p).exists():
                bad(f"{p} does not exist")
        self._check_anneal(bad)
        return self

    def _check_anneal(self, bad):
        if not self.anneal:
            return
        if self.grouped or self.double_buffer:
            bad("anneal: not with grouped=1 or double_buffer=1")
        if not self.all_stakes:
            bad("anneal: needs all_stakes=1 (the source's combos)")
        if not 0 <= self.anneal_start <= self.anneal_end:
            bad("anneal: 0 <= anneal_start <= anneal_end")
        if self.anneal_shape not in ("linear", "cosine") or self.anneal_adv not in ("blend", "per_game"):
            bad("anneal_shape: linear or cosine; anneal_adv: blend or per_game")
        if self.value_bins < 2 or self.win_bins < 2:
            bad("anneal: HL-Gauss heads (value_bins > 1, win_bins > 1)")
        from .models.policy import value_grid
        if value_grid(self.win_min, self.win_max, self.win_bins) is None or not self.win_min < 0 < 1 < self.win_max:
            bad("win_min / win_max: a valid grid with win_min < 0 and win_max > 1")
        beta_end = self.reward_deck_beta if self.reward_deck_beta_end < 0 else self.reward_deck_beta_end
        beta = max(self.reward_deck_beta, beta_end) if self.deck_target != "none" else 0.0
        wh = self.reward_win_hand if self.win_hand_target != "none" else 0.0
        if (beta > 0 or wh > 0) and not self.aux_win_head and not (self.win_min <= -beta and self.win_max >= 1 + beta + wh):
            bad("win_min / win_max: must cover the win head's return with deck shaping / win-hand bonus, "
                "[-reward_deck_beta, 1 + reward_deck_beta + reward_win_hand]")
        if self.aux_win_head:
            if not (math.isfinite(self.aux_win_coef) and self.aux_win_coef >= 0):
                bad("aux_win_coef: finite >= 0")
            if value_grid(self.aux_win_min, self.aux_win_max, self.aux_win_bins) is None:
                bad("aux_win_bins / aux_win_min / aux_win_max: a valid grid")
            g_top = 1.0 if self.boss_gauntlet else 0.0
            if not (self.aux_win_min <= -beta and self.aux_win_max >= g_top + beta + wh):
                bad("aux_win_min / aux_win_max: must cover the aux_win head's return, "
                    "[-reward_deck_beta, (1 if boss_gauntlet else 0) + reward_deck_beta + reward_win_hand]")
        if self.value_feats or self.value_mono:
            bad("anneal: not with value_feats / value_mono (the extra head reads the readout only)")
        if self.tgt_combo_weights:
            combo_weight_table(self.tgt_combo_weights)
        elif not self.tgt_stakes or not all(p.strip().isdigit() and 1 <= int(p) <= 8 for p in self.tgt_stakes.split(",")):
            bad("tgt_stakes: a comma list of 1..8")
        if self.anneal_endless not in ("", "prob", "cap", "off") or self.anneal_endless_cap_max < 0:
            bad("anneal_endless: prob, cap, off or \"\" (auto); anneal_endless_cap_max >= 0")
        if self.anneal_src_split not in ("", "deckfix") or (self.anneal_src_split and not self.reward_deckfix > 0):
            bad("anneal_src_split: \"\" or deckfix (needs reward_deckfix > 0)")
        if self.anneal_src_split and value_grid(self.deckfix_min, self.deckfix_max, self.deckfix_bins) is None:
            bad("deckfix_bins / deckfix_min / deckfix_max: a valid grid")
        if set(self.value_head_weights) - {"src", "deckfix", "win", "aux_win"} or not all(
                isinstance(w, (int, float)) and 0 <= w < float("inf") for w in self.value_head_weights.values()):
            bad("value_head_weights: {src: w, deckfix: w, win: w, aux_win: w} with finite weights >= 0")
        if not 0 <= self.tgt_start_frac <= 1:
            bad("tgt_start_frac: a share in [0, 1]")
        if self.tgt_start_frac_end >= 0 and not (0 <= self.tgt_start_frac_end <= 1):
            bad("tgt_start_frac_end: a share in [0, 1], or -1 to inherit start_frac_end")
        if self.tgt_start_frac_end >= 0 and self.start_frac_anneal_updates <= 0:
            bad("tgt_start_frac_end needs start_frac_anneal_updates > 0")
        if max(self.tgt_start_frac, self.tgt_start_frac_end) > 0 and not Path(self.tgt_start_pool).exists():
            bad(f"tgt_start_pool {self.tgt_start_pool!r} does not exist")
        if not 0 < self.tgt_gamma <= 1:
            bad("tgt_gamma: in (0, 1]")
        if self.win_critic and not Path(self.win_critic).exists():
            bad(f"win_critic {self.win_critic} does not exist")

    def anneal_endless_mode(self):
        """anneal_endless with "" resolved: prob for a source in Endless Mode, else off."""
        return self.anneal_endless or ("prob" if self.endless_ante > 8 else "off")

    def alpha_at(self, update):
        """The anneal's alpha at update `update` (0 when anneal is off)."""
        if not self.anneal or update < self.anneal_start:
            return 0.0
        if update >= self.anneal_end:
            return 1.0
        t = (update - self.anneal_start) / (self.anneal_end - self.anneal_start)
        return t if self.anneal_shape == "linear" else 0.5 - 0.5 * math.cos(math.pi * t)

    def _expert_curve(self, update, start, end):
        if end <= start or update <= start:
            return 0.0
        if update >= end:
            return 1.0
        t = (update - start) / (end - start)
        return t if self.expert_anneal_shape == "linear" else 0.5 - 0.5 * math.cos(math.pi * t)

    def has_expert_anneal(self):
        t0 = self.expert_anneal_start if self.target_anneal_start < 0 else self.target_anneal_start
        t1 = self.expert_anneal_end if self.target_anneal_end < 0 else self.target_anneal_end
        return self.expert_anneal_end > self.expert_anneal_start or t1 > t0

    def expert_progress_at(self, update):
        """Progress in [0.0, 1.0] along the expert shop-tilt anneal schedule."""
        return self._expert_curve(update, self.expert_anneal_start, self.expert_anneal_end)

    def target_progress_at(self, update):
        """Progress in [0.0, 1.0] along target_frac's anneal schedule (falls back to expert_anneal_*)."""
        t0 = self.expert_anneal_start if self.target_anneal_start < 0 else self.target_anneal_start
        t1 = self.expert_anneal_end if self.target_anneal_end < 0 else self.target_anneal_end
        return self._expert_curve(update, t0, t1)

    def deck_beta_at(self, update):
        """Effective win-kept deck shaping beta at `update` along expert_anneal_*."""
        if self.deck_target == "none" or self.reward_deck_beta <= 0:
            return 0.0
        end = self.reward_deck_beta if self.reward_deck_beta_end < 0 else self.reward_deck_beta_end
        return float(self.reward_deck_beta + self.expert_progress_at(update) * (end - self.reward_deck_beta))

    def win_other_scale_at(self, update):
        """Effective 0/1 win multiplier for non-matching wins at `update` along expert_anneal_*."""
        if self.win_hand_target == "none":
            return 1.0
        end = self.win_other_scale if self.win_other_scale_end < 0 else self.win_other_scale_end
        return float(self.win_other_scale + self.expert_progress_at(update) * (end - self.win_other_scale))

    def expert_schedule_at(self, update):
        """The 7-tuple passed to `env.set_expert_schedule` at `update`.
        Anneals game shares (`ban_jokers_frac`, `target_frac`) cleanly while keeping per-game tilt sharp."""
        p_ban = self.expert_progress_at(update)
        p_tgt = self.target_progress_at(update)
        ban_end = self.ban_jokers_frac if self.ban_jokers_frac_end < 0 else self.ban_jokers_frac_end
        tgt_end = self.target_frac if self.target_frac_end < 0 else self.target_frac_end
        return (
            float(self.ban_jokers_frac + p_ban * (ban_end - self.ban_jokers_frac)),
            float(self.target_frac + p_tgt * (tgt_end - self.target_frac)),
            float(self.ban_jokers_keep_prob),
            float(self.ban_jokers_perishable_prob),
            float(self.boost_jokers_mult),
            float(self.boost_jokers_perishable_prob),
            float(self.other_jokers_perishable_mult),
        )

    def _check_grouped(self, bad):
        extras = {"mc_frac": self.mc_frac > 0, "dom_weight": self.dom_weight > 0, "bc_weight": self.bc_weight > 0}
        if not self.grouped:
            if any(extras.values()):
                bad(f"{', '.join(k for k, on in extras.items() if on)} need grouped=1")
            return
        if self.group_size < 2:
            bad("group_size: >= 2 (a leave-one-out baseline needs another copy)")
        if self.adv_mode not in ("rloo", "gae", "mix") or not 0 <= self.adv_mix <= 1:
            bad("adv_mode: rloo, gae or mix; adv_mix in [0, 1]")
        if self.value_target not in ("gae", "mc"):
            bad("value_target: gae or mc")
        if self.start_human_frac < 0 or self.start_own_frac < 0 or self.start_human_frac + self.start_own_frac > 1:
            bad("start_human_frac, start_own_frac: >= 0 with a sum <= 1 (the rest start fresh)")
        if self.start_human_frac > 0 and not Path(self.start_pool).exists():
            bad(f"start_pool {self.start_pool} does not exist")
        if self.bc_weight > 0 and not (Path(self.start_pool) / "recordings").exists():
            bad(f"bc_weight > 0: {Path(self.start_pool) / 'recordings'} does not exist")
        try:
            antes = parse_antes(self.start_antes)
        except ValueError:
            antes = []
        if not antes or not all(1 <= a <= 8 for a in antes):
            bad("start_antes: a range a-b or a comma list of antes 1..8")
        if self.own_buffer < 1 or not 0 <= self.own_keep_prob <= 1:
            bad("own_buffer >= 1; own_keep_prob in [0, 1]")
        if not 0 <= self.mc_frac <= 1 or self.mc_conts < 1 or self.mc_horizon < 0 \
                or self.mc_group_weight < 0 or self.mc_cont_weight < 0:
            bad("mc_frac in [0, 1]; mc_conts >= 1; mc_horizon >= 0; mc_group_weight, mc_cont_weight >= 0")
        if self.dom_weight < 0 or self.dom_states < 1 or self.dom_scaling_steps < 1:
            bad("dom_weight >= 0; dom_states >= 1; dom_scaling_steps >= 1")
        unknown = set(self.dom_rel_weights) - {"money", "scaling", "level_top", "level_other"}
        if unknown or any(not w >= 0 for w in self.dom_rel_weights.values()):
            bad("dom_rel_weights: {money, scaling, level_top, level_other: weight >= 0}")
        try:
            ks = [float(k) for k in self.dom_money.split(",")]
        except ValueError:
            ks = []
        if not ks or not all(k > 0 for k in ks):
            bad("dom_money: a comma list of dollar amounts > 0")
        if self.bc_weight < 0 or self.bc_decay_updates < 1 or self.bc_batch < 1:
            bad("bc_weight >= 0; bc_decay_updates >= 1; bc_batch >= 1")
        if self.fresh_lane < 1:
            bad("fresh_lane: >= 1 (the fresh games give the run's win / ante columns)")
        if self.double_buffer:
            bad("grouped=1 does not use double_buffer")
        if self.group_size > self.num_envs:
            bad("group_size: at most num_envs")

    def start_frac_at(self, update):
        """The share of games that start from a pool state at update `update` (the anneal, if on)."""
        if self.start_frac_end < 0:
            return self.start_frac
        t = min(1.0, update / self.start_frac_anneal_updates)
        return self.start_frac + (self.start_frac_end - self.start_frac) * t

    def tgt_start_frac_at(self, update):
        """The share of target games that start from tgt_start_pool at update `update`."""
        end = self.tgt_start_frac_end if self.tgt_start_frac_end >= 0 else self.start_frac_end
        if end < 0 or self.start_frac_anneal_updates <= 0:
            return self.tgt_start_frac
        t = min(1.0, update / self.start_frac_anneal_updates)
        return self.tgt_start_frac + (end - self.tgt_start_frac) * t


def parse_antes(spec):
    """The antes of a start_antes spec ("1-8", "2,3,5"), sorted. Raises ValueError for a malformed one."""
    out = set()
    for part in spec.split(","):
        lo_s, sep, hi_s = part.strip().partition("-")
        lo = int(lo_s)
        hi = int(hi_s) if sep else lo
        if hi < lo:
            raise ValueError(f"empty ante range {part!r}")
        out.update(range(lo, hi + 1))
    return sorted(out)


def combo_weight_table(cw):
    """[((deck, stake), weight)] of every combo with a positive weight, from a combo_weights dict (see Config).
    Raises SystemExit naming the problem."""
    from .env import DECKS

    def bad(msg):
        raise SystemExit(f"config: combo_weights: {msg}")
    if not isinstance(cw, dict):
        bad(f"a mapping of deck -> 8 weights, got {type(cw).__name__}")
    rows = {}
    for k, row in cw.items():
        if k not in (*DECKS, "default"):
            bad(f"unknown deck {k!r} (decks: {', '.join(DECKS)}, or default)")
        if not isinstance(row, (list, tuple)) or len(row) != 8:
            bad(f"{k}: a list of 8 weights (stakes 1..8)")
        if not all(isinstance(w, (int, float)) and not isinstance(w, bool) and w >= 0 and w < float("inf")
                   for w in row):
            bad(f"{k}: weights must be finite numbers >= 0, got {list(row)}")
        rows[k] = [float(w) for w in row]
    default = rows.get("default", [0.0] * 8)
    out = [((d, s + 1), w) for d in DECKS for s, w in enumerate(rows.get(d, default)) if w > 0]
    if not out:
        bad("no combo has a positive weight")
    return out


def _value(text, current):
    try:
        v = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        v = text
    if isinstance(current, bool) and isinstance(v, str) and v.lower() in ("true", "false"):
        v = v.lower() == "true"
    elif isinstance(current, bool) and isinstance(v, int):
        v = bool(v)
    elif isinstance(current, float) and isinstance(v, int):
        v = float(v)
    if v is None and isinstance(current, str):
        v = ""
    elif isinstance(current, str) and not isinstance(v, str):
        v = text  # e.g. stakes=1,2,3 (a tuple to literal_eval)
    if type(v) is not type(current):
        raise SystemExit(f"config: {text!r} is a {type(v).__name__}, expected {type(current).__name__}")
    return v


# Keys of the native trainer's config (and of older launch scripts) that mean the same here.
_ALIASES = {
    "model.d_model": "d_model",
    "model.n_layers": "layers",
    "model.n_heads": "heads",
    "ppo.total_steps": "total_steps",
    "ppo.num_envs": "num_envs",
    "ppo.num_steps": "num_steps",
    "ppo.minibatch_size": "minibatch_size",
}
_EMBED_192 = "data/text_embeddings_192_v2.pt"
_EMBED_256 = "data/text_embeddings_256_v2.pt"
_EMBED_384 = "data/text_embeddings_384_v2.pt"


def _preset_run95(cfg):
    """The run95 / 0098 recipe: d384 x 8, its text embeddings, face-down cards hidden."""
    cfg.d_model, cfg.layers, cfg.heads = 384, 8, 12
    cfg.embed_from = _EMBED_384
    cfg.microbatch_size = 4096
    cfg.obs_hide_face_down = True
    cfg.keep_ckpt_every = 500
    cfg.total_steps = 1_310_720_000


PRESETS = {"run95": _preset_run95, "0095": _preset_run95, "0098": _preset_run95}


def parse(argv=None):
    """Config from YAML files and key=value overrides (argv, default sys.argv[1:]), plus the older flags."""
    cfg = Config()
    names = {f.name for f in fields(Config)}

    def set_(k, raw):
        k = _ALIASES.get(k, k)
        if k in ("grad_accum", "ppo.grad_accum"):
            cfg.microbatch_size = max(1, cfg.minibatch_size // max(1, int(raw)))
            return
        if k not in names:
            raise SystemExit(f"config: unknown key {k!r}")
        setattr(cfg, k, _value(raw, getattr(cfg, k)))

    args = list(sys.argv[1:] if argv is None else argv)
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("--name", "-n") and i + 1 < len(args):
            cfg.name = args[i + 1]
            i += 2
        elif a == "--preset" and i + 1 < len(args):
            if args[i + 1] not in PRESETS:
                raise SystemExit(f"config: unknown preset {args[i + 1]!r} (presets: {', '.join(PRESETS)})")
            PRESETS[args[i + 1]](cfg)
            i += 2
        elif a == "--resume":
            # (a path after it is the native trainer's; this trainer resumes from <out_dir>/<name>/ckpt.pt)
            cfg.resume = True
            i += 2 if i + 1 < len(args) and "=" not in args[i + 1] and not args[i + 1].startswith("-") else 1
        elif a == "--set" and i + 1 < len(args):
            i += 1
            while i < len(args) and not args[i].startswith("-"):
                if "=" in args[i]:
                    k, v = args[i].split("=", 1)
                    set_(k.lstrip("-").replace("-", "_"), v)
                i += 1
        elif "=" in a:
            k, v = a.split("=", 1)
            set_(k.lstrip("-").replace("-", "_"), v)
            i += 1
        elif a.endswith((".yaml", ".yml")):
            import yaml
            for k, v in (yaml.safe_load(Path(a).read_text()) or {}).items():
                set_(k, repr(v) if not isinstance(v, str) else v)
            i += 1
        else:
            raise SystemExit(f"config: expected key=value or a .yaml file, got {a!r}")
    if cfg.embed_from == _EMBED_256 and cfg.d_model in (192, 384):
        cfg.embed_from = {192: _EMBED_192, 384: _EMBED_384}[cfg.d_model]
    return cfg.check()


def as_dict(cfg):
    return dataclasses.asdict(cfg)
