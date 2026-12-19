"""Grouped one-ante PPO (config grouped=1): PPO's clipped update on groups of one-ante segments.

A group is group_size copies of one start state on one RNG (a human-pool state, one of the agent's own recent boss
cash-out states, or a fresh ante-1 run). Each copy plays until its ante ends:

- cash-out: the boss is beaten and cashed out. The env cashes out by itself (there is no cash-out decision), so the
  segment's end state is the first decision after it, the shop's first state, before any shop action. Its return is
  the in-segment reward plus V(end state), with V taken from the current network at the update;
- death: the in-segment reward, no bootstrap;
- win (the ante-8 boss): terminal, the in-segment reward (with the win's) and no bootstrap.

Advantage of every step of copy i: G_i minus the mean return of the group's other copies (RLOO, adv_mode=rloo), no
division by the group's std; or GAE within the segment (gae), or a mix. Value targets: the lambda-return within the
segment (value_target=gae) or the reward to go + V(end) (mc), plus the Monte Carlo targets (config mc_*), the
dominance hinge (algorithms/dominance.py) and the imitation loss (algorithms/imitation.py) as extra terms of each
minibatch's loss. Policy losses are summed over steps / the minibatch size, as in PPO.

Groups enter an update whole: the collector steps every env until the finished groups hold num_envs * num_steps rows;
unfinished segments carry over to the next update (their log-probs are those they were sampled with).

The `fresh_lane` envs play whole fresh games beside the groups with the same network (not trained on); they feed the
usual trackers, so log.csv's win / ante columns mean what they mean in a normal run (its fresh games).
"""
import dataclasses
import math
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
import torch

from .. import speed as SP
from ..config import parse_antes
from ..env import BalatroVecEnv, StartPool, challenge_kwargs, env_kwargs, is_challenge, is_vanilla, target_kwargs
from ..models.value_feats import SC_ANTE
from .ppo import PPO
from .rollout import Batch

SEG, CONT = 1, 2
END_KINDS = ("cashout", "death", "win", "trunc")
GROUP_SEED0 = 700_000_000   # group / continuation seeds: seed * 1e9 + this + a counter (the lane's games count up
                            # from seed * 1e9, the greedy evaluation's from 9e8)


# ---- the advantage arithmetic ------------------------------------------------------------------------------------
def rloo_advantages(returns):
    """Each return minus the mean of the others (the leave-one-out baseline)."""
    g = np.asarray(returns, dtype=np.float64)
    return g - (g.sum() - g) / (len(g) - 1)


def segment_gae(r, v, v_end, lam, gamma=1.0):
    """(advantages, lambda-returns) of one segment: rewards r, the rollout's values v, the value after its last step
    v_end (0 for a death or a win)."""
    adv = np.zeros(len(r))
    g = 0.0
    for t in range(len(r) - 1, -1, -1):
        nv = v_end if t == len(r) - 1 else v[t + 1]
        g = r[t] + gamma * nv - v[t] + gamma * lam * g
        adv[t] = g
    return adv, adv + np.asarray(v, dtype=np.float64)


def reward_to_go(r, v_end):
    """The reward still to come at each step of a segment, plus the value after it."""
    return np.cumsum(np.asarray(r, dtype=np.float64)[::-1])[::-1] + v_end


# ---- records -----------------------------------------------------------------------------------------------------
@dataclass(eq=False)
class Start:
    """Where a group starts: a pool point (pool None: a fresh run of deck / stake)."""
    source: str                  # human | own | fresh
    ante: int
    pool: object = None
    sid: int = -1
    deck: str = ""
    stake: int = 0


@dataclass(eq=False)
class Group:
    gid: int
    start: Start
    n: int
    seed: int
    cont_seeds: list
    segs: list = field(default_factory=list)


@dataclass(eq=False)
class Segment:
    group: Group
    rows: list = field(default_factory=list)
    end: str = ""
    end_row: int = -1


@dataclass(eq=False)
class ContTarget:
    """The continuations of one cash-out end state (its store row end_row)."""
    end_row: int
    pending: int
    returns: list = field(default_factory=list)
    boot_rows: list = field(default_factory=list)


@dataclass(eq=False)
class Cont:
    target: ContTarget
    seed: int
    point: tuple
    ret: float = 0.0
    antes: int = 0


# ---- the segment store -------------------------------------------------------------------------------------------
def default_store_rows(cfg):
    """The store's default capacity: an update's batch, the unfinished segments (up to 128 steps an env) and the
    finished copies waiting for the rest of their group (another batch's worth)."""
    batch = cfg.num_envs * cfg.num_steps
    return 2 * batch + 128 * cfg.num_envs


class SegmentStore:
    """Rows of rollout steps (and segment end states), allocated one by one and freed when their group is trained
    on. `x` lives on buf_dev, the rest on dev."""

    def __init__(self, cap, obs_dim, n_actions, dev, buf_dev):
        self.cap, self.dev = cap, dev
        pin = buf_dev.type == "cpu" and dev.type == "cuda"
        self.x = torch.zeros(cap, obs_dim, device=buf_dev, pin_memory=pin)
        self.m = torch.zeros(cap, n_actions, dtype=torch.bool, device=dev)
        self.a = torch.zeros(cap, dtype=torch.long, device=dev)
        self.lp = torch.zeros(cap, device=dev)
        self.v = torch.zeros(cap, device=dev)
        self.pk = torch.full((cap, 5), -1, dtype=torch.long, device=dev)
        self.sp = torch.zeros(cap, 4, dtype=torch.long, device=dev)
        self.pm = torch.zeros(cap, 5, dtype=torch.int32, device=dev)
        self.r = np.zeros(cap, dtype=np.float32)
        self.vh = np.zeros(cap, dtype=np.float32)   # the rollout values, on the host (GAE)
        self.free_rows = np.arange(cap - 1, -1, -1, dtype=np.int64)
        self.top = cap
        self.peak = 0
        self.refs = Counter()   # end rows: how many groups / continuation targets still need them

    @property
    def used(self):
        return self.cap - self.top

    def alloc(self, k):
        if k > self.top:
            raise RuntimeError(f"segment store full ({self.cap} rows): raise group_store_rows (or lower group_size)")
        self.top -= k
        rows = self.free_rows[self.top:self.top + k].copy()
        self.peak = max(self.peak, self.used)
        return rows

    def free(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        self.free_rows[self.top:self.top + len(rows)] = rows
        self.top += len(rows)

    def put(self, rows, x, mask, a, lp, v, pk, sp, pm):
        ri = torch.from_numpy(rows).to(self.dev)
        self.x[ri.to(self.x.device)] = x.to(self.x.device, non_blocking=True)
        self.m[ri], self.a[ri], self.lp[ri], self.v[ri] = mask, a, lp, v.float()
        self.pk[ri], self.sp[ri], self.pm[ri] = pk, sp, pm
        self.vh[rows] = v.float().cpu().numpy()

    def put_state(self, row, x_row):
        """An end state (its observation only; it is never acted on in the update)."""
        self.x[row] = torch.from_numpy(x_row).to(self.x.device)

    def hold(self, row):
        self.refs[row] += 1

    def drop(self, row):
        self.refs[row] -= 1
        if self.refs[row] == 0:
            del self.refs[row]
            self.free([row])


# ---- start states ------------------------------------------------------------------------------------------------
class StartSampler:
    """Group starts: human-pool points, own boss cash-out states, fresh runs (config start_*), pool and own starts
    spread uniformly over the antes of start_antes."""

    def __init__(self, cfg, rng, combos, verbose=True):
        self.cfg, self.rng, self.combos = cfg, rng, combos
        self.antes = parse_antes(cfg.start_antes)
        self.human = {a: [] for a in self.antes}
        self.human_pool = None
        if cfg.start_human_frac > 0:
            from ..curriculum.start_points import load_pool
            self.human_pool, pts = load_pool(cfg.start_pool, cfg.start_filter, cfg.start_ante_min,
                                             cfg.start_ante_max, verbose)
            for p in pts:
                if p["tags"]["ante"] in self.human:
                    self.human[p["tags"]["ante"]].append(p["sid"])
        self.own = {a: deque(maxlen=cfg.own_buffer) for a in self.antes}
        self.pool_cap = 4 * cfg.own_buffer * len(self.antes)
        self.pool = StartPool()

    def snapshot(self, env, i):
        """Env i's game as a start point (pool, id). The pool is append-only and replaced when full, so a point stays
        valid while anything holds it."""
        if len(self.pool) >= self.pool_cap:
            self.pool = StartPool()
        return self.pool, int(env._core.snapshot(int(i), self.pool._p))

    def keep_own(self, ante, point):
        if ante in self.own:
            self.own[ante].append(point)

    def _pick_ante(self, buckets):
        antes = [a for a in self.antes if buckets[a]]
        return antes[int(self.rng.integers(len(antes)))] if antes else None

    def sample(self):
        c, r = self.cfg, self.rng.random()
        if r < c.start_human_frac + c.start_own_frac:
            own = r >= c.start_human_frac
            for src in (("own", "human") if own else ("human",)):
                buckets = self.own if src == "own" else self.human
                a = self._pick_ante(buckets)
                if a is not None:
                    b = buckets[a]
                    k = int(self.rng.integers(len(b)))
                    pool, sid = b[k] if src == "own" else (self.human_pool, b[k])
                    return Start(src, a, pool, sid)
        deck, stake = self.combos._sample()
        return Start("fresh", 1, deck=deck, stake=stake)


# ---- the fresh-game lane -----------------------------------------------------------------------------------------
class Lane:
    """fresh_lane envs playing whole fresh runs (start_frac 0), with the curriculum / trackers / records of a normal
    run: what log.csv's game columns and the checkpoint's combos / completion come from."""

    def __init__(self, cfg):
        self.cfg = dataclasses.replace(cfg, num_envs=cfg.fresh_lane, start_frac=0.0, start_frac_end=-1.0)
        from ..env import make_vec_env
        self.env = make_vec_env(self.cfg)
        self.plan = self.tally = self.records = None
        self.prev_round = np.zeros(self.env.n, np.int32)
        self.prev_ante = np.zeros(self.env.n, np.int32)

    def attach(self, plan, tally):
        self.plan, self.tally = plan, tally

    def reset(self):
        from ..logging.games import GameRecords
        self.o, self.info = self.env.reset()
        self.plan.after_reset()
        self.records = GameRecords(self.env, self.cfg.max_steps)

    def step(self, a_np, pk_np, roll, state, step_now):
        env, tr, plan, records = self.env, self.tally, self.plan, self.records
        records.step(a_np, pk_np)
        fresh = plan.fresh()
        tr.before_step(self.o, a_np, fresh)
        o, r, term, trunc, info = env.step(a_np, pk_np)
        done = term | trunc
        ok = ~info["illegal"]
        tr.after_step(r, info, ok, fresh)
        roll["illegal"] += int((~ok).sum())
        roll["post_win"] += int((self.prev_ante > 8).sum())
        roll["timeouts"] += int(trunc.sum())
        roll["dead_ends"] += int(info["dead_end"].sum())
        roll["softlocks_avoided"] += int(info["softlocks_avoided"].sum())
        roll["reorders_unneeded"] += int(info["reorder_unneeded"].sum())
        roll["blinds"] += int(np.maximum(0, info["round"] - self.prev_round).sum())
        self.prev_round, self.prev_ante = np.where(done, 0, info["round"]), np.where(done, 0, info["ante"])
        for i in np.flatnonzero(done):
            won, combo = bool(info["won"][i]), plan.combos.cur[i]
            start_ante = plan.game_over(i, won, info["ante"][i], challenge=is_challenge(info, i),
                                        vanilla=is_vanilla(info, i))
            tr.game_over(i, won, info, combo, start_ante, records, state.update, steps=step_now)
            records.game_over(i, env.reset_seeds[i])
        roll["games"] += int(done.sum())
        self.o, self.info = o, info


# ---- the collector -----------------------------------------------------------------------------------------------
class GroupedCollector:
    """Steps the group envs (num_envs) and the lane together, one forward for both, until the finished groups fill
    an update. The algorithm (GroupedPPO) takes them with take_ready()."""

    def __init__(self, cfg, net, dev, lane, run_dir, store):
        self.cfg, self.net, self.dev, self.lane, self.run, self.store = cfg, net, dev, lane, run_dir, store
        self.amp = dev.type == "cuda" and cfg.bf16
        self.env = BalatroVecEnv(cfg.num_envs, threads=cfg.env_threads, deck=cfg.deck, stake=cfg.stake,
                                 seed_start=cfg.seed * 1_000_000_000 + GROUP_SEED0 // 2,
                                 joker_activation_stats=False, **env_kwargs(dataclasses.asdict(cfg)),
                                 **target_kwargs({**dataclasses.asdict(cfg), "target_frac": 0.0}),
                                 **challenge_kwargs(dataclasses.asdict(cfg)))
        E = self.env.n
        self.rng = np.random.default_rng([cfg.seed, 7])
        self.starts = StartSampler(cfg, self.rng, lane.plan.combos)
        self.kind = np.zeros(E, np.int8)
        self.task = [None] * E
        self.prev_ante = np.zeros(E, np.int64)
        self.cont_ret = np.zeros(E, np.float64)
        self.queue = deque()
        self.next_gid = 0
        self.next_seed = cfg.seed * 1_000_000_000 + GROUP_SEED0
        self.ready, self.ready_rows, self.cont_ready = [], 0, []
        self.dom_pool, self.dom_sids = None, []
        self.stats = Counter()
        self.starts_log = Counter()
        self._zeros = np.zeros(E, np.uint64)
        L = lane.env.n
        N = E + L
        pin = dev.type == "cuda"
        obs_size, sel_size = self.env._obs.shape[1], self.env._sel.shape[1]
        self._obs_pin = torch.zeros((N, obs_size), dtype=torch.float32, pin_memory=pin)
        self._sel_pin = torch.zeros((N, sel_size), dtype=torch.float32, pin_memory=pin)
        self._mask_pin = torch.zeros((N, self.env._masks.shape[1]), dtype=torch.uint8, pin_memory=pin)
        self._spec_pin = torch.zeros((N, *self.env._specs.shape[1:]), dtype=torch.int32, pin_memory=pin)
        self._hctx_pin = torch.zeros((N, *self.env._hctx.shape[1:]), dtype=torch.int32, pin_memory=pin)
        self._hctx_np = self._hctx_pin.numpy()
        for env_i, sl in ((self.env, slice(0, E)), (lane.env, slice(E, N))):
            env_i._obs = self._obs_pin[sl].numpy()
            env_i._sel = self._sel_pin[sl].numpy()
            env_i._masks = self._mask_pin[sl].numpy()
            env_i._specs = self._spec_pin[sl].numpy()
            env_i._hctx = self._hctx_pin[sl].numpy()
        self._x_gpu = torch.empty((N, obs_size + sel_size), dtype=torch.float32, device=dev)

    # (the training loop's interface: reset / collect / last_x, as Collector)
    @property
    def last_x(self):
        return self._x_gpu

    def reset(self, state):
        self.lane.reset()
        self.env.reset(np.zeros(self.env.n, np.uint64))
        self._assign(np.arange(self.env.n))
        return self._inputs()

    def _inputs(self):
        """The policy's inputs of the group envs then the lane's (x, mask, specs, hand context, its host copy)."""
        dev, obs_size = self.dev, self.env.obs_size
        nb = dev.type == "cuda"
        x = self._x_gpu
        x[:, :obs_size].copy_(self._obs_pin, non_blocking=nb)
        x[:, obs_size:].copy_(self._sel_pin, non_blocking=nb)
        mask = self._mask_pin.to(dev, non_blocking=nb).bool()
        spec = self._spec_pin.to(dev, non_blocking=nb).long()
        hctx_t = self._hctx_pin.to(dev, non_blocking=nb)
        if not bool(torch.isfinite(x.sum())):
            raise RuntimeError("non-finite observation features in the grouped rollout")
        return x, mask, spec, hctx_t, self._hctx_np

    # ---- tasks ----
    def _seed(self):
        self.next_seed += 1
        return self.next_seed

    def _new_group(self):
        c = self.cfg
        st = self.starts.sample()
        mc = c.mc_frac > 0 and self.rng.random() < c.mc_frac
        g = Group(self.next_gid, st, c.group_size, self._seed(), [self._seed() for _ in range(c.mc_conts)] if mc else [])
        self.next_gid += 1
        self.starts_log[(st.source, st.ante)] += 1
        self.queue.extend(("seg", g) for _ in range(g.n))

    def _assign(self, envs):
        """Give each env of `envs` its next task and start it (one reset_some for all)."""
        env, ids, seeds = self.env, [], []
        for j in envs:
            if not self.queue:
                self._new_group()
            kind, t = self.queue.popleft()
            if kind == "seg":
                g = t
                seg = Segment(g)
                g.segs.append(seg)
                st = g.start
                if st.pool is None:
                    env.set_start(j, None)
                    env.set_deck(j, st.deck, st.stake)
                else:
                    env.set_start(j, st.pool, st.sid, self.cfg.group_reseed)
                self.kind[j], self.task[j] = SEG, seg
                seed = g.seed
            else:
                env.set_start(j, t.point[0], t.point[1], True)
                self.kind[j], self.task[j] = CONT, t
                self.cont_ret[j] = 0.0
                seed = t.seed
            ids.append(j)
            seeds.append(seed)
        env._core.reset_some(np.asarray(ids, np.int64), np.asarray(seeds, np.uint64), env._obs, env._sel,
                             env._masks, env._specs, env._hctx)
        self.prev_ante[ids] = env._obs[ids, SC_ANTE].astype(np.int64)

    # ---- ends ----
    def _end_state(self, j):
        """Store env j's current state (a cash-out end) as a row; returns the row."""
        row = int(self.store.alloc(1)[0])
        self.store.put_state(row, np.concatenate([self.env._obs[j], self.env._sel[j]]))
        return row

    def _finish_seg(self, j, end, ante):
        c, seg, store = self.cfg, self.task[j], self.store
        g = seg.group
        seg.end = end
        self.stats[f"end_{end}"] += 1
        if end == "cashout":
            seg.end_row = self._end_state(j)
            store.hold(seg.end_row)
            keep_own = self.rng.random() < c.own_keep_prob
            if g.cont_seeds or keep_own:
                point = self.starts.snapshot(self.env, j)
                if keep_own:
                    self.starts.keep_own(ante, point)
                if g.cont_seeds:
                    ct = ContTarget(seg.end_row, len(g.cont_seeds))
                    store.hold(seg.end_row)
                    self.queue.extend(("cont", Cont(ct, s, point)) for s in g.cont_seeds)
        if sum(1 for s in g.segs if s.end) == g.n:
            self.ready.append(g)
            self.ready_rows += sum(len(s.rows) for s in g.segs)

    def _finish_cont(self, j, boot_row):
        t = self.task[j]
        ct = t.target
        ct.returns.append(float(self.cont_ret[j]))
        ct.boot_rows.append(boot_row)
        ct.pending -= 1
        if ct.pending == 0:
            self.cont_ready.append(ct)

    def take_ready(self):
        """The finished groups and continuation targets since the last call."""
        out = self.ready, self.cont_ready
        self.ready, self.ready_rows, self.cont_ready = [], 0, []
        return out

    def take_dom(self):
        """The dominance base states snapshot during the rollout: (pool, ids)."""
        out = self.dom_pool, self.dom_sids
        self.dom_pool, self.dom_sids = None, []
        return out

    def take_stats(self):
        out = dict(self.stats), dict(self.starts_log)
        self.stats.clear()
        self.starts_log.clear()
        return out

    # ---- the rollout ----
    def collect(self, buffer, state):
        c, store, env = self.cfg, self.store, self.env
        model = self.net.model
        model.eval()
        roll = {"illegal": 0, "dead_ends": 0, "softlocks_avoided": 0, "games": 0, "blinds": 0, "post_win": 0,
                "timeouts": 0, "reorders_unneeded": 0}
        target = c.num_envs * c.num_steps
        E = env.n
        dom_per_step = math.ceil(c.dom_states / c.num_steps) if c.dom_weight > 0 else 0
        t = 0
        while self.ready_rows < target:
            x, mask, spec, hctx_t, hctx_np = self._inputs()
            if dom_per_step and len(self.dom_sids) < c.dom_states:
                self._dom_snapshot(dom_per_step)
            a, lp, v, pk, sp, pm = model.act(x, mask, spec, hctx_t, hctx_np, amp=self.amp, pick_fn=self.net.pick_roll)
            seg_envs = np.flatnonzero(self.kind == SEG)
            rows = store.alloc(len(seg_envs))
            si = torch.from_numpy(seg_envs).to(self.dev)
            store.put(rows, x[si], mask[si], a[si], lp[si], v[si], pk[si], sp[si], pm[si])
            for j, row in zip(seg_envs.tolist(), rows.tolist()):
                self.task[j].rows.append(row)
            apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
            a_np, pk_np = apk[:, 0].astype(np.int32), np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            t += 1
            self.lane.step(a_np[E:], pk_np[E:], roll, state, state.steps + t * (E + self.lane.env.n))
            _, r, term, trunc, info = env.step(a_np[:E], pk_np[:E], reset_seeds=self._zeros)
            store.r[rows] = r[seg_envs]
            conts = self.kind == CONT
            self.cont_ret[conts] += r[conts]
            self.stats["steps_seg"] += len(seg_envs)
            self.stats["steps_cont"] += int(conts.sum())
            self.stats["steps_lane"] += self.lane.env.n
            self.stats["illegal_seg"] += int(info["illegal"].sum())
            done = term | trunc
            ante = info["ante"].astype(np.int64)
            cash = ~done & (ante > self.prev_ante)
            self.prev_ante = np.where(done, self.prev_ante, ante)
            ended = []
            for j in np.flatnonzero(done | cash).tolist():
                if self.kind[j] == SEG:
                    end = "cashout" if cash[j] else ("win" if info["won"][j] else ("trunc" if trunc[j] else "death"))
                    self._finish_seg(j, end, int(ante[j]))
                    ended.append(j)
                elif self.kind[j] == CONT:
                    if done[j]:
                        self._finish_cont(j, -1)
                        ended.append(j)
                    else:
                        self.task[j].antes += 1
                        if c.mc_horizon and self.task[j].antes >= c.mc_horizon:
                            row = self._end_state(j)
                            self._finish_cont(j, row)
                            ended.append(j)
            if ended:
                self._assign(ended)
        roll["steps"] = int(sum(len(s.rows) for g in self.ready for s in g.segs))
        return roll

    def _dom_snapshot(self, k):
        if self.dom_pool is None:
            self.dom_pool = StartPool()
        seg = np.flatnonzero(self.kind == SEG)
        for j in self.rng.choice(seg, size=min(k, len(seg)), replace=False).tolist():
            self.dom_sids.append(int(self.env._core.snapshot(j, self.dom_pool._p)))


# ---- the algorithm -----------------------------------------------------------------------------------------------
class GroupedPPO(PPO):
    """PPO on the collector's finished groups (see the module docstring). The training loop calls attach(collector)
    once both exist."""

    def __init__(self, cfg, net, dev, opt=None):
        super().__init__(cfg, net, dev, opt)
        self.collector = self.dom = self.bc = None
        self._prep = None
        self._mb_k = 0
        self._mbs_per_epoch = 1
        self._n_mb = 1
        self._extra_m = Counter()
        self.first_update = None

    def setup(self, obs_dim, n_actions, amp):
        c = self.cfg
        self.amp = amp
        self.buf_dev = torch.device(c.buf_device) if c.buf_device else self.dev
        self.pgather = SP.PinnedGather(self.dev) if c.pinned_gather and c.buf_device == "cpu" else None
        cap = c.group_store_rows or default_store_rows(c)
        self.buffer = SegmentStore(cap, obs_dim, n_actions, self.dev, self.buf_dev)

    def attach(self, collector, dom=None, bc=None):
        self.collector, self.dom, self.bc = collector, dom, bc

    # (PPO's hooks)
    def batch(self, last_x):
        return self._prep["batch"], self._prep["rows"]

    def norm_adv(self, a_mb):
        """adv_norm: PPO's normalisation (a minibatch of one row, which the update's variable size can leave, gets
        advantage 0); else as they are."""
        if not self.cfg.adv_norm:
            return a_mb
        return super().norm_adv(a_mb) if len(a_mb) > 1 else torch.zeros_like(a_mb)

    def explained_variance(self, b, rows, ret_var):
        resid = b.ret[rows] - self.buffer.v[rows]
        return 1 - float(resid.var()) / ret_var if ret_var > 0 else float("nan")

    def rebind_x(self, b):
        return b._replace(x=self.buffer.x)

    def out_of_memory(self, cs):
        c = self.cfg
        c.microbatch_size = max(1, cs // 2)
        print(f"out of GPU memory at microbatch {cs}: continuing with microbatch {c.microbatch_size}", flush=True)

    def _minibatch(self, jb, a_mb, b, ent_coef, vf_coef):
        acc = super()._minibatch(jb, a_mb, b, ent_coef, vf_coef)
        self._extras_backward(self._mb_k, len(jb), vf_coef)
        self._mb_k += 1
        return acc

    # ---- the update ----
    def update(self, last_x, state):
        if self.first_update is None:
            self.first_update = state.update - 1
        groups, conts = self.collector.take_ready()
        m_prep = self._prepare(groups, conts, state)
        self._mb_k = 0
        m = super().update(last_x, state)
        self._release(groups, conts)
        self._prep = None
        seg_stats, starts = self.collector.take_stats()
        m_roll = self._rollout_metrics(seg_stats, starts)
        return {**m, **m_prep, **m_roll, "store_peak": self.buffer.peak / self.buffer.cap}

    @torch.no_grad()
    def values(self, x):
        """V of observation rows x (any device), in chunks."""
        model, out = self.model, []
        cs = self.cfg.microbatch_size or 2048
        for i in range(0, len(x), cs):
            with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                _, vo = model(x[i:i + cs].to(self.dev))
            out.append(model.value(vo).float())
        return torch.cat(out) if out else torch.zeros(0, device=self.dev)

    def _prepare(self, groups, conts, state):
        c, st = self.cfg, self.buffer
        self.model.eval()
        end_rows = sorted({s.end_row for g in groups for s in g.segs if s.end_row >= 0}
                          | {r for ct in conts for r in ct.boot_rows if r >= 0}
                          | {ct.end_row for ct in conts})
        er = torch.as_tensor(end_rows, dtype=torch.long)
        v_end = dict(zip(end_rows, self.values(st.x[er.to(st.x.device)]).cpu().tolist())) if end_rows else {}
        all_rows, adv_l, ret_l = [], [], []
        aux_rows, aux_tgt, aux_w = [], [], []
        spreads, g_means, adv_r, adv_g, mc_err = [], [], [], [], []
        for g in groups:
            G, segs = [], []
            for s in g.segs:
                rows = np.asarray(s.rows, dtype=np.int64)
                r = st.r[rows].astype(np.float64)
                ve = v_end[s.end_row] if s.end == "cashout" else 0.0
                G.append(r.sum() + ve)
                segs.append((rows, r, ve))
            A = rloo_advantages(G)
            spreads.append(np.std(G))
            g_means.append(np.mean(G))
            for (rows, r, ve), a_i in zip(segs, A):
                if not len(rows):
                    continue
                ga, lr = segment_gae(r, st.vh[rows], ve, c.gae_lambda, c.gamma)
                adv = {"rloo": np.full(len(rows), a_i), "gae": ga,
                       "mix": c.adv_mix * a_i + (1 - c.adv_mix) * ga}[c.adv_mode]
                ret = lr if c.value_target == "gae" else reward_to_go(r, ve)
                all_rows.append(rows)
                adv_l.append(adv)
                ret_l.append(ret)
                adv_r.append(np.full(len(rows), a_i))
                adv_g.append(ga)
            first = next((s.rows[0] for s in g.segs if s.rows), None)
            if c.mc_group_weight > 0 and first is not None:
                aux_rows.append(first)
                aux_tgt.append(float(np.mean(G)))
                aux_w.append(c.mc_group_weight)
                mc_err.append(st.vh[first] - np.mean(G))
        cont_err, cont_var, cont_se, cont_tgt = [], [], [], []
        for ct in conts:
            R = np.array([ret + (v_end[b] if b >= 0 else 0.0) for ret, b in zip(ct.returns, ct.boot_rows)])
            if c.mc_cont_weight > 0:
                aux_rows.append(ct.end_row)
                aux_tgt.append(float(R.mean()))
                aux_w.append(c.mc_cont_weight)
            cont_tgt.append(float(R.mean()))
            cont_err.append(v_end[ct.end_row] - R.mean())
            cont_var.append(R.var(ddof=1) if len(R) > 1 else 0.0)
            cont_se.append(math.sqrt(cont_var[-1] / len(R)))
        rows = np.concatenate(all_rows) if all_rows else np.zeros(0, np.int64)
        adv_full = torch.zeros(st.cap, device=self.dev)
        ret_full = torch.zeros(st.cap, device=self.dev)
        ri = torch.from_numpy(rows).to(self.dev)
        if len(rows):
            adv_full[ri] = torch.from_numpy(np.concatenate(adv_l)).float().to(self.dev)
            ret_full[ri] = torch.from_numpy(np.concatenate(ret_l)).float().to(self.dev)
        b = Batch(st.x, st.m, st.a, st.lp, adv_full, ret_full, st.pk, st.sp, st.pm)
        ax = st.x[torch.as_tensor(aux_rows, dtype=torch.long).to(st.x.device)].to(self.dev) if aux_rows else None
        prep = {"batch": b, "rows": ri,
                "aux": (ax, torch.tensor(aux_tgt, device=self.dev), torch.tensor(aux_w, device=self.dev))
                if aux_rows else None}
        nan = float("nan")
        m = {"grp/groups": len(groups), "grp/rows": len(rows),
             "grp/ret_mean": float(np.mean(g_means)) if g_means else nan,
             "grp/ret_spread": float(np.mean(spreads)) if spreads else nan,
             "grp/zero_spread": float(np.mean(np.asarray(spreads) < 1e-6)) if spreads else nan,
             "mc/group_v_err": float(np.mean(mc_err)) if mc_err else nan,
             "mc/group_v_abs_err": float(np.mean(np.abs(mc_err))) if mc_err else nan,
             "mc/cont_targets": len(conts),
             "mc/cont_v_err": float(np.mean(cont_err)) if cont_err else nan,
             "mc/cont_v_abs_err": float(np.mean(np.abs(cont_err))) if cont_err else nan,
             "mc/cont_var": float(np.mean(cont_var)) if cont_var else nan,
             "mc/cont_se": float(np.mean(cont_se)) if cont_se else nan}
        if adv_r:
            ar, ag = np.concatenate(adv_r), np.concatenate(adv_g)
            m.update({"adv/rloo_mean": float(ar.mean()), "adv/rloo_std": float(ar.std()),
                      "adv/rloo_abs": float(np.abs(ar).mean()), "adv/gae_std": float(ag.std()),
                      "adv/rloo_gae_corr": float(np.corrcoef(ar, ag)[0, 1]) if ar.std() > 0 and ag.std() > 0 else nan})
        if cont_tgt:   # signal / noise of the continuation targets: their spread across end states vs their SE
            m["mc/cont_target_std"] = float(np.std(cont_tgt))
        prep["dom"] = None
        if self.dom is not None:
            pool, sids = self.collector.take_dom()
            prep["dom"], m_dom = self.dom.build(pool, sids, self)
            m.update(m_dom)
        prep["bc"] = None
        if self.bc is not None and not self.freeze_policy:
            coef = self.cfg.bc_weight * max(0.0, 1 - (state.update - 1 - self.first_update) / self.cfg.bc_decay_updates)
            if coef > 0:
                prep["bc"] = (coef, self.bc.sample(self.cfg.bc_batch, self.model))
            m["bc/coef"] = coef
        self._prep = prep
        self._mbs_per_epoch = max(1, math.ceil(len(rows) / c.minibatch_size))
        self._n_mb = c.epochs * self._mbs_per_epoch
        self._extra_m = Counter()
        return m

    def _chunk(self, k, n):
        """The slice of n extra items that minibatch k of the update takes."""
        per = n / self._n_mb
        return slice(int(round(k * per)), int(round((k + 1) * per)))

    @staticmethod
    def _epoch_chunk(ep, n, n_epochs):
        """The slice of n extra items that epoch ep of the update takes."""
        per = n / n_epochs
        return slice(int(round(ep * per)), int(round((ep + 1) * per)))

    def _extras_backward(self, k, nb, vf_coef):
        """The minibatch's share of the extra losses (MC value targets, dominance hinge, imitation), backward.
        aux and dom run once per epoch (on the epoch's first minibatch) in large chunks up to microbatch_size,
        with dom concatenating base and twin into one batched forward, preserving each epoch's total gradient."""
        p, model, c = self._prep, self.model, self.cfg
        mbs_ep = getattr(self, "_mbs_per_epoch", 1)
        n_epochs = max(1, self._n_mb // mbs_ep)
        if k % mbs_ep == 0:
            ep = (k // mbs_ep) % n_epochs
            if p["aux"] is not None:
                ax, at, aw = p["aux"]
                sl = self._epoch_chunk(ep, len(at), n_epochs)
                n_aux = sl.stop - sl.start
                if n_aux > 0:
                    ax_s, at_s, aw_s = ax[sl], at[sl], aw[sl]
                    cs = c.microbatch_size or n_aux
                    for i in range(0, n_aux, cs):
                        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                            _, vo = model(ax_s[i:i + cs])
                        loss = vf_coef * (aw_s[i:i + cs] * model.value_loss(vo.float(), at_s[i:i + cs])).sum() / nb
                        loss.backward()
                        self._extra_m["aux_loss"] += float(loss.detach())
            if p["dom"] is not None:
                xb, xt, rel_w = p["dom"]
                sl = self._epoch_chunk(ep, len(rel_w), n_epochs)
                n_dom = sl.stop - sl.start
                if n_dom > 0:
                    xb_s, xt_s, rw_s = xb[sl], xt[sl], rel_w[sl]
                    cs = max(1, (c.microbatch_size or (2 * n_dom)) // 2)
                    scale = mbs_ep * c.dom_weight / n_dom
                    for i in range(0, n_dom, cs):
                        xb_c, xt_c, rw_c = xb_s[i:i + cs], xt_s[i:i + cs], rw_s[i:i + cs]
                        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                            _, vo = model(torch.cat([xb_c, xt_c], 0))
                        vb, vt = vo[:len(xb_c)], vo[len(xb_c):]
                        gap = model.value(vb) - model.value(vt) + c.dom_margin
                        loss = scale * (rw_c * torch.relu(gap)).sum()
                        loss.backward()
                        self._extra_m["dom_loss"] += float(loss.detach())
        if p["bc"] is not None and not self.freeze_policy:
            coef, data = p["bc"]
            sl = self._chunk(k % self._n_mb, len(data["a"]))
            if sl.stop > sl.start:
                from .imitation import bc_logp
                lp = bc_logp(model, {kk: vv[sl] for kk, vv in data.items()}, self.amp)
                loss = -coef * lp.mean()
                loss.backward()
                self._extra_m["bc_nll"] += float(-lp.detach().mean())
                self._extra_m["bc_n"] += 1

    def _release(self, groups, conts):
        st = self.buffer
        for g in groups:
            for s in g.segs:
                st.free(s.rows)
                if s.end_row >= 0:
                    st.drop(s.end_row)
        for ct in conts:
            st.drop(ct.end_row)
            boots = [r for r in ct.boot_rows if r >= 0]
            if boots:
                st.free(boots)

    def _rollout_metrics(self, seg_stats, starts):
        m = {f"extra/{k}": v for k, v in self._extra_m.items() if k != "bc_n"}
        if self._extra_m.get("bc_n"):
            m["extra/bc_nll"] = self._extra_m["bc_nll"] / self._extra_m["bc_n"]
        ends = sum(seg_stats.get(f"end_{k}", 0) for k in END_KINDS)
        for k in END_KINDS:
            m[f"seg/{k}"] = seg_stats.get(f"end_{k}", 0) / max(1, ends)
        total = sum(seg_stats.get(k, 0) for k in ("steps_seg", "steps_cont", "steps_lane"))
        for k in ("steps_seg", "steps_cont", "steps_lane"):
            m[f"seg/{k}_share"] = seg_stats.get(k, 0) / max(1, total)
        m["seg/env_steps"] = total
        m["seg/illegal"] = seg_stats.get("illegal_seg", 0)
        n = sum(starts.values())
        for src in ("human", "own", "fresh"):
            m[f"start/{src}"] = sum(v for (s, _), v in starts.items() if s == src) / max(1, n)
        for a in range(1, 9):
            m[f"start/ante{a}"] = sum(v for (_, aa), v in starts.items() if aa == a) / max(1, n)
        return m
