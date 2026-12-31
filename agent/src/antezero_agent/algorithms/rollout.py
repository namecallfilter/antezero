"""The rollout buffer: num_steps steps of num_envs envs, and GAE over it.

Also provides PackedRolloutBuffer (config pack_episodes=True): accumulates per-env in-progress episodes on CPU,
computes exact full-episode GAE when each episode finishes, and packs whole episodes into each update's Batch
within [target * (1 - slack), target * (1 + slack)] without ever dropping or truncating an episode.
"""
from collections import deque
from typing import NamedTuple

import numpy as np
import torch


class Batch(NamedTuple):
    """A rollout flattened to N rows, with its advantages and returns."""
    x: torch.Tensor           # observation + selection features
    mask: torch.Tensor        # legal actions
    actions: torch.Tensor
    logp: torch.Tensor        # the rollout policy's log-probability of the action (with its card picks)
    adv: torch.Tensor         # GAE advantages
    ret: torch.Tensor         # value targets: adv + value
    picks: torch.Tensor       # the cards picked (-1: none)
    specs: torch.Tensor       # the action's card-pick spec
    pick_masks: torch.Tensor  # the legal cards at each pick (packed)


class RolloutBuffer:
    """T rollout steps of E parallel envs."""

    def __init__(self, T, E, obs_dim, n_actions, dev, buf_dev):
        self.T, self.E, self.dev = T, E, dev
        self.x = torch.zeros(T, E, obs_dim, device=buf_dev, pin_memory=buf_dev.type == "cpu" and dev.type == "cuda")
        self.m = torch.zeros(T, E, n_actions, dtype=torch.bool, device=dev)
        self.a = torch.zeros(T, E, dtype=torch.long, device=dev)
        self.lp = torch.zeros(T, E, device=dev)
        self.v = torch.zeros(T, E, device=dev)
        self.r = torch.zeros(T, E, device=dev)
        self.d = torch.zeros(T, E, device=dev)
        self.pk = torch.full((T, E, 5), -1, dtype=torch.long, device=dev)
        self.sp = torch.zeros(T, E, 4, dtype=torch.long, device=dev)
        self.pm = torch.zeros(T, E, 5, dtype=torch.int32, device=dev)
        self.cut = None   # (T, E): 1 where a step ends a boss-gauntlet trial fight (store_cut; None: no such step yet)

    def store_step(self, t, x, mask, a, lp, v, pk, sp, pm, sl=slice(None)):
        self.x[t, sl], self.m[t, sl], self.a[t, sl], self.lp[t, sl], self.v[t, sl] = x, mask, a, lp, v
        self.pk[t, sl], self.sp[t, sl], self.pm[t, sl] = pk, sp, pm

    def store_outcome(self, t, r, done, sl=slice(None)):
        self.r[t, sl] = torch.from_numpy(r).to(self.dev, non_blocking=True)
        self.d[t, sl] = torch.from_numpy(done.astype("float32")).to(self.dev, non_blocking=True)

    def store_cut(self, t, cut):
        """Marks the steps of row t whose `cut` (E,) is set: they end a boss-gauntlet trial fight (step info
        fight_end), after which the next fight starts from the same game. GAE bootstraps such a step from the next
        state's value as any non-terminal step, but its lambda trace stops there (lambda = 0 across the boundary), so
        no reward of a later fight reaches an earlier fight's advantages."""
        if self.cut is None:
            if not cut.any():
                return
            self.cut = torch.zeros(self.T, self.E, device=self.dev)
        self.cut[t] = torch.from_numpy(cut.astype("float32")).to(self.dev, non_blocking=True)

    def commit_step(self, done):
        """No-op for fixed-horizon RolloutBuffer (used by PackedRolloutBuffer to finalize finished episodes)."""
        pass

    def trace(self, t, nd):
        """The factor (E,) or (E, 1) that carries step t + 1's lambda-return into step t: not done, and (store_cut) not
        a fight's end."""
        if self.cut is None:
            return nd
        keep = 1 - self.cut[t]
        return nd * (keep if nd.dim() == 1 else keep[:, None])

    def gae(self, last_v, gamma, lam):
        """The flattened buffer with its advantages and returns (a Batch of T * E rows)."""
        T, E = self.T, self.E
        adv = torch.zeros_like(self.r)
        g = torch.zeros(E, device=self.dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else self.v[t + 1]
            nd = 1 - self.d[t]
            delta = self.r[t] + gamma * nv * nd - self.v[t]
            g = delta + gamma * lam * self.trace(t, nd) * g
            adv[t] = g
        ret = adv + self.v
        self.cut = None
        flat = lambda b: b.reshape(T * E, *b.shape[2:])   # noqa: E731
        return Batch(flat(self.x), flat(self.m), flat(self.a), flat(self.lp), adv.reshape(-1), ret.reshape(-1),
                     flat(self.pk), flat(self.sp), flat(self.pm))


def _cat_chunks(chunks, length):
    """Concatenate fixed-size numpy chunks up to `length` rows into one contiguous array."""
    if len(chunks) == 1:
        return np.ascontiguousarray(chunks[0][:length])
    out = np.empty((length, *chunks[0].shape[1:]), dtype=chunks[0].dtype)
    off = 0
    for ch in chunks:
        take = min(ch.shape[0], length - off)
        out[off:off + take] = ch[:take]
        off += take
    return out


class _EnvAccum:
    """Per-env chunked CPU accumulator for an in-progress episode."""
    __slots__ = ("length", "x", "m", "a", "lp", "v", "r", "pk", "sp", "pm", "cut")

    def __init__(self):
        self.reset()

    def reset(self):
        self.length = 0
        self.x, self.m, self.a, self.lp, self.v = [], [], [], [], []
        self.r, self.pk, self.sp, self.pm = [], [], [], []
        self.cut = None


class PackedRolloutBuffer:
    """Complete-episode packed rollout buffer (config pack_episodes=True).

    In-progress episodes live on CPU in small per-env chunks (no GPU memory for in-progress games, and no single long
    game pins other envs' memory). Whenever env `i` finishes (`done[i]` is True), exact full-episode GAE is computed
    (terminal, last_v = 0, respecting `cut` if present) and pushed to `ready` deque. `pack()` pops whole episodes to
    fill `[lo, hi]` around `target = T * E`, keeping leftovers for the next update so zero episodes are ever dropped.
    """
    CHUNK = 32

    def __init__(self, T, E, obs_dim, n_actions, dev, buf_dev, gamma=1.0, gae_lambda=0.95, slack=0.10):
        self.T, self.E, self.obs_dim, self.n_actions = T, E, obs_dim, n_actions
        self.dev, self.buf_dev = dev, buf_dev
        self.gamma, self.gae_lambda = float(gamma), float(gae_lambda)
        self.target = T * E
        self.lo = max(1, int(self.target * (1.0 - slack)))
        self.hi = max(self.lo, int(self.target * (1.0 + slack)))
        self.envs = [_EnvAccum() for _ in range(E)]
        self.ready = deque()
        self.ready_rows = 0
        self._cur_slot = [0] * E

    def _alloc_chunk(self, acc):
        C = self.CHUNK
        acc.x.append(np.empty((C, self.obs_dim), dtype=np.float32))
        acc.m.append(np.empty((C, self.n_actions), dtype=np.bool_))
        acc.a.append(np.empty(C, dtype=np.int64))
        acc.lp.append(np.empty(C, dtype=np.float32))
        acc.v.append(np.empty(C, dtype=np.float32))
        acc.r.append(np.empty(C, dtype=np.float32))
        acc.pk.append(np.empty((C, 5), dtype=np.int64))
        acc.sp.append(np.empty((C, 4), dtype=np.int64))
        acc.pm.append(np.empty((C, 5), dtype=np.int32))
        if acc.cut is not None:
            acc.cut.append(np.zeros(C, dtype=np.float32))

    def store_step(self, t, x, mask, a, lp, v, pk, sp, pm, sl=slice(None)):
        x_np = x.detach().cpu().numpy()
        m_np = mask.detach().cpu().numpy()
        a_np = a.detach().cpu().numpy()
        lp_np = lp.detach().cpu().numpy()
        v_np = v.detach().cpu().numpy()
        pk_np = pk.detach().cpu().numpy()
        sp_np = sp.detach().cpu().numpy()
        pm_np = pm.detach().cpu().numpy()
        C = self.CHUNK
        for i, acc in enumerate(self.envs):
            slot = acc.length % C
            if slot == 0:
                self._alloc_chunk(acc)
            acc.x[-1][slot] = x_np[i]
            acc.m[-1][slot] = m_np[i]
            acc.a[-1][slot] = a_np[i]
            acc.lp[-1][slot] = lp_np[i]
            acc.v[-1][slot] = v_np[i]
            acc.pk[-1][slot] = pk_np[i]
            acc.sp[-1][slot] = sp_np[i]
            acc.pm[-1][slot] = pm_np[i]
            self._cur_slot[i] = slot
            acc.length += 1

    def store_outcome(self, t, r, done, sl=slice(None)):
        for i, acc in enumerate(self.envs):
            acc.r[-1][self._cur_slot[i]] = r[i]

    def store_cut(self, t, cut):
        if not np.any(cut):
            return
        C = self.CHUNK
        for i in np.flatnonzero(cut):
            acc = self.envs[int(i)]
            if acc.cut is None:
                acc.cut = [np.zeros(C, dtype=np.float32) for _ in range(len(acc.r))]
            acc.cut[-1][self._cur_slot[int(i)]] = 1.0

    def _finalize_env(self, i):
        acc = self.envs[i]
        L = acc.length
        if L == 0:
            return
        v = _cat_chunks(acc.v, L)
        r = _cat_chunks(acc.r, L)
        cut = _cat_chunks(acc.cut, L) if acc.cut is not None else None
        adv = np.empty(L, dtype=np.float32)
        gamma, lam = self.gamma, self.gae_lambda
        g = 0.0
        for s in range(L - 1, -1, -1):
            if s == L - 1:
                g = float(r[s]) - float(v[s])
            else:
                delta = float(r[s]) + gamma * float(v[s + 1]) - float(v[s])
                keep = 1.0 - float(cut[s]) if cut is not None else 1.0
                g = delta + gamma * lam * keep * g
            adv[s] = g
        ret = adv + v
        ep = (
            L,
            _cat_chunks(acc.x, L),
            _cat_chunks(acc.m, L),
            _cat_chunks(acc.a, L),
            _cat_chunks(acc.lp, L),
            adv,
            ret,
            _cat_chunks(acc.pk, L),
            _cat_chunks(acc.sp, L),
            _cat_chunks(acc.pm, L),
        )
        self.ready.append(ep)
        self.ready_rows += L
        acc.reset()

    def commit_step(self, done):
        for i in np.flatnonzero(done):
            self._finalize_env(int(i))

    def _pop_episodes(self):
        picked = []
        packed = 0
        while self.ready:
            nxt_len = self.ready[0][0]
            if packed == 0 or packed < self.lo or packed + nxt_len <= self.hi:
                ep = self.ready.popleft()
                picked.append(ep)
                packed += ep[0]
                self.ready_rows -= ep[0]
            else:
                break
        if not picked:
            raise RuntimeError("PackedRolloutBuffer.pack(): no complete episodes ready")
        return picked, packed

    def pack(self):
        """Pop whole episodes within [lo, hi] and assemble a Batch (x on buf_dev, small tensors on dev)."""
        picked, n = self._pop_episodes()
        x = torch.empty((n, self.obs_dim), dtype=torch.float32)
        m = torch.empty((n, self.n_actions), dtype=torch.bool)
        a = torch.empty(n, dtype=torch.long)
        lp = torch.empty(n, dtype=torch.float32)
        adv = torch.empty(n, dtype=torch.float32)
        ret = torch.empty(n, dtype=torch.float32)
        pk = torch.empty((n, 5), dtype=torch.long)
        sp = torch.empty((n, 4), dtype=torch.long)
        pm = torch.empty((n, 5), dtype=torch.int32)
        off = 0
        for idx in range(len(picked)):
            L, ex, em, ea, elp, eadv, eret, epk, esp, epm = picked[idx]
            picked[idx] = None   # release episode memory as we copy
            sl = slice(off, off + L)
            x[sl] = torch.from_numpy(ex)
            m[sl] = torch.from_numpy(em)
            a[sl] = torch.from_numpy(ea)
            lp[sl] = torch.from_numpy(elp)
            adv[sl] = torch.from_numpy(eadv)
            ret[sl] = torch.from_numpy(eret)
            pk[sl] = torch.from_numpy(epk)
            sp[sl] = torch.from_numpy(esp)
            pm[sl] = torch.from_numpy(epm)
            off += L
        if self.buf_dev.type != "cpu":
            x = x.to(self.buf_dev, non_blocking=True)
        dev = self.dev
        return Batch(x, m.to(dev, non_blocking=True), a.to(dev, non_blocking=True), lp.to(dev, non_blocking=True),
                     adv.to(dev, non_blocking=True), ret.to(dev, non_blocking=True), pk.to(dev, non_blocking=True),
                     sp.to(dev, non_blocking=True), pm.to(dev, non_blocking=True))
