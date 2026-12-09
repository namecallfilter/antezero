"""The anneal (config `anneal`): PPO while the training distribution moves from a source (the run's ordinary
settings) to a target (the tgt_* keys, paying the 0/1 win), alpha = Config.alpha_at(update) going 0 -> 1.

Value heads (models/policy.py value_aux): head 0 `v` the source reward (value_bins over [value_min, value_max]),
head 1 `v_aux.0` the 0/1 win (win_bins over [win_min, win_max]). The env pays the source reward on every step; the
0/1 win reward is the env's `won_now` flag. Both heads train on every game:
- source head: rewards r, done = the env's terminal / truncation. A game the trainer stops early (at the win or past
  K endless antes, curriculum.AnnealPlan.stop) is a truncation for it: the step's reward gets + gamma * V_src(the
  state after the step), and the recursion is cut there (never a zero terminal).
- 0/1 head: reward 1 on the winning step, which is terminal for it; the steps after the win (Endless Mode) have no
  0/1 target and are masked out of its loss and of its advantage.
Value loss: per head, the HL-Gauss cross-entropy's mean over its valid rows (weights valid / the batch's valid share),
times value_head_weights[head] (default 1), summed over heads, times vf_coef. Logged per head (vl_src / vl_win, the
unweighted means) with its explained variance (ev_src / ev_win).

Advantage (anneal_adv): each head's GAE advantages are normalised per minibatch over its valid rows as PPO does
(mean 0, std 1). blend: A = (1 - alpha) norm(A_src) + alpha norm(A_win), the weights renormalised over the heads a
row has (a post-win row takes norm(A_src) at full weight; at alpha = 1 it gets 0). per_game: a row takes the
normalised advantage of the head its game pays (AnnealPlan.win_cur).
"""
from typing import NamedTuple

import numpy as np
import torch

from .ppo import PPO
from .rollout import RolloutBuffer

SRC, WIN = 0, 1
HEAD_NAMES = ("src", "win")


class AnnealBatch(NamedTuple):
    """A Batch (rollout.py) with per-head advantages / returns (N, heads), which rows each head trains on (valid),
    the value-loss weights (vw: valid / the valid share) and each row's reward head (rid, per_game)."""
    x: torch.Tensor
    mask: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    adv: torch.Tensor
    ret: torch.Tensor
    picks: torch.Tensor
    specs: torch.Tensor
    pick_masks: torch.Tensor
    valid: torch.Tensor
    vw: torch.Tensor
    rid: torch.Tensor


class AnnealBuffer(RolloutBuffer):
    """The rollout buffer with both heads' values (T, E, 2), the 0/1 reward / done / valid mask, each step's reward
    head, and the source head's truncation bootstraps (states after an early stop)."""

    def __init__(self, T, E, obs_dim, n_actions, dev, buf_dev):
        super().__init__(T, E, obs_dim, n_actions, dev, buf_dev)
        self.v = torch.zeros(T, E, 2, device=dev)
        self.r01 = torch.zeros(T, E, device=dev)
        self.d01 = torch.zeros(T, E, device=dev)
        self.m01 = torch.zeros(T, E, device=dev)
        self.rid = torch.zeros(T, E, dtype=torch.long, device=dev)
        self.boot = []   # (t, env ids (k,), observation rows (k, obs_dim)) of the steps the trainer stopped a game at

    def store_anneal(self, t, won_now, done01, valid01, rid):
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.dev, non_blocking=True)  # noqa: E731
        self.r01[t], self.d01[t], self.m01[t] = f(won_now), f(done01), f(valid01)
        self.rid[t] = torch.from_numpy(np.asarray(rid, dtype=np.int64)).to(self.dev, non_blocking=True)

    def store_boot(self, t, ids, x):
        self.boot.append((t, torch.as_tensor(ids, dtype=torch.long, device=self.dev), x))

    def gae_heads(self, last_v, boot_v, gammas, lam):
        """The flattened buffer with both heads' advantages and returns. last_v (E, 2): the values after the last
        step; boot_v: the source values of the boot states (in self.boot order, concatenated); gammas: (src, win)."""
        T, E = self.T, self.E
        r_src = self.r.clone()
        k = 0
        for t, ids, _ in self.boot:
            r_src[t, ids] += gammas[SRC] * boot_v[k:k + len(ids)]
            k += len(ids)
        r = torch.stack([r_src, self.r01], -1)
        d = torch.stack([self.d, self.d01], -1)
        g_ = torch.tensor(gammas, device=self.dev)
        adv = torch.zeros_like(self.v)
        g = torch.zeros(E, 2, device=self.dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else self.v[t + 1]
            nd = 1 - d[t]
            delta = r[t] + g_ * nv * nd - self.v[t]
            g = delta + g_ * lam * nd * g
            adv[t] = g
        ret = adv + self.v
        valid = torch.stack([torch.ones_like(self.m01), self.m01], -1).reshape(T * E, 2)
        share = valid.mean(0)
        vw = torch.where(share > 0, valid / share.clamp(min=1e-12), torch.zeros_like(valid))
        flat = lambda b: b.reshape(T * E, *b.shape[2:])   # noqa: E731
        return AnnealBatch(flat(self.x), flat(self.m), flat(self.a), flat(self.lp), adv.reshape(T * E, 2),
                           ret.reshape(T * E, 2), flat(self.pk), flat(self.sp), flat(self.pm), valid > 0, vw,
                           self.rid.reshape(-1))


def masked_norm(a, valid):
    """Each column of a (n, H) normalised to mean 0, std 1 (unbiased, as PPO.norm_adv) over its valid rows; 0 on
    the others."""
    v = valid.float()
    n = v.sum(0)
    mean = (a * v).sum(0) / n.clamp(min=1)
    var = (((a - mean) ** 2) * v).sum(0) / (n - 1).clamp(min=1)
    return torch.where(valid, (a - mean) / (var.sqrt() + 1e-8), torch.zeros_like(a))


def combine_adv(adv, valid, alpha, mode, rid=None):
    """The policy's advantages (n,) of rows with per-head advantages adv (n, 2) (see the module docstring)."""
    z = masked_norm(adv, valid)
    if mode == "per_game":
        pick = torch.where(valid.gather(1, rid[:, None]).squeeze(1), rid, torch.zeros_like(rid))
        return z.gather(1, pick[:, None]).squeeze(1)
    w = torch.tensor([1.0 - alpha, alpha], device=adv.device) * valid.float()
    den = w.sum(1)
    return torch.where(den > 0, (w * z).sum(1) / den.clamp(min=1e-12), torch.zeros_like(den))


class AnnealPPO(PPO):
    """PPO with the anneal's two value heads and advantage mix (module docstring)."""

    def __init__(self, cfg, net, dev, opt=None):
        super().__init__(cfg, net, dev, opt)
        self.alpha = cfg.alpha_at(0)
        hw = cfg.value_head_weights
        self.head_w = torch.tensor([float(hw.get(n, 1.0)) for n in HEAD_NAMES], device=dev)
        self._track = False
        self._vl_heads = None
        self._fit = {}

    def setup(self, obs_dim, n_actions, amp):
        super().setup(obs_dim, n_actions, amp)
        c = self.cfg
        self.buffer = AnnealBuffer(c.num_steps, c.num_envs, obs_dim, n_actions, self.dev, self.buf_dev)

    def begin_update(self, state):
        self.alpha = self.cfg.alpha_at(state.update)
        return super().begin_update(state)

    def _values(self, x):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            _, out = self.model(x)
        return self.model.value(out).float()

    def batch(self, last_x):
        c, buf = self.cfg, self.buffer
        last_v = self._values(last_x)
        boot_v = torch.zeros(0, device=self.dev)
        if buf.boot:
            # (in chunks of the rollout's own row count, padded with last_x's rows: one compiled shape)
            xs = torch.cat([x.to(self.dev) for _, _, x in buf.boot])
            out, E = [], last_x.shape[0]
            for i in range(0, len(xs), E):
                part = xs[i:i + E]
                pad = torch.cat([part, last_x[len(part):]]) if len(part) < E else part
                out.append(self._values(pad)[:len(part), SRC])
            boot_v = torch.cat(out)
        b = buf.gae_heads(last_v, boot_v, (c.gamma, c.tgt_gamma), c.gae_lambda)
        self._boot_rows = len(boot_v)
        buf.boot = []
        return b, None

    def mb_adv(self, b, jb):
        return combine_adv(b.adv[jb], b.valid[jb], self.alpha, self.cfg.anneal_adv, b.rid[jb])

    def value_term(self, vout, b, j, nb):
        lh = self.model.value_loss(vout, b.ret[j]) * b.vw[j]
        if self._track:
            self._vl_heads += lh.detach().sum(0) / nb
        return (lh * self.head_w).sum() / nb

    def _minibatch(self, jb, a_mb, b, ent_coef, vf_coef):
        self._track = True
        try:
            return super()._minibatch(jb, a_mb, b, ent_coef, vf_coef)
        finally:
            self._track = False

    def value_fit(self, b, rows):
        c = self.cfg
        ev = []
        for h in (SRC, WIN):
            m = b.valid[:, h]
            ret, adv = b.ret[m, h], b.adv[m, h]
            rv = float(ret.var()) if len(ret) > 1 else 0.0
            ev.append(1 - float(adv.var()) / rv if rv > 0 else float("nan"))
        r0, r1 = b.ret[:, SRC], b.ret[b.valid[:, WIN], WIN]
        self._fit = {"ev_src": ev[0], "ev_win": ev[1],
                     "ret_out_of_range_win": float(((r1 < c.win_min) | (r1 > c.win_max)).float().mean())
                     if len(r1) else float("nan"),
                     "win_valid_share": float(b.valid[:, WIN].float().mean()),
                     "ret_win": float(r1.mean()) if len(r1) else float("nan")}
        return ev[0], float(((r0 < c.value_min) | (r0 > c.value_max)).float().mean())

    def optimize(self, last_x, ent_coef, split=False, share=False):
        self._vl_heads = torch.zeros(2, device=self.dev)
        m = super().optimize(last_x, ent_coef, split=split, share=share)
        n = self.buffer.T * self.buffer.E
        steps = self.cfg.epochs * -(-n // self.cfg.minibatch_size)
        vl = (self._vl_heads / steps).tolist()
        return {**m, **self._fit, "vl_src": vl[SRC], "vl_win": vl[WIN], "alpha": self.alpha,
                "boot_rows": self._boot_rows}


class AnnealSteps:
    """The collector's part of the anneal, after each env step: the 0/1 reward and its done / valid mask, each row's
    reward head, and the games the trainer stops (a stop's state is kept for the source head's bootstrap, then the
    env starts its next game)."""

    def __init__(self, env, anneal):
        self.env, self.ann = env, anneal
        self.won_before = np.zeros(env.n, bool)   # the env's game is past its win
        self.stopped = 0

    def after_step(self, t, buffer, o, term, trunc, info):
        """Returns the step's `term` with the stopped games ended (and marks them won in info)."""
        won_now = info["won_now"].astype(bool)
        done = term | trunc
        stop = self.ann.stop_cur
        forced = (stop > 0) & (info["ante"] > stop) & ~done
        if forced.any():
            ids = np.flatnonzero(forced)
            env = self.env
            x = torch.from_numpy(np.concatenate([env.obs_buffer[ids], o["selection"][ids]], 1).astype(np.float32))
            buffer.store_boot(t, ids, x)
            env.reset_some(ids, env.reset_seeds[ids])
            term = term | forced
            info["won"][ids] = True   # (stopped past the win: a won run)
            done = term | trunc
            self.stopped += len(ids)
        # (a step is past the win if its game won before, or it is not the winning step and its ante is past 8: a
        # start-pool point already in Endless Mode)
        pre_win = ~self.won_before & (won_now | (info["ante"] <= 8))
        buffer.store_anneal(t, won_now, done | won_now, pre_win, self.ann.win_cur)
        self.won_before = (self.won_before | won_now) & ~done
        return term
