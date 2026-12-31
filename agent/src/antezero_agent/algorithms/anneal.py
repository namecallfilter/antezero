"""The anneal (config `anneal`): PPO while the training distribution moves from a source (the run's ordinary
settings) to a target (the tgt_* keys, paying the 0/1 win), alpha = Config.alpha_at(update) going 0 -> 1.

Value heads (models/policy.py value_aux): head 0 `v` the source reward (value_bins over [value_min, value_max]),
head 1 `v_aux.0` the 0/1 win (win_bins over [win_min, win_max]). The env pays the source reward on every step; the
0/1 win reward is the env's `win01` (1 on the `won_now` step; with boss_gauntlet each won fight's share, its weight
over the weights' total, so a game's 0/1 return stays in [0, 1]), plus the env's `deck_shaping` with
reward_deck_beta (the win-kept deck shaping is on outside the anneal, so the 0/1 return is in [-beta, 1 + beta]).
Both heads train on every game:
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
from .rollout import PackedRolloutBuffer, RolloutBuffer, _EnvAccum, _cat_chunks

SRC, WIN = 0, -1   # (the first head is the source's (its best-score part with anneal_src_split), the last the 0/1 win)


def head_names(cfg):
    """The value heads by name: src, [deckfix], win, [aux_win]."""
    names = ["src"]
    if getattr(cfg, "anneal_src_split", ""):
        names.append("deckfix")
    names.append("win")
    if getattr(cfg, "aux_win_head", False):
        names.append("aux_win")
    return tuple(names)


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

    def __init__(self, T, E, obs_dim, n_actions, dev, buf_dev, n_src=1, deckfix_w=0.0, has_aux_win=False):
        """n_src: the source heads (1, or 2 with anneal_src_split: the reward minus its deck-fixing part, and that
        part, deckfix_w x the step's deck_drop). has_aux_win: add a separate aux_win head after win."""
        super().__init__(T, E, obs_dim, n_actions, dev, buf_dev)
        self.n_src, self.deckfix_w = int(n_src), float(deckfix_w)
        self.has_aux_win = bool(has_aux_win)
        self.n_tgt = 2 if self.has_aux_win else 1
        self.v = torch.zeros(T, E, self.n_src + self.n_tgt, device=dev)
        self.rdf = torch.zeros(T, E, device=dev)
        self.r01 = torch.zeros(T, E, device=dev)
        self.raux = torch.zeros(T, E, device=dev) if self.has_aux_win else None
        self.d01 = torch.zeros(T, E, device=dev)
        self.m01 = torch.zeros(T, E, device=dev)
        self.rid = torch.zeros(T, E, dtype=torch.long, device=dev)
        self.boot = []   # (t, env ids (k,), observation rows (k, obs_dim)) of the steps the trainer stopped a game at

    def store_anneal(self, t, r01, done01, valid01, rid, rdf=None, raux=None):
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.dev, non_blocking=True)  # noqa: E731
        self.r01[t], self.d01[t], self.m01[t] = f(r01), f(done01), f(valid01)
        if rdf is not None:
            self.rdf[t] = f(rdf)
        if self.raux is not None and raux is not None:
            self.raux[t] = f(raux)
        self.rid[t] = torch.from_numpy(np.asarray(rid, dtype=np.int64)).to(self.dev, non_blocking=True)

    def store_boot(self, t, ids, x):
        self.boot.append((t, torch.as_tensor(ids, dtype=torch.long, device=self.dev), x))

    def gae_heads(self, last_v, boot_v, gammas, lam):
        """The flattened buffer with every head's advantages and returns. last_v (E, H): the values after the last
        step; boot_v (k, n_src): the source heads' values of the boot states (in self.boot order, concatenated);
        gammas: (source, win)."""
        T, E, ns, nt = self.T, self.E, self.n_src, self.n_tgt
        H = ns + nt
        srcs = [self.r - self.rdf, self.rdf] if ns == 2 else [self.r.clone()]
        if boot_v.dim() == 1:
            boot_v = boot_v[:, None]
        k = 0
        for t, ids, _ in self.boot:
            for h in range(ns):
                srcs[h][t, ids] += gammas[0] * boot_v[k:k + len(ids), h]
            k += len(ids)
        tgts = [self.r01, self.raux] if self.has_aux_win else [self.r01]
        r = torch.stack(srcs + tgts, -1)
        d = torch.stack([self.d] * ns + [self.d01] * nt, -1)
        g_ = torch.tensor([gammas[0]] * ns + [gammas[1]] * nt, device=self.dev)
        adv = torch.zeros_like(self.v)
        g = torch.zeros(E, H, device=self.dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else self.v[t + 1]
            nd = 1 - d[t]
            delta = r[t] + g_ * nv * nd - self.v[t]
            g = delta + g_ * lam * self.trace(t, nd) * g
            adv[t] = g
        ret = adv + self.v
        self.cut = None
        valid = torch.stack([torch.ones_like(self.m01)] * ns + [self.m01] * nt, -1).reshape(T * E, H)
        share = valid.mean(0)
        vw = torch.where(share > 0, valid / share.clamp(min=1e-12), torch.zeros_like(valid))
        flat = lambda b: b.reshape(T * E, *b.shape[2:])   # noqa: E731
        return AnnealBatch(flat(self.x), flat(self.m), flat(self.a), flat(self.lp), adv.reshape(T * E, H),
                           ret.reshape(T * E, H), flat(self.pk), flat(self.sp), flat(self.pm), valid > 0, vw,
                           self.rid.reshape(-1))


class _AnnealEnvAccum(_EnvAccum):
    __slots__ = ("r01", "d01", "m01", "rid", "rdf", "raux", "boot_v")

    def reset(self):
        super().reset()
        self.r01, self.d01, self.m01, self.rid = [], [], [], []
        self.rdf, self.raux = [], []
        self.boot_v = None


class PackedAnnealBuffer(PackedRolloutBuffer):
    """Complete-episode packed buffer for AnnealPPO (config pack_episodes=True, anneal=True)."""

    def __init__(self, T, E, obs_dim, n_actions, dev, buf_dev, n_src=1, deckfix_w=0.0, has_aux_win=False,
                 gammas=(1.0, 1.0), gae_lambda=0.95, slack=0.10, boot_fn=None):
        self.n_src, self.deckfix_w = int(n_src), float(deckfix_w)
        self.has_aux_win = bool(has_aux_win)
        self.n_tgt = 2 if self.has_aux_win else 1
        self.H = self.n_src + self.n_tgt
        self.gammas = (float(gammas[0]), float(gammas[1]))
        self.boot_fn = boot_fn
        self.last_boot_rows = 0
        super().__init__(T, E, obs_dim, n_actions, dev, buf_dev, gamma=gammas[0], gae_lambda=gae_lambda, slack=slack)
        self.envs = [_AnnealEnvAccum() for _ in range(E)]

    def _alloc_chunk(self, acc):
        C = self.CHUNK
        acc.x.append(np.empty((C, self.obs_dim), dtype=np.float32))
        acc.m.append(np.empty((C, self.n_actions), dtype=np.bool_))
        acc.a.append(np.empty(C, dtype=np.int64))
        acc.lp.append(np.empty(C, dtype=np.float32))
        acc.v.append(np.empty((C, self.H), dtype=np.float32))
        acc.r.append(np.empty(C, dtype=np.float32))
        acc.pk.append(np.empty((C, 5), dtype=np.int64))
        acc.sp.append(np.empty((C, 4), dtype=np.int64))
        acc.pm.append(np.empty((C, 5), dtype=np.int32))
        if acc.cut is not None:
            acc.cut.append(np.zeros(C, dtype=np.float32))
        acc.r01.append(np.empty(C, dtype=np.float32))
        acc.d01.append(np.empty(C, dtype=np.float32))
        acc.m01.append(np.empty(C, dtype=np.float32))
        acc.rid.append(np.empty(C, dtype=np.int64))
        if self.n_src == 2:
            acc.rdf.append(np.empty(C, dtype=np.float32))
        if self.has_aux_win:
            acc.raux.append(np.empty(C, dtype=np.float32))

    def store_anneal(self, t, r01, done01, valid01, rid, rdf=None, raux=None):
        r01_a = np.asarray(r01, dtype=np.float32)
        d01_a = np.asarray(done01, dtype=np.float32)
        m01_a = np.asarray(valid01, dtype=np.float32)
        rid_a = np.asarray(rid, dtype=np.int64)
        rdf_a = np.asarray(rdf, dtype=np.float32) if (self.n_src == 2 and rdf is not None) else None
        raux_a = np.asarray(raux, dtype=np.float32) if (self.has_aux_win and raux is not None) else None
        for i, acc in enumerate(self.envs):
            slot = self._cur_slot[i]
            acc.r01[-1][slot] = r01_a[i]
            acc.d01[-1][slot] = d01_a[i]
            acc.m01[-1][slot] = m01_a[i]
            acc.rid[-1][slot] = rid_a[i]
            if rdf_a is not None:
                acc.rdf[-1][slot] = rdf_a[i]
            if raux_a is not None:
                acc.raux[-1][slot] = raux_a[i]

    def store_boot(self, t, ids, x):
        if self.boot_fn is None or len(ids) == 0:
            return
        vals = self.boot_fn(x.to(self.dev))[:, :self.n_src].detach().cpu().numpy()
        for k, gi in enumerate(ids):
            self.envs[int(gi)].boot_v = vals[k]

    def _finalize_env(self, i):
        acc = self.envs[i]
        L = acc.length
        if L == 0:
            return
        ns, nt, H = self.n_src, self.n_tgt, self.H
        v = _cat_chunks(acc.v, L)
        r = _cat_chunks(acc.r, L)
        r01 = _cat_chunks(acc.r01, L)
        d01 = _cat_chunks(acc.d01, L)
        m01 = _cat_chunks(acc.m01, L)
        rid = _cat_chunks(acc.rid, L)
        cut = _cat_chunks(acc.cut, L) if acc.cut is not None else None
        if ns == 2:
            rdf = _cat_chunks(acc.rdf, L)
            srcs = [r - rdf, rdf]
        else:
            srcs = [r.copy()]
        had_boot = 1 if acc.boot_v is not None else 0
        if acc.boot_v is not None:
            for h in range(ns):
                srcs[h][L - 1] += self.gammas[0] * float(acc.boot_v[h])
        tgts = [r01, _cat_chunks(acc.raux, L)] if self.has_aux_win else [r01]
        r_all = np.stack(srcs + tgts, axis=-1)   # (L, H)
        d_src = np.zeros(L, dtype=np.float32)
        d_src[L - 1] = 1.0
        d_all = np.stack([d_src] * ns + [d01] * nt, axis=-1)   # (L, H)
        g_vec = np.array([self.gammas[0]] * ns + [self.gammas[1]] * nt, dtype=np.float32)
        lam = self.gae_lambda
        adv = np.empty((L, H), dtype=np.float32)
        g = np.zeros(H, dtype=np.float32)
        for s in range(L - 1, -1, -1):
            nv = 0.0 if s == L - 1 else v[s + 1]
            nd = 1.0 - d_all[s]
            delta = r_all[s] + g_vec * nv * nd - v[s]
            keep = nd * (1.0 - cut[s]) if cut is not None else nd
            g = delta + g_vec * lam * keep * g
            adv[s] = g
        ret = adv + v
        valid = np.stack([np.ones(L, dtype=np.float32)] * ns + [m01] * nt, axis=-1)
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
            valid,
            rid,
            had_boot,
        )
        self.ready.append(ep)
        self.ready_rows += L
        acc.reset()

    def pack(self):
        picked, n = self._pop_episodes()
        x = torch.empty((n, self.obs_dim), dtype=torch.float32)
        m = torch.empty((n, self.n_actions), dtype=torch.bool)
        a = torch.empty(n, dtype=torch.long)
        lp = torch.empty(n, dtype=torch.float32)
        adv = torch.empty((n, self.H), dtype=torch.float32)
        ret = torch.empty((n, self.H), dtype=torch.float32)
        pk = torch.empty((n, 5), dtype=torch.long)
        sp = torch.empty((n, 4), dtype=torch.long)
        pm = torch.empty((n, 5), dtype=torch.int32)
        valid = torch.empty((n, self.H), dtype=torch.float32)
        rid = torch.empty(n, dtype=torch.long)
        off = 0
        boots = 0
        for idx in range(len(picked)):
            L, ex, em, ea, elp, eadv, eret, epk, esp, epm, evalid, erid, eboot = picked[idx]
            picked[idx] = None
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
            valid[sl] = torch.from_numpy(evalid)
            rid[sl] = torch.from_numpy(erid)
            boots += eboot
            off += L
        self.last_boot_rows = boots
        if self.buf_dev.type != "cpu":
            x = x.to(self.buf_dev, non_blocking=True)
        dev = self.dev
        valid_d = valid.to(dev, non_blocking=True)
        share = valid_d.mean(0)
        vw = torch.where(share > 0, valid_d / share.clamp(min=1e-12), torch.zeros_like(valid_d))
        return AnnealBatch(x, m.to(dev, non_blocking=True), a.to(dev, non_blocking=True),
                           lp.to(dev, non_blocking=True), adv.to(dev, non_blocking=True),
                           ret.to(dev, non_blocking=True), pk.to(dev, non_blocking=True),
                           sp.to(dev, non_blocking=True), pm.to(dev, non_blocking=True),
                           valid_d > 0, vw, rid.to(dev, non_blocking=True))


def masked_norm(a, valid):
    """Each column of a (n, H) normalised to mean 0, std 1 (unbiased, as PPO.norm_adv) over its valid rows; 0 on
    the others."""
    v = valid.float()
    n = v.sum(0)
    mean = (a * v).sum(0) / n.clamp(min=1)
    var = (((a - mean) ** 2) * v).sum(0) / (n - 1).clamp(min=1)
    return torch.where(valid, (a - mean) / (var.sqrt() + 1e-8), torch.zeros_like(a))


def combine_adv(adv, valid, alpha, mode, rid=None, n_src=None, aux_win_coef=0.0):
    """The policy's advantages (n,) of rows with per-head advantages adv (n, H) (see the module docstring). With more
    than one source head, the source advantage is their raw sum (their relative scale kept), then normalised. When an
    aux_win head is present (n_src is set and H == n_src + 2), it is normalised separately and mixed with weight
    alpha * aux_win_coef alongside win (weight alpha)."""
    H = adv.shape[1]
    has_aux = n_src is not None and H == n_src + 2
    if has_aux:
        src_a = adv[:, :n_src].sum(1) if n_src > 1 else adv[:, 0]
        adv = torch.stack([src_a, adv[:, n_src], adv[:, n_src + 1]], 1)
        valid = torch.stack([valid[:, 0], valid[:, n_src], valid[:, n_src + 1]], 1)
        z = masked_norm(adv, valid)
        if mode == "per_game":
            tgt = (z[:, 1] + aux_win_coef * z[:, 2]) / (1.0 + aux_win_coef)
            return torch.where((rid == 1) & valid[:, 1], tgt, z[:, 0])
        w = torch.tensor([1.0 - alpha, alpha, alpha * aux_win_coef], device=adv.device) * valid.float()
        den = w.sum(1)
        return torch.where(den > 0, (w * z).sum(1) / den.clamp(min=1e-12), torch.zeros_like(den))
    if H > 2:
        adv = torch.stack([adv[:, :-1].sum(1), adv[:, -1]], 1)
        valid = torch.stack([valid[:, 0], valid[:, -1]], 1)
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
        self.names = head_names(cfg)
        self.head_w = torch.tensor([float(hw.get(n, 1.0)) for n in self.names], device=dev)
        self._track = False
        self._vl_heads = None
        self._fit = {}

    def setup(self, obs_dim, n_actions, amp):
        super().setup(obs_dim, n_actions, amp)
        c = self.cfg
        has_aux = bool(getattr(c, "aux_win_head", False))
        ns = len(self.names) - (2 if has_aux else 1)
        if getattr(c, "pack_episodes", False):
            self.buffer = PackedAnnealBuffer(c.num_steps, c.num_envs, obs_dim, n_actions, self.dev, self.buf_dev, ns,
                                             c.reward_deckfix if ns == 2 else 0.0, has_aux_win=has_aux,
                                             gammas=(c.gamma, c.tgt_gamma), gae_lambda=c.gae_lambda,
                                             slack=c.pack_slack, boot_fn=self._values)
        else:
            self.buffer = AnnealBuffer(c.num_steps, c.num_envs, obs_dim, n_actions, self.dev, self.buf_dev, ns,
                                       c.reward_deckfix if ns == 2 else 0.0, has_aux_win=has_aux)

    def begin_update(self, state):
        self.alpha = self.cfg.alpha_at(state.update)
        self._update = state.update
        return super().begin_update(state)

    def _values(self, x):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            _, out = self.model(x)
        return self.model.value(out).float()

    def batch(self, last_x):
        c, buf = self.cfg, self.buffer
        if getattr(c, "pack_episodes", False):
            b = buf.pack()
            self._boot_rows = buf.last_boot_rows
            return b, None
        if self.needs_value_pass():   # (a critic stream the rollout did not run: the rollout's values, all heads)
            self.value_pass()
        last_v = self._values(last_x)
        ns = buf.n_src
        boot_v = torch.zeros(0, ns, device=self.dev)
        if buf.boot:
            # (in chunks of the rollout's own row count, padded with last_x's rows: one compiled shape)
            xs = torch.cat([x.to(self.dev) for _, _, x in buf.boot])
            out, E = [], last_x.shape[0]
            for i in range(0, len(xs), E):
                part = xs[i:i + E]
                pad = torch.cat([part, last_x[len(part):]]) if len(part) < E else part
                out.append(self._values(pad)[:len(part), :ns])
            boot_v = torch.cat(out)
        b = buf.gae_heads(last_v, boot_v, (c.gamma, c.tgt_gamma), c.gae_lambda)
        self._boot_rows = len(boot_v)
        buf.boot = []
        return b, None

    def mb_adv(self, b, jb):
        c = self.cfg
        return combine_adv(b.adv[jb], b.valid[jb], self.alpha, c.anneal_adv, b.rid[jb],
                           n_src=self.buffer.n_src, aux_win_coef=float(getattr(c, "aux_win_coef", 0.0)))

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
        for h in range(len(self.names)):
            m = b.valid[:, h]
            ret, adv = b.ret[m, h], b.adv[m, h]
            rv = float(ret.var()) if len(ret) > 1 else 0.0
            ev.append(1 - float(adv.var()) / rv if rv > 0 else float("nan"))
        win_i = self.buffer.n_src
        r0, r1 = b.ret[:, SRC], b.ret[b.valid[:, win_i], win_i]
        self._fit = {**{f"ev_{n}": e for n, e in zip(self.names, ev)},
                     "ret_out_of_range_win": float(((r1 < c.win_min) | (r1 > c.win_max)).float().mean())
                     if len(r1) else float("nan"),
                     "win_valid_share": float(b.valid[:, win_i].float().mean()),
                     "ret_win": float(r1.mean()) if len(r1) else float("nan")}
        if self.buffer.has_aux_win:
            ra = b.ret[b.valid[:, win_i + 1], win_i + 1]
            self._fit["ret_aux_win"] = float(ra.mean()) if len(ra) else float("nan")
            self._fit["ret_out_of_range_aux_win"] = (
                float(((ra < c.aux_win_min) | (ra > c.aux_win_max)).float().mean()) if len(ra) else float("nan")
            )
        return ev[0], float(((r0 < c.value_min) | (r0 > c.value_max)).float().mean())

    def optimize(self, last_x, ent_coef, split=False, share=False):
        self._vl_heads = torch.zeros(len(self.names), device=self.dev)
        m = super().optimize(last_x, ent_coef, split=split, share=share)
        steps = getattr(self, "_last_opt_steps", self.cfg.epochs * -(-(self.buffer.T * self.buffer.E) // self.cfg.minibatch_size))
        vl = (self._vl_heads / max(1, steps)).tolist()
        out = {**m, **self._fit, **{f"vl_{n}": x for n, x in zip(self.names, vl)}, "alpha": self.alpha,
               "boot_rows": self._boot_rows}
        u = getattr(self, "_update", 0)
        if self.cfg.reward_deck_beta > 0 and self.cfg.deck_target != "none" and self.cfg.reward_deck_beta_end >= 0:
            out["deck_beta"] = self.cfg.deck_beta_at(u)
        if self.cfg.win_hand_target != "none" and (self.cfg.win_other_scale < 1.0 or 0 <= self.cfg.win_other_scale_end < 1.0):
            out["win_other_scale"] = self.cfg.win_other_scale_at(u)
        return out


class AnnealSteps:
    """The collector's part of the anneal, after each env step: the 0/1 reward and its done / valid mask, each row's
    reward head, and the games the trainer stops (a stop's state is kept for the source head's bootstrap, then the
    env starts its next game)."""

    def __init__(self, env, anneal, deck_shaping=False, win_hand=False, cfg=None):
        """deck_shaping: add the env's deck_shaping (reward_deck_beta) to the 0/1 reward.
        win_hand: add the env's win_hand_bonus (reward_win_hand) to the 0/1 reward.
        cfg: optional Config providing annealed deck_beta_at(update) and win_other_scale_at(update)."""
        self.env, self.ann, self.cfg = env, anneal, cfg
        self.won_before = np.zeros(env.n, bool)   # the env's game is past its win
        self.deck_shaping = deck_shaping
        self.win_hand = win_hand
        self._beta0 = float(cfg.reward_deck_beta) if (cfg is not None and deck_shaping) else 0.0
        self._beta_scale = 1.0
        self._use_w_other = bool(cfg is not None and cfg.win_hand_target != "none"
                                 and (cfg.win_other_scale < 1.0 or 0 <= cfg.win_other_scale_end < 1.0))
        self._w_other = float(cfg.win_other_scale_at(0)) if self._use_w_other else 1.0
        self.stopped = 0

    def set_update(self, update):
        if self.cfg is None:
            return
        if self._beta0 > 0:
            self._beta_scale = self.cfg.deck_beta_at(update) / self._beta0
        if self._use_w_other:
            self._w_other = self.cfg.win_other_scale_at(update)

    def after_step(self, t, buffer, o, term, trunc, info):
        """Returns the step's `term` with the stopped games ended (and marks them won in info)."""
        won_now = info["won_now"].astype(bool)
        aux_win_head = bool(self.cfg is not None and getattr(self.cfg, "aux_win_head", False))
        if aux_win_head:
            # Pure P(win) on the game's own Ante 8 boss; gauntlet + shaping go to the dedicated aux_win head.
            r01 = won_now.astype(np.float32)
            use_gauntlet = bool(getattr(self.cfg, "boss_gauntlet", False)) and "win01" in info
            raux = info["win01"].astype(np.float32) if use_gauntlet else np.zeros_like(r01)
            if self._use_w_other and self._w_other < 1.0:
                hit = info["win_hand_hit"].astype(bool) if "win_hand_hit" in info else (info["win_hand_bonus"] > 0)
                raux = np.where(hit, raux, raux * np.float32(self._w_other))
            if self.deck_shaping:
                raux = raux + info["deck_shaping"] * np.float32(self._beta_scale)
            if self.win_hand:
                raux = raux + info["win_hand_bonus"]
        else:
            # (the 0/1 reward: 1 on the winning step; with boss_gauntlet each won fight's share of it, the last fight's on
            # the winning step)
            r01 = info["win01"] if "win01" in info else won_now.astype(np.float32)
            if self._use_w_other and self._w_other < 1.0:
                hit = info["win_hand_hit"].astype(bool) if "win_hand_hit" in info else (info["win_hand_bonus"] > 0)
                r01 = np.where(hit, r01, r01 * np.float32(self._w_other))
            if self.deck_shaping:   # (the win-kept deck shaping, on outside the anneal: the 0/1 head's return too)
                r01 = r01 + info["deck_shaping"] * np.float32(self._beta_scale)
            if self.win_hand:       # (small winning-hand bonus, on outside the anneal: the 0/1 head's return too)
                r01 = r01 + info["win_hand_bonus"]
            raux = None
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
        rdf = buffer.deckfix_w * info["deck_drop"] if getattr(buffer, "n_src", 1) == 2 else None
        buffer.store_anneal(t, r01, done | won_now, pre_win, self.ann.win_cur, rdf, raux)
        self.won_before = (self.won_before | won_now) & ~done
        return term
