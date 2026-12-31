"""PPO, RLBalatro's recipe: the clipped-surrogate update of each rollout, Muon + Adam, an exp-decay learning rate
scaled by the KL controller, and an entropy bonus that the entropy controller can adapt. With share_ctl the
gradient-share controller sets the value and entropy coefficients instead (schedules.update_share_controller).

An algorithm (algorithms.ALGORITHMS) gives the training loop:
- `opt`, its optimizer, and `state_dict()` / `load_state_dict(d)`, the rest of its state (both are checkpointed),
- `setup(obs_dim, n_actions, amp)`, once the first observation is known,
- `buffer`, where the collector stores each rollout step (`store_step`, `store_outcome`),
- `begin_update(state) -> lr`, before the rollout (state: the RunState, read only),
- `update(last_x, state) -> metrics`, after it (state.update already counts this update).
"""
import math
import time

import torch
import torch.nn as nn

from .. import speed as SP
from ..env import IDS
from ..models import is_value_param
from ..models.value_feats import SC_ANTE

_BACK_NAMES = {v + 1: k[2:] for k, v in IDS["center"].items() if k.startswith("b_")}
from .optim import build_optimizer, muon_params
from .rollout import PackedRolloutBuffer, RolloutBuffer
from .schedules import (compute_lr, new_snr_mb_ctl, update_ent_controller, update_kl_controller,
                        update_share_controller, update_snr_mb_controller)

GRAD_SPLIT_EVERY = 10   # updates between measurements of the policy / value gradient split (two extra passes each)


class PPO:
    def __init__(self, cfg, net, dev, opt=None):
        """`net`: a models.Net (its model, card-picker call site and text-embedding tables). `opt` replaces the
        Muon + Adam optimizer (tests)."""
        self.cfg, self.net, self.model, self.dev = cfg, net, net.model, dev
        self.freeze_policy = bool(getattr(cfg, "freeze_policy", False))
        if self.freeze_policy:
            for n, p in net.model.named_parameters():
                p.requires_grad_(is_value_param(n, net.model))
        if opt is None:
            self.opt, self.emb_ids = build_optimizer(net.model, cfg, dev, net.emb_params)
        else:
            self.opt, self.emb_ids = opt, set()
        self.pick_train = net.pick_train or net.model.pick_cards
        self.moe = getattr(net.model, "moe", None) is not None
        self.state = {"kl_ctl": {"m": 1.0, "ema": None}, "ent_ctl": {"coef": cfg.ent_coef, "ema": None}}
        self.share = bool(getattr(cfg, "share_ctl", False)) and not self.freeze_policy
        self._share_active = True   # step() sets it each update (False before share_start)
        if self.share:
            # the trunk (Muon's matrices, whether or not Muon is the optimizer), where the shares are measured
            self.trunk = muon_params(net.model, cfg, net.emb_params)
            self.state["share_ctl"] = new_share_ctl(cfg)
        self.snr_mb = float(getattr(cfg, "snr_mb_thresh", 0.0)) > 0 and not self.freeze_policy
        if self.snr_mb:
            self.state["snr_mb"] = new_snr_mb_ctl(cfg)
        self._mb0_probe = None
        self._sizes = None   # _minibatch's rows' token counts (_row_sizes)
        self.buffer = self.buf_dev = self.pgather = None
        self.amp, self.lr = False, float("nan")
        self.t_value_pass = float("nan")

    def state_dict(self):
        """The controllers' state (the KL controller's lr factor, the entropy coefficient, their EMAs; with
        share_ctl the gradient-share controller's coefficients and log-norm EMAs)."""
        return self.state

    def load_state_dict(self, d):
        ent_ctl = d.get("ent_ctl") if self.cfg.ent_target > 0 else None   # controller off: the config's ent_coef
        self.state = {"kl_ctl": d["kl_ctl"], "ent_ctl": ent_ctl or {"coef": self.cfg.ent_coef, "ema": None}}
        if self.share:   # (a checkpoint without it, e.g. from a run without the controller: a fresh controller)
            self.state["share_ctl"] = d.get("share_ctl") or new_share_ctl(self.cfg)
        if self.snr_mb:
            ctl = d.get("snr_mb")
            if ctl is None:
                self.state["snr_mb"] = new_snr_mb_ctl(self.cfg)
            else:
                batch_rows = self.cfg.num_envs * self.cfg.num_steps
                cap = min(int(self.cfg.snr_mb_max), batch_rows) if self.cfg.snr_mb_max > 0 else batch_rows
                mb = min(max(int(self.cfg.minibatch_size), int(ctl.get("mb", self.cfg.minibatch_size))), cap)
                ctl = dict(ctl)
                ctl["mb"] = mb
                if mb != int(ctl.get("b2", mb)):
                    ctl["b2"] = mb
                    ctl["m1"], ctl["m2"] = [], []
                self.state["snr_mb"] = ctl
                self.cfg.minibatch_size = mb

    def setup(self, obs_dim, n_actions, amp):
        c = self.cfg
        self.amp = amp
        self.buf_dev = torch.device(c.buf_device) if c.buf_device else self.dev
        self.pgather = SP.PinnedGather(self.dev) if c.pinned_gather and c.buf_device == "cpu" else None
        if getattr(c, "pack_episodes", False):
            self.buffer = PackedRolloutBuffer(c.num_steps, c.num_envs, obs_dim, n_actions, self.dev, self.buf_dev,
                                              gamma=c.gamma, gae_lambda=c.gae_lambda, slack=c.pack_slack)
        else:
            self.buffer = RolloutBuffer(c.num_steps, c.num_envs, obs_dim, n_actions, self.dev, self.buf_dev)

    def begin_update(self, state):
        """Set this update's learning rate (embedding tables at 0 while frozen) and return it."""
        c = self.cfg
        lr = compute_lr(c, state.update, state.steps, self.state["kl_ctl"])
        frozen = bool(self.net.emb_params) and (c.embed_freeze_updates < 0 or state.update < c.embed_freeze_updates)
        for gp in self.opt.param_groups:
            gp["lr"] = 0.0 if frozen and any(id(p) in self.emb_ids for p in gp["params"]) else lr * gp.get("lr_mult", 1.0)
        self.lr = lr
        return lr

    def update(self, last_x, state):
        """PPO on the rollout in the buffer, then the controllers. Returns this update's metrics."""
        if self.freeze_policy:
            ent_coef = self.state["ent_ctl"]["coef"]
            m = self.optimize(last_x, ent_coef, split=False)
            return {**m, "lr": self.lr, "kl_factor": self.state["kl_ctl"]["m"], "ent_coef": ent_coef}
        split = state.update % GRAD_SPLIT_EVERY == 1
        self._cur_update = state.update
        if self.share:   # the gradient-share controller sets both coefficients (the entropy controller is bypassed)
            self._share_active = state.update >= self.cfg.share_start
            m = self.optimize(last_x, None, split=split, share=(state.update - 1) % self.cfg.share_every == 0)
            update_kl_controller(self.cfg, state.update, m["kl"], self.state["kl_ctl"])
            snr_m = self._step_snr_mb(state, m, split)
            return {**m, **snr_m, "lr": self.lr, "kl_factor": self.state["kl_ctl"]["m"]}
        ent_coef = self.state["ent_ctl"]["coef"]   # the coefficient this update uses
        m = self.optimize(last_x, ent_coef, split=split)
        update_kl_controller(self.cfg, state.update, m["kl"], self.state["kl_ctl"])
        update_ent_controller(self.cfg, state.update, m["ent"], self.state["ent_ctl"])
        snr_m = self._step_snr_mb(state, m, split)
        return {**m, **snr_m, "lr": self.lr, "kl_factor": self.state["kl_ctl"]["m"], "ent_coef": ent_coef}

    def _step_snr_mb(self, state, m, split):
        if not self.snr_mb:
            return {}
        nan = float("nan")
        sig = bcrit = nan
        if split and self._mb0_probe is not None:
            g_pg, g_v, g_cos = m.get("grad_pg", nan), m.get("grad_v", nan), m.get("grad_cos", nan)
            if math.isfinite(g_pg) and math.isfinite(g_v) and math.isfinite(g_cos):
                m1 = g_pg * g_pg + g_v * g_v + 2.0 * g_pg * g_v * g_cos
                n0, b1, b2 = self._mb0_probe
                old_mb = int(self.cfg.minibatch_size)
                batch_rows = getattr(self, "_last_batch_rows", self.buffer.T * self.buffer.E)
                new_mb, jumped, sig, bcrit = update_snr_mb_controller(
                    self.cfg, state.update, m1, n0 * n0, b1, b2, self.state["snr_mb"], batch_rows)
                if jumped:
                    self.cfg.minibatch_size = new_mb
                    bc_s = f"{bcrit / 1000:.1f}k" if math.isfinite(bcrit) else "inf"
                    print(f"[snr_mb] u={state.update}: minibatch_size {old_mb} -> {new_mb} "
                          f"(sig={sig:.3f}, B_crit={bc_s})", flush=True)
        return {"minibatch_size": int(self.cfg.minibatch_size), "snr_sig": sig, "snr_bcrit": bcrit}

    def optimize(self, last_x, ent_coef, split=False, share=False):
        """One PPO update on the full buffer. Returns the means over its minibatches of the policy loss (pg), value
        loss (vl), entropy (ent) and approx KL before each step (kl, the KL controller's input), and:
        - kl_last: the approx KL of the last minibatch before its step, after all the update's other steps;
        - clip_frac: the share of rows whose probability ratio the clip changed;
        - grad_norm: the mean gradient norm before clipping (max_grad_norm);
        - ev: the explained variance of the returns by the rollout's values (NaN if the returns do not vary);
        - ret_out_of_range: value_bins > 0, the share of returns outside [value_min, value_max] (NaN otherwise);
        - grad_pg / grad_v / grad_cos: with `split`, the gradient norms of the policy part (with the entropy bonus)
          and the value part of the first microbatch's loss before the first step, and their cosine; NaN without.
        With share_ctl (ent_coef is then None: both coefficients are the controller's) also vf_coef / ent_coef, the
        coefficients this update used, and share_*: with `share`, the trunk gradient norms of the first minibatch
        (_share_measure), measured before the first step, which then move the coefficients; NaN without."""
        c = self.cfg
        vf_coef = c.vf_coef
        if self.share:
            ctl = self.state["share_ctl"]
            share_m = dict.fromkeys(("share_pg", "share_ent", "share_vl", "share_vf_ratio", "share_ent_ratio"),
                                    float("nan"))
        b, rows = self.batch(last_x)
        n = len(b.actions) if rows is None else len(rows)
        self._last_batch_rows = n
        self.model.train()
        self._mb0_probe = None
        nan = float("nan")
        stats, norms, split_m = [], [], {"grad_pg": nan, "grad_v": nan, "grad_cos": nan}
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.dev)
            if rows is not None:
                perm = rows[perm]
            sizes = self._row_sizes(b.x, perm)
            i = 0
            while i < n:
                end = n if (n - (i + c.minibatch_size) == 1) else min(n, i + c.minibatch_size)
                jb = perm[i:end]
                a_mb = self.mb_adv(b, jb)
                while True:
                    # Out of GPU memory: use less (out_of_memory) and redo this minibatch (and the split). The
                    # microbatch only splits the gradient accumulation (losses are summed / the minibatch size), so
                    # the update is the same.
                    cs = c.microbatch_size or len(jb)
                    try:
                        if self.share:
                            if share and not stats and math.isnan(share_m["share_pg"]):   # (once, not on a redo)
                                share_m = self._share_measure(b, jb, a_mb)
                            vf_coef, ent_coef = ctl["vf"], ctl["ent"]
                        if split and not stats:
                            split_m = self._grad_split(b, jb, a_mb, cs, ent_coef, vf_coef)
                            if getattr(c, "deck_grad_cos", False):
                                split_m = {**split_m, **self._deck_grad_cos(b, ent_coef, vf_coef, cs)}
                        self._sizes = None if sizes is None else sizes[:, i:end]
                        acc = self._minibatch(jb, a_mb, b, ent_coef, vf_coef)
                        break
                    except torch.OutOfMemoryError:
                        if cs <= 1:
                            raise
                    # (outside the except block, so the failed attempt's tensors are freed first)
                    self.opt.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.out_of_memory(cs)
                    b = self.rebind_x(b)   # (the buffer's observations may have moved)
                norms.append(nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm))
                if len(norms) == 1:
                    self._mb0_probe = (float(norms[0]), min(cs, len(jb)), len(jb))
                self.opt.step()
                ent = getattr(self.model, "entity_encoder", None)
                if ent is not None:   # (ent_enc: usage EMA + frequency-scaled delta_id shrinkage)
                    ent.post_step(self.lr * self.cfg.emb_lr_mult)
                if self.moe and not self.freeze_policy:
                    self.model.moe_step()   # (the MoE bias balancer, from this step's loads)
                stats.append(acc)
                i = end
        self._last_opt_steps = len(stats)
        s = torch.stack(stats)
        pg, vl, ent, kl = s[:, :4].mean(0).tolist()
        ev, out_of_range = self.value_fit(b, rows)
        if self.share:
            split_m = {**split_m, **share_m, "vf_coef": vf_coef, "ent_coef": ent_coef}
        joker_m = self.model.joker_stats(last_x) if hasattr(self.model, "joker_stats") else {}   # ({} when off)
        if getattr(self.model, "entity_encoder", None) is not None:
            joker_m = {**joker_m, **self.model.entity_encoder.stats()}
        pack_m = {"batch_rows": n, "ready_rows": self.buffer.ready_rows} if getattr(c, "pack_episodes", False) else {}
        return {"pg": pg, "vl": vl, "ent": ent, "kl": kl, "kl_last": float(s[-1, 3]),
                "clip_frac": float(s[:, 4].sum()) / (c.epochs * n), "grad_norm": float(torch.stack(norms).mean()),
                "ev": ev, "ret_out_of_range": out_of_range, "t_value_pass": self.t_value_pass,
                **pack_m, **split_m, **joker_m}

    @torch.no_grad()
    def _row_sizes(self, x, perm):
        """The model's row_sizes of the observations x in the order perm, on the CPU, so that the update's microbatches
        do not each wait for the GPU to learn them. None if the model does not use them or x is not on the GPU."""
        m = self.model
        if self.freeze_policy or x.device.type != self.dev.type or not (hasattr(m, "packs") and m.packs(self.dev)):
            return None
        return torch.cat([m.row_sizes(xs) for xs in x.split(8192)], 1)[:, perm].cpu()

    def mb_adv(self, b, jb):
        """The advantages the policy loss takes for the rows jb of the batch b."""
        return self.norm_adv(b.adv[jb])

    def value_term(self, vout, b, j, nb):
        """Rows j's value loss, summed / nb."""
        return self.model.value_loss(vout, b.ret[j]).sum() / nb

    def value_fit(self, b, rows):
        """(explained variance, share of returns outside the value range) of the update's batch."""
        c = self.cfg
        ret = b.ret if rows is None else b.ret[rows]
        ret_var = float(ret.var())
        out_of_range = (float(((ret < c.value_min) | (ret > c.value_max)).float().mean()) if c.value_bins
                        else float("nan"))
        return self.explained_variance(b, rows, ret_var), out_of_range

    def batch(self, last_x):
        """(the update's Batch, the rows of it to train on: None for all of its rows). PPO: the rollout buffer
        with its GAE advantages, bootstrapped from the values of last_x (or packed complete episodes)."""
        c = self.cfg
        if getattr(c, "pack_episodes", False):
            return self.buffer.pack(), None
        if self.needs_value_pass():
            self.value_pass()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            _, last_out = self.model(last_x)
        return self.buffer.gae(self.model.value(last_out), c.gamma, c.gae_lambda), None

    def needs_value_pass(self):
        """Whether the rollout's stored values must be recomputed before GAE: a critic stream (critic_stream=1) that
        the rollout did not run (critic_rollout=0), so act() stored the value head on the actor's stream."""
        m = self.model
        return (getattr(m, "cstream", None) is not None or getattr(m, "sep", None) is not None) and not m.critic_rollout

    @torch.no_grad()
    def value_pass(self):
        """The rollout's values (buffer.v) from the full model (with its critic stream), in no-grad batches of
        value_pass_batch rows (self.t_value_pass: its seconds)."""
        buf, model = self.buffer, self.model
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        was = model.training
        model.eval()
        X, V = buf.x.reshape(buf.T * buf.E, -1), buf.v.view(buf.T * buf.E, -1)   # (V: (rows, value heads))
        bs = int(getattr(self.cfg, "value_pass_batch", 8192))
        for s in range(0, X.shape[0], bs):
            xb = X[s:s + bs]
            if xb.device != self.dev:
                xb = xb.to(self.dev, non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                vals = model.critic_values(xb)
            V[s:s + bs] = vals.float().reshape(len(xb), -1)
        model.train(was)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t_value_pass = time.perf_counter() - t0

    def rebind_x(self, b):
        """b with the buffer's observations as they are now (after out_of_memory moved them)."""
        if getattr(self.cfg, "pack_episodes", False):
            return b._replace(x=b.x.to(self.buf_dev))
        buf = self.buffer
        return b._replace(x=buf.x.reshape(buf.T * buf.E, *buf.x.shape[2:]))

    @staticmethod
    def norm_adv(a_mb):
        """A minibatch's advantages as the policy loss takes them: normalised to mean 0, std 1."""
        if a_mb.numel() <= 1:
            return torch.zeros_like(a_mb)
        return (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)

    @staticmethod
    def explained_variance(b, rows, ret_var):
        """The explained variance of the returns by the rollout's values (adv = ret - value under GAE)."""
        return 1 - float(b.adv.var()) / ret_var if ret_var > 0 else float("nan")

    def out_of_memory(self, cs):
        """Use less GPU memory after an out-of-memory error at microbatch cs, as RLBalatro's train/gold_scale.py does:
        halve the microbatch down to 512, then move the rollout buffer's observations to the CPU, then keep halving."""
        c = self.cfg
        if cs > 512 or self.buf_dev.type == "cpu":
            c.microbatch_size = max(1, cs // 2)
            print(f"out of GPU memory at microbatch {cs}: continuing with microbatch {c.microbatch_size}", flush=True)
            return
        cpu = torch.device("cpu")
        buf = self.buffer
        if hasattr(buf, "x"):
            buf.x = buf.x.to(cpu).pin_memory() if torch.cuda.is_available() else buf.x.to(cpu)
        else:
            buf.buf_dev = cpu
        self.buf_dev = cpu
        if self.pgather is None and getattr(c, "pinned_gather", False) and self.dev.type == "cuda":
            self.pgather = SP.PinnedGather(self.dev)
        c.buf_device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"out of GPU memory at microbatch {cs}: rollout buffer moved to the CPU", flush=True)

    def _losses(self, b, j, a_, nb, sizes=None):
        """Rows j of the batch b (a_: their normalised advantages): the policy loss, value loss and entropy, each
        summed over the rows / nb, and the rows' log-prob change since the rollout. sizes: the rows' _row_sizes, if known."""
        c = self.cfg
        if self.buf_dev.type == self.dev.type:
            xb = b.x[j]
        elif self.pgather is not None:
            xb = self.pgather(b.x, j)
        else:
            xb = b.x[j.cpu()].to(self.dev, non_blocking=True)
        if self.freeze_policy:
            with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                _, vout = self.model(xb)
            vl = self.value_term(vout, b, j, nb)
            z = torch.zeros((), device=self.dev)
            return z, vl, z, torch.zeros(len(j), device=self.dev)
        ent_w = None
        if c.ent_ante_end > 1.0:
            ante = xb[:, SC_ANTE].float()
            ent_w = ((c.ent_ante_end - ante) / (c.ent_ante_end - 1.0)).clamp(0.0, 1.0)
        lp, vout, ent_sum = self.model.evaluate_actions(xb, b.mask[j], b.actions[j], b.specs[j], b.picks[j],
                                                        b.pick_masks[j], amp=self.amp, pick_fn=self.pick_train,
                                                        ent_weight=ent_w,
                                                        **({} if sizes is None else {"sizes": sizes}))
        d = lp - b.logp[j]
        ratio = d.exp()
        pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - c.clip, 1 + c.clip)).sum() / nb
        vl = self.value_term(vout, b, j, nb)
        return pg, vl, ent_sum / nb, d

    def _minibatch(self, jb, a_mb, b, ent_coef, vf_coef):
        """Gradients of one minibatch (rows jb of the batch b), accumulated over microbatches; returns the summed
        (pg, vl, ent, kl, clipped rows)."""
        c = self.cfg
        nb, cs = len(jb), c.microbatch_size or len(jb)
        self.opt.zero_grad()
        if self.moe and not self.freeze_policy:   # (the MoE aux loss's gradient, balance=aux: moe_aux_coef times its row-weighted mean)
            self.model.moe_aux_weight(getattr(c, "moe_aux_coef", 0.0) / nb)
        acc = torch.zeros(5, device=self.dev)
        for c0 in range(0, nb, cs):
            sz = None if self._sizes is None else self._sizes[:, c0:c0 + cs]
            pg, vl, ent, d = self._losses(b, jb[c0:c0 + cs], a_mb[c0:c0 + cs], nb, sz)
            loss = vf_coef * vl if self.freeze_policy else pg + vf_coef * vl - ent_coef * ent
            loss.backward()
            with torch.no_grad():
                ratio = d.exp()
                kl = (ratio - 1 - d).sum() / nb
                clipped = (ratio != ratio.clamp(1 - c.clip, 1 + c.clip)).sum()
                acc += torch.stack([pg.detach(), vl.detach(), ent.detach(), kl, clipped])
        if self.moe and not self.freeze_policy:
            self.model.moe_aux_weight(0.0)
        return acc

    def _grad_split(self, b, jb, a_mb, cs, ent_coef, vf_coef):
        """Gradient norms of the policy part (with the entropy bonus) and the value part of the first microbatch
        (jb[:b1]), their cosine, and pure-policy split-half SNR / critical batch size (grad_pg_cos, grad_snr_pg,
        grad_bcrit_pg) from two disjoint policy microbatches jb[:b1] and jb[b1:2*b1]."""
        nan = float("nan")
        if self.freeze_policy:
            return {"grad_pg": nan, "grad_v": nan, "grad_cos": nan,
                    "grad_pg_cos": nan, "grad_snr_pg": nan, "grad_bcrit_pg": nan}
        nb = len(jb)
        b1 = min(cs, nb // 2) if nb >= 2 else nb
        j, a_ = jb[:b1], a_mb[:b1]
        ps, gs = list(self.model.parameters()), []
        for value in (False, True):
            self.opt.zero_grad()
            pg, vl, ent, _ = self._losses(b, j, a_, len(j))
            (vf_coef * vl if value else pg - ent_coef * ent).backward()
            gs.append(torch.cat([(torch.zeros_like(q) if q.grad is None else q.grad).float().flatten() for q in ps]))
        n_pg, n_v = gs[0].norm(), gs[1].norm()
        out = {"grad_pg": float(n_pg), "grad_v": float(n_v), "grad_cos": float(gs[0] @ gs[1] / (n_pg * n_v)),
               "grad_pg_cos": nan, "grad_snr_pg": nan, "grad_bcrit_pg": nan}
        if nb >= 2 * b1 and b1 > 0:
            self.opt.zero_grad()
            pg2, _, ent2, _ = self._losses(b, jb[b1:2 * b1], a_mb[b1:2 * b1], b1)
            (pg2 - ent_coef * ent2).backward()
            g2 = torch.cat([(torch.zeros_like(q) if q.grad is None else q.grad).float().flatten() for q in ps])
            n_pg2 = g2.norm()
            sig2 = float(gs[0] @ g2)
            diff2 = float((gs[0] - g2).pow(2).sum())
            out["grad_pg_cos"] = float(sig2 / (float(n_pg * n_pg2) + 1e-12))
            noise2_nb = 0.25 * diff2 * (2.0 * b1 / nb)
            if noise2_nb > 0:
                snr_pg = sig2 / noise2_nb
                out["grad_snr_pg"] = snr_pg
                if snr_pg > 0:
                    out["grad_bcrit_pg"] = nb / snr_pg
        return out

    def _deck_grad_cos(self, b, ent_coef, vf_coef, cs):
        """Rotating between-deck (and within-deck split-half SNR baseline) gradient cosine on the full PPO loss.
        Runs 2 standalone microbatch passes every GRAD_SPLIT_EVERY updates without altering minibatch order."""
        if self.freeze_policy:
            return {}
        deck_ids = b.x[:, 38].long()
        uniq = torch.unique(deck_ids)
        min_rows = max(32, min(256, cs // 2))
        by_deck = {}
        for d in uniq.tolist():
            if d <= 0:
                continue
            idx = torch.nonzero(deck_ids == d, as_tuple=False).squeeze(1)
            if len(idx) >= min_rows:
                by_deck[d] = idx
        decks = sorted(by_deck)
        if len(decks) < 2:
            return {}
        probes = []
        if len(decks) <= 5:
            for i in range(len(decks)):
                for j in range(i + 1, len(decks)):
                    probes.append((decks[i], decks[j]))
        else:
            for d in decks:
                probes.append((d, None))
        for d in decks:
            if len(by_deck[d]) >= 2 * min_rows:
                probes.append((d, d))
        slot = (getattr(self, "_cur_update", 0) // GRAD_SPLIT_EVERY) % len(probes)
        da, db = probes[slot]
        ia = by_deck[da]
        ia = ia[torch.randperm(len(ia), device=ia.device)]
        if da == db:
            k = min(cs, len(ia) // 2)
            ja, jb = ia[:k], ia[k:2 * k]
        elif db is None:
            ib = torch.nonzero(deck_ids != da, as_tuple=False).squeeze(1)
            ib = ib[torch.randperm(len(ib), device=ib.device)]
            k = min(cs, len(ia), len(ib))
            ja, jb = ia[:k], ib[:k]
        else:
            ib = by_deck[db]
            ib = ib[torch.randperm(len(ib), device=ib.device)]
            k = min(cs, len(ia), len(ib))
            ja, jb = ia[:k], ib[:k]
        ps, gs = list(self.model.parameters()), []
        for j in (ja, jb):
            j = j.to(self.dev)
            self.opt.zero_grad(set_to_none=True)
            pg, vl, ent, _ = self._losses(b, j, self.mb_adv(b, j), len(j))
            (pg + vf_coef * vl - ent_coef * ent).backward()
            gs.append(torch.cat([(torch.zeros_like(q) if q.grad is None else q.grad).float().flatten() for q in ps]))
        self.opt.zero_grad(set_to_none=True)
        na, nb = gs[0].norm(), gs[1].norm()
        cos = float(gs[0] @ gs[1] / (na * nb).clamp_min(1e-12))
        na_s = _BACK_NAMES.get(da, str(da))
        if da == db:
            return {"deck_cos/same": cos, f"deck_cos/same_{na_s}": cos}
        nb_s = "rest" if db is None else _BACK_NAMES.get(db, str(db))
        return {"deck_cos/between": cos, f"deck_cos/{na_s}_vs_{nb_s}": cos}

    def _share_measure(self, b, jb, a_mb):
        """The gradient-share controller's measurement on minibatch jb (a_mb: its normalised advantages): the trunk
        gradient norms of the policy loss, the entropy and the value loss (both unscaled), each accumulated over the
        microbatches as _minibatch does, with its own forwards and backwards (a compiled graph's backward runs once).
        Moves the controller's coefficients, and returns the norms and the shares at the coefficients they had."""
        c, ctl = self.cfg, self.state["share_ctl"]
        nb, cs = len(jb), c.microbatch_size or len(jb)
        norms = []
        for term in range(3):   # pg, ent, vl
            self.opt.zero_grad(set_to_none=True)
            for c0 in range(0, nb, cs):
                losses = self._losses(b, jb[c0:c0 + cs], a_mb[c0:c0 + cs], nb)
                (losses[0] if term == 0 else losses[2] if term == 1 else losses[1]).backward()
            gs = [q.grad.float().norm() for q in self.trunk if q.grad is not None]
            norms.append(float(torch.stack(gs).norm()) if gs else 0.0)
        self.opt.zero_grad(set_to_none=True)
        n_pg, n_ent, n_vl = norms
        vf, ent = ctl["vf"], ctl["ent"]
        update_share_controller(c, ctl, n_pg, n_ent, n_vl, active=self._share_active)
        return {"share_pg": n_pg, "share_ent": n_ent, "share_vl": n_vl,
                "share_vf_ratio": vf * n_vl / n_pg if n_pg > 0 else float("nan"),
                "share_ent_ratio": ent * n_ent / n_pg if n_pg > 0 else float("nan")}


def new_share_ctl(cfg):
    """The gradient-share controller before its first measurement: the config's coefficients, no EMAs."""
    return {"vf": float(cfg.vf_coef), "ent": float(cfg.ent_coef), "ema_pg": None, "ema_ent": None, "ema_vl": None,
            "ema_ent_r": None, "ema_vf_r": None, "n": 0}
