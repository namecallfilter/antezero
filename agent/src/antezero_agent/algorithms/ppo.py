"""PPO, RLBalatro's recipe: the clipped-surrogate update of each rollout, Muon + Adam, an exp-decay learning rate
scaled by the KL controller, and an entropy bonus that the entropy controller can adapt.

An algorithm (algorithms.ALGORITHMS) gives the training loop:
- `opt`, its optimizer, and `state_dict()` / `load_state_dict(d)`, the rest of its state (both are checkpointed),
- `setup(obs_dim, n_actions, amp)`, once the first observation is known,
- `buffer`, where the collector stores each rollout step (`store_step`, `store_outcome`),
- `begin_update(state) -> lr`, before the rollout (state: the RunState, read only),
- `update(last_x, state) -> metrics`, after it (state.update already counts this update).
"""
import torch
import torch.nn as nn

from .. import speed as SP
from .optim import build_optimizer
from .rollout import RolloutBuffer
from .schedules import compute_lr, update_ent_controller, update_kl_controller


class PPO:
    def __init__(self, cfg, net, dev, opt=None):
        """`net`: a models.Net (its model, card-picker call site and text-embedding tables). `opt` replaces the
        Muon + Adam optimizer (tests)."""
        self.cfg, self.net, self.model, self.dev = cfg, net, net.model, dev
        if opt is None:
            self.opt, self.emb_ids = build_optimizer(net.model, cfg, dev, net.emb_params)
        else:
            self.opt, self.emb_ids = opt, set()
        self.pick_train = net.pick_train or net.model.pick_cards
        self.state = {"kl_ctl": {"m": 1.0, "ema": None}, "ent_ctl": {"coef": cfg.ent_coef, "ema": None}}
        self.buffer = self.buf_dev = self.pgather = None
        self.amp, self.lr = False, float("nan")

    def state_dict(self):
        """The controllers' state (the KL controller's lr factor, the entropy coefficient, their EMAs)."""
        return self.state

    def load_state_dict(self, d):
        ent_ctl = d.get("ent_ctl") if self.cfg.ent_target > 0 else None   # controller off: the config's ent_coef
        self.state = {"kl_ctl": d["kl_ctl"], "ent_ctl": ent_ctl or {"coef": self.cfg.ent_coef, "ema": None}}

    def setup(self, obs_dim, n_actions, amp):
        c = self.cfg
        self.amp = amp
        self.buf_dev = torch.device(c.buf_device) if c.buf_device else self.dev
        self.pgather = SP.PinnedGather(self.dev) if c.pinned_gather and c.buf_device == "cpu" else None
        self.buffer = RolloutBuffer(c.num_steps, c.num_envs, obs_dim, n_actions, self.dev, self.buf_dev)

    def begin_update(self, state):
        """Set this update's learning rate (embedding tables at 0 while frozen) and return it."""
        c = self.cfg
        lr = compute_lr(c, state.update, state.steps, self.state["kl_ctl"])
        frozen = bool(self.net.emb_params) and (c.embed_freeze_updates < 0 or state.update < c.embed_freeze_updates)
        for gp in self.opt.param_groups:
            gp["lr"] = 0.0 if frozen and any(id(p) in self.emb_ids for p in gp["params"]) else lr
        self.lr = lr
        return lr

    def update(self, last_x, state):
        """PPO on the rollout in the buffer, then the controllers. Returns this update's metrics."""
        ent_coef = self.state["ent_ctl"]["coef"]   # the coefficient this update uses
        pg, vl, ent, kl = self.optimize(last_x, ent_coef)
        update_kl_controller(self.cfg, state.update, kl, self.state["kl_ctl"])
        update_ent_controller(self.cfg, state.update, ent, self.state["ent_ctl"])
        return {"pg": pg, "vl": vl, "ent": ent, "kl": kl, "lr": self.lr, "kl_factor": self.state["kl_ctl"]["m"],
                "ent_coef": ent_coef}

    def optimize(self, last_x, ent_coef):
        """One PPO update on the full buffer. Returns the mean (policy loss, value loss, entropy, approx KL)."""
        c = self.cfg
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            _, last_v = self.model(last_x)
        b = self.buffer.gae(last_v.float(), c.gamma, c.gae_lambda)
        n = self.buffer.T * self.buffer.E
        self.model.train()
        stats = []
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, c.minibatch_size):
                jb = perm[i:i + c.minibatch_size]
                a_mb = b.adv[jb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                while True:
                    # Out of GPU memory: use less (out_of_memory) and redo this minibatch. The microbatch only splits
                    # the gradient accumulation (losses are summed / the minibatch size), so the update is the same.
                    cs = c.microbatch_size or len(jb)
                    try:
                        acc = self._minibatch(jb, a_mb, b, ent_coef)
                        break
                    except torch.OutOfMemoryError:
                        if cs <= 1:
                            raise
                    # (outside the except block, so the failed attempt's tensors are freed first)
                    self.opt.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.out_of_memory(cs)
                    b = b._replace(x=self.buffer.x.reshape(n, *self.buffer.x.shape[2:]))   # (it may have moved)
                nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                self.opt.step()
                stats.append(acc)
        return torch.stack(stats).mean(0).cpu().tolist() if stats else [float("nan")] * 4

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
        buf.x = buf.x.to(cpu).pin_memory() if torch.cuda.is_available() else buf.x.to(cpu)
        self.buf_dev = cpu
        if self.pgather is None and getattr(c, "pinned_gather", False) and self.dev.type == "cuda":
            self.pgather = SP.PinnedGather(self.dev)
        c.buf_device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"out of GPU memory at microbatch {cs}: rollout buffer moved to the CPU", flush=True)

    def _minibatch(self, jb, a_mb, b, ent_coef):
        """Gradients of one minibatch (rows jb of the batch b), accumulated over microbatches; returns the summed
        (pg, vl, ent, kl)."""
        c = self.cfg
        nb, cs = len(jb), c.microbatch_size or len(jb)
        self.opt.zero_grad()
        acc = torch.zeros(4, device=self.dev)
        for c0 in range(0, nb, cs):
            j, a_ = jb[c0:c0 + cs], a_mb[c0:c0 + cs]
            if self.buf_dev.type == self.dev.type:
                xb = b.x[j]
            elif self.pgather is not None:
                xb = self.pgather(b.x, j)
            else:
                xb = b.x[j.cpu()].to(self.dev, non_blocking=True)
            lp, v, ent_sum = self.model.evaluate_actions(xb, b.mask[j], b.actions[j], b.specs[j], b.picks[j],
                                                         b.pick_masks[j], amp=self.amp, pick_fn=self.pick_train)
            ent = ent_sum / nb
            ratio = (lp - b.logp[j]).exp()
            pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - c.clip, 1 + c.clip)).sum() / nb
            vl = 0.5 * ((v - b.ret[j]) ** 2).sum() / nb
            loss = pg + c.vf_coef * vl - ent_coef * ent
            loss.backward()
            with torch.no_grad():
                kl = ((ratio - 1) - (lp - b.logp[j])).sum() / nb
                acc += torch.stack([pg.detach(), vl.detach(), ent.detach(), kl])
        return acc
