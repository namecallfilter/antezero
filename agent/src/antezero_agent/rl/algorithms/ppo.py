"""PPO: the clipped-surrogate update of a rollout (`PPOTrainer`) and the algorithm a run trains with (`PPO`): its
optimizer, learning-rate schedule and KL / entropy controllers.

An algorithm (algorithms.ALGORITHMS) gives the training loop:
- `buffer`, where the collector stores each rollout step (`store_step`, `store_outcome`),
- `new_state()`, its part of the run state saved in checkpoints, and `opt` (saved too),
- `setup(obs_dim, n_actions, amp)`, once the first observation is known,
- `begin_update(state) -> lr`, before the rollout,
- `update(last_x, state) -> metrics`, after it (state["update"] already counts this update).
"""
import torch
import torch.nn as nn

from .. import speed as SP
from .optim import build_optimizer
from .rollout import RolloutBuffer
from .schedules import compute_lr, update_ent_controller, update_kl_controller


class PPOTrainer:
    def __init__(self, model, opt, cfg, dev, buf_dev, obs_dim, n_actions, amp=False, pick_train=None, pgather=None):
        self.model, self.opt, self.cfg, self.dev, self.buf_dev = model, opt, cfg, dev, buf_dev
        self.mb = cfg.minibatch_size
        self.ent_coef = cfg.ent_coef  # the entropy controller sets it
        self.amp = amp
        self.pick_train = pick_train or model.pick_cards
        self.pgather = pgather
        self.buffer = RolloutBuffer(cfg.num_steps, cfg.num_envs, obs_dim, n_actions, dev, buf_dev)

    def update(self, last_x):
        """One PPO update on the full buffer. Returns the mean (policy loss, value loss, entropy, approx KL)."""
        c = self.cfg
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            _, last_v = self.model(last_x)
        fx, fm, fa, flp, fadv, fret, fpk, fsp, fpm = self.buffer.gae(last_v.float(), c.gamma, c.gae_lambda)
        n = self.buffer.T * self.buffer.E
        self.model.train()
        stats = []
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, self.mb):
                jb = perm[i:i + self.mb]
                a_mb = fadv[jb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                while True:
                    # Out of GPU memory: use less (out_of_memory) and redo this minibatch. The microbatch only splits
                    # the gradient accumulation (losses are summed / the minibatch size), so the update is the same.
                    cs = c.microbatch_size or len(jb)
                    try:
                        acc = self._minibatch(jb, a_mb, fx, fm, fa, flp, fret, fpk, fsp, fpm)
                        break
                    except torch.OutOfMemoryError:
                        if cs <= 1:
                            raise
                    # (outside the except block, so the failed attempt's tensors are freed first)
                    self.opt.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.out_of_memory(cs)
                    fx = self.buffer.x.reshape(n, *self.buffer.x.shape[2:])   # (the buffer may have moved)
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
        b = self.buffer
        b.x = b.x.to(cpu).pin_memory() if torch.cuda.is_available() else b.x.to(cpu)
        self.buf_dev = cpu
        if self.pgather is None and getattr(c, "pinned_gather", False) and self.dev.type == "cuda":
            self.pgather = SP.PinnedGather(self.dev)
        c.buf_device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"out of GPU memory at microbatch {cs}: rollout buffer moved to the CPU", flush=True)

    def _minibatch(self, jb, a_mb, fx, fm, fa, flp, fret, fpk, fsp, fpm):
        """Gradients of one minibatch, accumulated over microbatches; returns the summed (pg, vl, ent, kl)."""
        c = self.cfg
        nb, cs = len(jb), c.microbatch_size or len(jb)
        self.opt.zero_grad()
        acc = torch.zeros(4, device=self.dev)
        for c0 in range(0, nb, cs):
            j, a_ = jb[c0:c0 + cs], a_mb[c0:c0 + cs]
            if self.buf_dev.type == self.dev.type:
                xb = fx[j]
            elif self.pgather is not None:
                xb = self.pgather(fx, j)
            else:
                xb = fx[j.cpu()].to(self.dev, non_blocking=True)
            lp, v, ent_sum = self.model.evaluate_actions(xb, fm[j], fa[j], fsp[j], fpk[j], fpm[j], amp=self.amp,
                                                         pick_fn=self.pick_train)
            ent = ent_sum / nb
            ratio = (lp - flp[j]).exp()
            pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - c.clip, 1 + c.clip)).sum() / nb
            vl = 0.5 * ((v - fret[j]) ** 2).sum() / nb
            loss = pg + c.vf_coef * vl - self.ent_coef * ent
            loss.backward()
            with torch.no_grad():
                kl = ((ratio - 1) - (lp - flp[j])).sum() / nb
                acc += torch.stack([pg.detach(), vl.detach(), ent.detach(), kl])
        return acc


class PPO:
    """RLBalatro's PPO recipe: Muon + Adam, an exp-decay learning rate scaled by the KL controller, and an entropy
    bonus that the entropy controller can adapt."""

    def __init__(self, cfg, net, dev):
        self.cfg, self.net, self.dev = cfg, net, dev
        self.opt, self.emb_ids = build_optimizer(net.model, cfg, dev, net.emb_params)
        self.trainer = None

    def new_state(self):
        return {"kl_ctl": {"m": 1.0, "ema": None}, "ent_ctl": {"coef": self.cfg.ent_coef, "ema": None}}

    def load_state(self, st):
        st.setdefault("ent_ctl", {"coef": self.cfg.ent_coef, "ema": None})  # checkpoints from before the controller

    def setup(self, obs_dim, n_actions, amp):
        c = self.cfg
        buf_dev = torch.device(c.buf_device) if c.buf_device else self.dev
        pgather = SP.PinnedGather(self.dev) if c.pinned_gather and c.buf_device == "cpu" else None
        self.trainer = PPOTrainer(self.net.model, self.opt, c, self.dev, buf_dev, obs_dim, n_actions, amp=amp,
                                  pick_train=self.net.pick_train, pgather=pgather)

    @property
    def buffer(self):
        return self.trainer.buffer

    def begin_update(self, st):
        """Set this update's learning rate (embedding tables at 0 while frozen) and return it."""
        c = self.cfg
        lr = compute_lr(c, st["update"], st["steps"], st["kl_ctl"])
        frozen = bool(self.net.emb_params) and (c.embed_freeze_updates < 0 or st["update"] < c.embed_freeze_updates)
        for gp in self.opt.param_groups:
            gp["lr"] = 0.0 if frozen and any(id(p) in self.emb_ids for p in gp["params"]) else lr
        self.lr = lr
        return lr

    def update(self, last_x, st):
        """PPO on the rollout in the buffer, then the controllers. Returns this update's metrics."""
        self.trainer.ent_coef = st["ent_ctl"]["coef"]
        pg, vl, ent, kl = self.trainer.update(last_x)
        update_kl_controller(self.cfg, st["update"], kl, st["kl_ctl"])
        ent_coef = self.trainer.ent_coef  # the coefficient this update used
        update_ent_controller(self.cfg, st["update"], ent, st["ent_ctl"])
        return {"pg": pg, "vl": vl, "ent": ent, "kl": kl, "lr": self.lr, "kl_factor": st["kl_ctl"]["m"],
                "ent_coef": ent_coef}
