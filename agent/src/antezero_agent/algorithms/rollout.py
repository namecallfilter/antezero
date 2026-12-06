"""The rollout buffer: num_steps steps of num_envs envs, and GAE over it."""
from typing import NamedTuple

import torch


class Batch(NamedTuple):
    """A rollout flattened to T * E rows, with its advantages and returns."""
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

    def store_step(self, t, x, mask, a, lp, v, pk, sp, pm, sl=slice(None)):
        self.x[t, sl], self.m[t, sl], self.a[t, sl], self.lp[t, sl], self.v[t, sl] = x, mask, a, lp, v
        self.pk[t, sl], self.sp[t, sl], self.pm[t, sl] = pk, sp, pm

    def store_outcome(self, t, r, done, sl=slice(None)):
        self.r[t, sl] = torch.from_numpy(r).to(self.dev, non_blocking=True)
        self.d[t, sl] = torch.from_numpy(done.astype("float32")).to(self.dev, non_blocking=True)

    def gae(self, last_v, gamma, lam):
        """The flattened buffer with its advantages and returns (a Batch of T * E rows)."""
        T, E = self.T, self.E
        adv = torch.zeros_like(self.r)
        g = torch.zeros(E, device=self.dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else self.v[t + 1]
            nd = 1 - self.d[t]
            delta = self.r[t] + gamma * nv * nd - self.v[t]
            g = delta + gamma * lam * nd * g
            adv[t] = g
        ret = adv + self.v
        flat = lambda b: b.reshape(T * E, *b.shape[2:])   # noqa: E731
        return Batch(flat(self.x), flat(self.m), flat(self.a), flat(self.lp), adv.reshape(-1), ret.reshape(-1),
                     flat(self.pk), flat(self.sp), flat(self.pm))
