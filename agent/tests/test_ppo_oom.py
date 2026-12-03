"""PPO update: running out of GPU memory halves the microbatch and redoes the minibatch, with the same result."""

import copy
import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from antezero_agent.algorithms.ppo import PPO

OBS, NA = 6, 3


class Tiny(nn.Module):
    def __init__(self, oom_above=None):
        super().__init__()
        self.body, self.pi, self.v = nn.Linear(OBS, OBS), nn.Linear(OBS, NA), nn.Linear(OBS, 1)
        self.oom_above, self.ooms = oom_above, 0

    def forward(self, x, extra=False):
        h = torch.tanh(self.body(x))   # (shared, so the policy and value gradients overlap)
        return self.pi(h), self.v(h).squeeze(-1)

    def pick_cards(self, *a, **k):
        return None

    def value(self, vout):
        return vout.float()

    def value_loss(self, vout, target):
        return 0.5 * (vout - target) ** 2

    def evaluate_actions(self, xb, m, a, sp, pk, pm, amp=False, pick_fn=None):
        if self.oom_above is not None and len(xb) > self.oom_above:
            self.ooms += 1
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        logits = self(xb)[0].masked_fill(~m, -1e9)
        d = torch.distributions.Categorical(logits=logits)
        return d.log_prob(a), self(xb)[1], d.entropy().sum()


def trainer(model, microbatch):
    torch.manual_seed(0)
    cfg = SimpleNamespace(minibatch_size=16, microbatch_size=microbatch, epochs=2, gamma=0.99, gae_lambda=0.95,
                          clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5, num_steps=8, num_envs=4,
                          pinned_gather=False, buf_device="", value_bins=0)
    net = SimpleNamespace(model=model, pick_train=None, emb_params=[])
    t = PPO(cfg, net, torch.device("cpu"), opt=torch.optim.SGD(model.parameters(), lr=0.1))
    t.setup(OBS, NA, amp=False)
    g = torch.Generator().manual_seed(1)
    b = t.buffer
    b.x.copy_(torch.randn(8, 4, OBS, generator=g))
    b.m.fill_(True)
    b.a.copy_(torch.randint(0, NA, (8, 4), generator=g))
    b.lp.copy_(-torch.rand(8, 4, generator=g))
    b.v.copy_(torch.randn(8, 4, generator=g))
    b.r.copy_(torch.randn(8, 4, generator=g))
    return t


def test_out_of_memory_halves_the_microbatch_and_gives_the_same_update():
    base = Tiny()
    ref, oom = copy.deepcopy(base), copy.deepcopy(base)
    oom.oom_above = 4
    t_ref, t_oom = trainer(ref, 4), trainer(oom, 16)
    torch.manual_seed(0)
    s_ref = t_ref.optimize(torch.randn(4, OBS, generator=torch.Generator().manual_seed(2)), 0.01)
    torch.manual_seed(0)
    s_oom = t_oom.optimize(torch.randn(4, OBS, generator=torch.Generator().manual_seed(2)), 0.01)
    assert oom.ooms == 2 and t_oom.cfg.microbatch_size == 4   # 16 -> 8 -> 4, then it stays at 4
    for p, q in zip(ref.parameters(), oom.parameters()):
        assert torch.allclose(p, q, atol=1e-6)
    assert all(abs(s_ref[k] - s_oom[k]) < 1e-6 for k in ("pg", "vl", "ent", "kl", "kl_last", "clip_frac", "ev"))


def test_the_gradient_split_measures_without_changing_training():
    base = Tiny()
    plain, split = copy.deepcopy(base), copy.deepcopy(base)
    t_plain, t_split = trainer(plain, 4), trainer(split, 4)
    x = torch.randn(4, OBS, generator=torch.Generator().manual_seed(2))
    torch.manual_seed(0)
    s_plain = [t_plain.optimize(x, 0.01), t_plain.optimize(x, 0.01)]
    rng_plain = torch.get_rng_state()
    torch.manual_seed(0)
    s_split = [t_split.optimize(x, 0.01, split=True), t_split.optimize(x, 0.01)]
    assert torch.equal(rng_plain, torch.get_rng_state())
    for p, q in zip(plain.parameters(), split.parameters()):
        assert torch.equal(p, q)
    assert all(s_plain[1][k] == s_split[1][k] for k in ("pg", "vl", "ent", "kl", "kl_last", "clip_frac", "grad_norm"))
    assert all(math.isnan(s_plain[0][k]) for k in ("grad_pg", "grad_v", "grad_cos"))
    m = s_split[0]
    assert m["grad_pg"] > 0 and m["grad_v"] > 0 and m["grad_cos"] != 0 and -1 <= m["grad_cos"] <= 1


def test_the_gradient_split_falls_back_like_the_update_on_out_of_memory():
    base = Tiny()
    ref, oom = copy.deepcopy(base), copy.deepcopy(base)
    oom.oom_above = 4
    t_ref, t_oom = trainer(ref, 4), trainer(oom, 32)   # (a microbatch above the 16-row minibatch)
    x = torch.randn(4, OBS, generator=torch.Generator().manual_seed(2))
    torch.manual_seed(0)
    s_ref = t_ref.optimize(x, 0.01, split=True)
    torch.manual_seed(0)
    s_oom = t_oom.optimize(x, 0.01, split=True)
    assert oom.ooms == 3 and t_oom.cfg.microbatch_size == 4   # 32 (16 rows, the minibatch) -> 16 -> 8 -> 4
    for p, q in zip(ref.parameters(), oom.parameters()):
        assert torch.allclose(p, q, atol=1e-6)
    assert all(abs(s_ref[k] - s_oom[k]) < 1e-6 for k in ("grad_pg", "grad_v", "grad_cos"))


def test_explained_variance_is_nan_when_the_returns_do_not_vary():
    t = trainer(Tiny(), 4)
    t.buffer.r.zero_()
    t.buffer.d.fill_(1)   # every step ends its game with no reward: every return is 0
    assert math.isnan(t.optimize(torch.randn(4, OBS), 0.01)["ev"])


def test_at_microbatch_512_the_buffer_moves_to_the_cpu_first():
    t = trainer(Tiny(), 1024)
    t.buf_dev = torch.device("meta")   # stands in for the GPU: anything but "cpu"
    t.out_of_memory(1024)
    assert t.cfg.microbatch_size == 512 and t.buf_dev.type == "meta"
    t.out_of_memory(512)
    assert t.cfg.microbatch_size == 512 and t.buf_dev.type == "cpu" and t.buffer.x.device.type == "cpu"
    t.out_of_memory(512)
    assert t.cfg.microbatch_size == 256
