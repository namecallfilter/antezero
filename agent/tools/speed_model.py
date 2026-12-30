"""Microbenchmarks of the model outside the encoder, on a snapshot of a real rollout (profiling only).

    speed_model.py snap OUT.pt N_UPDATES <train args>     train N updates, then save rows of its batch + act inputs
    speed_model.py time SNAP.pt [part ...]                ms per part (all parts by default)
    speed_model.py eq SNAP.pt REF.pt                      outputs + gradients: write REF, or compare with it
    speed_model.py prof SNAP.pt learn|act                 top GPU kernels of that part (torch.profiler)
"""
import os
import sys
import time
import types

import torch

N_ROWS = 16384


def snap(out, n_upd, argv):
    from antezero_agent import algorithms, train
    from antezero_agent.algorithms.collector import Collector
    holder = {}
    make = algorithms.make
    init = Collector.__init__

    def init2(self, *a, **k):
        init(self, *a, **k)
        holder["col"] = self

    def make2(cfg, net, dev):
        if os.environ.get("INIT"):   # (trained weights, where name and shape match: realistic games and lengths)
            sd, own = torch.load(os.environ["INIT"], map_location=dev)["model"], net.model.state_dict()
            sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
            print("init", len(sd), "of", len(own), [k for k in own if k not in sd], flush=True)
            net.model.load_state_dict(sd, strict=False)
        algo = make(cfg, net, dev)
        batch = algo.batch
        count = [0]

        def batch2(last_x):
            b, rows = batch(last_x)
            count[0] += 1
            if count[0] == n_upd:
                g = torch.Generator().manual_seed(0)
                j = torch.randperm(len(b.x), generator=g)[:N_ROWS].to(b.x.device)
                x, mask, spec, hctx, hnp = holder["col"].inputs
                torch.save({"argv": argv, "groups": holder["col"].env.groups,
                            "batch": {k: v[j].cpu() for k, v in b._asdict().items()},
                            "model": {k: v.cpu() for k, v in net.model.state_dict().items()},
                            "act": (x.cpu(), mask.cpu(), spec.cpu(), hctx.cpu(), hnp.copy())}, out)
                print("snapshot", out, flush=True)
                raise SystemExit(0)
            return b, rows
        algo.batch = batch2
        return algo
    algorithms.make = make2
    Collector.__init__ = init2
    train.main(argv)


def load(path):
    from antezero_agent import algorithms, models
    from antezero_agent.algorithms.anneal import AnnealBatch
    from antezero_agent.config import parse
    s = torch.load(path, weights_only=False)
    cfg = parse(s["argv"])
    dev = torch.device("cuda")
    torch.manual_seed(0)
    net = models.build(cfg, s["groups"], dev)
    net.model.load_state_dict(s["model"])
    algo = algorithms.make(cfg, net, dev)
    algo.amp, algo.buf_dev, algo.alpha = True, dev, 0.5
    algo.buffer = types.SimpleNamespace(n_src=2, has_aux_win=False)
    algo._vl_heads = torch.zeros(3, device=dev)
    b = AnnealBatch(**{k: v.to(dev) for k, v in s["batch"].items()})
    act = tuple(t.to(dev) for t in s["act"][:4]) + (s["act"][4],)
    return cfg, net, algo, b, act


def timeit(name, fn, warm=4, n=24):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    print(f"{name:34s} median {ts[len(ts) // 2]:8.3f} ms   min {ts[0]:8.3f}", flush=True)
    return ts[len(ts) // 2]


class Ident(torch.nn.Module):
    def forward(self, x, src_key_padding_mask=None, **_):
        return x

    def packed(self, x, off, qoff, qidx):
        return x.index_select(0, qidx)

    packed_act = packed

    def prepare_act(self):
        return True


class Parts:
    def __init__(self, path):
        self.cfg, self.net, self.algo, self.b, self.act_in = load(path)
        self.m, self.k = self.net.model, 0
        self.a = self.algo.mb_adv(self.b, torch.arange(4096, device="cuda"))

    def rows(self, n):
        i = self.k * n % N_ROWS
        self.k += 1
        return torch.arange(i, i + n, device="cuda")

    def learn(self):
        """one minibatch of 4096: forwards + backwards"""
        self.m.train()
        self.algo._minibatch(self.rows(4096), self.a, self.b, 0.01, self.cfg.vf_coef)

    def opt(self):
        torch.nn.utils.clip_grad_norm_(self.m.parameters(), 4.0)
        self.algo.opt.step()

    def table(self):
        self.m.train()
        w = self.m.entity_encoder.table()
        w.backward(torch.ones_like(w))

    def act(self):
        self.m.eval()
        with torch.no_grad():
            return self.m.act(*self.act_in, amp=True)

    def act_fwd(self):
        self.m.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            return self.m(self.act_in[0], extra=True)

    def capture(self, j):
        """evaluate_actions' picker inputs and the encoder's inputs for rows j."""
        cap, m = {"enc": []}, self.m
        m.train()
        fns, m.rows_fn, enc = m.rows_fn, None, m.enc.forward

        def enc2(x, *a, **k):
            cap["enc"].append((x.detach(), a, k))
            return enc(x, *a, **k)
        m.enc.forward = enc2
        with torch.no_grad():
            m.evaluate_actions(self.b.x[j], self.b.mask[j], self.b.actions[j], self.b.specs[j], self.b.picks[j],
                               self.b.pick_masks[j], amp=True,
                               pick_fn=lambda *a, **k: cap.update(pick=(a, k)) or m.pick_cards(*a, **k))
        m.enc.forward, m.rows_fn = enc, fns
        return cap

    def setup_split(self):
        self.cap = self.capture(self.rows(2048))
        self.cenc = torch.compile(lambda x, *a, **k: self.m.enc(x, *a, **k), dynamic=True)

    def encoder(self):
        """the encoder alone, fwd + bwd, both microbatches of a minibatch (same rows twice)"""
        self.m.train()
        for _ in range(2):
            for x, a, k in self.cap["enc"]:
                with torch.autocast("cuda", torch.bfloat16):
                    h = self.cenc(x.requires_grad_(True), *a, **k)
                h.backward(torch.ones_like(h))

    def pick(self):
        self.m.train()
        a, k = self.cap["pick"]
        a = tuple(t.detach().requires_grad_(True) if i < 2 else t for i, t in enumerate(a))
        k = {**k, "joker_h": k["joker_h"].detach().requires_grad_(True)}
        for _ in range(2):
            with torch.autocast("cuda", torch.bfloat16):
                _, lp, ent = self.algo.pick_train(*a, **k)
            (lp.sum() + ent.sum()).backward()

    def act_post(self):
        """the rollout's compiled sampling after the encoder (heads, action, maskers, 5 pick steps)"""
        from antezero_agent.models import hand_select as HS
        self.m.eval()
        _, mask, spec, hctx, hnp = self.act_in
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            if not hasattr(self, "aout"):
                self.aout = self.m(self.act_in[0], extra=True)
            o, tab = self.aout, HS.straight_table(mask.device, HS.straight_modes(hnp))
            return self.m.act_post_fn(o[0], o[1], o[2], o[3], o[4][0], o[4][1], o[5], o[6], mask, spec, hctx, *tab)

    def action_dist(self):
        """eager action_dist + entropy, fwd + bwd, for a minibatch"""
        b = self.b
        for _ in range(2):
            j = self.rows(2048)
            lg = torch.zeros(2048, b.mask.shape[1], device="cuda", requires_grad=True)
            ro = torch.zeros(2048, self.m.d, device="cuda", requires_grad=True)
            with torch.autocast("cuda", torch.bfloat16):
                lp, ent = self.m.action_dist(lg, ro, b.mask[j])
            (lp.gather(1, b.actions[j][:, None]).sum() + ent.sum()).backward()

    def _noenc(self, name, train, fn):
        """fn with the encoder replaced by the identity (its own compiled forward)."""
        from antezero_agent import speed
        m = self.m
        if not hasattr(self, name):
            setattr(self, name, speed.CompiledSite(name, m._rows))
        enc, fns = m.enc, m.rows_fn
        m.enc, m.rows_fn = Ident(), {train: getattr(self, name)}
        m.train(train)
        try:
            fn(m)
        finally:
            m.enc, m.rows_fn = enc, fns

    def noenc_learn(self):
        """forward() without its encoder (tokens, bucketing, heads), fwd + bwd, for a minibatch"""
        def f(m):
            for _ in range(2):
                with torch.autocast("cuda", torch.bfloat16):
                    o = m(self.b.x[self.rows(2048)], extra=True)
                sum(t.float().sum() for t in (o[0], o[1], o[2], o[3], o[5], o[6])).backward()
        self._noenc("fwd_noenc_train", True, f)

    def noenc_act(self):
        def f(m):
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                m(self.act_in[0], extra=True)
        self._noenc("fwd_noenc_roll", False, f)

    def plan(self):
        """row_lens, the bucket plan (its GPU -> CPU sync) and the row gathers, for a minibatch"""
        for _ in range(2):
            x = self.b.x[self.rows(2048)]
            lens = self.m.row_lens(x)
            torch.bincount(lens, minlength=200).tolist()
            x.index_select(0, torch.argsort(lens, stable=True))


def grads(p):
    """evaluate_actions' outputs and the loss gradients for the snapshot's first 2048 rows."""
    m, j, b, a = p.m, torch.arange(2048, device="cuda"), p.b, p.a[:2048]
    m.train()
    m.zero_grad(set_to_none=True)
    lp, v, ent = m.evaluate_actions(b.x[j], b.mask[j], b.actions[j], b.specs[j], b.picks[j], b.pick_masks[j],
                                    amp=True, pick_fn=p.algo.pick_train)
    r = (lp - b.logp[j]).exp()
    vl = p.algo.value_term(v, b, j, 2048)
    (torch.max(-a * r, -a * r.clamp(0.8, 1.2)).sum() / 2048 + p.cfg.vf_coef * vl - 0.01 * ent / 2048).backward()
    out = {"lp": lp.detach().float(), "v": v.detach().float(), "ent": ent.detach().float() / 2048}
    return {**out, **{"g." + n: q.grad.float().clone() for n, q in m.named_parameters() if q.grad is not None}}


def pick_grads(p, a, k, amp):
    """The picker alone on saved inputs (compiled under bf16 autocast, or eager float32): outputs and gradients."""
    m = p.m
    m.zero_grad(set_to_none=True)
    a = tuple(t.detach().requires_grad_(True) if i < 2 else t for i, t in enumerate(a))
    k = {**k, "joker_h": k["joker_h"].detach().requires_grad_(True)}
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        _, lp, ent = (p.algo.pick_train if amp else m.pick_cards)(*a, **k)
    (lp.sum() + ent.sum()).backward()
    out = {"lp": lp.detach().float(), "v": torch.zeros(1, device="cuda"), "ent": ent.detach().float(),
           "g.hand_h": a[0].grad, "g.sel_h": a[1].grad, "g.joker_h": k["joker_h"].grad}
    return {**out, **{"g." + n: q.grad.float().clone() for n, q in m.named_parameters() if q.grad is not None}}


def compare(a, b, title):
    """Largest differences; gradients relative to the parameter's own gradient norm."""
    print(f"== {title}: keys equal {a.keys() == b.keys()}")
    for k in ("lp", "v", "ent"):
        print(f"  {k}: max abs diff {float((a[k] - b[k]).abs().max()):.3g}, mean {float((a[k] - b[k]).abs().mean()):.3g}")
    ks = [k for k in a if k.startswith("g.") and k in b]
    fa, fb = (torch.cat([t[k].flatten() for k in ks]) for t in (a, b))
    print(f"  all gradients: relative diff {float((fa - fb).norm() / fa.norm()):.3g}, norm {float(fa.norm()):.4g}")
    rel = sorted(((float((a[k] - b[k]).norm() / a[k].norm().clamp_min(1e-12)), k) for k in ks), reverse=True)
    print("  worst:", ", ".join(f"{k} {r:.2g}" for r, k in rel[:6]), flush=True)


def main():
    cmd, path = sys.argv[1:3]
    if cmd == "snap":
        return snap(path, int(sys.argv[3]), sys.argv[4:])
    p = Parts(path)
    if cmd == "eq":   # eq SNAP REF.pt: write REF if missing, else compare with it
        ref = sys.argv[3]
        to = lambda o, d: {k: to(v, d) for k, v in o.items()} if isinstance(o, dict) else (   # noqa: E731
            type(o)(to(v, d) for v in o) if isinstance(o, (tuple, list)) else o.to(d) if torch.is_tensor(o) else o)
        r = to(torch.load(ref), "cuda") if os.path.exists(ref) else None
        inp = r["inp"] if r else p.capture(torch.arange(2048, device="cuda"))["pick"]
        grads(p)
        cur = {"full step": grads(p), "picker, compiled bf16": pick_grads(p, *inp, True),
               "picker, eager float32": pick_grads(p, *inp, False)}
        compare(cur["full step"], grads(p), "full step, this code twice (noise)")
        compare(cur["picker, compiled bf16"], pick_grads(p, *inp, True), "picker compiled, this code twice (noise)")
        for name, g in cur.items() if r else ():
            compare(r[name], g, f"{name}, against {ref}")
        if not r:
            torch.save(to({**cur, "inp": inp}, "cpu"), ref)
        return None
    p.setup_split()
    if cmd == "time":
        for x, a, k in p.cap["enc"]:
            print("bucket", tuple(x.shape))
        sp = p.b.specs
        print("rows whose action picks cards: learn", float(((sp[:, 0] >= 0) & (sp[:, 2] >= 0)).float().mean()),
              " picks by row count 0..5:", torch.bincount((p.b.picks >= 0).sum(1), minlength=6).tolist())
        for name in sys.argv[3:] or ["learn", "encoder", "pick", "table", "plan", "opt", "act", "act_fwd", "act_post",
                                    "action_dist", "noenc_learn", "noenc_act"]:
            timeit(name, getattr(p, name))
        from antezero_agent import speed
        print(speed.summary())
        print("peak GB", torch.cuda.max_memory_allocated() / 2**30)
        return None
    from torch.profiler import ProfilerActivity, profile
    fn = getattr(p, sys.argv[3])
    for _ in range(6):
        fn()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as pr:
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
    ev = {}
    for e in pr.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            t = ev.setdefault(e.name[:150], [0, 0])
            t[0] += e.device_time / 4e3
            t[1] += 1
    rt = {}
    for e in pr.events():
        if e.device_type == torch.autograd.DeviceType.CPU and ("ynchronize" in e.name or "emcpy" in e.name
                                                              or e.name in ("aten::item", "aten::nonzero", "cudaLaunchKernel")):
            t = rt.setdefault(e.name, [0, 0])
            t[0] += e.cpu_time / 4e3
            t[1] += 1
    print("host:", {k: (round(t, 3), c / 4) for k, (t, c) in rt.items()})
    tot = sum(v[0] for v in ev.values())
    print(f"GPU kernel time per call: {tot:.2f} ms")
    for k, (t, c) in sorted(ev.items(), key=lambda kv: -kv[1][0])[:int(os.environ.get("TOP", 60))]:
        print(f"{t:8.3f} ms {100 * t / tot:5.1f}% x{c / 4:<6.1f} {k}")


if __name__ == "__main__":
    main()
