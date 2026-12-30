"""Microbenchmarks of act()'s encoder on a rollout snapshot (speed_model.py snap): timings, GPU kernels, and how far the
rollout's log-probs are from the ones learn computes for the same states and actions.

    speed_act.py SNAP.pt time | prof | lp [REF.pt] ...     (several commands in one process share its compiled code)
"""
import contextlib
import os
import sys

import torch

from speed_model import Parts, compare, timeit


class Act(Parts):
    def setup(self):
        """The packed encoder's inputs in each bucket of one act() (and its outputs)."""
        self.calls, enc, fns = [], self.m.enc, self.m.rows_fn
        name = "packed_act" if getattr(self.m, "act_encoder", False) else "packed"
        f = getattr(enc, name)
        self.m.eval()
        self.m.rows_fn = None

        def rec(*a):
            self.calls.append(a)
            return f(*a)
        setattr(enc, name, rec)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            self.m(self.act_in[0], extra=True)
        delattr(enc, name)
        self.m.rows_fn = fns
        self.f = torch.compile(getattr(enc, name), dynamic=True)
        print("buckets (tokens, rows, read tokens):",
              [(a[0].shape[0], a[1].shape[0] - 1, a[3].shape[0], str(a[0].dtype)) for a in self.calls], flush=True)

    def enc_act(self):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for a in self.calls:
                self.f(*a)

    def lp(self, ref=None):
        """Log-probs and values of one act() against evaluate_actions on the same rows, actions and picks."""
        m, (x, mask, spec, hctx, hnp) = self.m, self.act_in
        torch.manual_seed(0)
        m.eval()
        a, lp, v, pk, sp, pm = m.act(x, mask, spec, hctx, hnp, amp=True)
        m.train()
        with torch.no_grad():
            lp2, v2, _ = m.evaluate_actions(x, mask, a, sp, pk, pm, amp=True, pick_fn=self.algo.pick_train)
        v2 = m.value(v2)
        d = (lp - lp2).abs()
        print(f"rollout vs learn log-prob: mean {float(d.mean()):.3g} p99 {float(d.quantile(.99)):.3g} max {float(d.max()):.3g}"
              f"; approx KL {float(((lp2 - lp).exp() - 1 - (lp2 - lp)).mean()):.3g}"
              f"; value mean {float((v - v2).abs().mean()):.3g} max {float((v - v2).abs().max()):.3g}", flush=True)


def main():
    p, cmds = Act(sys.argv[1]), sys.argv[2:]
    p.setup()
    for c in cmds:
        if c == "time":
            for n in ("act", "act_fwd", "enc_act", "act_post", "noenc_act"):
                with contextlib.suppress(AttributeError) if n == "noenc_act" else contextlib.nullcontext():
                    timeit(n, getattr(p, n), warm=6, n=40)
        elif c == "ab":
            for enc, k in ((False, 4), (False, 2), (True, 4), (True, 2), (False, 4), (True, 2)):
                p.m.act_encoder, p.m.act_buckets = enc, k
                timeit(f"act, act_encoder={int(enc)} act_buckets={k}", p.act, warm=8, n=60)
                p.lp()
        elif c == "lp":
            p.lp()
        elif c == "prof":
            from torch.profiler import ProfilerActivity, profile
            for name in ("enc_act", "act"):
                fn = getattr(p, name)
                for _ in range(5):
                    fn()
                with profile(activities=[ProfilerActivity.CUDA]) as pr:
                    for _ in range(4):
                        fn()
                    torch.cuda.synchronize()
                ev = {}
                for e in pr.events():
                    if e.device_type == torch.autograd.DeviceType.CUDA:
                        t = ev.setdefault(e.name.split("(")[0][-120:], [0, 0])
                        t[0] += e.device_time / 4e3
                        t[1] += 1
                print(f"-- {name}: GPU kernel time {sum(t for t, _ in ev.values()):.2f} ms per call")
                for k, (t, c_) in sorted(ev.items(), key=lambda kv: -kv[1][0])[:int(os.environ.get("TOP", 30))]:
                    print(f"{t:8.3f} ms x{c_ / 4:<6.1f} {k}")


if __name__ == "__main__":
    main()
