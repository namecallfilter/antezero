"""Profile the critic stream's learn / value-pass cost (GPU): compiled sites as in training, real states.

Per arm: fb_ms (one PPO-like train forward + backward of --micro rows), vp_s (no-grad value forward of --rows rows in
chunks of each --vp_batch), roll_ms (rollout forward of 1024 rows, critic on / off), and a torch.profiler table of the
fb step's CUDA time by op (--prof).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from antezero_agent import models

ARMS = {
    "control": None,
    "cs8_sg": dict(critic_fork=8, critic_ffn_dim=384, critic_stopgrad=True),
    "cs8_g": dict(critic_fork=8, critic_ffn_dim=384, critic_stopgrad=False),
    "cs8_sg_split": dict(critic_fork=8, critic_ffn_dim=384, critic_stopgrad=True, critic_sdpa="split"),
    "cs8_sg_mat": dict(critic_fork=8, critic_ffn_dim=384, critic_stopgrad=True, critic_sdpa="materialize"),
    "cs4_sg": dict(critic_fork=4, critic_ffn_dim=384, critic_stopgrad=True),
    "cs2_sg": dict(critic_fork=2, critic_ffn_dim=384, critic_stopgrad=True),
}


class _Ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def clock(fn, reps=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="control,cs8_sg,cs8_g,cs8_sg_split,cs8_sg_mat,cs4_sg")
    ap.add_argument("--micro", type=int, default=2048)
    ap.add_argument("--rows", type=int, default=65536)
    ap.add_argument("--vp_batch", default="8192,16384,32768")
    ap.add_argument("--prof", default="control,cs8_sg")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    from critic_bench import Data
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    import antezero_sim
    groups = antezero_sim.balatro_obs_layout()[0]
    data = Data(args.data, dev)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    x, mask, y = data.batch(data.test[:args.micro], False)
    big = data.batch(np.resize(data.test, args.rows), False)[0]
    res, prof_out = {}, []
    for arm in args.arms.split(","):
        ov = ARMS[arm]
        mc = {**ck["config"], **({"critic_stream": True, **ov} if ov else {})}
        torch.manual_seed(0)
        m = models._make(mc, groups).to(dev)
        models.Net(m, None, None).load_weights({k: t.to(dev) for k, t in ck["model"].items()})
        models._compile(m, _Ns(len_buckets=4, len_round=0, compile=True, compile_mode="default",
                               compile_act_post=True), dev)

        def fb():
            m.train()
            with torch.autocast("cuda", torch.bfloat16):
                o = m(x, extra=True)
            lp, ent = m.action_dist(o[0], o[6], mask)
            loss = (m.value_loss(o[1].float(), y).mean() - lp.float().amax(1).mean() - 0.01 * ent.float().mean())
            loss.backward()
            m.zero_grad(set_to_none=True)
        r = {"fb_ms": clock(fb) * 1e3}

        def roll(c):
            m.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                m(x[:1024], extra=True, critic=c)
        r["roll_ms"] = clock(lambda: roll(False)) * 1e3
        if ov:
            r["roll_critic_ms"] = clock(lambda: roll(True)) * 1e3
        for vb in (int(b) for b in args.vp_batch.split(",")):
            def vp():
                m.eval()
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    for s in range(0, args.rows, vb):
                        m.value(m(big[s:s + vb])[1])
            r[f"vp_s_{vb}"] = clock(vp, reps=3, warm=1)
        if arm in args.prof.split(","):
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
                for _ in range(3):
                    fb()
                torch.cuda.synchronize()
            tab = p.key_averages().table(sort_by="cuda_time_total", row_limit=30)
            prof_out.append(f"==== {arm} (3 fb steps)\n{tab}")
        res[arm] = r
        print(arm, {k: round(v, 3) for k, v in r.items()}, flush=True)
        del m
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(res, indent=1))
    Path(args.out).with_suffix(".prof.txt").write_text("\n".join(prof_out))


if __name__ == "__main__":
    main()
