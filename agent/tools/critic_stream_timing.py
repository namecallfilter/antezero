"""Critic stream timing (GPU): per arm, with the trainer's compiled sites (compile=1, len_buckets 4, bf16) on real
states of a critic_data.py file:
- roll_ms: the rollout forward (no grad, extra=True, critic off: what act() runs) of --roll_batch rows,
- roll_critic_ms: the same with the critic stream on (the critic_rollout=1 alternative),
- vpass_s: PPO's value pass, the no-grad forward with the critic of --update_rows rows in --vp_batch chunks,
- fb_ms: a PPO-like training forward + backward of --micro rows (action log-probs + entropy + value loss),
and the estimated PPO sps at 117e's split (--t_roll s rollout, --t_learn s learn per --update_rows-step update):
    rollout = t_roll (+ steps per env x (roll_critic_ms - roll_ms of control) with critic_rollout=1)
    learn = t_learn + microbatches x (fb_ms - fb_ms of control) (+ vpass_s with the value pass).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from antezero_agent import models
from antezero_agent import speed as SP

ARMS = {
    "control": {},
    "cs8_1x_sh_sg": dict(critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=True),
    "cs8_1x_sh_g": dict(critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=False),
    "cs4_1x_sh_sg": dict(critic_fork=4, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=True),
    "cs4_1x_sh_g": dict(critic_fork=4, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=False),
    "cs2_1x_sh_sg": dict(critic_fork=2, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=True),
    "cs8_4x_sh_sg": dict(critic_fork=8, critic_ffn_dim=1536, critic_attn_map="shared", critic_stopgrad=True),
    "cs4_4x_sh_sg": dict(critic_fork=4, critic_ffn_dim=1536, critic_attn_map="shared", critic_stopgrad=True),
    "cs8_1x_own_sg": dict(critic_fork=8, critic_ffn_dim=384, critic_attn_map="own", critic_stopgrad=True),
    "cs8_4x_own_sg": dict(critic_fork=8, critic_ffn_dim=1536, critic_attn_map="own", critic_stopgrad=True),
    "cs8_4x_own_g": dict(critic_fork=8, critic_ffn_dim=1536, critic_attn_map="own", critic_stopgrad=False),
    # how the shared map is applied (fused: one SDPA call on [V_a, V_c]; split: two calls; materialize: P once)
    "cs8_1x_sh_g_split": dict(critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=False,
                              critic_sdpa="split"),
    "cs8_1x_sh_g_mat": dict(critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=False,
                            critic_sdpa="materialize"),
    "cs8_1x_sh_sg_mat": dict(critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared", critic_stopgrad=True,
                             critic_sdpa="materialize"),
}


class _Ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def build(ck, groups, dev, ov):
    mc = {**ck["config"], **({"critic_stream": True, **ov} if ov else {})}
    m = models._make(mc, groups).to(dev)
    models.Net(m, None, None).load_weights({k: t.to(dev) for k, t in ck["model"].items()})
    _, pick_train = models._compile(m, _Ns(len_buckets=4, len_round=0, compile=True, compile_mode="default",
                                           compile_act_post=True), dev)
    return m


def clock(fn, reps, warm):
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
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--roll_batch", type=int, default=1024)
    ap.add_argument("--micro", type=int, default=2048)
    ap.add_argument("--update_rows", type=int, default=65536)
    ap.add_argument("--vp_batch", default="8192,2048")
    ap.add_argument("--steps_per_env", type=int, default=64)
    ap.add_argument("--t_roll", type=float, default=1.49)
    ap.add_argument("--t_learn", type=float, default=3.20)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from critic_bench import Data   # (the benchmark's data reader)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    import antezero_sim
    groups = antezero_sim.balatro_obs_layout()[0]
    data = Data(args.data, dev)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    rows = data.test[:max(args.micro, args.roll_batch)]
    x, mask, y = data.batch(rows, False)
    xr = x[:args.roll_batch]
    xm, mm, ym = x[:args.micro], mask[:args.micro], y[:args.micro]
    big = data.batch(np.resize(data.test, args.update_rows), False)[0]
    res = {}
    for arm in args.arms.split(","):
        ov = ARMS[arm]
        torch.manual_seed(0)
        m = build(ck, groups, dev, ov)
        r = {"params": int(sum(p.numel() for p in m.parameters())),
             "critic_params": int(sum(p.numel() for n, p in m.named_parameters() if n.startswith("cstream.")))}

        def roll(critic):
            m.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                m(xr, extra=True, critic=critic)
        r["roll_ms"] = clock(lambda: roll(False), args.reps, 5) * 1e3
        if ov:
            r["roll_critic_ms"] = clock(lambda: roll(True), args.reps, 5) * 1e3
            for vb in (int(b) for b in args.vp_batch.split(",")):
                def vpass():
                    m.eval()
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        for s in range(0, args.update_rows, vb):
                            m.value(m(big[s:s + vb])[1])
                r[f"vpass_s_{vb}"] = clock(vpass, max(3, args.reps // 4), 2)

        def fb():
            m.train()
            with torch.autocast("cuda", torch.bfloat16):
                o = m(xm, extra=True)
            lp, ent = m.action_dist(o[0], o[6], mm)
            a = lp.float().argmax(1)
            loss = (m.value_loss(o[1].float(), ym).mean() - lp.float().gather(1, a[:, None]).mean()
                    - 0.01 * ent.float().mean())
            loss.backward()
            m.zero_grad(set_to_none=True)
        r["fb_ms"] = clock(fb, args.reps, 5) * 1e3
        r["mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        torch.cuda.reset_peak_memory_stats()
        r["compile"] = SP.summary()
        res[arm] = r
        print(arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "compile"},
              flush=True)
        del m
        torch.cuda.empty_cache()
    ctl = res.get("control")
    if ctl:
        n_micro = args.update_rows // args.micro
        base = args.update_rows / (args.t_roll + args.t_learn)
        for arm, r in res.items():
            learn = args.t_learn + n_micro * (r["fb_ms"] - ctl["fb_ms"]) / 1e3
            if arm == "control":
                r["sps_est"] = base
                continue
            vp = min(v for k, v in r.items() if k.startswith("vpass_s_"))
            r["sps_est_value_pass"] = args.update_rows / (args.t_roll + learn + vp)
            roll = args.t_roll + args.steps_per_env * (r["roll_critic_ms"] - ctl["roll_ms"]) / 1e3
            r["sps_est_critic_in_rollout"] = args.update_rows / (roll + learn)
            r["pct_of_control"] = 100 * max(r["sps_est_value_pass"], r["sps_est_critic_in_rollout"]) / base
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
