"""Offline critic benchmark: train value functions of several designs on a frozen policy's rollouts (critic_data.py)
against the Monte Carlo 0/1 win outcome, with the same data, batches, steps and evaluation states, and rank them on
held-out games (split by game: game k is held out iff k % 5 == 0).

Every arm but `sep_d256` starts from the policy checkpoint (its trunk, readout and value head; new critic parameters
from load_weights' rules). Reported per arm: held-out Brier, log-loss, explained variance and a 10-bin reliability
table, overall and by ante, at the start and the end; the policy drift (mean KL of the top-level action distribution,
before || after, on held-out states) for arms whose value loss reaches the policy's parameters; the train step time.
--timing: instead, forward / forward+backward time of each arm's model on PPO-shaped batches.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from antezero_agent import models

ARMS = {
    "control": {},
    "control_frozen": {},                 # (only the value head trains)
    "value_token": dict(readout_tokens=2, readout_mode="value_token"),
    "B1": dict(critic_expert=True),
    "B2": dict(critic_expert=True, critic_kv_stopgrad=True),
    "B2_add": dict(critic_expert=True, critic_kv_stopgrad=True, critic_ffn="add"),
    "B1_add": dict(critic_expert=True, critic_ffn="add"),
    "sep_qo": dict(critic_expert=True, critic_kv_stopgrad=True, critic_attn="own_qo"),
    "B3": dict(critic_expert=True, critic_kv_stopgrad=True, critic_privileged=True),
    "B3_grad": dict(critic_expert=True, critic_privileged=True),
    "sep_qo_priv": dict(critic_expert=True, critic_kv_stopgrad=True, critic_attn="own_qo", critic_privileged=True),
    "sep_own": dict(critic_expert=True, critic_kv_stopgrad=True, critic_attn="own"),
    "sep_d256": "d256",
    # the critic stream (critic_stream; models/critic_stream.py): cs<fork>_<ffn x d>_<attention map>_<sg: stopgrad | g>
    "cs8_1x_sh_sg": dict(critic_stream=True, critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared",
                         critic_stopgrad=True),
    "cs8_1x_sh_g": dict(critic_stream=True, critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared",
                        critic_stopgrad=False),
    "cs4_1x_sh_sg": dict(critic_stream=True, critic_fork=4, critic_ffn_dim=384, critic_attn_map="shared",
                         critic_stopgrad=True),
    "cs2_1x_sh_sg": dict(critic_stream=True, critic_fork=2, critic_ffn_dim=384, critic_attn_map="shared",
                         critic_stopgrad=True),
    "cs8_4x_own_sg": dict(critic_stream=True, critic_fork=8, critic_ffn_dim=1536, critic_attn_map="own",
                          critic_stopgrad=True),
}
N_ACT = 152


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Data:
    def __init__(self, path, dev):
        d = np.load(path)
        self.dev = dev
        self.x_dim, self.p_dim = int(d["x_dim"]), int(d["p_dim"])
        self.x_ptr = np.concatenate([[0], np.cumsum(d["x_len"])]).astype(np.int64)
        self.p_ptr = np.concatenate([[0], np.cumsum(d["p_len"])]).astype(np.int64)
        self.x_idx, self.x_val = d["x_idx"], d["x_val"]   # (int16 column indices: widened per batch)
        self.p_idx, self.p_val = d["p_idx"], d["p_val"]
        self.mask = d["mask"]
        self.game, self.ante, self.v0 = d["game"], d["ante"], d["v"]
        self.won = d["g_won"].astype(np.float32)
        self.y = self.won[self.game]
        self.n = len(self.game)
        test, valid = self.game % 5 == 0, self.game % 5 == 1   # (held out by game; valid: early stopping only)
        self.test, self.valid = np.flatnonzero(test), np.flatnonzero(valid)
        self.train = np.flatnonzero(~test & ~valid)

    @staticmethod
    def _dense(ptr, idx, val, rows, dim):
        lens = ptr[rows + 1] - ptr[rows]
        tot = int(lens.sum())
        start = np.repeat(ptr[rows] - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        pos = start + np.arange(tot)
        out = np.zeros((len(rows), dim), np.float32)
        out[np.repeat(np.arange(len(rows)), lens), idx[pos].astype(np.int64)] = val[pos]
        return out

    def batch(self, rows, priv):
        x = self._dense(self.x_ptr, self.x_idx, self.x_val, rows, self.x_dim)
        if priv:
            x = np.concatenate([x, self._dense(self.p_ptr, self.p_idx, self.p_val, rows, self.p_dim)], 1)
        x = torch.from_numpy(x)
        x = x.pin_memory().to(self.dev, non_blocking=True) if self.dev.type == "cuda" else x.to(self.dev)
        m = torch.from_numpy(np.unpackbits(self.mask[rows], axis=1)[:, :N_ACT].astype(bool)).to(self.dev)
        return x, m, torch.from_numpy(self.y[rows]).to(self.dev)


def build(arm, ck, groups, dev, embed256):
    ov = ARMS[arm]
    if ov == "d256":
        mc = {**ck["config"], "d_model": 256, "layers": 6, "heads": 8}
        torch.manual_seed(0)
        m = models._make(mc, groups).to(dev)
        models.copy_text_embeddings(m, embed256, dev)
        return m
    m = models._make({**ck["config"], **ov}, groups).to(dev)
    models.Net(m, None, None).load_weights({k: t.to(dev) for k, t in ck["model"].items()})
    return m


def stopgrad(m):
    """Whether the model's critic (expert or stream) sends no value gradient into the policy."""
    c = getattr(m, "critic", None) or getattr(m, "cstream", None)
    return c is not None and c.stopgrad


def trainable(arm, m):
    """The parameters the value loss trains (and reaches): all, the value head only (control_frozen), or the value
    parameters (critic expert / stream with stopgrad: nothing else gets a gradient)."""
    if arm == "control_frozen" or stopgrad(m):
        names = [n for n, _ in m.named_parameters() if models.is_value_param(n, m)]
    else:
        names = [n for n, _ in m.named_parameters()]
    keep = set(names)
    for n, p in m.named_parameters():
        p.requires_grad_(n in keep)
    return [p for n, p in m.named_parameters() if n in keep]


def predict(m, data, rows, bs=1024, policy=False):
    m.eval()
    ps, lps = [], []
    with torch.no_grad():
        for s in range(0, len(rows), bs):
            x, mask, _ = data.batch(rows[s:s + bs], m.n_priv > 0)
            with torch.autocast("cuda", torch.bfloat16):
                out = m(x, extra=policy)
            ps.append(m.value(out[1]).float().clamp(0, 1).cpu())
            if policy:
                lp, _ = m.action_dist(out[0], out[6], mask)
                lps.append(lp.float().cpu())
    return torch.cat(ps).numpy(), (torch.cat(lps) if policy else None)


def metrics(p, y, ante):
    def one(sel):
        pp, yy = p[sel], y[sel]
        if len(yy) == 0:
            return None
        pc = np.clip(pp, 1e-4, 1 - 1e-4)
        var = yy.var()
        return dict(n=int(len(yy)), base=float(yy.mean()), brier=float(((pp - yy) ** 2).mean()),
                    logloss=float(-(yy * np.log(pc) + (1 - yy) * np.log(1 - pc)).mean()),
                    ev=float(1 - ((yy - pp) ** 2).mean() / var) if var > 0 else float("nan"))
    out = {"all": one(np.ones(len(y), bool))}
    for a in range(1, 9):
        out[f"ante{a}"] = one((np.maximum(ante, 1) == a))
    bins = np.minimum((p * 10).astype(int), 9)
    out["reliability"] = [dict(bin=b, n=int((bins == b).sum()), p=float(p[bins == b].mean()) if (bins == b).any()
                               else None, y=float(y[bins == b].mean()) if (bins == b).any() else None)
                          for b in range(10)]
    out["ece"] = float(sum(abs(r["p"] - r["y"]) * r["n"] for r in out["reliability"] if r["n"]) / len(y))
    return out


def run_arm(arm, args, data, ck, groups, dev):
    m = build(arm, ck, groups, dev, args.embed256)
    params = trainable(arm, m)
    reaches_policy = arm != "control_frozen" and not stopgrad(m)
    drift_rows = data.test[:args.drift_states]
    res = {"arm": arm, "params_trained": int(sum(p.numel() for p in params)),
           "params_total": int(sum(p.numel() for p in m.parameters()))}
    p0, _ = predict(m, data, data.test)
    res["start"] = metrics(p0, data.y[data.test], data.ante[data.test])
    pv0, _ = predict(m, data, data.valid)
    res["best_valid"], res["best"] = (float(((pv0 - data.y[data.valid]) ** 2).mean()), 0), res["start"]
    lp0 = predict(m, data, drift_rows, policy=True)[1] if reaches_policy and arm != "sep_d256" else None
    lr = args.lr_scratch if arm == "sep_d256" else args.lr
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, s / args.steps)))))
    order = np.random.default_rng(0).permutation(np.resize(data.train, args.steps * args.batch))
    times, losses = [], []
    m.train()
    for s in range(args.steps):
        rows = np.sort(order[s * args.batch:(s + 1) * args.batch])
        x, _, y = data.batch(rows, m.n_priv > 0)
        _sync()
        t0 = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16):
            _, v = m(x)
        loss = m.value_loss(v.float(), y).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        _sync()
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
        if (s + 1) in args.eval_at or s + 1 == args.steps:
            pv, _ = predict(m, data, data.valid)
            vb = float(((pv - data.y[data.valid]) ** 2).mean())
            pm, _ = predict(m, data, data.test)
            e = metrics(pm, data.y[data.test], data.ante[data.test])
            prev = res["curve"][-1]["step"] if res.get("curve") else 0
            res.setdefault("curve", []).append({"step": s + 1, "train_ce": float(np.mean(losses[prev:])),
                                                "valid_brier": vb, **e["all"]})
            if vb < res.get("best_valid", (np.inf,))[0]:   # (early stopping on the validation games)
                res["best_valid"] = (vb, s + 1)
                res["best"] = e
            print(f"{arm} eval step {s + 1}: valid {vb:.5f} test brier {e['all']['brier']:.5f}", flush=True)
            m.train()
        if (s + 1) % 500 == 0:
            print(f"{arm} step {s + 1}: loss {np.mean(losses[-500:]):.4f}, {np.mean(times[-500:]) * 1e3:.1f} ms/step",
                  flush=True)
    p1, _ = predict(m, data, data.test)
    res["end"] = metrics(p1, data.y[data.test], data.ante[data.test])
    res["train_ms_per_step"] = float(np.median(times[50:]) * 1e3)
    res["train_loss_last500"] = float(np.mean(losses[-500:]))
    if lp0 is not None:
        lp1 = predict(m, data, drift_rows, policy=True)[1]
        p_0 = lp0.exp()
        kl = (p_0 * (lp0 - lp1)).masked_fill(lp0 < -1e8, 0).sum(-1)
        res["policy_kl"] = dict(mean=float(kl.mean()), p99=float(kl.quantile(0.99)), max=float(kl.max()))
    np.save(Path(args.out_dir) / f"pred_{arm}.npy", p1)
    del m, opt
    torch.cuda.empty_cache()
    return res


def timing(args, data, ck, groups, dev):
    """Forward (no grad, rollout-like) and forward + backward (value loss + a policy-logit term, PPO-like) time per
    batch of each arm's model, eager bf16, every parameter trainable."""
    rows = data.test[:args.time_batch]
    out = {}
    for arm in args.arms.split(","):
        m = build(arm, ck, groups, dev, args.embed256)
        x, mask, y = data.batch(rows, m.n_priv > 0)
        fw, fb = [], []
        for it in range(25):
            _sync()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                m.eval()
                m(x, extra=True)
            _sync()
            t1 = time.perf_counter()
            m.train()
            with torch.autocast("cuda", torch.bfloat16):
                o = m(x, extra=True)
            lp, _ = m.action_dist(o[0], o[6], mask)
            loss = m.value_loss(o[1].float(), y).mean() - (lp.exp() * lp).masked_fill(~mask, 0).sum(-1).mean()
            loss.backward()
            m.zero_grad(set_to_none=True)
            _sync()
            t2 = time.perf_counter()
            if it >= 5:
                fw.append(t1 - t0), fb.append(t2 - t1)
        out[arm] = dict(fwd_ms=float(np.median(fw) * 1e3), fwd_bwd_ms=float(np.median(fb) * 1e3),
                        params=int(sum(p.numel() for p in m.parameters())))
        print(arm, out[arm], flush=True)
        del m
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_scratch", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--drift_states", type=int, default=8192)
    ap.add_argument("--embed256", default="data/text_embeddings_256_v2.pt")
    ap.add_argument("--eval_at", default="500,1000,2000", help="steps with an extra held-out evaluation")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--device", default="cuda", help="(cpu: a smoke test of the pipeline)")
    ap.add_argument("--time_batch", type=int, default=2048)
    args = ap.parse_args()
    args.eval_at = {int(t) for t in args.eval_at.split(",") if t}
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = Data(args.data, dev)
    import antezero_sim
    groups = antezero_sim.balatro_obs_layout()[0]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    print(f"{data.n} states, train {len(data.train)} / valid {len(data.valid)} / test {len(data.test)}; win rate (states) {data.y.mean():.3f}, "
          f"(games) {data.won.mean():.3f}", flush=True)
    if args.timing:
        (out_dir / "timing.json").write_text(json.dumps(timing(args, data, ck, groups, dev), indent=1))
        return
    v0 = np.clip(data.v0[data.test], 0, 1)
    base = {"arm": "rollout_value_117e", "end": metrics(v0, data.y[data.test], data.ante[data.test])}
    (out_dir / "rollout_value.json").write_text(json.dumps(base, indent=1))
    for arm in args.arms.split(","):
        torch.manual_seed(0)
        res = run_arm(arm, args, data, ck, groups, dev)
        res["config"] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(args).items()}
        (out_dir / f"{arm}.json").write_text(json.dumps(res, indent=1))
        e = res["end"]["all"]
        print(f"== {arm}: brier {e['brier']:.5f} logloss {e['logloss']:.5f} ev {e['ev']:.4f} "
              f"(start {res['start']['all']['brier']:.5f}) kl {res.get('policy_kl')} "
              f"{res['train_ms_per_step']:.1f} ms/step", flush=True)


if __name__ == "__main__":
    main()

