"""End-to-end PPO speed test of the critic stream: real training runs of --updates updates each (W&B off, no
evaluation, no kept checkpoints), warm-started from a checkpoint with its run's settings (--run_config), in scratch run
directories that are deleted afterwards (their log.csv is kept as <out>/<n>_log.csv).

Per arm: steady-state sps (log.csv's sps, skipping the first --skip updates: compiling), t_rollout / t_learn /
t_value_pass per update (medians), and the % of control. Run names are plain numbers (1, 2, ...; the arm of each is in
the results).

    python tools/critic_stream_e2e.py --run_config runs/117e/config.json --ckpt runs/117e/ckpts/ckpt_u10000.pt \\
        --paths_from /path/to/117e/agent --out /tmp/e2e --scratch /tmp/e2e/runs
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

ARMS = {
    "control": {},
    "cs8_1x_sh_sg": dict(critic_stream=True, critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared",
                         critic_stopgrad=True),
    "cs8_1x_sh_g": dict(critic_stream=True, critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared",
                        critic_stopgrad=False),
    "cs4_1x_sh_sg": dict(critic_stream=True, critic_fork=4, critic_ffn_dim=384, critic_attn_map="shared",
                         critic_stopgrad=True),
    "sep": dict(critic_separate=True),
    "cs8_1x_sh_sg_inroll": dict(critic_stream=True, critic_fork=8, critic_ffn_dim=384, critic_attn_map="shared",
                                critic_stopgrad=True, critic_rollout=True),
}
# run-identity / logging / schedule keys not carried over from the source run
DROP = {"name", "out_dir", "resume", "init_from", "warm_start", "wandb", "wandb_entity", "wandb_id", "total_steps",
        "eval_every", "save_every", "keep_ckpt_every"}


def run_config(rc, paths_from):
    """The source run's settings as this trainer's keys (unknown keys dropped and listed), relative paths that exist
    under paths_from made absolute."""
    from antezero_agent.config import Config
    names = {f.name for f in fields(Config)}
    src = json.loads(Path(rc).read_text())
    out, unknown = {}, []
    for k, v in src.items():
        if k in DROP:
            continue
        if k not in names:
            unknown.append(k)
            continue
        if isinstance(v, str) and v and paths_from and not Path(v).is_absolute() and (Path(paths_from) / v).exists():
            v = str(Path(paths_from) / v)
        out[k] = v
    return out, unknown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--paths_from", default="", help="the source run's working directory (pools/, data/ paths)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--arms", default="control,cs8_1x_sh_sg,cs8_1x_sh_g,cs4_1x_sh_sg")
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--skip", type=int, default=10)
    ap.add_argument("--keep_runs", action="store_true")
    ap.add_argument("--extra", default="", help="key=value overrides for every arm (e.g. compile_mode=...)")
    args = ap.parse_args()
    out, scratch = Path(args.out), Path(args.scratch)
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    base, unknown = run_config(args.run_config, args.paths_from)
    if unknown:
        print(f"source config keys this trainer does not have (dropped): {unknown}", flush=True)
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state"]
    per_update = base["num_envs"] * base["num_steps"]
    res = {"unknown_keys": unknown, "start_update": st["update"]}
    for n, arm in enumerate(args.arms.split(","), 1):
        cfg = {**base, **ARMS[arm]}
        yml = out / f"{n}_config.yaml"
        yml.write_text(json.dumps(cfg))   # (JSON is YAML)
        cmd = [sys.executable, "-u", "-m", "antezero_agent.train", str(yml), f"name={n}", f"out_dir={scratch}",
               f"warm_start={args.ckpt}", "wandb=", "eval_every=0", "save_every=1000000", "keep_ckpt_every=0",
               "resume=0", f"total_steps={st['steps'] + args.updates * per_update}", *args.extra.split()]
        print(f"== {n}: {arm}: {' '.join(cmd)}", flush=True)
        with open(out / f"{n}_train.log", "w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        log = scratch / str(n) / "log.csv"
        r = {"arm": arm, "returncode": rc}
        if log.exists():
            shutil.copy(log, out / f"{n}_log.csv")
            rows = list(csv.DictReader(open(log)))[args.skip:]
            col = lambda k: np.array([float(x[k]) for x in rows if x.get(k) not in (None, "", "nan")])   # noqa: E731
            tlog = (out / f"{n}_train.log").read_text()
            r["compile_probe_s"] = next((float(ln.split()[2]) for ln in tlog.splitlines()
                                         if ln.startswith("compile probe")), None)
            if rows:
                r.update(updates=len(rows), sps=float(np.median(col("sps"))), sps_mean=float(col("sps").mean()),
                         t_rollout=float(np.median(col("t_rollout"))), t_learn=float(np.median(col("t_learn"))))
                tv = col("t_value_pass") if "t_value_pass" in rows[0] else np.zeros(0)
                r["t_value_pass"] = float(np.median(tv)) if len(tv) else None
                r["vl"], r["ev"] = float(col("vl").mean()), float(col("ev").mean())
        if not args.keep_runs:
            shutil.rmtree(scratch / str(n), ignore_errors=True)
        res[arm] = r
        print(arm, r, flush=True)
        (out / "e2e.json").write_text(json.dumps(res, indent=1))
    ctl = res.get("control", {}).get("sps")
    if ctl:
        for arm in args.arms.split(","):
            if res[arm].get("sps"):
                res[arm]["pct_of_control"] = 100 * res[arm]["sps"] / ctl
    (out / "e2e.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
