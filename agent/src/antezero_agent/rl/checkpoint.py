"""The run directory: config.json, ckpt.pt (resume), kept copies, model.pt, and stopping (SIGTERM, a STOP file).

ckpt.pt holds {"model", "config" (models.model_config), "opt", "state" (counters + the algorithm's state),
"combos", "completion"}; last.pt is a hard link to it (what L2DM's launcher resumes from), ckpts/ckpt_uNNNNN.pt the
kept copies. A STOP file in the run directory, or SIGTERM (spot preemption), ends the run after the current update
with a checkpoint; the STOP file is removed so the next launch resumes.
"""
import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path

import torch

from .models import model_config
from .paths import PKG


def code_version():
    """The git commit (and whether the tree had local changes) and a hash of the package's sources."""
    out = {}
    try:
        g = lambda *a: subprocess.run(["git", "-C", str(PKG), *a], capture_output=True, text=True, timeout=10)  # noqa: E731
        r = g("rev-parse", "HEAD")
        if r.returncode == 0:
            out["commit"] = r.stdout.strip()
            out["dirty"] = bool(g("status", "--porcelain", "--untracked-files=no").stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    h = hashlib.sha256()
    for f in sorted(PKG.rglob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    out["source_sha256"] = h.hexdigest()[:16]
    return out


class Run:
    def __init__(self, cfg, cfgd):
        self.cfg = cfg
        self.dir = Path(cfg.out_dir) / cfg.name
        self.dir.mkdir(parents=True, exist_ok=True)
        json.dump({**cfgd, "code": code_version()}, open(self.dir / "config.json", "w"), indent=1)
        self._sigterm = []
        signal.signal(signal.SIGTERM, lambda *_: self._sigterm.append(1))
        self.stopped = False

    def resume(self, net, algo, env, combos, completion, dev):
        """The saved state when resuming (model, optimizer, env seeds, curriculum, completion loaded), else None."""
        p = self.dir / "ckpt.pt"
        if not (self.cfg.resume and p.exists()):
            return None
        ck = torch.load(p, map_location=dev, weights_only=False)
        net.model.load_state_dict(ck["model"])
        algo.opt.load_state_dict(ck["opt"])
        st = ck["state"]
        algo.load_state(st)
        env.next_seed = st["next_seed"]
        combos.load(ck["combos"])
        completion.load(ck["completion"])
        print(f"resumed from {p} at update {st['update']}", flush=True)
        return st

    def init_source(self):
        """Where init_from's weights are: a .pt file, or a run under out_dir."""
        from .paths import resolve
        c = self.cfg
        return resolve(c.init_from) if Path(c.init_from).suffix == ".pt" else Path(c.out_dir) / c.init_from

    def should_stop(self):
        if (self.dir / "STOP").exists():
            (self.dir / "STOP").unlink()
            print("STOP file: stopping after this update", flush=True)
            self._sigterm.append(0)
        self.stopped = bool(self._sigterm)
        return self.stopped

    def save_due(self, update, last):
        keep = self.cfg.keep_ckpt_every > 0 and update % self.cfg.keep_ckpt_every == 0
        return update % self.cfg.save_every == 0 or keep or last

    def save(self, st, net, algo, env, combos, completion):
        c, d = self.cfg, self.dir
        st["next_seed"] = env.next_seed
        torch.save({"model": net.model.state_dict(), "config": model_config(c), "opt": algo.opt.state_dict(),
                    "state": st, "combos": combos.state(), "completion": completion.state()}, d / "ckpt.tmp")
        os.replace(d / "ckpt.tmp", d / "ckpt.pt")
        (d / "last.pt").unlink(missing_ok=True)
        os.link(d / "ckpt.pt", d / "last.pt")
        if c.keep_ckpt_every > 0 and st["update"] % c.keep_ckpt_every == 0:
            (d / "ckpts").mkdir(exist_ok=True)
            kp = d / "ckpts" / f"ckpt_u{st['update']:05d}.pt"
            kp.unlink(missing_ok=True)
            os.link(d / "ckpt.pt", kp)

    def finish(self, net):
        """model.pt (the final weights); SIGTERM / STOP exit with 143 so a launcher can tell a stop from a finish."""
        torch.save({"model": net.model.state_dict(), "config": model_config(self.cfg)}, self.dir / "model.pt")
        if self.stopped:
            print("stopped; checkpoint saved", flush=True)
            raise SystemExit(143)
        print("done", flush=True)
