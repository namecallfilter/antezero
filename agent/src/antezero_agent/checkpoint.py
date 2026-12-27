"""The run directory and the run's state: config.json, ckpt.pt (resume), kept copies, model.pt, and stopping
(SIGTERM, a STOP file).

ckpt.pt holds {"model", "config" (models.model_config), "opt", "state" (RunState's counters + the algorithm's
state_dict), "combos", "completion"}; last.pt is a hard link to it (what L2DM's launcher resumes from),
ckpts/ckpt_uNNNNN.pt the kept copies. A STOP file in the run directory, or SIGTERM (spot preemption), ends the run
after the current update with a checkpoint; the STOP file is removed so the next launch resumes.
"""
import dataclasses
import hashlib
import json
import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import as_dict
from .models import check_value_spec, model_config

PKG = Path(__file__).resolve().parent   # the package (code_version hashes its sources)


@dataclass
class RunState:
    """The run's counters. The training loop advances them (`advance`); the rest of the run reads them."""
    update: int = 0            # updates done
    steps: int = 0             # environment steps done
    games: int = 0             # games finished
    blinds_attempted: int = 0  # blinds started (rounds entered, over every game)

    def advance(self, steps, roll):
        """One update of `steps` environment steps, whose rollout counted roll["games"] / roll["blinds"]."""
        self.update += 1
        self.steps += steps
        self.games += roll["games"]
        self.blinds_attempted += roll["blinds"]

    def to_dict(self, algo_state, next_seed):
        """ckpt.pt's "state": these counters, the algorithm's state and the envs' next game seed."""
        return {"steps": self.steps, "games": self.games, "update": self.update,
                "blinds_attempted": self.blinds_attempted, **algo_state, "next_seed": next_seed}

    @classmethod
    def from_dict(cls, d):
        """(RunState, the algorithm's part of the dict, next_seed) of a ckpt.pt "state"."""
        names = {f.name for f in dataclasses.fields(cls)}
        rest = {k: v for k, v in d.items() if k not in names and k != "next_seed"}
        return cls(**{k: d[k] for k in names if k in d}), rest, d["next_seed"]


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
    def __init__(self, cfg):
        self.cfg = cfg
        self.dir = Path(cfg.out_dir) / cfg.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.code = code_version()
        self._sigterm = []
        self._backup = None   # the thread copying the last checkpoint to ckpt_backup_dir
        signal.signal(signal.SIGTERM, lambda *_: self._sigterm.append(1))
        self.stopped = False

    def save_config(self):
        """Writes config.json. The trainer calls it once the checkpoint or weights the run starts from have loaded,
        so a start that is refused leaves the file of the run that is there."""
        json.dump({**as_dict(self.cfg), "code": self.code}, open(self.dir / "config.json", "w"), indent=1)

    def resume(self, net, algo, env, dev):
        """(RunState, the checkpoint) when resuming, with the model, optimizer, algorithm and env seeds loaded;
        else (a fresh RunState, None). The curriculum and completion parts of the checkpoint are their owners'."""
        p = self.dir / "ckpt.pt"
        if not (self.cfg.resume and p.exists()):
            if self.cfg.warm_start:
                return self._warm_start(Path(self.cfg.warm_start), net, algo, env, dev)
            return RunState(), None
        # (after a hard reset the newest file may be unreadable: fall back to ckpt.prev.pt, then the kept ckpts)
        cands = [p, self.dir / "ckpt.prev.pt"] + sorted((self.dir / "ckpts").glob("ckpt_u*.pt"), reverse=True)
        if self.cfg.ckpt_backup_dir:
            cands += sorted(Path(self.cfg.ckpt_backup_dir).glob("ckpt_u*.pt"), reverse=True)
        ck = None
        for c in cands:
            if not c.exists():
                continue
            try:
                ck = torch.load(c, map_location=dev, weights_only=False)
                ck["state"], ck["model"]   # noqa: B018  (a complete checkpoint)
            except Exception as ex:   # noqa: BLE001
                print(f"resume: {c} unreadable ({type(ex).__name__}: {str(ex)[:120]}); trying an older one", flush=True)
                ck = None
                continue
            p = c
            break
        if ck is None:
            raise SystemExit(f"resume: no readable checkpoint in {self.dir}")
        check_value_spec(net.model, ck["config"], p)
        net.model.load_state_dict(ck["model"])
        algo.opt.load_state_dict(ck["opt"])
        state, algo_state, env.next_seed = RunState.from_dict(ck["state"])
        algo.load_state_dict(algo_state)
        print(f"resumed from {p} at update {state.update}", flush=True)
        return state, ck

    def _warm_start(self, p, net, algo, env, dev):
        """warm_start: resume from another run's checkpoint `p` (see config). A model with parameters the checkpoint
        lacks (value token, value features) gets them at their init and a fresh optimizer."""
        ck = torch.load(p, map_location=dev, weights_only=False)
        check_value_spec(net.model, ck["config"], p)
        missing = net.load_weights(ck["model"])
        stream_only = bool(missing) and all(k.startswith(("cstream.", "cv.", "sep.", "pick_loop.")) for k in missing)
        if stream_only and not self.cfg.freeze_policy and hasattr(algo.opt, "load_state_dict_prefix") \
                and algo.opt.load_state_dict_prefix(ck["opt"]):
            print(f"warm start: {len(missing)} new critic parameters at their init; the optimizer state of the "
                  f"others loaded", flush=True)
        elif missing or self.cfg.freeze_policy:
            why = f"{len(missing)} new parameters at their init ({', '.join(missing[:4])}...)" if missing else "freeze_policy"
            print(f"warm start: {why}; fresh optimizer", flush=True)
        else:
            algo.opt.load_state_dict(ck["opt"])
        state, algo_state, env.next_seed = RunState.from_dict(ck["state"])
        algo.load_state_dict(algo_state)
        print(f"warm start from {p} at update {state.update}", flush=True)
        return state, ck

    def init_source(self):
        """Where init_from's weights are: a .pt file, or a run under out_dir."""
        c = self.cfg
        return Path(c.init_from) if Path(c.init_from).suffix == ".pt" else Path(c.out_dir) / c.init_from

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

    def save(self, state, net, algo, env, plan, tally):
        c, d = self.cfg, self.dir
        with open(d / "ckpt.tmp", "wb") as f:   # (written, synced to disk, then renamed: a hard reset leaves the
            # old or the new checkpoint whole; the previous one stays as ckpt.prev.pt for a fallback)
            payload = {"model": net.model.state_dict(), "config": model_config(c), "opt": algo.opt.state_dict(),
                       "state": state.to_dict(algo.state_dict(), env.next_seed), "combos": plan.combos.state(),
                       "completion": tally.completion.state()}
            if getattr(plan, "loss_replay", None) is not None:
                payload["loss_replay"] = plan.loss_replay.state()
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt" and self._backup is not None:   # (Windows can't replace a file the backup still reads)
            self._backup.join()
        if (d / "ckpt.pt").exists():
            (d / "ckpt.prev.pt").unlink(missing_ok=True)
            os.link(d / "ckpt.pt", d / "ckpt.prev.pt")
        os.replace(d / "ckpt.tmp", d / "ckpt.pt")
        if os.name != "nt":   # (sync the rename itself; Windows can't open a directory to sync it)
            dfd = os.open(d, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        if c.ckpt_backup_dir:   # (a background copy of this checkpoint's file: its own open handle, so a later
            # save that replaces ckpt.pt does not change what is copied)
            import shutil
            import threading
            src = open(d / "ckpt.pt", "rb")
            dst = Path(c.ckpt_backup_dir) / f"ckpt_u{state.update:05d}.pt"

            def copy():
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with src, open(dst.with_suffix(".tmp"), "wb") as f:
                        shutil.copyfileobj(src, f, 16 << 20)
                    os.replace(dst.with_suffix(".tmp"), dst)
                except OSError as ex:
                    print(f"checkpoint backup to {dst} failed: {ex}", flush=True)
            self._backup = threading.Thread(target=copy, daemon=True)
            self._backup.start()
        (d / "last.pt").unlink(missing_ok=True)
        os.link(d / "ckpt.pt", d / "last.pt")
        if c.keep_ckpt_every > 0 and state.update % c.keep_ckpt_every == 0:
            (d / "ckpts").mkdir(exist_ok=True)
            kp = d / "ckpts" / f"ckpt_u{state.update:05d}.pt"
            kp.unlink(missing_ok=True)
            os.link(d / "ckpt.pt", kp)

    def finish(self, net):
        """model.pt (the final weights); SIGTERM / STOP exit with 143 so a launcher can tell a stop from a finish."""
        torch.save({"model": net.model.state_dict(), "config": model_config(self.cfg)}, self.dir / "model.pt")
        if self.stopped:
            print("stopped; checkpoint saved", flush=True)
            raise SystemExit(143)
        print("done", flush=True)
