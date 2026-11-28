"""The rollout: every env plays num_steps steps with the current policy (sampled actions and card picks), stored in
the algorithm's buffer. Finished games feed the trackers, the curriculum and the best-game files."""
import json

import numpy as np
import torch

from .logging.games import GameRecords


class Collector:
    def __init__(self, cfg, env, net, dev, amp, run_dir, combos, starts, trackers, best, st):
        self.cfg, self.env, self.net, self.dev, self.amp, self.run = cfg, env, net, dev, amp, run_dir
        self.combos, self.starts, self.tr, self.best, self.st = combos, starts, trackers, best, st
        self.obs_pin = None
        if dev.type == "cuda":
            # observations are written by the envs straight into pinned memory, then copied to the GPU in one go
            self.obs_pin = torch.zeros(env.obs_buffer.shape, dtype=torch.float32, pin_memory=True)
            env._obs = self.obs_pin.numpy()
        self.nonfinite = {"steps": 0, "dumped": 0}
        self.records = None
        self.prev_round = np.zeros(env.n, np.int32)

    def reset(self):
        """Start every env's first game; returns the first policy inputs."""
        self.o, self.info = self.env.reset()
        self.starts.after_reset()
        self.records = GameRecords(self.env, self.cfg.max_steps)
        self.inputs = self._inputs(self.o, self.info)
        return self.inputs

    def _scrub_obs(self):
        """Replace inf/NaN observation features (a CUDA assert in sampling otherwise ends the run); dump the first few."""
        buf = self.env.obs_buffer
        if np.isfinite(buf).all():
            return
        bad = ~np.isfinite(buf)
        nf, st = self.nonfinite, self.st
        nf["steps"] += 1
        if nf["dumped"] < 5:
            nf["dumped"] += 1
            rows = np.flatnonzero(bad.any(1))
            rec = {"update": st["update"], "steps": st["steps"], "envs": rows.tolist(),
                   "cols": {int(i): np.flatnonzero(bad[i]).tolist() for i in rows},
                   "vals": {int(i): [str(v) for v in buf[i][bad[i]]] for i in rows}}
            if self.records is not None:
                rec["games"] = {int(i): {**self.records.game(i), "combo": list(map(str, self.combos.cur[i]))}
                                for i in rows}
            with open(self.run / "nonfinite_obs.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"WARNING: non-finite observation features at update {st['update']}: "
                  f"{ {int(i): rec['cols'][int(i)] for i in rows[:4]} } (dumped to nonfinite_obs.jsonl)", flush=True)
        np.nan_to_num(buf, copy=False, nan=0.0, posinf=1e30, neginf=-1e30)

    def _inputs(self, o, info):
        self._scrub_obs()
        dev, env = self.dev, self.env
        b = (self.obs_pin if self.obs_pin is not None else torch.from_numpy(env.obs_buffer)).to(dev)
        return (torch.cat([b, torch.from_numpy(o["selection"]).to(dev)], 1), torch.from_numpy(info["action_mask"]).to(dev),
                torch.from_numpy(info["sel_spec"]).to(dev).long(), torch.from_numpy(info["hand_ctx"]).to(dev),
                info["hand_ctx"])

    def collect(self, buffer):
        """num_steps steps of every env into `buffer`; returns the rollout's counts."""
        cfg, env, model, tr, st = self.cfg, self.env, self.net.model, self.tr, self.st
        combos, starts, records = self.combos, self.starts, self.records
        x, mask, spec_t, hctx_t, hctx_np = self.inputs
        o = self.o
        model.eval()
        illegal = dead = softlocks = 0
        for t in range(cfg.num_steps):
            a, lp, v, pk, sp, pm = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=self.amp, pick_fn=self.net.pick_roll)
            buffer.store_step(t, x, mask, a, lp, v, pk, sp, pm)
            apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
            a_np, pk_np = apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            records.step(a_np, pk_np)
            tr.before_step(o, a_np)
            o, r, term, trunc, info = env.step(a_np, pk_np)
            done = term | trunc
            ok = ~info["illegal"].astype(bool)
            tr.after_step(r, info, ok)
            illegal += int((~ok).sum())
            dead += int(info["dead_end"].sum())
            softlocks += int(info["softlocks_avoided"].sum())
            st["blinds_attempted"] += int(np.maximum(0, info["round"] - self.prev_round).sum())
            self.prev_round = np.where(done, 0, info["round"])
            for i in np.flatnonzero(done):
                won = bool(info["won"][i])
                start_ante = starts.game_over(i)
                new_run = start_ante is None
                if won and new_run:
                    tr.completion.won(combos.cur[i][1], tr.jok.last[i])
                    self.best.won(i, combos.cur[i], info["score"][i], records, st["update"])
                tr.game_over(i, won, info, start_ante)
                combos.game_over(i, won, info["ante"][i], new_run)
                records.game_over(i, env.reset_seeds[i])
            st["games"] += int(done.sum())
            buffer.store_outcome(t, r, done)
            x, mask, spec_t, hctx_t, hctx_np = self.inputs = self._inputs(o, info)
        self.o, self.info = o, info
        return {"illegal": illegal, "dead_ends": dead, "softlocks_avoided": softlocks}
