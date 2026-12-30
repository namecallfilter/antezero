"""The rollout: every env plays num_steps steps with the current policy (sampled actions and card picks), stored in
the algorithm's buffer. Finished games feed the trackers and pick each env's next game (the curriculum)."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

from ..env import SplitBalatroVecEnv, is_challenge, is_vanilla
from ..logging.games import GameRecords
from .reorder_cost import ReorderCost


def _make_pins(vec_env):
    """Bind a BalatroVecEnv's output arrays directly to C-contiguous pinned host tensors for async H2D."""
    obs_pin = torch.zeros(vec_env._obs.shape, dtype=torch.float32, pin_memory=True)
    sel_pin = torch.zeros(vec_env.sel_buffer.shape, dtype=torch.float32, pin_memory=True)
    mask_pin = torch.zeros(vec_env._masks.shape, dtype=torch.uint8, pin_memory=True)
    spec_pin = torch.zeros(vec_env._specs.shape, dtype=torch.int32, pin_memory=True)
    hctx_pin = torch.zeros(vec_env._hctx.shape, dtype=torch.int32, pin_memory=True)
    obs_np, sel_np = obs_pin.numpy(), sel_pin.numpy()
    mask_np, spec_np, hctx_np = mask_pin.numpy(), spec_pin.numpy(), hctx_pin.numpy()
    vec_env._obs = obs_np
    if getattr(vec_env, "_extra_sel", False):
        vec_env._selx = sel_np
    else:
        vec_env._sel = sel_np
    vec_env._masks = mask_np
    vec_env._specs = spec_np
    vec_env._hctx = hctx_np
    return (obs_pin, sel_pin, mask_pin, spec_pin, hctx_pin, obs_np, sel_np, mask_np, spec_np, hctx_np)


def obs_tensor(env, dev):
    """The envs' observation buffer as a tensor, which each step refills in place. On CUDA it is pinned memory that
    the envs write into, so it reaches the GPU in one copy."""
    if dev.type != "cuda":
        return torch.from_numpy(env.obs_buffer)
    obs = torch.zeros(env.obs_buffer.shape, dtype=torch.float32, pin_memory=True)
    env._obs = obs.numpy()
    return obs


def policy_inputs(obs, o, info, dev):
    """The policy's inputs after a step: (observation + selection features, action mask, card-pick specs, hand
    context) on dev, and the hand context on the host. obs: obs_tensor of the envs."""
    return (torch.cat([obs.to(dev), torch.from_numpy(o["selection"]).to(dev)], 1),
            torch.from_numpy(info["action_mask"]).to(dev), torch.from_numpy(info["sel_spec"]).to(dev).long(),
            torch.from_numpy(info["hand_ctx"]).to(dev), info["hand_ctx"])


class Collector:
    def __init__(self, cfg, env, net, dev, plan, tally, run_dir):
        """plan: the Curriculum; tally: the Trackers; run_dir: where non-finite observations are dumped."""
        self.cfg, self.env, self.net, self.dev, self.plan, self.tr, self.run = cfg, env, net, dev, plan, tally, run_dir
        self.amp = dev.type == "cuda" and cfg.bf16
        self._split = isinstance(env, SplitBalatroVecEnv)
        obs_dim = env.obs_size + env.sel_size
        self._x_gpu = torch.empty((env.n, obs_dim), dtype=torch.float32, device=dev)
        self.obs_pin = None
        if self._split:
            self._x_gpu_h = (self._x_gpu[env.slices[0]], self._x_gpu[env.slices[1]])
            self._pins_h = tuple(_make_pins(h) for h in env.halves) if dev.type == "cuda" else (None, None)
            self._pool = ThreadPoolExecutor(max_workers=1)
            self._copy_stream = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
            self._copy_events = [torch.cuda.Event(), torch.cuda.Event()] if dev.type == "cuda" else None
            self._has_event = [False, False]
            self._fin_h = [None, None]
        else:
            self._pins = _make_pins(env) if dev.type == "cuda" else None
            if self._pins is not None:
                self.obs_pin = self._pins[0]
            self._pool = None
            self._copy_stream = None
            self._copy_events = None
        self.records, self._fin = None, None
        self.prev_round, self.prev_ante = np.zeros(env.n, np.int32), np.zeros(env.n, np.int32)
        self.anneal = None
        self.reorder_cost = ReorderCost(cfg)
        if getattr(plan, "anneal", None) is not None:
            from .anneal import AnnealSteps
            self.anneal = AnnealSteps(env, plan.anneal,
                                      deck_shaping=cfg.reward_deck_beta > 0 and cfg.deck_target != "none",
                                      win_hand=cfg.reward_win_hand > 0 and cfg.win_hand_target != "none",
                                      cfg=cfg)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __del__(self):
        self.close()

    def reset(self, state):
        """Start every env's first game; returns the first policy inputs."""
        init_seeds = self.plan.init_seeds()
        if self._split:
            res = self.env.reset_halves(init_seeds)
            self.plan.after_reset()
            self.records = GameRecords(self.env, self.cfg.max_steps)
            self._o_h = [res[0][0], res[1][0]]
            self._info_h = [res[0][1], res[1][1]]
            self._inputs_h = [
                self._inputs_from(self.env.halves[h], self._pins_h[h], self._x_gpu_h[h],
                                  self._o_h[h], self._info_h[h], state, self.env.offsets[h], sync_check=True)[0]
                for h in (0, 1)
            ]
            self._has_event = [False, False]
            self._fin_h = [None, None]
            i0, i1 = self._inputs_h
            return (self._x_gpu, torch.cat([i0[1], i1[1]], 0), torch.cat([i0[2], i1[2]], 0),
                    torch.cat([i0[3], i1[3]], 0), np.concatenate([i0[4], i1[4]], 0))
        self.o, self.info = self.env.reset(init_seeds)
        self.plan.after_reset()
        self.records = GameRecords(self.env, self.cfg.max_steps)
        self.inputs, _ = self._inputs_from(self.env, self._pins, self._x_gpu, self.o, self.info, state, sync_check=True)
        return self.inputs

    @property
    def last_x(self):
        """The observations after the last rollout step (the value bootstrap)."""
        return self._x_gpu

    def _dump_nonfinite(self, obs_buf, sel, state, offset=0):
        """Stop on inf/NaN observation features, after dumping the games that show them (seed, combo, actions, picks,
        columns, values) to nonfinite_obs.jsonl. Columns past the observation's are the selection features `sel`.
        No checkpoint is saved, so the last ckpt.pt stays the resume point."""
        if np.isfinite(obs_buf).all() and np.isfinite(sel).all():
            return
        buf = np.concatenate([obs_buf, sel], 1)
        bad = ~np.isfinite(buf)
        local_rows = np.flatnonzero(bad.any(1))
        rows = local_rows + offset
        rec = {"update": state.update, "steps": state.steps, "envs": rows.tolist(),
               "cols": {int(g): np.flatnonzero(bad[l]).tolist() for l, g in zip(local_rows, rows)},
               "vals": {int(g): [str(v) for v in buf[l][bad[l]]] for l, g in zip(local_rows, rows)}}
        if self.records is not None:
            rec["games"] = {int(g): {**self.records.game(int(g)), "combo": list(map(str, self.plan.combos.cur[int(g)]))}
                            for g in rows}
        path = self.run / "nonfinite_obs.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        raise RuntimeError(f"non-finite observation features in the rollout after update {state.update}: env {int(rows[0])} columns "
                           f"{rec['cols'][int(rows[0])][:8]}" + (f" (and {len(rows) - 1} more envs)" if len(rows) > 1
                                                                  else "") + f"; the games are dumped to {path}")

    def _check_obs(self, sel, state):
        self._dump_nonfinite(self.env.obs_buffer, sel, state)

    def _inputs_from(self, vec_env, pins, x_gpu, o, info, state, offset=0, sync_check=True):
        dev = self.dev
        obs_size = vec_env.obs_size
        if pins is not None:
            obs_pin, sel_pin, mask_pin, spec_pin, hctx_pin, obs_np, sel_np, mask_np, spec_np, hctx_np = pins
            x_gpu[:, :obs_size].copy_(
                obs_pin if vec_env._obs is obs_np else torch.from_numpy(vec_env.obs_buffer), non_blocking=True)
            x_gpu[:, obs_size:].copy_(
                sel_pin if o["selection"] is sel_np else torch.from_numpy(o["selection"]), non_blocking=True)
            mask = (mask_pin if info["action_mask"].base is mask_np
                    else torch.from_numpy(info["action_mask"])).to(dev, non_blocking=True).bool()
            spec_t = (spec_pin if info["sel_spec"] is spec_np
                      else torch.from_numpy(info["sel_spec"])).to(dev, non_blocking=True).long()
            hctx_t = (hctx_pin if info["hand_ctx"] is hctx_np
                      else torch.from_numpy(info["hand_ctx"])).to(dev, non_blocking=True)
            fin_t = torch.isfinite(x_gpu.sum())
            if sync_check and not bool(fin_t):
                self._dump_nonfinite(vec_env.obs_buffer, o["selection"], state, offset)
            return (x_gpu, mask, spec_t, hctx_t, info["hand_ctx"]), fin_t
        self._dump_nonfinite(vec_env.obs_buffer, o["selection"], state, offset)
        x_gpu[:, :obs_size].copy_(torch.from_numpy(vec_env.obs_buffer))
        x_gpu[:, obs_size:].copy_(torch.from_numpy(o["selection"]))
        return (x_gpu, torch.from_numpy(info["action_mask"]).to(dev),
                torch.from_numpy(info["sel_spec"]).to(dev).long(),
                torch.from_numpy(info["hand_ctx"]).to(dev), info["hand_ctx"]), None

    def _finish_half(self, t, h, o, r, term, trunc, info, fresh, step_now, buffer, roll, state, rc_pre=None):
        env, tr, plan, records = self.env, self.tr, self.plan, self.records
        sl = env.slices[h]
        off = env.offsets[h]
        done = term | trunc
        ok = ~info["illegal"].astype(bool)
        self.reorder_cost.charge(rc_pre, r, info, roll)
        tr.after_step(r, info, ok, fresh, sl=sl, slot=h)
        roll["illegal"] += int((~ok).sum())
        roll["post_win"] += int((self.prev_ante[sl] > 8).sum())
        roll["timeouts"] += int(trunc.sum())
        roll["dead_ends"] += int(info["dead_end"].sum())
        roll["softlocks_avoided"] += int(info["softlocks_avoided"].sum())
        roll["reorders_unneeded"] += int(info["reorder_unneeded"].sum())
        roll["blinds"] += int(np.maximum(0, info["round"] - self.prev_round[sl]).sum())
        self.prev_round[sl] = np.where(done, 0, info["round"])
        self.prev_ante[sl] = np.where(done, 0, info["ante"])
        for li in np.flatnonzero(done):
            gi = off + int(li)
            won, combo = bool(info["won"][li]), plan.combos.cur[gi]
            start_ante = plan.game_over(gi, won, info["ante"][li], challenge=is_challenge(info, li),
                                        vanilla=is_vanilla(info, li))
            tr.game_over(gi, won, info, combo, start_ante, records, state.update, steps=step_now, info_i=int(li))
            records.game_over(gi, env.reset_seeds[gi])
        roll["games"] += int(done.sum())
        buffer.store_outcome(t, r, done, sl=sl)
        self._o_h[h], self._info_h[h] = o, info
        if self._copy_stream is not None:
            with torch.cuda.stream(self._copy_stream):
                inp, fin_t = self._inputs_from(env.halves[h], self._pins_h[h], self._x_gpu_h[h],
                                               o, info, state, off, sync_check=False)
                self._copy_events[h].record(self._copy_stream)
            self._inputs_h[h] = inp
            self._fin_h[h] = fin_t
            self._has_event[h] = True
        else:
            inp, _ = self._inputs_from(env.halves[h], None, self._x_gpu_h[h], o, info, state, off, sync_check=True)
            self._inputs_h[h] = inp

    def _collect_split(self, buffer, state):
        cfg, env, model, tr, plan, records = self.cfg, self.env, self.net.model, self.tr, self.plan, self.records
        model.eval()
        if self.anneal is not None:
            self.anneal.set_update(state.update)
        roll = {"illegal": 0, "dead_ends": 0, "softlocks_avoided": 0, "games": 0, "blinds": 0, "post_win": 0,
                "timeouts": 0, "reorders_unneeded": 0, **ReorderCost.new_counts()}
        pending = None
        try:
            for t in range(cfg.num_steps):
                step_now = state.steps + (t + 1) * env.n
                for h in (0, 1):
                    sl = env.slices[h]
                    off = env.offsets[h]
                    if self._copy_stream is not None and self._has_event[h]:
                        torch.cuda.current_stream(self.dev).wait_event(self._copy_events[h])
                        self._has_event[h] = False
                        fin_t = self._fin_h[h]
                        self._fin_h[h] = None
                        if fin_t is not None and not bool(fin_t):
                            self._dump_nonfinite(env.halves[h].obs_buffer, self._o_h[h]["selection"], state, off)
                    x, mask, spec_t, hctx_t, hctx_np = self._inputs_h[h]
                    a, lp, v, pk, sp, pm = model.act(x, mask, spec_t, hctx_t, hctx_np,
                                                     amp=self.amp, pick_fn=self.net.pick_roll)
                    buffer.store_step(t, x, mask, a, lp, v, pk, sp, pm, sl=sl)
                    apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
                    a_np, pk_np = apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
                    if pending is not None:
                        pt, ph, pfut, pfresh, pstep_now, prc = pending
                        pending = None
                        po, pr, pterm, ptrunc, pinfo = pfut.result()
                        self._finish_half(pt, ph, po, pr, pterm, ptrunc, pinfo, pfresh, pstep_now, buffer, roll, state,
                                          prc)
                    records.step(a_np, pk_np, sl=sl)
                    fresh = plan.fresh()[sl]
                    tr.before_step(self._o_h[h], a_np, fresh, sl=sl, slot=h)
                    rc = self.reorder_cost.pre(self._o_h[h], a_np)
                    seeds = plan.next_reset_seeds(sl) if plan.loss_replay else env.alloc_seeds(h)
                    fut = self._pool.submit(env.halves[h].step, a_np, pk_np, seeds)
                    pending = (t, h, fut, fresh, step_now, rc)
            if pending is not None:
                pt, ph, pfut, pfresh, pstep_now, prc = pending
                pending = None
                po, pr, pterm, ptrunc, pinfo = pfut.result()
                self._finish_half(pt, ph, po, pr, pterm, ptrunc, pinfo, pfresh, pstep_now, buffer, roll, state, prc)
            if self._copy_stream is not None:
                cur_stream = torch.cuda.current_stream(self.dev)
                for h in (0, 1):
                    if self._has_event[h]:
                        cur_stream.wait_event(self._copy_events[h])
                        self._has_event[h] = False
                    fin_t = self._fin_h[h]
                    self._fin_h[h] = None
                    if fin_t is not None and not bool(fin_t):
                        self._dump_nonfinite(env.halves[h].obs_buffer, self._o_h[h]["selection"], state, env.offsets[h])
        except BaseException:
            if pending is not None:
                try:
                    pending[2].result()
                except Exception:
                    pass
            raise
        return roll

    def collect(self, buffer, state):
        """num_steps steps of every env into `buffer` (state: the RunState, read only); returns the rollout's counts."""
        if self._split:
            return self._collect_split(buffer, state)
        cfg, env, model, plan, records = self.cfg, self.env, self.net.model, self.plan, self.records
        o = self.o
        model.eval()
        if self.anneal is not None:
            self.anneal.set_update(state.update)
        roll = {"illegal": 0, "dead_ends": 0, "softlocks_avoided": 0, "games": 0, "blinds": 0, "post_win": 0,
                "timeouts": 0, "reorders_unneeded": 0, **ReorderCost.new_counts()}
        # A step's bookkeeping (_finish_step) needs nothing the GPU computes and changes nothing the policy's next
        # inputs show, so it runs while the GPU acts on them: after act is dispatched, before its actions are waited
        # for. It ends before the next env.step, which overwrites the arrays it reads and plays the games it draws.
        pending = None
        for t in range(cfg.num_steps):
            x, mask, spec_t, hctx_t, hctx_np = self.inputs
            a, lp, v, pk, sp, pm = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=self.amp, pick_fn=self.net.pick_roll)
            buffer.store_step(t, x, mask, a, lp, v, pk, sp, pm)
            apk = torch.cat([a[:, None], pk], 1)
            if pending is not None:
                self._finish_step(*pending, buffer, roll, state)
            try:
                apk = apk.cpu().numpy()
            except RuntimeError:   # (sampling from a non-finite policy output fails on the GPU before the check below)
                self._dump_nonfinite(env.obs_buffer, o["selection"], state)
                raise
            self._check_finite(o, state)
            a_np, pk_np = apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            records.step(a_np, pk_np)
            fresh = plan.fresh()
            self.tr.before_step(o, a_np, fresh)
            rc = self.reorder_cost.pre(o, a_np)   # (before the step overwrites o's arrays)
            seeds = plan.next_reset_seeds() if plan.loss_replay else None
            o, r, term, trunc, info = env.step(a_np, pk_np, reset_seeds=seeds)
            if self.anneal is not None:   # (games the trainer stops end here, as won)
                term = self.anneal.stop_games(t, buffer, o, term, trunc, info)
            self.inputs, self._fin = self._inputs_from(env, self._pins, self._x_gpu, o, info, state, sync_check=False)
            pending = (t, r, term, trunc, info, fresh, rc)
        self._finish_step(*pending, buffer, roll, state)
        self._check_finite(o, state)
        self.o, self.info = o, info
        return roll

    def _check_finite(self, o, state):
        """Stop if the last uploaded observations were not finite (_inputs_from's flag, waited for here)."""
        fin, self._fin = self._fin, None
        if fin is not None and not bool(fin):
            self._dump_nonfinite(self.env.obs_buffer, o["selection"], state)

    def _finish_step(self, t, r, term, trunc, info, fresh, rc, buffer, roll, state):
        """Step t's bookkeeping: its rewards and ends into the buffer, the trackers and counts, and the finished
        games' next ones (collect)."""
        env, tr, plan, records = self.env, self.tr, self.plan, self.records
        self.reorder_cost.charge(rc, r, info, roll)   # (the source reward: trackers and buffer see it)
        if self.anneal is not None:
            self.anneal.store(t, buffer, term, trunc, info)
        done = term | trunc
        ok = ~info["illegal"]
        tr.after_step(r, info, ok, fresh)
        roll["illegal"] += int((~ok).sum())
        roll["post_win"] += int((self.prev_ante > 8).sum())
        roll["timeouts"] += int(trunc.sum())
        roll["dead_ends"] += int(info["dead_end"].sum())
        roll["softlocks_avoided"] += int(info["softlocks_avoided"].sum())
        roll["reorders_unneeded"] += int(info["reorder_unneeded"].sum())
        roll["blinds"] += int(np.maximum(0, info["round"] - self.prev_round).sum())
        self.prev_round, self.prev_ante = np.where(done, 0, info["round"]), np.where(done, 0, info["ante"])
        step_now = state.steps + (t + 1) * env.n
        for i in np.flatnonzero(done):
            won, combo = bool(info["won"][i]), plan.combos.cur[i]
            start_ante = plan.game_over(i, won, info["ante"][i], challenge=is_challenge(info, i),
                                        vanilla=is_vanilla(info, i))
            tr.game_over(i, won, info, combo, start_ante, records, state.update, steps=step_now)
            records.game_over(i, env.reset_seeds[i])
        roll["games"] += int(done.sum())
        buffer.store_outcome(t, r, done)
        if "fight_end" in info:
            buffer.store_cut(t, info["fight_end"])
