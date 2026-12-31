"""Training: RLBalatro's recipe on the antezero Rust engine (the exact port of its env, antezero_sim.BalatroCoreVecEnv).

    az-train name=az_0102                                      # config.py defaults
    az-train configs/baseline_1024x64.yaml name=az_0102        # settings from YAML, then key=value overrides
    python -m antezero_agent.train --preset run95 --name az_run95_d384_l8   # the older flags

A run lives in <out_dir>/<name> (checkpoint.py): config.json, log.csv, ckpt.pt (rerun the same command to resume),
ckpts/, model.pt, best/<deck>.bal (the best won game per deck) and the interval tables (logging/).

Each update: every env plays num_steps steps with the current policy (algorithms/collector.py), then the algorithm
trains on the rollout (algorithms/, config `algo`). The network is models/ (config `model`); which game an env plays
next (deck, stake, start-pool state) is curriculum/'s.
"""
from contextlib import contextmanager
import fcntl
import time

import numpy as np
import torch

from . import algorithms, models
from .algorithms.collector import Collector
from .checkpoint import Run
from .config import parse
from .curriculum import Curriculum
from .algorithms.dominance import DomBuilder, ProbeEnv
from .algorithms.grouped import GroupedCollector, Lane
from .algorithms.imitation import HumanBC
from .env import make_vec_env
from .evaluation import ExtraEvals, GreedyEval
from .logging import Logger, Trackers


@contextmanager
def _gpu_lock(path, dev):
    """Cross-process exclusive lock around PPO's GPU update so two simultaneous runs anti-phase train vs rollout."""
    if not path:
        yield
        return
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def main(argv=None):
    cfg = parse(argv)
    run = Run(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    # ---- env, network, algorithm; resumed, or fresh (optionally from other weights) ---------------------------------
    # (grouped: `env` is the fresh-game lane, whose games give the run's game columns and checkpointed curriculum)
    lane = Lane(cfg) if cfg.grouped else None
    env = lane.env if cfg.grouped else make_vec_env(cfg)
    net = models.build(cfg, env.groups, dev)
    algo = algorithms.make(cfg, net, dev)
    resumed = cfg.resume and (run.dir / "ckpt.pt").exists()
    state, saved = run.resume(net, algo, env, dev)
    if saved is None and cfg.init_from:
        net.init_from(run.init_source(), env.groups, dev,
                      keep_value=not (cfg.reset_value_head or bool(cfg.critic_init)))
    if not resumed and cfg.critic_init:
        net.init_critic(cfg.critic_init)
    if not resumed and cfg.anneal and cfg.win_critic:
        net.init_win_head(cfg.win_critic, readout=cfg.win_critic_readout)
    run.save_config()
    params = sum(p.numel() for p in net.model.parameters())
    print(f"{cfg.name}: {params / 1e6:.2f}M params on {dev}, {cfg.num_envs} envs x {cfg.num_steps} steps, reward "
          f"{cfg.reward_mode}, algo {cfg.algo}", flush=True)

    # ---- first games ------------------------------------------------------------------------------------------------
    plan = Curriculum(lane.cfg if lane else cfg, env, state.update, saved)
    plan.start()
    tally = Trackers(lane.cfg if lane else cfg, env, run.dir, saved)
    if cfg.grouped:
        lane.attach(plan, tally)
        algo.setup(env.obs_size + env.sel_size, env.n_actions, dev.type == "cuda" and cfg.bf16)
        collector = GroupedCollector(cfg, net, dev, lane, run.dir, algo.buffer)
        bc_on = cfg.bc_weight > 0 and not cfg.freeze_policy
        probe = ProbeEnv(cfg) if cfg.dom_weight > 0 or bc_on else None
        algo.attach(collector, DomBuilder(cfg, env.groups, probe) if cfg.dom_weight > 0 else None,
                    HumanBC(cfg, probe) if bc_on else None)
        if cfg.has_expert_anneal():
            env.set_expert_schedule(cfg.expert_schedule_at(state.update))
        first = collector.reset(state)
        if cfg.compile:
            net.probe(first, collector.amp, algo.opt, greedy=cfg.eval_every > 0)
    else:
        collector = Collector(cfg, env, net, dev, plan, tally, run.dir)
        if cfg.has_expert_anneal():
            env.set_expert_schedule(cfg.expert_schedule_at(state.update))
        first = collector.reset(state)
        if cfg.compile:
            net.probe(first, collector.amp, algo.opt, greedy=cfg.eval_every > 0)
        algo.setup(first[0].shape[1], env.n_actions, collector.amp)
    device = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    log = Logger(cfg, run.dir, algo.opt, plan, tally, state, {"code": run.code, "params": params, "device": device})
    evaluator = GreedyEval(cfg, dev, boss=cfg.eval_boss) if cfg.eval_every else None
    extra_evals = ExtraEvals(cfg, dev, evaluator) if evaluator else None

    # ---- updates ----------------------------------------------------------------------------------------------------
    at_stop = 0 < cfg.stop_update <= state.update   # (stop_update: a planned end, as a finish)
    if (resumed or bool(cfg.warm_start)) and cfg.resume_warmup_updates > 0 and not run.stopped and not at_stop:
        n_warm = cfg.resume_warmup_updates
        plan.set_update(state.update)
        if cfg.has_expert_anneal():
            env.set_expert_schedule(cfg.expert_schedule_at(state.update))
        for wu in range(1, n_warm + 1):
            if run.should_stop():
                break
            algo.begin_update(state)
            collector.collect(algo.buffer, state)
            with _gpu_lock(cfg.gpu_train_lock, dev):
                algo.update(collector.last_x, state)
            if wu % 10 == 0 or wu == n_warm:
                print(f"resume warmup {wu}/{n_warm} (buffers filling...)", flush=True)
        tally.plays.reset()
        tally.acts.reset()
        log.last_time = time.time()
        log.last_steps = state.steps
    while state.steps < cfg.total_steps and not run.stopped and not at_stop:
        plan.set_update(state.update)
        if cfg.has_expert_anneal():
            env.set_expert_schedule(cfg.expert_schedule_at(state.update))
        algo.begin_update(state)
        t0 = time.perf_counter()
        roll = collector.collect(algo.buffer, state)
        t1 = time.perf_counter()
        state.advance(roll.get("steps", cfg.num_steps * cfg.num_envs), roll)
        with _gpu_lock(cfg.gpu_train_lock, dev):
            metrics = algo.update(collector.last_x, state)
        log.update(state, roll, metrics, {"t_rollout": t1 - t0, "t_learn": time.perf_counter() - t1})
        at_stop = 0 < cfg.stop_update <= state.update
        last = run.should_stop() or state.steps >= cfg.total_steps or at_stop
        if run.save_due(state.update, last):
            ts = time.perf_counter()
            run.save(state, net, algo, env, plan, tally)
            print(f"checkpoint at update {state.update}: {time.perf_counter() - ts:.2f} s", flush=True)
            log.tables(state)
        if evaluator and state.update % cfg.eval_every == 0 and not run.stopped:
            log.eval(state, evaluator.run(net, plan.eval_combos(), collector.amp))
            for name, res in extra_evals.run(net, collector.amp):
                log.eval(state, res, name)
        if at_stop and not run.stopped:
            print(f"stop_update {cfg.stop_update}: stopping after update {state.update}", flush=True)
    log.finish(stopped=run.stopped)
    run.finish(net)


if __name__ == "__main__":
    main()
