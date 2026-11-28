"""Training: RLBalatro's recipe on the antezero Rust engine (the exact port of its env, antezero_sim.BalatroCoreVecEnv).

    az-rl-train name=az_0102                                   # config.py defaults
    az-rl-train configs/baseline_1024x64.yaml name=az_0102     # settings from YAML, then key=value overrides
    python -m antezero_agent.rl.train --preset run95 --name az_run95_d384_l8   # the older flags

A run lives in <out_dir>/<name> (checkpoint.py): config.json, log.csv, ckpt.pt (rerun the same command to resume),
ckpts/, model.pt, best/<deck>.bal (the best won game per deck) and the interval tables (logging/).

Each update: every env plays num_steps steps with the current policy (collector.py), then the algorithm trains on
the rollout (algorithms/, config `algo`). The network is models/ (config `model`); which game an env plays next
(deck, stake, start-pool state) is curriculum.py's.
"""
import numpy as np
import torch

from . import algorithms, models
from .checkpoint import Run
from .collector import Collector
from .config import as_dict, parse
from .curriculum import Combos, StartStates
from .env import make_vec_env
from .logging import BestGames, Logger, Trackers, new_completion
from .paths import resolve


def main(argv=None):
    cfg = parse(argv)
    cfgd = as_dict(cfg)
    run = Run(cfg, cfgd)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    amp = dev.type == "cuda" and cfg.bf16

    # ---- env, network, algorithm --------------------------------------------------------------------------------
    env = make_vec_env(cfg)
    net = models.build(cfg, env.groups, dev)
    algo = algorithms.make(cfg, net, dev)

    # ---- state: resumed, or fresh (optionally from other weights) -----------------------------------------------
    combos = Combos(cfg, env, np.random.default_rng(cfg.seed))
    completion = new_completion()
    st = run.resume(net, algo, env, combos, completion, dev)
    if st is not None:
        combos.rng = np.random.default_rng(cfg.seed + st["update"])
    else:
        st = {"steps": 0, "games": 0, "update": 0, "blinds_attempted": 0, **algo.new_state()}
        if cfg.init_from:
            net.init_from(run.init_source(), env.groups, dev)
    print(f"{cfg.name}: {sum(p.numel() for p in net.model.parameters()) / 1e6:.2f}M params on {dev}, {cfg.num_envs} "
          f"envs x {cfg.num_steps} steps, reward {cfg.reward_mode}, algo {cfg.algo}", flush=True)

    # ---- first games ------------------------------------------------------------------------------------------------
    pool = resolve(cfg.start_pool) if max(cfg.start_frac, cfg.start_frac_end) > 0 else None
    starts = StartStates(cfg, env, pool, cfg.seed, st["update"])
    starts.start()
    combos.start()
    trackers = Trackers(env, completion, cfg.endless_ante)
    best = BestGames(run.dir, cfgd, cfg.resume)
    collector = Collector(cfg, env, net, dev, amp, run.dir, combos, starts, trackers, best, st)
    first = collector.reset()
    if cfg.compile:
        net.probe(first, amp, algo.opt)
    algo.setup(first[0].shape[1], env.n_actions, amp)
    log = Logger(run.dir, cfg, cfgd, algo.opt, trackers, combos, starts, best, st)

    # ---- updates ----------------------------------------------------------------------------------------------------
    while st["steps"] < cfg.total_steps and not run.stopped:
        starts.set_update(st["update"])
        algo.begin_update(st)
        roll = collector.collect(algo.buffer)
        st["steps"] += cfg.num_steps * cfg.num_envs
        st["update"] += 1
        metrics = algo.update(collector.inputs[0], st)
        log.update(st, roll, metrics)
        last = run.should_stop() or st["steps"] >= cfg.total_steps
        if run.save_due(st["update"], last):
            run.save(st, net, algo, env, combos, completion)
            log.tables(st)
    log.finish(stopped=run.stopped)
    run.finish(net)


if __name__ == "__main__":
    main()
