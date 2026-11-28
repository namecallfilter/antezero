"""Training algorithms, by name (config `algo`). A new variant is a module here with a class of the `PPO`
interface (see ppo.py), registered in ALGORITHMS; the training loop does not change."""
from .ppo import PPO, PPOTrainer

ALGORITHMS = {"ppo": PPO}


def make(cfg, net, dev):
    if cfg.algo not in ALGORITHMS:
        raise SystemExit(f"config: algo {cfg.algo!r} is not one of {', '.join(ALGORITHMS)}")
    return ALGORITHMS[cfg.algo](cfg, net, dev)

__all__ = ["ALGORITHMS", "PPO", "PPOTrainer", "make"]
