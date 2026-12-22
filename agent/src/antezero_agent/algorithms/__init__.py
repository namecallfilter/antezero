"""Training algorithms, by name (config `algo`). A new variant is a module here with a class of the `PPO`
interface (see ppo.py), registered in ALGORITHMS; the training loop does not change."""
from .collector import Collector
from .ppo import PPO

ALGORITHMS = {"ppo": PPO}


def make(cfg, net, dev):
    """The run's algorithm (anneal=1: AnnealPPO, algorithms/anneal.py)."""
    if cfg.algo not in ALGORITHMS:
        raise SystemExit(f"config: algo {cfg.algo!r} is not one of {', '.join(ALGORITHMS)}")
    if getattr(cfg, "anneal", False):
        from .anneal import AnnealPPO
        return AnnealPPO(cfg, net, dev)
    return ALGORITHMS[cfg.algo](cfg, net, dev)


__all__ = ["ALGORITHMS", "Collector", "PPO", "make"]
