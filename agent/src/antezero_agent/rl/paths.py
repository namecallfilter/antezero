"""Where the package, agent/ and its data live, and how relative paths in a config are found."""
from pathlib import Path

PKG = Path(__file__).resolve().parent      # antezero_agent/rl
AGENT_ROOT = PKG.parents[2]                # agent/
DATA = AGENT_ROOT / "data"


def resolve(path):
    """A relative path as given (from the working directory), else inside agent/, else the repo."""
    p = Path(path)
    for cand in (p, AGENT_ROOT / p, PKG / p, PKG.parent / p, AGENT_ROOT.parent / p):
        if cand.exists():
            return cand
    raise FileNotFoundError(path)
