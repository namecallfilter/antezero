"""Start pools: mid-run states of recorded games that training episodes can start from (BalatroEnv.set_start)."""
import json
import re
from pathlib import Path

COND = re.compile(r"^\s*(!?)([a-z_0-9]+)\s*(>=|<=|!=|=|>|<|:)\s*(.+?)\s*$")


def parse_filter(spec):
    """'ante>=3,jokers:j_baron' -> a predicate over a tags dict."""
    conds = []
    for part in [p for p in (spec or "").split(",") if p.strip()]:
        m = COND.match(part)
        if not m:
            raise ValueError(f"bad start filter condition {part!r}")
        neg, key, op, val = m.groups()
        try:
            num = float(val)
        except ValueError:
            num = None
        conds.append((neg == "!", key, op, val, num))

    def ok(tags):
        for neg, key, op, val, num in conds:
            if key not in tags:
                raise KeyError(f"start filter: no tag {key!r} (tags: {', '.join(sorted(tags))})")
            t = tags[key]
            if op == ":":
                r = val in t
            else:
                x, y = (float(t), num) if num is not None and isinstance(t, (int, float)) else (str(t), val)
                r = {">=": x >= y, "<=": x <= y, ">": x > y, "<": x < y, "=": x == y, "!=": x != y}[op]
            if r == neg:
                return False
        return True
    return ok


POOLS_FILE = "pools.json"   # a combined pool: {"pools": [member dirs, relative to it]} in place of index.jsonl


def index_entries(pool_dir):
    """[(directory, entry)] of the pool's index, where `directory` holds the entry's recordings/. A pool directory has
    an index.jsonl and recordings/, or a pools.json that lists member pools: their entries, in the listed order, each
    read from its own directory (so a combined pool needs no copies). A recording name in two members is an error."""
    pool_dir = Path(pool_dir)
    if not (pool_dir / POOLS_FILE).exists():
        return [(pool_dir, json.loads(l)) for l in open(pool_dir / "index.jsonl") if l.strip()]
    out, seen = [], {}
    for member in json.loads((pool_dir / POOLS_FILE).read_text())["pools"]:
        for d, e in index_entries(pool_dir / member):
            if seen.setdefault(e["rec"], d) != d:
                raise ValueError(f"start pool {pool_dir}: recording {e['rec']} is in both {seen[e['rec']]} and {d}")
            out.append((d, e))
    return out


def read_index(pool_dir):
    return [e for _, e in index_entries(pool_dir)]


def load_pool(pool_dir, spec="", ante_min=0, ante_max=99, verbose=True):
    """Load the pool's points that pass the filter into a StartPool (one replay per recording)."""
    from ..env import StartPool
    pool_dir = Path(pool_dir)
    pred = parse_filter(spec)
    entries = index_entries(pool_dir)
    rec_dir = {p["rec"]: d for d, p in entries}
    pts = [p for _, p in entries if ante_min <= p["tags"]["ante"] <= ante_max and pred(p["tags"])]
    pool = StartPool()
    by_rec = {}
    for p in pts:
        by_rec.setdefault(p["rec"], []).append(p)
    out = []
    for rec, ps in sorted(by_rec.items()):
        script = (rec_dir[rec] / "recordings" / rec).read_text()
        ids = pool.add(script, [p["k"] for p in ps])
        for p, sid in zip(ps, ids):
            if sid < 0:
                if verbose:
                    print(f"start pool: {rec} action {p['k']} not loadable: {pool.error()}", flush=True)
                continue
            out.append({**p, "sid": int(sid)})
    if verbose:
        print(f"start pool {pool_dir}: {len(out)} of {len(entries)} points pass "
              f"(ante {ante_min}..{ante_max}{', ' + spec if spec else ''}), "
              f"from {len(by_rec)} recordings", flush=True)
    return pool, out
