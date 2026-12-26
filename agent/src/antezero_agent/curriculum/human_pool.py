"""Build a start pool from recordings of real games, checked against this sim (not RLBalatro's C++ port).

    python -m antezero_agent.curriculum.human_pool POOL_DIR rec1.bal rec2.bal ... [--points shop,blind]
    python -m antezero_agent.curriculum.human_pool POOL_DIR --clean CLEAN_DIR/*.bal [--wins-only]

--clean takes recordings written by clean_recording (they replay in this sim to the end, so every state along the
replay is used, not just the checkpointed ones; won runs' endless states included); --wins-only skips the runs
the current simulator replays as lost.

Each recording is replayed in the Rust StartPool. It is used up to its first problem: an action the sim rejects, or a
`#@` checkpoint whose ante, round or dollars differ from the sim's state at that point. Start points are taken from
its checkpoints before then: "shop" = the shop right after a cash-out, "blind" = each blind selection screen, never
action 0 (a normal start) or a won run. Written as POOL_DIR/index.jsonl + POOL_DIR/recordings (start_points.load_pool
reads it); building again into the same directory replaces a recording already in it. Prints one line per recording.
"""
import argparse
import json
from pathlib import Path

from ..env import BalatroEnv, StartPool


def checkpoints(text):
    """[(actions done, checkpoint dict)] and the action count."""
    out, n = [], 0
    for ln in text.splitlines()[1:]:
        s = ln.strip()
        if s.startswith("#@"):
            out.append((n, json.loads(s[2:])))
        elif s and not s.startswith("#"):
            n += 1
    return out, n


def prefix(text, k):
    """The script through its first k actions (comments and checkpoints kept)."""
    out, n = [], 0
    for ln in text.splitlines():
        s = ln.strip()
        if out and s and not s.startswith("#"):
            if n == k:
                break
            n += 1
        out.append(ln)
    return "\n".join(out) + "\n"


def reach(text, n):
    """How many of the first n actions the sim accepts."""
    lo, hi = 0, n
    if StartPool().add(prefix(text, n), [n])[0] >= 0:
        return n
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (m, hi) if StartPool().add(prefix(text, m), [m])[0] >= 0 else (lo, m)
    return lo


def check(text, env):
    """(blind-select and shop checkpoints in sync, why the rest was not used): ante and dollars compared there
    (elsewhere the env's auto-advance, e.g. the cash-out at ROUND_EVAL, moves past the recorded state)."""
    cps, n = checkpoints(text)
    r = reach(text, n)
    why = None if r == n else f"action {r + 1} not legal in the sim"
    cps = [(k, cp) for k, cp in cps if k <= r and cp.get("st") in ("BLIND_SELECT", "SHOP")]
    pool = StartPool()
    ids = pool.add(prefix(text, r), [k for k, _ in cps])
    good = []
    for (k, cp), sid in zip(cps, ids):
        if sid < 0:
            return good, f"action {k}: {pool.error()}"
        env.set_start(pool, int(sid), reseed=False)
        env.reset(seed=0)
        ante, dollars = float(env._buf[10]), float(env._buf[12])
        # (round is not compared: the sim and the game advance its counter at different points around skips)
        if (ante, dollars) != (float(cp["ante"]), float(cp["dollars"])):
            return good, (f"action {k}: sim ante {ante:g} ${dollars:g}, recorded ante {cp['ante']} "
                          f"${cp['dollars']}")
        good.append((k, cp))
    return good, why


def add_clean(p, text, hdr, kinds, wins_only, pool_dir, index, env):
    from .clean_recording import parse, replay, script
    info = next((json.loads(line[len("#azclean "):]) for line in text.splitlines() if line.startswith("#azclean ")), None)
    if info is None:
        print(f"{p.name}: no #azclean line (not clean_recording output): skipped")
        return 0
    head, items = parse(text)
    states, r, complete, outcome = replay(head, items, env)
    if not complete:
        print(f"{p.name}: replay stops at action {r + 1}: skipped")
        return 0
    if wins_only and not outcome["won"]:
        print(f"{p.name}: lost at ante {outcome['ante']}: skipped (--wins-only)")
        return 0
    pts = []
    for k in range(1, min(r, len(items)) + 1):
        st = states[k] if k < len(states) else None
        if st is None:
            continue
        if (st["state"] == "BLIND_SELECT" and "blind" in kinds) or (
                st["state"] == "SHOP" and items[k - 1][0] == "cash_out" and "shop" in kinds):
            pts.append((k, st))
    if pts:
        (pool_dir / "recordings" / p.name).write_text(script(head, items, pts[-1][0]))
    for k, st in pts:
        index.append({"id": 0, "k": k, "rec": p.name, "tags": {
            "ante": st["ante"], "round": st["round"], "state": st["state"], "dollars": st["dollars"],
            "stake": int(hdr.get("stake", 1)), "deck_name": hdr.get("deck", "b_red"), "challenge": "",
            "won": bool(st["win_notified"]), "n_jokers": len(st["jokers"]), "jokers": [c["key"] for c in st["jokers"]],
            "cons": [c["key"] for c in st["consumables"]], "rec": p.name, "k": k}})
    print(f"{p.name}: {len(items)} actions ({'won' if outcome['won'] else 'lost'}, best round {outcome['best_round']:.3g}), "
          f"{len(pts)} start points", flush=True)
    return len(pts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--points", default="shop,blind")
    ap.add_argument("--clean", action="store_true", help="files are clean_recording output: use the whole replay")
    ap.add_argument("--wins-only", action="store_true")
    a = ap.parse_args(argv)
    kinds = set(a.points.split(","))
    pool_dir = Path(a.pool)
    (pool_dir / "recordings").mkdir(parents=True, exist_ok=True)
    idx_path = pool_dir / "index.jsonl"
    names = {Path(f).name for f in a.files}
    old = [json.loads(line) for line in open(idx_path)] if idx_path.exists() else []
    index = [p for p in old if p["rec"] not in names]
    env = BalatroEnv()
    total = 0
    for f in a.files:
        p = Path(f)
        text = p.read_text()
        head = text.splitlines()[0].split()
        if "#rlrec" not in text:
            print(f"{p.name}: not a recording (no #rlrec header): skipped")
            continue
        hdr = dict(zip(head[::2], head[1::2]))
        if a.clean:
            total += add_clean(p, text, hdr, kinds, a.wins_only, pool_dir, index, env)
            continue
        good, why = check(text, env)
        # the action before each checkpoint (to tell a shop just after a cash-out)
        acts = [ln.strip() for ln in text.splitlines()[1:] if ln.strip() and not ln.strip().startswith("#")]
        pts = [(k, cp) for k, cp in good if k > 0 and (
            (cp.get("st") == "BLIND_SELECT" and "blind" in kinds)
            or (cp.get("st") == "SHOP" and acts[k - 1] == "cash_out" and "shop" in kinds))]
        if pts:
            (pool_dir / "recordings" / p.name).write_text(prefix(text, pts[-1][0]))
        for k, cp in pts:
            index.append({"id": 0, "k": k, "rec": p.name, "tags": {
                "ante": cp["ante"], "round": cp["round"], "state": cp["st"], "dollars": cp["dollars"],
                "stake": int(hdr.get("stake", 1)), "deck_name": hdr.get("deck", "b_red"),
                "challenge": hdr.get("challenge", ""), "n_jokers": len(cp.get("jokers", [])),
                "jokers": cp.get("jokers", []), "cons": cp.get("cons", []), "rec": p.name, "k": k}})
        total += len(pts)
        n = checkpoints(text)[1]
        print(f"{p.name}: {n} actions, in sync through action {good[-1][0] if good else -1}"
              f"{'' if why is None else ' (' + why + ')'}, {len(pts)} start points", flush=True)
    for i, p in enumerate(index):
        p["id"] = i
    with open(idx_path, "w") as fh:
        for p in index:
            fh.write(json.dumps(p) + "\n")
    print(f"{pool_dir}: {len(index)} start points ({total} from these recordings)")


if __name__ == "__main__":
    main()
