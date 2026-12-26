"""Rewrite a real-game recording (.bal) in the current recorder format, as this sim replays it.

    python -m antezero_agent.curriculum.clean_recording OUT_DIR rec.bal [rec2.bal ...] [--drop rec.bal:348,352 ...]

Every action line gets the recorder's notes (bridge recorder.lua): "card: <code>" for the card it acts on (the
consumable used, the shop / pack card bought or picked, the card sold, the booster opened, the voucher redeemed) and
"targets: <codes>" for the hand cards its indices name, in selection order; "busy: ..." notes are kept. Card codes
are the recorder's: S_A, S_A/m_glass/foil/Red, j_banner/polychrome. The notes come from this sim's state before the
action, so a replay can tell when its hand order drifts.

--drop removes action lines (1-based action numbers, e.g. drag lines the recorder logged that the game never did;
see deckfix drift_search.py) before replaying. Checkpoints (#@) are kept after their action (dropped with it). A
"#azclean" line after the header records the source, the drops, and the outcome here: whether the run is won, its
final ante, its best round total and best hand. Files that do not replay to the end are reported and not written.
"""
import argparse
import json
import math
from pathlib import Path

from ..env import ACTIONS, BalatroEnv, StartPool

RC = 8203  # round_ctx in the flat observation: [0] = ln(1 + last hand score)
PLAY = ACTIONS.index("PLAY")


def card_code(c):
    """The recorder's card_code: key (a playing card's rank code, then its enhancement), edition, seal."""
    if c.get("card"):
        s = c["card"] + ("" if c.get("key") in (None, "c_base") else "/" + c["key"])
    else:
        s = c["key"]
    if c.get("edition"):
        s += "/" + c["edition"]
    if c.get("seal"):
        s += "/" + c["seal"]
    return s


def parse(text):
    """(header lines, [(action, notes, [checkpoint lines])])."""
    lines = text.splitlines()
    head, items = [], []
    for ln in lines:
        s = ln.strip()
        if not items and (not head or s.startswith("#rlrec") or (s.startswith("#") and not s.startswith("#@"))):
            head.append(ln)
            continue
        if s.startswith("#@") or (s.startswith("#") and items):
            if items:
                items[-1][2].append(ln)
            else:
                head.append(ln)
            continue
        if not s:
            continue
        act, _, note = s.partition("#")
        items.append((act.strip(), [n.strip() for n in note.split(";") if n.strip().startswith("busy")], []))
    return head, items


def script(head, items, upto=None):
    return "\n".join([head[0]] + [a for a, _, _ in items[:upto]]) + "\n"


def notes_for(act, st):
    t = act.split()
    verb, args = t[0], [int(x) for x in t[1:] if x.lstrip("-").isdigit()]
    hand = st.get("hand") or []
    area = {"use": "consumables", "sell_cons": "consumables", "sell_joker": "jokers", "buy": "shop_jokers",
            "buy_use": "shop_jokers", "pick": "pack_cards", "open": "shop_booster", "redeem": "shop_vouchers"}.get(verb)
    out = []
    if area and args:
        cards = st.get(area) or []
        if args[0] < len(cards):
            out.append("card: " + card_code(cards[args[0]]))
    tg = args if verb in ("play", "discard") else args[1:] if verb in ("use", "pick") else []
    if tg:
        codes = [card_code(hand[i]) if i < len(hand) else "?" for i in tg]
        missing = sum(i >= len(hand) for i in tg)
        out.append("targets: " + " ".join(codes) + (f" ({missing} not in hand)" if missing else ""))
    return out


def replay(head, items, env):
    """Per action, the sim state before it (None where it cannot be restored), how far the sim accepts the script,
    and the outcome (won, final ante, best round total, best hand)."""
    n = len(items)
    full = script(head, items)
    pool = StartPool()
    restored_end = pool.add(full, n) >= 0
    terminal_end = not restored_end and pool.error() == f"the run is over after line {n}"
    if restored_end:
        r = n
    else:  # a terminal action is accepted, but no start point exists after it
        lo, hi = 0, n
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (m, hi) if StartPool().add(script(head, items, m), [m])[0] >= 0 else (lo, m)
        r = lo
    pool = StartPool()
    ids = pool.add(script(head, items, r), list(range(r + 1)))
    states = [json.loads(pool._p.state_json(int(i))) if i >= 0 else None for i in ids]
    best_round = best_hand = 0.0
    won, ante = False, 0
    for k in range(min(r + int(terminal_end), n)):
        st = states[k]
        if st is None:
            continue
        won |= bool(st["win_notified"])
        ante = max(ante, st["ante"])
        if not items[k][0].startswith("play"):
            continue
        env.set_start(pool, int(ids[k]), reseed=False)
        env.reset(seed=0)
        before = float(env._buf[15])
        if k + 1 <= r and ids[k + 1] >= 0:
            env.set_start(pool, int(ids[k + 1]), reseed=False)
            env.reset(seed=0)
            hand = math.expm1(float(env._buf[RC]))
        else:  # use a non-endless env for the actual native terminal outcome
            terminal_env = BalatroEnv()
            terminal_env.set_start(pool, int(ids[k]), reseed=False)
            terminal_env.reset(seed=0)
            _, _, terminated, _, info = terminal_env.step((PLAY, [int(x) for x in items[k][0].split()[1:]]))
            if info["illegal"] or not terminated:
                terminal_end = False
                continue
            hand = float(info["hand_score"])
            won |= info["won"]
            ante = max(ante, info["ante"])
        best_round, best_hand = max(best_round, before + hand), max(best_hand, hand)
    if r < len(states) and states[r] is not None:  # the state after the last action restored
        won |= bool(states[r]["win_notified"])
        ante = max(ante, states[r]["ante"])
    complete = restored_end or (terminal_end and r == n - 1)
    return states, r, complete, {"won": won, "ante": ante, "best_round": best_round, "best_hand": best_hand}


def clean(path, drops=(), env=None):
    env = env or BalatroEnv(endless_ante=16)
    text = Path(path).read_text()
    head, items = parse(text)
    items = [it for i, it in enumerate(items) if i + 1 not in set(drops)]
    states, r, complete, out = replay(head, items, env)
    lines = [head[0], *[h for h in head[1:]]]
    lines.insert(1 + any(h.startswith("#rlrec") for h in head[1:2]), "#azclean " + json.dumps(
        {"source": Path(path).name, "dropped_actions": sorted(drops), "actions": len(items), **out}))
    for k, (act, busy, cps) in enumerate(items):
        notes = busy + (notes_for(act, states[k]) if k < len(states) and states[k] else [])
        lines.append(act + ("   # " + "; ".join(notes) if notes else ""))
        lines.extend(cps)
    return "\n".join(lines) + "\n", r, len(items), complete, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--drop", action="append", default=[], help="NAME.bal:3,7 (1-based action numbers)")
    a = ap.parse_args(argv)
    drops = {}
    for d in a.drop:
        name, _, ks = d.rpartition(":")
        drops[Path(name).name] = [int(x) for x in ks.split(",") if x]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = BalatroEnv(endless_ante=16)
    for f in a.files:
        p = Path(f)
        text, r, n, complete, o = clean(p, drops.get(p.name, ()), env)
        msg = (f"{p.name}: {'replays to the end' if complete else f'NOT written: the sim stops at action {r + 1} of {n}'}"
               f"; won {o['won']}, ante {o['ante']}, best round {o['best_round']:.4g}, best hand {o['best_hand']:.4g}")
        print(msg, flush=True)
        if complete:
            (out_dir / p.name).write_text(text)


if __name__ == "__main__":
    main()
