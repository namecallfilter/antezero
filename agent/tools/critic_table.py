"""Print critic_bench.py's results (a results directory) as markdown tables."""
import json
import sys
from pathlib import Path


def main(d):
    d = Path(d)
    rows = []
    for p in sorted(d.glob("*.json")):
        if p.name == "timing.json":
            continue
        rows.append(json.loads(p.read_text()))
    tim = json.loads((d / "timing.json").read_text()) if (d / "timing.json").exists() else {}
    ctl = tim.get("control", {})
    print("| arm | Brier (end) | early-stopped Brier (step) | log-loss | EV | ECE | Brier@start | test curve | policy KL mean (p99) | "
          "trained params | train ms/step | fwd ms (x ctl) | fwd+bwd ms (x ctl) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows.sort(key=lambda r: r["end"]["all"]["brier"])
    for r in rows:
        e = r["end"]["all"]
        st = r.get("start", {}).get("all", {}).get("brier")
        cur = "/".join(f"{c['step']}:{c['brier']:.4f}" for c in r.get("curve", []))
        b = r.get("best")
        es = f"{b['all']['brier']:.5f} ({r['best_valid'][1]})" if b else ""
        kl = r.get("policy_kl")
        t = tim.get(r["arm"], {})
        f = (f"{t['fwd_ms']:.1f} ({t['fwd_ms'] / ctl['fwd_ms']:.2f})" if t and ctl else "")
        fb = (f"{t['fwd_bwd_ms']:.1f} ({t['fwd_bwd_ms'] / ctl['fwd_bwd_ms']:.2f})" if t and ctl else "")
        print(f"| {r['arm']} | {e['brier']:.5f} | {es} | {e['logloss']:.4f} | {e['ev']:.4f} | {r['end']['ece']:.4f} | "
              f"{'' if st is None else f'{st:.5f}'} | {cur} | "
              f"{'' if not kl else f'{kl['mean']:.3f} ({kl['p99']:.2f})'} | {r.get('params_trained', '')} | "
              f"{r.get('train_ms_per_step', 0):.1f} | {f} | {fb} |")
    print("\nBrier by ante (held-out):\n")
    print("| arm | " + " | ".join(f"a{a}" for a in range(1, 9)) + " |")
    print("|---|" + "---|" * 8)
    for r in rows:
        print(f"| {r['arm']} | " + " | ".join(
            f"{r['end'][f'ante{a}']['brier']:.4f}" if r["end"].get(f"ante{a}") else "" for a in range(1, 9)) + " |")
    r0 = rows[0]
    print("\nn / base rate by ante: " + ", ".join(
        f"a{a} {r0['end'][f'ante{a}']['n']}/{r0['end'][f'ante{a}']['base']:.2f}" for a in range(1, 9)
        if r0["end"].get(f"ante{a}")))
    print("\nReliability (mean p -> outcome), best arm and control:")
    for r in rows:
        if r["arm"] in (rows[0]["arm"], "control", "rollout_value_117e"):
            print(r["arm"], " ".join(f"{x['p']:.2f}->{x['y']:.2f}({x['n']})" for x in r["end"]["reliability"]
                                     if x["n"]))


if __name__ == "__main__":
    main(sys.argv[1])
