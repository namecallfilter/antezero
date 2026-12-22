"""Run the value-probe benches (value_probe.bench / value_probe.bc_bench, small-arch branch) with the entity encoder.

The benches live on the small-arch branch, which another agent is editing; this wrapper adds the encoder without
touching them. It loads this branch's semantic_spec + models/entity_encoder into the `antezero_agent` package that is
on PYTHONPATH (small-arch's), wraps the model factory so the trunk's center table comes from the encoder, and passes
everything else through to the bench's own CLI.

    PYTHONPATH=<small-arch>/agent/src python entity_bench.py value train --data DIR --d 192 --layers 6 --heads 6 \
        --entity-encoder set+graph --id-dropout 0.1 --holdout 15 --name 200_s0 ...
    PYTHONPATH=<small-arch>/agent/src python entity_bench.py bc train --data DIR ... --entity-encoder set

Extra flags (removed before the bench parses its own):
    --entity-encoder none|set|set+graph   none = per-id rows (the bench's default model)
    --id-dropout P          row dropout of the per-id residual (encoder modes)
    --holdout N             N jokers (fixed RNG over jokers held in >= 0.5% of train states) never get an id: UNK row
                            (none) or spec only (encoder). Their keys and the test metrics on states holding one of
                            them are added to the result record (final_holdout / final_rest).
    --enc-layers L, --graph-layers L, --enc-heads H
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src" / "antezero_agent"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--entity-encoder", default="none", choices=["none", "set", "set+graph"])
    ap.add_argument("--id-dropout", type=float, default=0.0)
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--enc-layers", type=int, default=1)
    ap.add_argument("--graph-layers", type=int, default=1)
    ap.add_argument("--enc-heads", type=int, default=4)
    a, rest = ap.parse_known_args(argv)
    bench_kind, rest = rest[0], rest[1:]

    import antezero_agent                     # the bench's package (small-arch on PYTHONPATH)
    import antezero_agent.models as M
    from antezero_agent.env import IDS, _layout
    ours = json.loads((SRC / "ids.json").read_text())
    if ours["center"] != IDS["center"]:
        raise SystemExit("ids.json differs between this branch and the bench's package: center rows would not match")
    _load("antezero_agent.semantic_spec", SRC / "semantic_spec.py")
    E = _load("antezero_agent.models.entity_encoder", SRC / "models" / "entity_encoder.py")
    B = __import__(f"antezero_agent.value_probe.{'bench' if bench_kind == 'value' else 'bc_bench'}",
                   fromlist=["x"])
    groups, _ = _layout()
    jo, jr, jc = {name: (o, r, c) for name, o, r, c in groups}["jokers"]

    def joker_block(data, idx, chunk=8192):
        """The joker columns of data.states[idx], read in chunks (a full obs row is ~33 KB)."""
        return np.concatenate([np.asarray(data.states[idx[i:i + chunk]])[:, jo:jo + jr * jc]
                               for i in range(0, len(idx), chunk)]) if len(idx) else np.zeros((0, jr * jc))

    st = {"data": None, "holdout": [], "enc": None, "model": None, "eval": None}

    data_cls = "ValueData" if bench_kind == "value" else "BCData"
    Orig = getattr(B, data_cls)

    class Data(Orig):                         # capture the data (the hold-out set is picked from its train states)
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            st["data"] = self
            if a.holdout:
                rng = np.random.default_rng(0)
                idx = np.sort(rng.choice(self.train_idx, min(len(self.train_idx), 100_000), replace=False))
                st["holdout"] = E.pick_holdout(joker_block(self, idx), groups, n=a.holdout)
                print(f"[entity] held-out jokers ({len(st['holdout'])}): {', '.join(st['holdout'])}", flush=True)

    setattr(B, data_cls, Data)

    make0 = M._make

    def make(mc, gr):
        m = make0(mc, gr)
        if mc.get("arch", "policy") == "policy" and (a.entity_encoder != "none" or st["holdout"]):
            st["enc"] = E.attach_entity_encoder(m, a.entity_encoder, id_dropout=a.id_dropout,
                                                holdout=st["holdout"], layers=a.enc_layers,
                                                graph_layers=a.graph_layers, heads=a.enc_heads)
            n = sum(p.numel() for p in st["enc"].parameters()) if st["enc"] is not None else 0
            print(f"[entity] encoder {a.entity_encoder}: {n:,} parameters (+ the shared tables)", flush=True)
        st["model"] = m
        return m

    M._make = make
    if hasattr(B, "_make"):
        B._make = make

    if bench_kind == "value":
        pred0 = B.predict

        def predict(model, data, idx, dev, bs=1024, amp=False):
            st["eval"] = (model, dev, amp)
            return pred0(model, data, idx, dev, bs=bs, amp=amp)

        B.predict = predict

        def subset_metrics(idx):
            model, dev, amp = st["eval"]
            return B.eval_metrics(st["data"], idx, *pred0(model, st["data"], idx, dev, amp=amp))
    else:
        ev0 = B.evaluate

        def evaluate(model, data, idx, dev, bs=1024, amp=False):
            st["eval"] = (model, dev, amp)
            return ev0(model, data, idx, dev, bs=bs, amp=amp)

        B.evaluate = evaluate

        def subset_metrics(idx):
            model, dev, amp = st["eval"]
            return ev0(model, st["data"], idx, dev, amp=amp)

    app0 = B.append_result

    def append_result(data, rec):
        rec["entity"] = {"encoder": a.entity_encoder, "id_dropout": a.id_dropout, "holdout": st["holdout"],
                         "enc_layers": a.enc_layers, "graph_layers": a.graph_layers,
                         "enc_params": sum(p.numel() for p in st["enc"].parameters()) if st["enc"] else 0}
        if st["holdout"] and rec.get("kind") != "baseline" and st["eval"] is not None:
            te = data.test_idx
            h = E.holds_any(joker_block(data, te), groups, st["holdout"])
            rec["final_holdout"] = subset_metrics(te[h]) if h.any() else None
            rec["final_rest"] = subset_metrics(te[~h]) if (~h).any() else None
            rec["entity"]["n_test_holdout"] = int(h.sum())
            print(f"[entity] test states holding a held-out joker: {int(h.sum()):,}; "
                  f"metrics {json.dumps(rec['final_holdout'])[:300]}", flush=True)
        app0(data, rec)

    B.append_result = append_result
    B.main(rest)


if __name__ == "__main__":
    main()
