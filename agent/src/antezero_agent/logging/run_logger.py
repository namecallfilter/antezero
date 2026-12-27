"""log.csv rows (and W&B), and the interval tables written with each checkpoint."""
import csv
import json
import math
import os

import numpy as np
import torch

from ..env import HANDS
from .trackers import CONS_EVENTS, JOKER_COLUMNS, PLANETS, SPECTRALS, TAROTS


def _fmt(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.6g}"
    return v


def _deck(d):
    """A deck's name in W&B keys (b_red -> red)."""
    return d[2:] if d.startswith("b_") else d


def _drop_rows_after(path, update):
    """Rewrite a csv (log.csv, eval.csv) without its rows past `update`, and without a last row that a kill cut short
    (no line end, or not a full row). Nothing to drop: the file is left as it is."""
    text = open(path, newline="").read()
    rows = list(csv.reader(text.splitlines()))
    i = rows[0].index("update")

    def whole(r):
        try:
            return len(r) == len(rows[0]) and int(float(r[i])) <= update
        except ValueError:
            return False
    keep = [rows[0]] + [r for r in rows[1:] if whole(r)]
    if not text.endswith("\n") and len(keep) == len(rows) > 1:
        keep.pop()
    if len(keep) < len(rows):
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            csv.writer(f).writerows(keep)
        os.replace(tmp, path)
        print(f"{path.name}: dropped {len(rows) - len(keep)} rows past update {update} or cut short (logged after the "
              f"last checkpoint)", flush=True)


def joker_activation_wandb(js, wb=None, top=5, min_antes=20):
    """W&B values of the per-joker activation columns of an interval (js: flush() of the JokerTracker): the trigger
    rate (antes_trig / antes_held) of every joker held in at least `min_antes` antes, as the mean and the top /
    bottom `top` (jokers/trig_rate_mean, jokers/trig_top1_rate ...; names in a jokers/activation table), and the
    same for the targets (jokers/tgt_trig_rate_mean)."""
    i = {c: k for k, c in enumerate(JOKER_COLUMNS)}
    out, rows = {}, []
    for prefix, held, trig in (("", "antes_held", "antes_trig"), ("tgt_", "tgt_antes_held", "tgt_antes_trig")):
        rates = sorted(((v[i[trig]] / v[i[held]], nm) for nm, v in js.items() if v[i[held]] >= min_antes),
                       reverse=True)
        if not rates:
            continue
        out[f"jokers/{prefix}trig_rate_mean"] = float(np.mean([r for r, _ in rates]))
        for k, (r, nm) in enumerate(rates[:top]):
            out[f"jokers/{prefix}trig_top{k + 1}_rate"] = r
            rows.append([prefix + "top", k + 1, nm, r])
        for k, (r, nm) in enumerate(rates[::-1][:top]):
            out[f"jokers/{prefix}trig_bottom{k + 1}_rate"] = r
            rows.append([prefix + "bottom", k + 1, nm, r])
    if wb is not None and rows:
        try:
            import wandb
        except ImportError:
            return out
        out["jokers/activation"] = wandb.Table(columns=["list", "rank", "joker", "trig_rate"], data=rows)
    return out


def expert_joker_wandb(js, cfg, n_g):
    """W&B trigger & usage metrics for specialist joker groups (`target_jokers`, `boost_jokers`, `ban_jokers`)
    plus per-joker trigger rates for each anchor in `target_jokers`. Empty when none of the three are configured."""
    i = {c: k for k, c in enumerate(JOKER_COLUMNS)}
    denom = max(1, int(n_g))
    out = {}

    def _names(spec):
        if not spec:
            return []
        return [p.strip()[2:] if p.strip().startswith("j_") else p.strip()
                for p in str(spec).split(",") if p.strip()]

    for group, key in (("target", "target_jokers"), ("boost", "boost_jokers"), ("ban", "ban_jokers")):
        names = _names(cfg.get(key, ""))
        if not names:
            continue
        held = sum(js[nm][i["antes_held"]] for nm in names if nm in js)
        trig = sum(js[nm][i["antes_trig"]] for nm in names if nm in js)
        runs = sum(js[nm][i["runs"]] for nm in names if nm in js)
        wins = sum(js[nm][i["wins"]] for nm in names if nm in js)
        losses = sum(js[nm][i["losses"]] for nm in names if nm in js)
        out[f"expert/{group}_held_per_game"] = held / denom
        out[f"expert/{group}_trig_per_game"] = trig / denom
        out[f"expert/{group}_runs_per_game"] = runs / denom
        if held > 0:
            out[f"expert/{group}_trig_rate"] = trig / held
        if wins + losses > 0:
            out[f"expert/{group}_win_rate"] = wins / (wins + losses)

    for nm in _names(cfg.get("target_jokers", "")):
        v = js.get(nm)
        held = v[i["antes_held"]] if v else 0
        trig = v[i["antes_trig"]] if v else 0
        out[f"expert_joker/{nm}_trig_per_game"] = trig / denom
        if held > 0:
            out[f"expert_joker/{nm}_trig_rate"] = trig / held
    return out


def target_sold_wandb(js, wb=None, top=5, min_runs=20):
    """W&B values of the per-target sale columns of an interval (js: flush() of the JokerTracker): over all targeted
    runs, the sell rate (tgt_sold / tgt_runs, jokers/tgt_sold_rate), the share of sales that fired the sell ability
    (jokers/tgt_sold_trig_frac) and the mean sale ante (jokers/tgt_sold_ante_mean); and the `top` targets by sell rate
    among those with at least `min_runs` targeted runs (jokers/tgt_sold_top1_rate ...; with their trigger share and
    mean sale ante in a jokers/target_sold table)."""
    i = {c: k for k, c in enumerate(JOKER_COLUMNS)}
    runs, sold, trig, ante = (sum(v[i[c]] for v in js.values())
                              for c in ("tgt_runs", "tgt_sold", "tgt_sold_trig", "tgt_sold_ante_sum"))
    if not runs:
        return {}
    out = {"jokers/tgt_sold_rate": sold / runs}
    if sold:
        out["jokers/tgt_sold_trig_frac"] = trig / sold
        out["jokers/tgt_sold_ante_mean"] = ante / sold
    ranked = sorted(((v[i["tgt_sold"]] / v[i["tgt_runs"]], nm, v) for nm, v in js.items()
                     if v[i["tgt_runs"]] >= min_runs and v[i["tgt_sold"]] > 0), key=lambda x: (-x[0], x[1]))
    rows = []
    for k, (r, nm, v) in enumerate(ranked[:top]):
        out[f"jokers/tgt_sold_top{k + 1}_rate"] = r
        n = v[i["tgt_sold"]]
        rows.append([k + 1, nm, v[i["tgt_runs"]], r, v[i["tgt_sold_trig"]] / n, v[i["tgt_sold_ante_sum"]] / n])
    if wb is not None and rows:
        try:
            import wandb
        except ImportError:
            return out
        out["jokers/target_sold"] = wandb.Table(
            columns=["rank", "joker", "tgt_runs", "sold_rate", "trig_frac", "mean_sale_ante"], data=rows)
    return out


class RunLogger:
    """log.csv (+ W&B) rows of named values, and the interval tables written at each checkpoint."""

    def __init__(self, run_dir, cfg_dict, opt, resume, update=0):
        """`update`: the update the run resumes from; rows past it (logged after the last checkpoint, before a
        crash) are dropped, since the resumed run logs those updates again."""
        self.run = run_dir
        self.cfg = cfg_dict
        self.cols = None
        has_log = (run_dir / "log.csv").exists() and (run_dir / "log.csv").stat().st_size > 0
        has_ckpt = (run_dir / "ckpt.pt").exists()
        self.new = not (has_log and has_ckpt and resume)
        if not self.new:
            self.cols = open(run_dir / "log.csv").readline().strip().split(",")
            _drop_rows_after(run_dir / "log.csv", update)
            for path in sorted(run_dir.glob("eval*.csv")):   # (eval.csv and the eval_extra ones)
                _drop_rows_after(path, update)
        else:
            for path in run_dir.glob("eval*.csv"):
                path.unlink()
        self.logf = open(run_dir / "log.csv", "w" if self.new else "a", newline="")
        self.log = csv.writer(self.logf)
        self.wb = None
        if cfg_dict.get("wandb"):
            import wandb
            name = cfg_dict["name"]
            self.wb = wandb.init(entity=cfg_dict.get("wandb_entity") or None, project=cfg_dict["wandb"],
                                 name=f"balatro-{name}", id=cfg_dict.get("wandb_id") or f"balatro-{name}", resume="allow", config=cfg_dict,
                                 dir=str(run_dir))
        self.w_groups = [("weights/rms_muon" if isinstance(o, torch.optim.Muon) else "weights/rms_adam",
                          [q for g in o.param_groups for q in g["params"]]) for o in opt.opts]

    def write(self, row, extra_wb=None):
        if self.cols is None:
            self.cols = list(row)
            self.log.writerow(self.cols)
        elif extra := [k for k in row if k not in self.cols]:
            self._add_columns(extra)
        self.log.writerow([_fmt(row.get(k, float("nan"))) for k in self.cols])
        self.logf.flush()
        if self.wb:
            d = {f"train/{k}": float(v) for k, v in row.items() if k != "update" and not
                 (isinstance(v, float) and math.isnan(v))}
            with torch.no_grad():
                for k, ps in self.w_groups:
                    if ps:
                        d[k] = math.sqrt(float(torch.stack([q.float().square().sum() for q in ps]).sum())
                                         / sum(q.numel() for q in ps))
            self.wb.log({**d, **(extra_wb or {})}, step=row["update"])

    def _add_columns(self, extra):
        """Add columns to a resumed log.csv that older code wrote without them (NaN in its rows)."""
        self.logf.close()
        path = self.run / "log.csv"
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            csv.writer(f).writerows([rows[0] + extra] + [r + ["nan"] * len(extra) for r in rows[1:]])
        os.replace(tmp, path)
        self.cols += extra
        self.logf = open(path, "a", newline="")
        self.log = csv.writer(self.logf)

    def _append(self, name, header, rows):
        new = not (self.run / name).exists()
        if not new:
            self._widen(self.run / name, header)
        with open(self.run / name, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            w.writerows(rows)

    @staticmethod
    def _widen(path, header):
        """A table that older code wrote with fewer columns (a prefix of `header`) gets the new ones, empty in its
        rows."""
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        if not rows or len(rows[0]) >= len(header) or rows[0] != header[:len(rows[0])]:
            return
        extra = len(header) - len(rows[0])
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            csv.writer(f).writerows([header] + [r + [""] * extra for r in rows[1:]])
        os.replace(tmp, path)

    def interval_tables(self, update, steps, games, n_g, completion, cons, jok, hands, combos, best):
        head = [update, steps, games, n_g]
        completion.write_csv(self.run / "completion.csv")
        cc, js, (hs, h_wins) = cons.flush(), jok.flush(), hands.flush()
        self._append("hands.csv", ["update", "steps", "games", "interval_games", "interval_wins", "hand", "plays",
                                   "plays_won"], [[*head, h_wins, nm, *hs[k]] for k, nm in enumerate(HANDS)])
        self._append("jokers.csv", ["update", "steps", "games", "interval_games", "joker", *JOKER_COLUMNS],
                     [[*head, nm, *js[nm]] for nm in sorted(js)])
        self._append("consumables.csv", ["update", "steps", "games", "interval_games", "card", "set", *CONS_EVENTS],
                     [[*head, nm, st, *[cc.get(((nm, st), e), 0) for e in CONS_EVENTS]]
                      for nm, st in sorted({k[0] for k in cc})])
        self._append("combos.csv", ["update", "steps", "games", "deck", "stake", "combo_games", "combo_wins",
                                    "recent_n", "recent_win", "recent_ante"],
                     [[update, steps, games, d, s, combos.games.get((d, s), 0), combos.wins.get((d, s), 0), len(q),
                       f"{np.mean([w for w, _ in q]):.4f}", f"{np.mean([a for _, a in q]):.2f}"]
                      for (d, s), q in sorted(combos.recent.items())])
        json.dump({"unlocked": sorted(combos.unlocked), "passed": sorted(combos.passed),
                   "games": {f"{d}/{s}": n for (d, s), n in combos.games.items()},
                   "wins": {f"{d}/{s}": n for (d, s), n in combos.wins.items()}},
                  open(self.run / "curriculum.json", "w"), indent=1)
        if self.wb:
            # each (deck, stake): the win rate (combo/red_8) and mean final ante (combo_ante/red_8) of its last 500
            # fresh games, as recent_win / recent_ante in combos.csv
            per = {}
            for (d, s), q in combos.recent.items():
                k = f"{_deck(d)}_{s}"
                per[f"combo/{k}"] = float(np.mean([w for w, _ in q]))
                per[f"combo_ante/{k}"] = float(np.mean([a for _, a in q]))
            for st in ("tarot", "planet", "spectral"):
                per[f"consumables/{st}_used_per_game"] = sum(
                    v for (k, e), v in cc.items() if k[1] == st and e in ("used", "buy_use", "pack_pick")) / max(1, n_g)
                per[f"consumables/{st}_sold_per_game"] = sum(
                    v for (k, e), v in cc.items() if k[1] == st and e == "sold") / max(1, n_g)
            # each card: used (from the consumable slots, bought-and-used in the shop, or picked from a pack) and
            # sold per game, e.g. tarot/death_used_per_game (0 for the cards not seen this interval)
            for st, lst in (("tarot", TAROTS), ("planet", PLANETS), ("spectral", SPECTRALS)):
                for nm in lst:
                    per[f"{st}/{nm}_used_per_game"] = sum(
                        cc.get(((nm, st), e), 0) for e in ("used", "buy_use", "pack_pick")) / max(1, n_g)
                    per[f"{st}/{nm}_sold_per_game"] = cc.get(((nm, st), "sold"), 0) / max(1, n_g)
            for k, nm in enumerate(HANDS):
                per[f"hands/{nm.lower().replace(' ', '_')}_per_game"] = hs[k][0] / max(1, n_g)
            per.update(joker_activation_wandb(js, self.wb))
            per.update(expert_joker_wandb(js, self.cfg, n_g))
            per.update(target_sold_wandb(js, self.wb))
            for deck, b in best.items():
                per[f"best/{_deck(deck)}_stake"] = b["stake"]
            for st in completion.wins:
                for k in (1, 10, 100, 1000):
                    per[f"completion/stake{st}_ge{k}"] = completion.coverage(st, k)
            self.wb.log(per, step=update)

    def eval_table(self, update, steps, res, name=""):
        """A greedy evaluation (evaluation.GreedyEval.run): eval.csv rows per combo, W&B eval/* and
        eval_combo/<deck>_<stake> (its win rate); an eval_extra one named `name`: eval_<name>.csv, eval_<name>/* and
        eval_<name>_combo/*. With the final-boss eval: eval_boss.csv (a row per evaluation) and W&B eval_boss/*."""
        e = f"eval_{name}" if name else "eval"
        self._append(f"{e}.csv", ["update", "steps", "deck", "stake", "games", "wins", "ante"],
                     [[update, steps, d, s, n, w, f"{a:.3f}"] for (d, s), (n, w, a) in res["combos"].items()])
        if self.wb:
            self.wb.log({f"{e}/greedy_win": res["wins"] / res["games"], f"{e}/greedy_ante": res["ante"],
                         f"{e}/steps_per_game": res["steps_per_game"], f"{e}/timeouts": res["timeouts"],
                         f"{e}/illegal": res["illegal"], f"{e}/seconds": res["seconds"],
                         **{f"{e}_combo/{_deck(d)}_{s}": w / n for (d, s), (n, w, _) in res["combos"].items()}},
                        step=update)
        if "boss" in res:   # the final-boss eval (evaluation.boss_summary): eval_boss.csv, W&B eval_boss/*
            b = res["boss"]
            self._append(f"{e}_boss.csv", ["update", "steps", *b], [[update, steps, *map(_fmt, b.values())]])
            if self.wb:
                self.wb.log({f"{e}_boss/{k}": v for k, v in b.items()}, step=update)

    def finish(self, stopped=False):
        if self.wb:
            self.wb.finish(exit_code=143 if stopped else 0)
