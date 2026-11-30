"""Greedy evaluation (evaluation.py): the most likely action and picks, the same games played the same way each
time, and training unchanged by it."""
import csv

import torch

from antezero_agent import models
from antezero_agent.algorithms.collector import obs_tensor, policy_inputs
from antezero_agent.config import parse
from antezero_agent.evaluation import GreedyEval
from antezero_agent.train import main
from test_rl_train import TINY

CPU = torch.device("cpu")


def test_greedy_play_takes_the_most_likely_action_and_picks():
    cfg = parse([*TINY, "embed_from=", "eval_games=4", "num_envs=4"])
    ev = GreedyEval(cfg, CPU)
    model = models.build(cfg, ev.env.groups, CPU).model.eval()
    o, info = ev.env.reset(seeds=torch.arange(4).numpy())
    x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs_tensor(ev.env, CPU), o, info, CPU)
    a, _, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, greedy=True)
    a2, _, _, pk2, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, greedy=True)
    with torch.no_grad():
        out = model(x, extra=True)
        lp_a, _ = model.action_dist(out[0], out[3], mask)
    assert torch.equal(a, lp_a.argmax(1)) and torch.equal(a, a2) and torch.equal(pk, pk2)


def test_the_evaluation_plays_the_same_games_the_same_way():
    cfg = parse([*TINY, "embed_from=", "eval_games=6", "num_envs=4"])   # (more games than envs)
    ev = GreedyEval(cfg, CPU)
    net = models.build(cfg, ev.env.groups, CPU)
    combos = [("b_red", 8), ("b_blue", 8)]
    first, second = ev.run(net, combos, False), ev.run(net, combos, False)
    del first["seconds"], second["seconds"]
    assert first == second
    assert first["games"] == 6 and [n for n, _, _ in first["combos"].values()] == [3, 3]


def test_training_is_the_same_with_the_evaluation_on(tmp_path):
    args = [f"out_dir={tmp_path}", *TINY, f"total_steps={2 * 8 * 16}"]
    main([*args, "name=off", "eval_every=0"])
    main([*args, "name=on", "eval_every=1", "eval_games=4"])
    off, on = (torch.load(tmp_path / n / "ckpt.pt", weights_only=False) for n in ("off", "on"))
    assert all(torch.equal(off["model"][k], on["model"][k]) for k in off["model"])
    assert off["state"] == on["state"] and off["combos"] == on["combos"]
    rows = list(csv.DictReader(open(tmp_path / "on" / "eval.csv")))
    assert [(r["update"], r["deck"], r["stake"]) for r in rows] == [
        (u, d, "8") for u in ("1", "2") for d in ("b_red", "b_blue", "b_yellow", "b_green")]
    assert not (tmp_path / "off" / "eval.csv").exists()
