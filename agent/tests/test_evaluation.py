"""Greedy evaluation (evaluation.py): the most likely action and picks, the intended games, the same result each
time, training unchanged by it, and eval.csv across resumes, new runs and stops."""
import csv

import numpy as np
import pytest
import torch

from antezero_agent import models
from antezero_agent.algorithms.collector import obs_tensor, policy_inputs
from antezero_agent.config import as_dict, parse
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv, env_kwargs
from antezero_agent.evaluation import GreedyEval
from antezero_agent.train import main
from test_rl_train import TINY

CPU = torch.device("cpu")


def rows(path):
    return list(csv.DictReader(open(path)))


def tiny(*args):
    cfg = parse([*TINY, "embed_from=", *args])
    ev = GreedyEval(cfg, CPU)
    return cfg, ev, models.build(cfg, ev.env.groups, CPU)


def test_greedy_play_takes_the_most_likely_action_and_each_most_likely_pick(monkeypatch):
    cfg, ev, net = tiny("eval_games=8", "num_envs=8")
    model, env, obs = net.model.eval(), ev.env, ev.obs
    o, info = env.reset(seeds=np.arange(8))
    picks = 0
    for _ in range(12):
        inputs = policy_inputs(obs, o, info, CPU)
        a, _, _, pk, _, _ = model.act(*inputs, greedy=True)
        with monkeypatch.context() as m:   # the sampling path with every draw replaced by the most likely item
            m.setattr(torch, "multinomial", lambda p, n, replacement=False: p.argmax(-1, keepdim=True))
            a_ref, _, _, pk_ref, _, _ = model.act(*inputs)
        assert torch.equal(a, a_ref) and torch.equal(pk, pk_ref)
        picks += int((pk >= 0).sum())
        o, _, _, _, info = env.step(a.numpy(), np.ascontiguousarray(pk.numpy(), dtype=np.int32))
    assert picks > 0


def test_the_evaluation_plays_game_k_on_combo_k_from_seed_k():
    cfg, ev, net = tiny("eval_games=5", "num_envs=4")   # (more games than envs: the hand-off to the next game)
    combos = [("b_red", 8), ("b_blue", 8)]
    one = BalatroVecEnv(1, threads=2, **env_kwargs({**as_dict(cfg), "endless_ante": 8}))
    obs, ref = obs_tensor(one, CPU), []
    for k in range(5):   # each game alone
        one.set_deck(0, *combos[k % 2])
        o, info = one.reset(seeds=[900_000_000 + k])   # (TODO.md's greedy games)
        while True:
            a, _, _, pk, _, _ = net.model.act(*policy_inputs(obs, o, info, CPU), greedy=True)
            o, _, term, trunc, info = one.step(a.numpy(), np.ascontiguousarray(pk.numpy(), dtype=np.int32))
            if term[0] or trunc[0]:
                ref.append((bool(info["won"][0]), int(info["ante"][0]), int(info["steps"][0])))
                break
    res = ev.run(net, combos, False)
    assert res["steps_per_game"] == np.mean([s for _, _, s in ref]) and res["wins"] == sum(w for w, _, _ in ref)
    assert res["combos"] == {c: (len(g), sum(w for w, _, _ in g), np.mean([a for _, a, _ in g]))
                             for c, g in ((c, ref[j::2]) for j, c in enumerate(combos))}
    assert ev.run(net, combos, False)["steps_per_game"] == res["steps_per_game"]   # and the same the next time


def test_a_non_finite_observation_stops_the_evaluation():
    cfg, ev, net = tiny("eval_games=2", "num_envs=4")
    reset = ev.env.reset

    def bad_reset(seeds):
        o, info = reset(seeds=seeds)
        o["selection"][1, 0] = float("nan")
        return o, info
    ev.env.reset = bad_reset
    with pytest.raises(RuntimeError, match="non-finite observation features in the greedy evaluation: games \\[1\\]"):
        ev.run(net, [("b_red", 8)], False)


def test_training_is_the_same_with_the_evaluation_on(tmp_path):
    args = [f"out_dir={tmp_path}", *TINY, f"total_steps={2 * 8 * 16}"]
    # A oneDNN matmul that fails (some CI machines) turns oneDNN off for the rest of the process, so the second run
    # would use other kernels than the first: both runs go without it.
    with torch.backends.mkldnn.flags(enabled=False):
        main([*args, "name=off", "eval_every=0"])
        main([*args, "name=on", "eval_every=1", "eval_games=4"])
    off, on = (torch.load(tmp_path / n / "ckpt.pt", weights_only=False) for n in ("off", "on"))
    assert all(torch.equal(off["model"][k], on["model"][k]) for k in off["model"])
    assert off["state"] == on["state"] and off["combos"] == on["combos"]
    assert [(r["update"], r["deck"], r["stake"]) for r in rows(tmp_path / "on" / "eval.csv")] == [
        (u, d, "8") for u in ("1", "2") for d in ("b_red", "b_blue", "b_yellow", "b_green")]
    assert not (tmp_path / "off" / "eval.csv").exists()


def test_eval_csv_follows_the_checkpoint_and_starts_over_with_a_new_run(tmp_path):
    args = [f"out_dir={tmp_path}", "name=r", *TINY, "eval_every=1", "eval_games=2"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    path = tmp_path / "r" / "eval.csv"
    path.write_text(path.read_text() + "3,384,b_red,8,1,0,1.000\n")   # an evaluation after the last checkpoint
    main([*args, f"total_steps={3 * 8 * 16}"])   # resumes at update 2
    assert [r["update"] for r in rows(path)] == ["1", "1", "2", "2", "3", "3"]
    main([*args, "resume=0", f"total_steps={8 * 16}"])
    assert [r["update"] for r in rows(path)] == ["1", "1"]


def test_a_stop_saves_without_evaluating(tmp_path):
    run = tmp_path / "s"
    run.mkdir()
    (run / "STOP").touch()
    with pytest.raises(SystemExit):
        main([f"out_dir={tmp_path}", "name=s", *TINY, "eval_every=1", "eval_games=2", f"total_steps={10 * 8 * 16}"])
    assert (run / "ckpt.pt").exists() and not (run / "eval.csv").exists()


def test_a_fixed_deck_run_evaluates_the_configured_combo_after_a_resume(tmp_path):
    args = [f"out_dir={tmp_path}", "name=f", *TINY, "all_stakes=0", "stake_only=0", "eval_every=1", "eval_games=1"]
    main([*args, "deck=b_red", "stake=8", f"total_steps={2 * 8 * 16}"])
    main([*args, "deck=b_blue", "stake=1", f"total_steps={3 * 8 * 16}"])
    assert [(r["deck"], r["stake"]) for r in rows(tmp_path / "f" / "eval.csv")] == [
        ("b_red", "8"), ("b_red", "8"), ("b_blue", "1")]


def test_eval_extra_logs_each_evaluation_apart_and_leaves_the_main_one(tmp_path):
    args = [f"out_dir={tmp_path}", *TINY, "eval_every=1", "eval_games=2", f"total_steps={2 * 8 * 16}"]
    main([*args, "name=plain"])
    main([*args, "name=x", "eval_extra=s1,jokerless_s1"])
    plain, x = tmp_path / "plain", tmp_path / "x"
    assert rows(plain / "eval.csv") == rows(x / "eval.csv")
    off, on = (torch.load(d / "ckpt.pt", weights_only=False) for d in (plain, x))
    assert all(torch.equal(off["model"][k], on["model"][k]) for k in off["model"])
    assert [(r["update"], r["deck"], r["stake"]) for r in rows(x / "eval_s1.csv")] == [
        (u, d, "1") for u in ("1", "2") for d in ("b_red", "b_blue")]   # (2 games: the first 2 of the 15 decks)
    assert [(r["update"], r["deck"], r["stake"]) for r in rows(x / "eval_jokerless_s1.csv")] == [
        (u, "c_jokerless_1", "1") for u in ("1", "2")]
    # A resume drops their rows past the checkpoint too; a new run starts them over.
    path = x / "eval_s1.csv"
    path.write_text(path.read_text() + "3,384,b_red,1,1,0,1.000\n")
    main([*args, "name=x", "eval_extra=s1,jokerless_s1", f"total_steps={3 * 8 * 16}"])
    assert [r["update"] for r in rows(path)] == ["1", "1", "2", "2", "3", "3"]
    main([*args, "name=x", "resume=0", f"total_steps={8 * 16}"])
    assert not path.exists() and not (x / "eval_jokerless_s1.csv").exists()


def test_extra_evals_play_the_15_decks_at_their_stake():
    from antezero_agent.env import DECKS
    from antezero_agent.evaluation import ExtraEvals
    cfg, ev, net = tiny("eval_games=2", "eval_extra=s8,s1")
    extra = ExtraEvals(cfg, CPU, ev)
    assert [(n, e is ev, c) for n, e, c in extra.evals] == [
        ("s8", True, [(d, 8) for d in DECKS]), ("s1", True, [(d, 1) for d in DECKS])]
    assert [(name, res["games"]) for name, res in extra.run(net, False)] == [("s8", 2), ("s1", 2)]
    for bad in ("s9", "s1,s1"):
        with pytest.raises(SystemExit, match="eval_extra"):
            parse([*TINY, "embed_from=", f"eval_extra={bad}"])


def test_stop_update_ends_the_run_with_its_checkpoint_and_eval_and_a_later_one_resumes(tmp_path):
    args = [f"out_dir={tmp_path}", *TINY, "name=s", "eval_every=1", "eval_games=2", "save_every=100",
            f"total_steps={4 * 8 * 16}"]
    main([*args, "stop_update=2"])
    assert sorted({r["update"] for r in rows(tmp_path / "s" / "eval.csv")}) == ["1", "2"]
    assert torch.load(tmp_path / "s" / "ckpt.pt", weights_only=False)["state"]["update"] == 2
    main([*args, "stop_update=3"])   # (resumes from update 2; the schedules still read total_steps)
    assert sorted({r["update"] for r in rows(tmp_path / "s" / "eval.csv")}) == ["1", "2", "3"]
    with pytest.raises(SystemExit, match="stop_update"):
        parse([*TINY, "embed_from=", "stop_update=-1"])


def test_a_jokerless_evaluation_plays_challenge_runs():
    from antezero_agent.evaluation import ExtraEvals
    cfg, ev, net = tiny("eval_games=2", "eval_extra=jokerless_s1,s8")
    extra = ExtraEvals(cfg, CPU, ev)
    (n1, jl, combos1), (n2, main_ev, combos2) = extra.evals
    assert (n1, combos1, n2, main_ev) == ("jokerless_s1", [("b_red", 1)], "s8", ev)
    assert combos2 == [(d, 8) for d in DECKS]
    jl.env.set_deck(0, "b_red", 1)
    _, info = jl.env.reset(seeds=[900_000_000, 900_000_001])
    _, _, _, _, info = jl.env.step(np.full(2, ACTIONS.index("SELECT_BLIND"), np.int32))
    assert not info["illegal"].any() and info["challenge"].all()
    for name, res in extra.run(net, False):
        assert res["games"] == 2
        if name == "jokerless_s1":
            assert set(res["combos"]) == {("c_jokerless_1", 1)}
