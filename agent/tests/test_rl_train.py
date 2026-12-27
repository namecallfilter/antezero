"""The training loop (antezero_agent.train): a tiny CPU run, resume, the STOP file and the registries."""
import csv
from pathlib import Path
import json

import pytest
import torch

from antezero_agent import algorithms, models
from antezero_agent.config import parse
from antezero_agent.train import main

TINY = ["num_envs=8", "num_steps=16", "minibatch_size=64", "microbatch_size=32", "d_model=32", "layers=1", "heads=2",
        "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=2", "seed=1"]


def rows(run):
    return list(csv.DictReader(open(run / "log.csv")))


def test_tiny_run_trains_saves_and_resumes(tmp_path):
    args = [f"out_dir={tmp_path}", "name=t", *TINY, "start_frac=0.5", "start_frac_end=0",
            "start_frac_anneal_updates=2"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "t"
    assert [r["update"] for r in rows(run)] == ["1", "2"]
    assert [float(r["start_frac"]) for r in rows(run)] == [0.5, 0.25]
    # every column from the first row on, whether or not a game has finished yet
    head = set(rows(run)[0])
    assert {"win", "ante", "deck_cards", "start_win", "start_share", "win_unweighted", "ante_unweighted", "timeouts",
            "post_win_share", "kl_last", "clip_frac", "ev", "grad_norm", "grad_pg", "grad_v", "grad_cos",
            "t_rollout", "t_learn"} <= head
    assert [r["grad_pg"] == "nan" for r in rows(run)] == [False, True]   # measured at updates 1, 11, 21...
    for f in ("config.json", "ckpt.pt", "last.pt", "model.pt", "hands.csv", "jokers.csv", "combos.csv"):
        assert (run / f).exists(), f
    cfg = json.load(open(run / "config.json"))
    assert cfg["start_frac_end"] == 0 and "code" in cfg
    ck = torch.load(run / "ckpt.pt", weights_only=False)
    assert ck["state"]["update"] == 2 and ck["config"]["arch"] == "policy"
    with open(run / "log.csv", newline="") as f:
        old = list(csv.reader(f))
    k = old[0].index("kl_last")
    with open(run / "log.csv", "w", newline="") as f:   # a log.csv from code that did not log kl_last
        csv.writer(f).writerows([r[:k] + r[k + 1:] for r in old])
    main([*args, f"total_steps={3 * 8 * 16}"])   # resumes at update 2
    assert [r["update"] for r in rows(run)] == ["1", "2", "3"]
    assert [r["kl_last"] == "nan" for r in rows(run)] == [True, True, False]
    # a crash after a logged update but before its checkpoint: that row is dropped and logged again on resume
    ck3 = torch.load(run / "ckpt.pt", weights_only=False)
    assert ck3["state"]["update"] == 3
    log = (run / "log.csv").read_text()
    (run / "log.csv").write_text(log + log.splitlines()[-1].replace("3,", "4,", 1) + "\n")
    main([*args, f"total_steps={4 * 8 * 16}"])   # resumes at update 3
    assert [r["update"] for r in rows(run)] == ["1", "2", "3", "4"]


def test_a_stop_file_ends_the_run_with_a_checkpoint(tmp_path):
    run = tmp_path / "s"
    run.mkdir()
    (run / "STOP").touch()
    with pytest.raises(SystemExit) as e:
        main([f"out_dir={tmp_path}", "name=s", *TINY, "start_frac=0", f"total_steps={10 * 8 * 16}"])
    assert e.value.code == 143
    assert not (run / "STOP").exists()
    assert torch.load(run / "ckpt.pt", weights_only=False)["state"]["update"] == 1


def test_unknown_algorithm_and_model_are_rejected():
    cfg = parse([*TINY, "algo=nope"])
    with pytest.raises(SystemExit):
        algorithms.make(cfg, None, "cpu")
    with pytest.raises(SystemExit):
        models.build(parse([*TINY, "model=nope"]), None, "cpu")


def test_the_older_flags_still_parse():
    cfg = parse(["--name", "r", "--preset", "run95", "--set", "ppo.num_envs=256", "model.n_layers=4", "--resume",
                 "agent/runs/r/last.pt"])
    assert (cfg.name, cfg.d_model, cfg.layers, cfg.num_envs, cfg.resume) == ("r", 384, 4, 256, True)
    assert cfg.embed_from.endswith("384_v2.pt")
    with pytest.raises(SystemExit):   # a misspelt preset is an error, not the defaults
        parse(["--preset", "run59"])


def test_the_defaults_name_files_that_exist():
    cfg = parse([])   # (check() refuses a path that does not exist; the tests run from agent/, see conftest.py)
    assert cfg.len_buckets == 4
    assert Path(cfg.embed_from).exists() and Path(cfg.start_pool).exists()
    assert Path(parse(["d_model=384"]).embed_from).name == "text_embeddings_384_v2.pt"


def test_a_missing_path_is_a_config_error():
    with pytest.raises(SystemExit, match="start_pool: nope does not exist"):
        parse(["start_pool=nope"])
    with pytest.raises(SystemExit, match="embed_from"):
        parse(["embed_from=nope.pt"])
    parse(["start_pool=nope", "start_frac=0"])   # an unused pool is not checked


def test_a_non_finite_observation_stops_the_run_with_a_dump(tmp_path, monkeypatch):
    """No fallback: an inf/NaN observation feature raises, after writing the game to nonfinite_obs.jsonl, and no
    checkpoint is written after it (the last good ckpt.pt stays the resume point)."""
    import numpy as np

    from antezero_agent import env as env_mod
    args = [f"out_dir={tmp_path}", "name=nf", *TINY, "start_frac=0", f"total_steps={10 * 8 * 16}"]
    main([*args[:-1], f"total_steps={2 * 8 * 16}"])   # a good checkpoint at update 2
    run = tmp_path / "nf"
    ck_before = (run / "ckpt.pt").read_bytes()
    step, calls = env_mod.BalatroVecEnv.step, {"n": 0}

    def bad_step(self, *a, **k):
        out = step(self, *a, **k)
        calls["n"] += 1
        if calls["n"] == 20:   # in update 4's rollout (after update 3)
            self.obs_buffer[3, 8206] = np.inf
            self.obs_buffer[5, 10] = np.nan
        return out
    monkeypatch.setattr(env_mod.BalatroVecEnv, "step", bad_step)
    with pytest.raises(RuntimeError, match=r"non-finite observation features in the rollout after update 3: env 3 columns \[8206\]"):
        main(args)
    rec = json.loads((run / "nonfinite_obs.jsonl").read_text().splitlines()[-1])
    assert rec["update"] == 3 and rec["envs"] == [3, 5]
    assert rec["cols"] == {"3": [8206], "5": [10]} and rec["vals"] == {"3": ["inf"], "5": ["nan"]}
    g = rec["games"]["3"]
    assert {"seed", "acts", "picks", "combo"} <= set(g) and len(g["acts"]) == len(g["picks"]) > 0
    assert (run / "ckpt.pt").read_bytes() == ck_before   # (resumed at update 2, died in update 4's rollout)


def test_a_checkpoint_from_before_the_round_context_grew_resumes(tmp_path):
    """A run saved when round_ctx had one column less (before best_score): its weights and optimizer state load with
    a zero column, a resumed update steps, and the column stays zero while the feature is."""
    args = [f"out_dir={tmp_path}", "name=old", *TINY, "start_frac=0"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    p = tmp_path / "old" / "ckpt.pt"
    ck = torch.load(p, weights_only=False)
    full = ck["model"]["glob_ctx.weight"]
    ck["model"]["glob_ctx.weight"] = full[:, :-1].clone()
    cut = 0
    for sd in ck["opt"]:
        for st in sd["state"].values():
            for k, v in st.items():
                if torch.is_tensor(v) and v.shape == full.shape:
                    st[k], cut = v[:, :-1].clone(), cut + 1
    assert cut == 1
    torch.save(ck, p)
    from antezero_agent.env import BalatroEnv
    model, _ = models.load(p, BalatroEnv().groups)
    assert torch.equal(model.glob_ctx.weight[:, :-1], full[:, :-1].to(model.glob_ctx.weight.device)) and not model.glob_ctx.weight[:, -1].any()
    main([*args, f"total_steps={3 * 8 * 16}"])
    after = torch.load(p, weights_only=False)
    assert after["state"]["update"] == 3 and after["model"]["glob_ctx.weight"].shape == full.shape
    assert not after["model"]["glob_ctx.weight"][:, -1].any()
    assert not torch.equal(after["model"]["glob_ctx.weight"][:, :-1], full[:, :-1])


def test_a_fixed_entropy_bonus_follows_the_config_on_resume(tmp_path):
    args = [f"out_dir={tmp_path}", "name=e", *TINY, "start_frac=0"]
    main([*args, "ent_coef=0.01", f"total_steps={2 * 8 * 16}"])
    main([*args, "ent_coef=0.02", f"total_steps={3 * 8 * 16}"])
    assert [float(r["ent_coef"]) for r in rows(tmp_path / "e")] == [0.01, 0.01, 0.02]


def test_a_last_minibatch_of_one_row_is_a_config_error():
    with pytest.raises(SystemExit, match="one row"):
        parse([*TINY, "num_envs=3", "num_steps=3", "minibatch_size=4", "microbatch_size=4"])
    with pytest.raises(SystemExit, match="start_frac"):
        parse([*TINY, "start_frac=1.5"])


def test_a_log_row_cut_short_is_dropped_on_resume(tmp_path):
    from antezero_agent.logging.run_logger import _drop_rows_after
    log = tmp_path / "log.csv"
    for tail in ("3", "3,0.", "x"):
        log.write_text("update,v\n1,0.5\n2,0.6\n" + tail)
        _drop_rows_after(log, 2)
        assert log.read_text().split() == ["update,v", "1,0.5", "2,0.6"], tail


def test_out_of_memory_in_a_compiled_site_reaches_the_caller():
    """PPO halves the microbatch on it; it must not be taken for a compile failure (which ends compiling)."""
    from antezero_agent import speed as SP

    def oom(*a):
        raise torch.OutOfMemoryError("CUDA out of memory")
    site = SP.CompiledSite("t", lambda x: x, enabled=False)
    site.cfn = oom
    with pytest.raises(torch.OutOfMemoryError):
        site(1)
    assert not SP.is_off()


def test_a_non_finite_selection_feature_stops_the_run(tmp_path, monkeypatch):
    import numpy as np

    from antezero_agent import env as env_mod
    step = env_mod.BalatroVecEnv.step

    def bad_step(self, *a, **k):
        out = step(self, *a, **k)
        self._sel[2, 7] = np.inf
        return out
    monkeypatch.setattr(env_mod.BalatroVecEnv, "step", bad_step)
    with pytest.raises(RuntimeError, match=rf"env 2 columns \[{env_mod.BalatroEnv().obs_size + 7}\]"):
        main([f"out_dir={tmp_path}", "name=sel", *TINY, "start_frac=0", f"total_steps={8 * 16}"])
