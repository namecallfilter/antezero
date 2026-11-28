"""The training loop (antezero_agent.rl.train): a tiny CPU run, resume, the STOP file and the registries."""
import csv
import json

import pytest
import torch

from antezero_agent.rl import algorithms, models
from antezero_agent.rl.config import parse
from antezero_agent.rl.train import main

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
    for f in ("config.json", "ckpt.pt", "last.pt", "model.pt", "hands.csv", "jokers.csv", "combos.csv"):
        assert (run / f).exists(), f
    cfg = json.load(open(run / "config.json"))
    assert cfg["start_frac_end"] == 0 and "code" in cfg
    ck = torch.load(run / "ckpt.pt", weights_only=False)
    assert ck["state"]["update"] == 2 and ck["config"]["arch"] == "policy"
    main([*args, f"total_steps={3 * 8 * 16}"])   # resumes at update 2
    assert [r["update"] for r in rows(run)] == ["1", "2", "3"]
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
    from antezero_agent.rl.paths import resolve
    cfg = parse([])
    assert cfg.len_buckets == 4
    assert resolve(cfg.embed_from).exists() and resolve(cfg.start_pool).exists()
    assert resolve(parse(["d_model=384"]).embed_from).name == "text_embeddings_384_v2.pt"
