"""Checkpoints survive a hard reset: written via fsync + rename, the previous kept as ckpt.prev.pt, and a resume
falls back to it when ckpt.pt is unreadable."""
import csv

from antezero_agent.train import main
from test_anneal import TINY


def test_resume_falls_back_to_the_previous_checkpoint(tmp_path, capsys):
    args = [f"out_dir={tmp_path}", "name=r", *TINY, "save_every=1", "num_envs=8", "num_steps=16"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    d = tmp_path / "r"
    assert (d / "ckpt.pt").exists() and (d / "ckpt.prev.pt").exists() and not (d / "ckpt.tmp").exists()
    (d / "ckpt.pt").write_bytes((d / "ckpt.pt").read_bytes()[:1000])   # (a torn write)
    main([*args, f"total_steps={3 * 8 * 16}"])
    out = capsys.readouterr().out
    assert "unreadable" in out and "ckpt.prev.pt at update 1" in out
    assert [r["update"] for r in csv.DictReader(open(d / "log.csv"))][-1] == "3"   # (resumed at update 1, ran 2 and 3)


def test_backup_dir_copies_and_is_a_resume_fallback(tmp_path, capsys):
    import time
    bk = tmp_path / "hdd"
    args = [f"out_dir={tmp_path}", "name=b", *TINY, "save_every=1", "num_envs=8", "num_steps=16",
            f"ckpt_backup_dir={bk}"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    for _ in range(50):
        if (bk / "ckpt_u00002.pt").exists():
            break
        time.sleep(0.1)
    assert (bk / "ckpt_u00001.pt").exists() and (bk / "ckpt_u00002.pt").exists()
    d = tmp_path / "b"
    for f in ("ckpt.pt", "ckpt.prev.pt"):
        (d / f).write_bytes(b"x")
    main([*args, f"total_steps={3 * 8 * 16}"])
    assert "ckpt_u00002.pt at update 2" in capsys.readouterr().out
