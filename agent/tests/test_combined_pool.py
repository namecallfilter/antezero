"""A combined start pool (pools.json) reads its members' indices and recordings in place. doc_human_gold_v1, the target
pool of runs 114 on (129l's tgt_start_pool), was a 144-recording copy of doc_gold_v1 + human_gold_v2_ante6; its
pools.json must give the same start positions, in the same order, as that copy."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from antezero_agent.curriculum.start_points import index_entries, load_pool

POOL = Path("pools/doc_human_gold_v1")
# sha256 over the old copy's index entries (in file order) and its recordings (by name): its index.jsonl and
# recordings/ at e90149d ("data: doc_human_gold_v1 start pool").
OLD_COPY_DIGEST = "bbf664788809f9810b8202a6ff8f6a83739e3f74fee52d61cf97315210670ead"


def digest(pool_dir):
    h, recs = hashlib.sha256(), {}
    for d, e in index_entries(pool_dir):
        h.update(json.dumps(e, sort_keys=True).encode())
        recs[e["rec"]] = d
    for rec in sorted(recs):
        h.update(rec.encode())
        h.update((recs[rec] / "recordings" / rec).read_bytes())
    return h.hexdigest()


def copy_of(pool_dir, dest):
    """The pool as one directory, as doc_human_gold_v1 used to be: the members' index lines, concatenated, and their
    recordings copied."""
    (dest / "recordings").mkdir(parents=True)
    lines = []
    for d, e in index_entries(pool_dir):
        lines.append(json.dumps(e))
        shutil.copy(d / "recordings" / e["rec"], dest / "recordings" / e["rec"])
    (dest / "index.jsonl").write_text("\n".join(lines) + "\n")
    return dest


def test_the_combined_pool_has_the_old_copys_entries_and_recordings():
    entries = index_entries(POOL)
    assert len(entries) == 5852 and len({e["rec"] for _, e in entries}) == 144
    assert {d.resolve().name for d, _ in entries} == {"doc_gold_v1", "human_gold_v2_ante6"}
    assert digest(POOL) == OLD_COPY_DIGEST


def test_the_combined_pool_loads_the_copys_start_states_in_its_order(tmp_path):
    pool, pts = load_pool(POOL, verbose=False)
    old_pool, old_pts = load_pool(copy_of(POOL, tmp_path / "copy"), verbose=False)
    assert len(pts) == 5852 and pts == old_pts   # (rec, k, tags, sid: the same points in the same order)
    for p, q in zip(pts, old_pts):
        assert pool._p.state_json(p["sid"]) == old_pool._p.state_json(q["sid"])
        assert pool._p.script(p["sid"]) == old_pool._p.script(q["sid"])
    # StartStates draws a point as rng.integers(len(points)) from default_rng([seed, update, 4]): same draws
    for seed, update in [(0, 0), (0, 20000)]:
        a, b = np.random.default_rng([seed, update, 4]), np.random.default_rng([seed, update, 4])
        assert ([pts[int(a.integers(len(pts)))]["sid"] for _ in range(500)]
                == [old_pts[int(b.integers(len(old_pts)))]["sid"] for _ in range(500)])


def test_a_filter_applies_to_the_combined_pool_as_to_the_copy(tmp_path):
    old = copy_of(POOL, tmp_path / "copy")
    for spec, lo, hi in [("", 0, 99), ("ante>=3", 0, 99), ("", 2, 5), ("deck_name=b_plasma", 0, 99)]:
        assert load_pool(POOL, spec, lo, hi, verbose=False)[1] == load_pool(old, spec, lo, hi, verbose=False)[1]


def test_a_recording_in_two_members_is_refused(tmp_path):
    for m in ("a", "b"):
        shutil.copytree("pools/human_gold_v2_ante6", tmp_path / m)
    (tmp_path / "ab").mkdir()
    (tmp_path / "ab" / "pools.json").write_text(json.dumps({"pools": ["../a", "../b"]}))
    with pytest.raises(ValueError, match="is in both"):
        index_entries(tmp_path / "ab")
