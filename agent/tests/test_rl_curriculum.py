"""The start-pool anneal of the curriculum (antezero_agent.rl)."""
from types import SimpleNamespace

import pytest

from antezero_agent.rl.config import parse
from antezero_agent.rl.curriculum import StartStates


def stub_env(n=4):
    return SimpleNamespace(n=n, set_deck=lambda *a: None, set_challenge=lambda *a: None,
                           set_start=lambda *a: None)


# ---- start_frac anneal ----------------------------------------------------------------------------------------------

def test_without_an_end_the_share_stays_start_frac():
    cfg = parse([])
    assert [cfg.start_frac_at(u) for u in (0, 500, 10**6)] == [0.2, 0.2, 0.2]


def test_the_share_anneals_linearly_then_holds():
    cfg = parse(["start_frac=0.2", "start_frac_end=0", "start_frac_anneal_updates=20000"])
    assert cfg.start_frac_at(0) == pytest.approx(0.2)
    assert cfg.start_frac_at(5000) == pytest.approx(0.15)
    assert cfg.start_frac_at(10000) == pytest.approx(0.1)
    assert cfg.start_frac_at(20000) == pytest.approx(0.0)
    assert cfg.start_frac_at(50000) == pytest.approx(0.0)
    up = parse(["start_frac=0", "start_frac_end=0.4", "start_frac_anneal_updates=10"])
    assert up.start_frac_at(5) == pytest.approx(0.2)


@pytest.mark.parametrize("args", [["start_frac_end=1.5", "start_frac_anneal_updates=10"],
                                  ["start_frac_end=0"]])
def test_bad_anneals_are_rejected(args):
    with pytest.raises(SystemExit):
        parse(args)


def test_start_states_draw_with_the_annealed_share(monkeypatch):
    import antezero_agent.rl.curriculum as cur
    pts = [{"sid": i, "tags": {"ante": 3}} for i in range(5)]
    monkeypatch.setattr(cur, "load_pool", lambda *a, **k: (object(), pts))
    cfg = parse(["start_frac=0.5", "start_frac_end=0", "start_frac_anneal_updates=100"])
    s = StartStates(cfg, stub_env(64), "pool", seed=0, update=0)
    s.start()
    assert 0 < (s.nxt >= 0).sum() < 64
    s.set_update(100)
    assert s.frac == 0
    for i in range(64):
        s.assign(i)
    assert (s.nxt < 0).all()
    # a pool is loaded when only the end share is positive
    s0 = StartStates(parse(["start_frac=0", "start_frac_end=0.3", "start_frac_anneal_updates=10"]), stub_env(), "p",
                     seed=0, update=0)
    assert s0.on and s0.frac == 0
