"""Tests for `.replay` compressed replay pack codec (`antezero_agent.replay_pack`)."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from antezero_agent.replay_common import Rans, RansReader
from antezero_agent.replay_pack import (
    DECKS,
    Replay,
    ReplayPack,
    pack_replays,
)

RECORDINGS_DIR = Path(__file__).resolve().parents[1] / "pools" / "human_gold_v2_ante6" / "recordings"


def test_roundtrip_all_action_variants_and_escapes():
    """Cover every Step variant from sim/src/balatro/script.rs + >16-card masks + challenges."""
    bal = "\n".join(
        [
            "# leading comment",
            "seed 8KXCIX3Y deck b_challenge stake 1 challenge c_omelette_1",
            "select",
            "skip",
            "reroll_boss",
            "play 4 2 0 1 3",          # unordered -> canonical 0 1 2 3 4
            "discard 7 6 5 4 3",
            "play 9 8 1",              # 16-bit mask
            "discard 10 9 0",          # 16-bit mask
            "play 20 19 0",            # >16-bit varint mask
            "discard 21 0",            # >16-bit varint mask
            "use 0",
            "use 1 4 2",
            "buy_use 0 3 1",
            "pick 2",
            "pick 0 5 1",
            "buy 0",
            "buy 3",
            "redeem 0",
            "open 1",
            "sell_joker 4",
            "sell_cons 1",
            "move_joker 0 3",
            "move_hand 7 2",
            "reroll",
            "end_shop",
            "cash_out",
            "skip_pack",
            "sort_rank",
            "sort_suit",
            "endless",
            "dbg_skip_pack",
            "dbg_reseed NEWSEED1",
            "dbg_fight bl_final_bell",
            "dbg_pack_joker 0 j_joker",
            "dbg_pack_card 1 c_soul j_perkeo",
        ]
    )
    r = Replay.from_bal(bal)
    blob = pack_replays([r])
    pack = ReplayPack(blob)
    assert len(pack) == 1
    out = pack[0]
    assert out == r
    assert out.challenge == "c_omelette_1"
    assert out.deck == "b_challenge"
    assert "play 0 1 2 3 4" in out.to_bal()
    assert "play 0 19 20" in out.to_bal()
    assert "dbg_pack_card 1 c_soul j_perkeo" in out.to_bal()


def test_empty_pack_and_empty_replay():
    # Empty pack
    blob0 = pack_replays([])
    pack0 = ReplayPack(blob0)
    assert len(pack0) == 0
    assert pack0.decode_all() == []

    # Pack with empty action list + normal game
    r_empty = Replay(seed="EMPTY001", deck="b_red", stake=8, actions=())
    r_small = Replay.from_bal("seed SMALL001 deck b_blue stake 8\nselect\nplay 0 1\ncash_out\n")
    blob = pack_replays([r_empty, r_small, r_empty])
    pack = ReplayPack(blob)
    assert len(pack) == 3
    assert pack[0] == r_empty
    assert pack[1] == r_small
    assert pack[2] == r_empty


def test_implicit_sequential_test_suite():
    """Verify automatic header elision for TEST0000..TEST0049 (DECKS[k % 15], stake=8)."""
    replays = []
    for k in range(50):
        bal = (
            f"seed TEST{k:04d} deck {DECKS[k % 15]} stake 8\n"
            "select\nplay 0 1 2 3 4\ncash_out\nend_shop\nselect\n"
        )
        replays.append(Replay.from_bal(bal))

    blob = pack_replays(replays)
    pack = ReplayPack(blob)
    assert pack.implicit_spec is not None
    assert pack.implicit_spec.prefix == "TEST"
    assert pack.implicit_spec.deck_cycle is True
    assert pack.decode_all() == replays
    # Random access check
    assert pack[37] == replays[37]
    assert pack[37].seed == "TEST0037"
    assert pack[37].deck == DECKS[37 % 15]


def test_implicit_sequential_letter_o_seeds():
    """The benchmark suites write their seeds with the letter O for 0; their headers are elided too."""
    from antezero_agent.evaluation import make_seed_fn

    for suite, prefix in (("test", "TEST"), ("val", "VAL")):
        seed_fn = make_seed_fn(suite)
        for start in (0, 95):
            replays = [
                Replay.from_bal(f"seed {seed_fn(k)} deck {DECKS[k % 15]} stake 8\nselect\nskip\n")
                for k in range(start, start + 30)
            ]
            pack = ReplayPack(pack_replays(replays))
            assert pack.implicit_spec is not None
            assert (pack.implicit_spec.prefix, pack.implicit_spec.start_index) == (prefix, start)
            assert pack.implicit_spec.letter_o == ("O" in seed_fn(start))
            assert pack.decode_all() == replays


def test_mixed_zero_and_letter_o_seeds_keep_their_headers():
    seeds = ["TESTO008", "TESTO009", "TESTO01O", "TESTO011"]
    replays = [Replay.from_bal(f"seed {s} deck b_red stake 8\nselect\n") for s in seeds]
    pack = ReplayPack(pack_replays(replays))
    assert pack.implicit_spec is None
    assert pack.decode_all() == replays


def test_implicit_sequential_fixed_deck():
    replays = [
        Replay.from_bal(f"seed VAL{k:05d} deck b_plasma stake 8\nselect\nskip\n")
        for k in range(10)
    ]
    pack = ReplayPack(pack_replays(replays))
    assert pack.implicit_spec is not None
    assert pack.implicit_spec.deck_cycle is False
    assert pack.implicit_spec.fixed_deck == "b_plasma"
    assert pack.decode_all() == replays


def test_real_gold_stake_corpus_roundtrip_and_compression():
    paths = sorted(RECORDINGS_DIR.glob("*.bal"))
    assert len(paths) >= 20
    raw_texts = [p.read_text() for p in paths]
    replays = [Replay.from_bal(t) for t in raw_texts]

    blob = pack_replays(replays)
    pack = ReplayPack(blob)

    # 100% lossless canonical roundtrip + random access
    assert len(pack) == len(replays)
    assert pack.decode_all() == replays
    for idx in (0, 17, len(replays) // 2, len(replays) - 1):
        assert pack[idx] == replays[idx]

    # Must beat gzip -9 substantially
    raw_concat = "".join(raw_texts).encode("utf-8")
    gz_len = len(gzip.compress(raw_concat, compresslevel=9))
    assert len(blob) < gz_len * 0.80, f".replay ({len(blob)}) should easily beat gzip -9 ({gz_len})"

    # Codebook must have learned multi-action combos (like end_shop -> select)
    assert len(pack.macros) >= 20
    labels = [row[1] for row in pack.codebook_table(30)]
    assert any("->" in lbl for lbl in labels)


def test_simulator_replay_equivalence():
    """Verify unpacked .replay scripts produce identical Rust simulator states to original .bal."""
    antezero_sim = pytest.importorskip("antezero_sim")
    paths = sorted(RECORDINGS_DIR.glob("*.bal"))[:8]
    raw_texts = [p.read_text() for p in paths]
    replays = [Replay.from_bal(t) for t in raw_texts]

    pack = ReplayPack(pack_replays(replays))
    for i, raw in enumerate(raw_texts):
        unpacked_bal = pack[i].to_bal()
        # Compare simulator state at step 30 (mid-run, guaranteed not yet over)
        step = min(30, len(replays[i].actions) - 1)
        p_orig = antezero_sim.StartPool()
        p_unp = antezero_sim.StartPool()
        p_orig.add(raw, [step])
        p_unp.add(unpacked_bal, [step])
        assert p_orig.state_json(0) == p_unp.state_json(0)


def test_eval_bench_save_replays_end_to_end(tmp_path):
    """End-to-end test of GreedyEval(record_actions=True) -> save_replays_balp -> ReplayPack."""
    torch = pytest.importorskip("torch")
    from antezero_agent.config import Config, as_dict
    from antezero_agent.env import BalatroEnv, env_kwargs
    from antezero_agent.eval_bench import save_replays_balp
    from antezero_agent.evaluation import GreedyEval, make_seed_fn
    from antezero_agent.models import Net, build

    cfg = Config(eval_games=6, num_envs=3, env_threads=2, d_model=32, layers=1, heads=2, embed_from="", compile=False)
    dev = torch.device("cpu")
    net = build(cfg, BalatroEnv().groups, dev)
    model = net.model
    seed_fn = make_seed_fn("test")
    combos = [(d, 8) for d in DECKS]

    res = GreedyEval(cfg, dev).run(net, combos, amp=False, seed_fn=seed_fn, record_actions=True)
    assert len(res["recorded_actions"]) == 6

    out_balp = tmp_path / "test_eval.replay"
    n_bytes, n_acts = save_replays_balp(out_balp, res["recorded_actions"], combos, seed_fn, cfg, threads=1)
    assert n_bytes > 0 and n_acts > 0

    pack = ReplayPack(out_balp.read_bytes())
    assert len(pack) == 6
    assert pack.implicit_spec is not None
    assert pack.implicit_spec.prefix == "TEST"
    for k in range(6):
        rep = pack[k]
        assert rep.seed == seed_fn(k)
        assert rep.deck == DECKS[k % 15]
        assert rep.stake == 8
        assert len(rep.actions) > 0
        # The recorded actions play the game the evaluation scored.
        env = BalatroEnv(deck=rep.deck, stake=8, **env_kwargs({**as_dict(cfg), "endless_ante": 8}))
        env.reset(seed=rep.seed)
        for i, row in enumerate(res["recorded_actions"][k]):
            _, _, term, trunc, info = env.step((int(row[0]), row[1:]))
            assert (term or trunc) == (i == len(res["recorded_actions"][k]) - 1)
        got = (info["won"], info["ante"], info["steps"])
        assert got == tuple(res["per_game"][f][k] for f in ("won", "ante", "steps"))

    # Also verify multi-model vmix_logp record_actions=True path
    from antezero_agent.eval_bench import run_vmix_logp
    res_ens = run_vmix_logp([model, model], cfg, combos, 4, 2, 2, dev, False, seed_fn, tau=0.05, record_actions=True)
    assert len(res_ens["recorded_actions"]) == 4
    out_ens = tmp_path / "test_ens.replay"
    n_bytes2, n_acts2 = save_replays_balp(out_ens, res_ens["recorded_actions"], combos, seed_fn, cfg, threads=1)
    assert n_bytes2 > 0 and n_acts2 > 0
    assert len(ReplayPack(out_ens.read_bytes())) == 4


def test_decks_match_the_env():
    from antezero_agent.env import DECKS as ENV_DECKS

    assert list(DECKS) == list(ENV_DECKS)


def test_rans_roundtrip_and_damage_detection():
    """Both coder sizes in use return the coded symbols, and reject a stream that does not end where it should."""
    for rans in (Rans(12, 1 << 16), Rans(15, 1 << 23)):
        scale = 1 << rans.prob_bits
        table = rans.table([0, 1, scale - 11, 0, 0, 10, 0])
        syms = [2, 1, 5, 5, 2, 1] * 20
        data = rans.encode([(table.freqs[s], table.cums[s]) for s in syms])
        reader = RansReader(rans, data)
        assert [reader.get(table) for _ in syms] == syms
        reader.verify_end()
        with pytest.raises(ValueError, match="integrity"):
            RansReader(rans, data).verify_end()
    with pytest.raises(ValueError, match="sum"):
        rans.table([1, 2])


def test_the_benchmark_archive_reads():
    """The committed games are those of the `test` suite."""
    from antezero_agent.evaluation import make_seed_fn

    seed_fn = make_seed_fn("test")
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "test10k_129l_136i_136k.replay"
    pack = ReplayPack(path.read_bytes())
    assert len(pack) == 10_000
    for k in (0, 42, 9999):
        game = pack[k]
        assert (game.seed, game.deck, game.stake) == (seed_fn(k), DECKS[k % 15], 8)
        assert len(game.actions) > 50
