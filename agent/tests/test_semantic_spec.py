"""The semantic spec files: coverage, vocabulary and the loader's id alignment."""
import numpy as np

from antezero_agent import semantic_spec as ss
from antezero_agent.env import IDS

CENTER = IDS["center"]


def _prefixed(prefix):
    return {k for k in CENTER if k.startswith(prefix)}


def test_every_joker_exactly_once():
    keys = list(ss.load("joker"))
    assert len(keys) == len(set(keys)) == 150
    assert set(keys) == _prefixed("j_")


def test_consumables_and_vouchers_cover_their_centers():
    cons = [k for f in ("tarot", "planet", "spectral") for k in ss.load(f)]
    assert len(ss.load("tarot")) == 22 and len(ss.load("spectral")) == 18 and len(ss.load("planet")) == 12
    assert len(cons) == len(set(cons)) and set(cons) == _prefixed("c_") - {"c_base"}
    assert set(ss.load("voucher")) == _prefixed("v_") and len(ss.load("voucher")) == 32


def test_card_mods_cover_every_enum_id():
    kinds = {}
    for e in ss.load("card_mod").values():
        kinds.setdefault(e["kind"], []).append(e["sim_id"])
    assert sorted(kinds["enhancement"]) == list(range(9))
    assert sorted(kinds["edition"]) == list(range(5))
    assert sorted(kinds["seal"]) == list(range(5))


def test_vocab_valid():
    assert ss.validate() == []


def test_copy_jokers():
    j = ss.load("joker")
    assert j["j_blueprint"]["copy"] == "right_neighbour"
    assert j["j_brainstorm"]["copy"] == "leftmost"
    assert {k for k, e in j.items() if e["copy"]} == {"j_blueprint", "j_brainstorm"}


def test_every_field_has_a_source():
    for fam in ss.FAMILIES:
        for key, e in ss.load(fam).items():
            src = e["source"]
            for i, c in enumerate(e.get("clauses", [])):
                for f in ("timing", "effect", "magnitude", "cond_kind", "cond_value", "probability"):
                    assert f"clauses[{i}].{f}" in src, (fam, key, f)
            assert all(v == "hand" or v == "default" or v.startswith("auto:") for v in src.values()), (fam, key)


def test_no_auto_conflicts():
    for fam in ss.FAMILIES:
        for key, e in ss.load(fam).items():
            assert e["auto_conflicts"] == [], (fam, key, e["auto_conflicts"])


def test_arrays_aligned_to_center_ids():
    a = ss.family_arrays("joker")
    assert [CENTER[k] for k in a["keys"]] == list(a["row_ids"])
    t = ss.center_arrays()
    bs = CENTER["j_bloodstone"]
    timing = list(ss.vocab()["timing"]).index("on_scored_card") + 1
    effect = list(ss.vocab()["effect"]).index("x_mult") + 1
    assert t["clause_int"][bs, 0, 0] == timing and t["clause_int"][bs, 0, 1] == effect
    assert np.isclose(t["clause_float"][bs, 0, 2], 0.5) and np.isclose(t["clause_float"][bs, 0, 0], 1.5)
    assert t["clause_values"][bs, 0, ss.value_tokens().index("Hearts")] == 1
    assert t["clause_int"][CENTER["b_red"], 0, 1] == list(ss.vocab()["effect"]).index("plus_discards") + 1
    assert not t["clause_int"][CENTER["c_base"]].any()
    jup = CENTER["c_jupiter"]
    assert t["clause_values"][jup, 0, ss.value_tokens().index("Flush")] == 1


def test_card_mod_arrays():
    a = ss.family_arrays("card_mod")
    i = a["keys"].index("m_glass")
    assert a["kinds"][i] == "enhancement" and a["row_ids"][i] == 4


def test_new_families_cover_their_ids():
    assert set(ss.load("boss")) == set(IDS["blind"])
    assert set(ss.load("tag")) == set(IDS["tag"])
    assert set(ss.load("booster")) == _prefixed("p_")
    assert set(ss.load("deck")) == _prefixed("b_")
    assert len(ss.load("card")) == 52 and len(ss.load("stake")) == 8


def test_produces_links():
    edges = ss.produce_edges()
    wraith = [t for s, t, w, r in edges if s == "c_wraith" and t.startswith("j_")]
    assert ("c_wraith", "effect:set_money_zero") in {(s, t) for s, t, w, r in edges}
    rare = [k for k, e in ss.load("joker").items() if e["rarity"] == "rare"]
    assert set(wraith) == set(rare)
    assert abs(sum(w for s, t, w, r in edges if s == "c_judgement") - 1) < 1e-3
    assert {t for s, t, w, r in edges if s == "c_sigil"} == {f"suit:{x}" for x in ("Spades", "Hearts", "Clubs",
                                                                                     "Diamonds")}
    ancient = [(t, w) for s, t, w, r in edges if s == "j_ancient" and r == "condition_value"]
    assert len(ancient) == 4 and all(abs(w - 0.25) < 1e-6 for _, w in ancient)


def test_every_tarot_and_spectral_produces_something():
    for fam in ("tarot", "spectral"):
        for k, e in ss.load(fam).items():
            assert e["produces"] or e.get("produces_none"), (fam, k)
