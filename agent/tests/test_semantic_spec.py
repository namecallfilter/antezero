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
    assert [CENTER[k] + 1 for k in a["keys"]] == list(a["row_ids"])   # the model's center table: row = id + 1
    t = ss.center_arrays()
    assert t["clause_int"].shape[0] == 301 and not t["clause_int"][0].any()   # nn.Embedding(N_CENTER + 1, d)
    ROW = {k: v + 1 for k, v in CENTER.items()}
    bs = ROW["j_bloodstone"]
    timing = list(ss.vocab()["timing"]).index("on_scored_card") + 1
    effect = list(ss.vocab()["effect"]).index("x_mult") + 1
    assert t["clause_int"][bs, 0, 0] == timing and t["clause_int"][bs, 0, 1] == effect
    assert np.isclose(t["clause_float"][bs, 0, 2], 0.5) and np.isclose(t["clause_float"][bs, 0, 0], 1.5)
    assert t["clause_values"][bs, 0, ss.value_tokens().index("Hearts")] == 1
    assert t["clause_int"][ROW["b_red"], 0, 1] == list(ss.vocab()["effect"]).index("plus_discards") + 1
    assert not t["clause_int"][ROW["c_base"]].any()
    jup = ROW["c_jupiter"]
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


# Fields that carry meaning for the model; text, notes, names, ids, game_config and a produces entry's `rule` / `source`
# are documentation.
SEMANTIC_FIELDS = ("clauses", "scale", "copy", "economy", "order_role", "rarity", "kind", "pack_kind", "effect",
                   "resource", "extra_effects", "suit", "rank", "rankclass")


def _vocab_value(v):
    if isinstance(v, (int, float)) or v is None:      # numbers, booleans, None
        return True
    return ss.is_ref(v) or v in ss.entity_keys() or any(v in sec for sec in ss.vocab().values())


def _walk(x, path, bad):
    if isinstance(x, dict):
        for k, v in x.items():
            _walk(v, f"{path}.{k}", bad)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            _walk(v, f"{path}[{i}]", bad)
    elif not _vocab_value(x):
        bad.append(f"{path}: {x!r}")


def test_no_free_text_semantic_fields():
    """Every semantic value is a number, a vocab value, a '<section>:<value>' vocab ref or an entity key."""
    bad = []
    for fam in ss.FAMILIES:
        for k, e in ss.load(fam).items():
            for f in SEMANTIC_FIELDS:
                if f in e:
                    _walk(e[f], f"{fam}/{k}.{f}", bad)
            for i, x in enumerate(e.get("produces", [])):
                _walk({"target": x["target"], "role": x["role"], "weight": x["weight"]}, f"{fam}/{k}.produces[{i}]",
                      bad)
    assert not bad, bad[:20]


def test_per_is_structured():
    pers = [(k, c["per"]) for fam in ss.FAMILIES for k, e in ss.load(fam).items() for c in e.get("clauses", [])
            if c.get("per") is not None]
    assert len(pers) >= 25
    for k, p in pers:
        assert isinstance(p, dict) and set(p) == set(ss.PER_KEYS), k
        assert all(ss.is_ref(r) for r in p["filter"]), k
    assert dict(pers)["j_cloud_9"] == {"count": "card", "zone": "full_deck", "filter": ["rank:9"], "step": 1}
    assert dict(pers)["j_steel_joker"]["filter"] == ["enhancement:steel"]


def test_game_texts_fully_linked():
    """Every rank, suit, hand, enhancement / edition / seal, rarity and consumable kind a game text names is a vocab
    ref somewhere in the entry (clauses, per, scale, produces)."""
    assert ss.text_mentions("Earn $1 for each 9 in your full deck") == {"rank:9"}
    assert ss.text_mentions("Doubles all listed probabilities (ex: 1 in 3 -> 2 in 3)") == set()
    assert ss.text_mentions("Discards 2 random cards per hand played") == set()
    assert ss.all_missing_mentions() == {}


def test_metagraph():
    g = ss.metagraph()
    assert len(g["nodes"]) == len(ss.entity_keys())
    E = {frozenset((e["a"], e["b"])): e for e in g["edges"]}
    e = E[frozenset(("j_cloud_9", "card_H9"))]
    assert any(s["concept"] == "rank:9" for s in e["shared"])
    e = E[frozenset(("j_bloodstone", "bl_head"))]
    assert {s["concept"]: (s["role_a"], s["role_b"]) for s in e["shared"]}["suit:Hearts"] in (
        ("condition", "debuff"), ("debuff", "condition"))
    assert g["idf"]["rank:9"] > g["idf"]["timing:on_scored_card"]
    assert ss.load_metagraph()["edges"] == g["edges"], "semantic_metagraph.json is stale: run gen_metagraph.py"
    keys = sorted(ss.load("joker"))
    A = ss.metagraph_adjacency(keys)
    assert A.shape == (len(keys), len(keys)) and (A == A.T).all() and A.max() > 0


def test_per_arrays():
    a = ss.family_arrays("joker")
    r = a["keys"].index("j_cloud_9")
    assert a["clause_int"][r, 0, 3] == list(ss.vocab()["per_count"]).index("card") + 1
    assert a["clause_per_filter"][r, 0, ss.ref_tokens().index("rank:9")] == 1
