"""The flat backbones (models/flat.py: mlp, resnet), the deck_stats observation rows and the policy's deck_stats input."""
import numpy as np
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.env import ACTIONS, DECK_STATS_F, DECK_STATS_FEATURES, SEL_FEATURES, BalatroEnv
from antezero_agent.train import main

from test_rl_train import TINY, rows

COL = {k: i for i, k in enumerate(DECK_STATS_FEATURES)}


def _stats(obs):
    assert obs["deck_stats"].shape == (2, DECK_STATS_F)
    return obs["deck_stats"]


def _first_obs(**kw):
    env = BalatroEnv(deck="b_red", stake=1, **kw)
    obs, _ = env.reset(seed=3)
    return env, obs


def _x(env):
    """The model input of env's current state: the flat observation + the selection features."""
    return torch.tensor(np.concatenate([env.obs_buffer, np.zeros(len(SEL_FEATURES), np.float32)]))[None]


def test_the_deck_stats_rows_count_a_fresh_red_deck():
    env, obs = _first_obs()
    full, rest = _stats(obs)
    assert full[COL["cards"]] == 52 and full[1:53].tolist() == [1.0] * 52
    assert full[COL["enh_base"]] == 52 and full[COL["ed_none"]] == 52 and full[COL["seal_none"]] == 52
    assert full[COL["face"]] == 12
    assert full[COL["chips"]] == 4 * (2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 10 + 10 + 10 + 11)
    # before the blind is selected the whole deck is still to be drawn
    assert np.array_equal(full, rest)


def test_the_remaining_row_drops_the_dealt_hand():
    env, obs = _first_obs()
    obs, *_ = env.step(ACTIONS.index("SELECT_BLIND"))
    full, rest = _stats(obs)
    assert full[COL["cards"]] == 52 and rest[COL["cards"]] == 52 - 8
    assert (rest <= full).all()


@pytest.mark.parametrize("arch", ["mlp", "resnet"])
@pytest.mark.parametrize("deck", ["stats", "detailed"])
def test_a_flat_model_trains_and_resumes(tmp_path, arch, deck):
    args = [f"out_dir={tmp_path}", "name=f", *TINY, f"model={arch}", "layers=2", "flat_width=64", "flat_expand=2",
            "flat_slot_dim=8", f"flat_deck={deck}", "flat_deck_rows=4", "flat_slots=hand=12,jokers=5"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    run = tmp_path / "f"
    ck = torch.load(run / "ckpt.pt", weights_only=False)
    assert ck["config"]["arch"] == arch and ck["config"]["slots"] == "hand=12,jokers=5"
    main([*args, f"total_steps={3 * 8 * 16}"])
    assert [r["update"] for r in rows(run)] == ["1", "2", "3"]
    env = BalatroEnv()
    m, mc = models.load(run / "model.pt", env.groups)
    assert type(m).__name__ == {"mlp": "FlatPolicy", "resnet": "ResNetPolicy"}[arch]
    assert m.caps["hand"] == 12 and m.caps["jokers"] == 5 and m.caps["shop"] == 8
    assert m.deck_rows == (4 if deck == "detailed" else 0)


def test_the_cards_past_the_slot_maxima_still_get_logits_and_picker_states():
    """A joker past flat_slots' maximum is out of the trunk's input, but every action has a logit (one linear head)
    and every hand card / joker a picker state."""
    env, obs = _first_obs()
    cfg = parse(["model=mlp", "d_model=32", "layers=1", "flat_width=32", "flat_slot_dim=4", "embed_from=",
                 "flat_slots=jokers=1"])
    m = models._make(models.model_config(cfg), env.groups).eval()
    out = m(_x(env), extra=True)
    assert out[0].shape == (1, len(m.actions)) and out[2].shape == (1, 24, 32) and out[5].shape == (1, 20, 32)
    assert out[3].shape == (1, len(m.sel_verbs), 32) and torch.equal(out[3][:, 0], out[3][:, 1])  # PLAY, DISCARD
    assert not hasattr(m, "verb_head") and not out[0].any()   # act_head starts at zero
    assert m.n_in == 3 * 32 + (16 + 1 + 6 + 8 + 4 + 4 + 8 + 6) * 4


def test_bad_flat_settings_are_config_errors():
    with pytest.raises(SystemExit, match="flat_deck"):
        parse(["flat_deck=rows"])
    with pytest.raises(SystemExit, match="hand=30"):
        parse(["model=mlp", "flat_slots=hand=30"])
    with pytest.raises(SystemExit, match="bad entry"):
        parse(["model=resnet", "flat_slots=hands=3"])


def test_the_policy_reads_deck_stats_only_when_asked(tmp_path):
    env = BalatroEnv()
    off = models._make(models.model_config(parse(["d_model=32", "layers=1", "heads=2", "embed_from="])), env.groups)
    on = models._make(models.model_config(parse(["d_model=32", "layers=1", "heads=2", "embed_from=",
                                                 "deck_stats=1"])), env.groups)
    assert off.dstats is None and on.dstats is not None
    assert not any(k.startswith("dstats") for k in off.state_dict())
    args = [f"out_dir={tmp_path}", "name=p", *TINY, "deck_stats=1"]
    main([*args, f"total_steps={8 * 16}"])
    m, mc = models.load(tmp_path / "p" / "model.pt", env.groups)
    assert mc["deck_stats"] and m.dstats is not None


def test_the_policy_with_a_softmax_action_head_trains_saves_and_reloads(tmp_path):
    env = BalatroEnv()
    pointer = models._make(models.model_config(parse(["d_model=32", "layers=1", "heads=2", "embed_from="])), env.groups)
    sd = pointer.state_dict()
    assert "verb_head.weight" in sd and not any(k.startswith("act_head") for k in sd)
    assert "action_head" not in models.model_config(parse([]))   # old checkpoints load as pointer
    args = [f"out_dir={tmp_path}", "name=s", *TINY, "action_head=softmax"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    main([*args, f"total_steps={3 * 8 * 16}"])   # resumes
    assert [r["update"] for r in rows(tmp_path / "s")] == ["1", "2", "3"]
    m, mc = models.load(tmp_path / "s" / "model.pt", env.groups)
    assert mc["action_head"] == "softmax" and m.act_head.out_features == len(m.actions)
    assert not hasattr(m, "verb_head") and not hasattr(m, "glob_head")
    with pytest.raises(SystemExit, match="action_head"):
        parse(["action_head=pointy"])
