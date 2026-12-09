"""Critic benchmark data: a frozen policy plays fresh games with sampled actions (as in training) and a random subset
of its states is saved with the game's outcome, for training / ranking value functions offline (critic_bench.py).

Game k (0 <= k < games) plays deck DECKS[k % 15] at --stake from seed --seed0 + k, to the ante-8 win or the loss
(every started game is played to its end, so short and long games are kept alike). Each state of game k is kept with
probability --keep. Saved (npz, --out): the observations + selection features (CSR: x_ptr / x_idx / x_val), the action
masks (packed bits), the privileged columns (CSR), and per state its game, step in the game, ante, round, the policy's
own value; per game its deck, outcome (won), final ante / round and steps.

--bench: instead, time the rollout (act + env step, steps per second) of the policy with each critic variant's model.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from antezero_agent import models
from antezero_agent.algorithms.collector import obs_tensor, policy_inputs
from antezero_agent.env import DECKS, SEL_FEATURES, BalatroVecEnv, env_kwargs

VARIANTS = {
    "control": {},
    "value_token": dict(readout_tokens=2, readout_mode="value_token"),
    "B2": dict(critic_expert=True, critic_kv_stopgrad=True),
    "B2_add": dict(critic_expert=True, critic_kv_stopgrad=True, critic_ffn="add"),
    "sep_qo": dict(critic_expert=True, critic_kv_stopgrad=True, critic_attn="own_qo"),
    "sep_own": dict(critic_expert=True, critic_kv_stopgrad=True, critic_attn="own"),
    "B3": dict(critic_expert=True, critic_kv_stopgrad=True, critic_privileged=True),
}

class _Ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def load_net(ckpt, groups, dev, overrides=None, compile=True):
    """The checkpoint's network (+ overrides of its model config; new parameters from load_weights' rules)."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    mc = {**ck["config"], **(overrides or {})}
    model = models._make(mc, groups).to(dev)
    net = models.Net(model, None, None)
    net.load_weights({k: t.to(dev) for k, t in ck["model"].items()})
    ns = _Ns(len_buckets=4, len_round=0, compile=compile, compile_mode="default", compile_act_post=True)
    net.pick_roll, net.pick_train = models._compile(model, ns, dev)
    model.eval()
    return net, mc


def _csr_rows(a):
    """(row lengths, column indices int16, values) of the nonzeros of 2-d array a."""
    r, c = np.nonzero(a)
    return np.bincount(r, minlength=a.shape[0]), c.astype(np.int16), a[r, c]


def play(net, env, obs, games, seed0, stake, keep, dev, rng, priv_on, max_states=None):
    E = env.n
    privbuf = np.zeros((E, env._core.privileged_len), np.float32)
    deck = lambda k: DECKS[k % len(DECKS)]   # noqa: E731
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    for i in range(E):
        env.set_deck(i, deck(cur[i]), stake)
    o, info = env.reset(seeds=seed0 + cur)
    for i in range(E):
        env.set_deck(i, deck(nxt[i]), stake)
    queue = 2 * E
    tstep, ante, rnd = np.zeros(E, np.int32), np.ones(E, np.int32), np.zeros(E, np.int32)
    G = games
    won, f_ante, f_round, f_steps = np.zeros(G, bool), np.zeros(G, np.int32), np.zeros(G, np.int32), np.zeros(G, np.int32)
    chunks = {k: [] for k in ("x_len", "x_idx", "x_val", "p_len", "p_idx", "p_val", "mask", "game", "t", "ante",
                              "round", "v")}
    left, steps, t0 = G, 0, time.time()
    model = net.model
    while left:
        x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs, o, info, dev)
        env._core.privileged_all(privbuf)
        if model.n_priv:
            x = torch.cat([x, torch.from_numpy(privbuf).to(dev)], 1)
        a, _, v, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=True, pick_fn=net.pick_roll)
        kp = (cur < G) & (rng.random(E) < keep) if keep > 0 else np.zeros(E, bool)
        if kp.any():
            ix = np.flatnonzero(kp)
            xs = x[torch.from_numpy(ix).to(dev), :obs.shape[1] + o["selection"].shape[1]].cpu().numpy()
            for pre, arr in (("x", xs), ("p", privbuf[ix])):
                ln, ci, va = _csr_rows(arr)
                chunks[f"{pre}_len"].append(ln), chunks[f"{pre}_idx"].append(ci), chunks[f"{pre}_val"].append(va)
            chunks["mask"].append(np.packbits(info["action_mask"][ix], axis=1))
            chunks["game"].append(cur[ix].astype(np.int32)), chunks["t"].append(tstep[ix].copy())
            chunks["ante"].append(ante[ix].copy()), chunks["round"].append(rnd[ix].copy())
            chunks["v"].append(v.float().cpu().numpy()[ix])
        apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
        o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                           reset_seeds=seed0 + nxt)
        steps += E
        tstep += 1
        ante[:], rnd[:] = info["ante"], info["round"]
        for i in np.flatnonzero(term | trunc):
            if cur[i] < G:
                k = cur[i]
                won[k], f_ante[k], f_round[k], f_steps[k] = info["won"][i], info["ante"][i], info["round"][i], tstep[i]
                left -= 1
            cur[i], nxt[i], queue = nxt[i], queue, queue + 1
            env.set_deck(i, deck(nxt[i]), stake)
            tstep[i], ante[i], rnd[i] = 0, 1, 0
        if max_states is not None and steps >= max_states:
            break
        if steps % (E * 200) == 0:
            print(f"{steps} steps, {G - left}/{G} games, {steps / (time.time() - t0):.0f} sps", flush=True)
    sec = time.time() - t0
    out = {k: np.concatenate(c) if c else np.zeros(0) for k, c in chunks.items()}
    return out, dict(won=won, ante=f_ante, round=f_round, steps=f_steps), steps, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run_config", required=True, help="the run's config.json (env options)")
    ap.add_argument("--out", default="critic_data.npz")
    ap.add_argument("--games", type=int, default=60000)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--keep", type=float, default=0.05)
    ap.add_argument("--seed0", type=int, default=700_000_000)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench_steps", type=int, default=150)
    args = ap.parse_args()
    dev = torch.device("cuda")
    cfg = json.loads(Path(args.run_config).read_text())
    env = BalatroVecEnv(args.envs, threads=args.threads, **env_kwargs(cfg))
    obs = obs_tensor(env, dev)
    torch.manual_seed(0)
    if args.bench:
        res = {}
        for name, ov in VARIANTS.items():
            net, _ = load_net(args.ckpt, env.groups, dev, ov)
            play(net, env, obs, 10**9, args.seed0, args.stake, 0.0, dev, np.random.default_rng(0), False,
                 max_states=args.envs * 20)   # (warm-up: compiling)
            torch.cuda.synchronize()
            _, _, steps, sec = play(net, env, obs, 10**9, args.seed0, args.stake, 0.0, dev,
                                    np.random.default_rng(0), False, max_states=args.envs * args.bench_steps)
            res[name] = steps / sec
            print(f"bench {name}: {steps / sec:.0f} sps", flush=True)
            del net
            torch.cuda.empty_cache()
        print(json.dumps(res))
        Path(args.out).with_suffix(".bench.json").write_text(json.dumps(res, indent=1))
        return
    net, _ = load_net(args.ckpt, env.groups, dev)
    data, per_game, steps, sec = play(net, env, obs, args.games, args.seed0, args.stake, args.keep, dev,
                                      np.random.default_rng(0), True)
    print(f"{steps} steps in {sec:.0f} s ({steps / sec:.0f} sps); {len(data['game'])} states; "
          f"win rate {per_game['won'].mean():.4f}", flush=True)
    np.savez(args.out, **data, **{f"g_{k}": v for k, v in per_game.items()},
             g_deck=np.arange(args.games) % len(DECKS), x_dim=env.obs_size + len(SEL_FEATURES),
             p_dim=env._core.privileged_len,
             meta=json.dumps(dict(vars(args), steps=steps, seconds=sec, decks=DECKS)))


if __name__ == "__main__":
    main()
