"""The networks: a registry by name (config `model`), building one for a run, and loading saved weights.

A model takes the env's flattened observation (+ selection features) and implements
`act(x, mask, spec_t, hctx_t, hctx_np, amp, pick_fn) -> (action, logp, value, picks, specs, pick masks)`,
`evaluate_actions(x, mask, a, specs, picks, pick masks, amp, pick_fn) -> (logp, value output, entropy sum)`,
`forward(x) -> (logits, value output)`, `value(value output) -> values`, `value_loss(value output, returns) ->
per-row loss` and `pick_cards` (the card picker the compiled sites wrap).
"""
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from .. import speed as SP
from . import hand_select as HS
from .policy import Policy, _hand_tables

MODELS = {"policy": Policy}


def model_config(cfg):
    """What a checkpoint stores to rebuild its network (`load`)."""
    mc = {"arch": cfg.model, "d_model": cfg.d_model, "layers": cfg.layers, "heads": cfg.heads,
          "deck_emb": bool(cfg.curriculum or cfg.all_white or cfg.all_stakes), "value_bins": cfg.value_bins,
          "value_range": (cfg.value_min, cfg.value_max)}
    if cfg.target_token or cfg.joker_experts != "none":   # (joker conditioning; absent: off)
        mc.update({k: getattr(cfg, k) for k in JOKER_KEYS})
    if cfg.joker_experts == "moe":
        mc.update({k: getattr(cfg, k) for k in MOE_KEYS})
    if cfg.joker_experts == "held":
        mc.update({k: getattr(cfg, k) for k in HELD_KEYS})
    if cfg.deck_seal_tokens:
        mc["deck_seal_tokens"] = True
    if getattr(cfg, "deck_mode", "default") != "default":   # (absent: no draw-pile rank tokens)
        mc["deck_mode"] = cfg.deck_mode
        if cfg.deck_mode.startswith("xattn") and cfg.deck_xattn_layers != "all":
            mc["deck_xattn_layers"] = cfg.deck_xattn_layers
        if getattr(cfg, "deck_rank_fast", False):
            mc["deck_rank_fast"] = True
    if getattr(cfg, "boss_mode", "default") != "default":   # (absent: no boss-history tokens)
        mc["boss_mode"] = cfg.boss_mode
        if cfg.boss_mode in ("xattn", "compact_xattn") and cfg.boss_xattn_layers != "all":
            mc["boss_xattn_layers"] = cfg.boss_xattn_layers
    if getattr(cfg, "run_tokens", False):   # (absent: no dedicated deck/stake/skip-tag/voucher entity tokens)
        mc["run_tokens"] = True
    rule_mode = getattr(cfg, "rule_mode", "default")
    if rule_mode != "default":
        mc["rule_mode"] = rule_mode
        mc["rule_tokens"] = True
        if rule_mode == "xattn" and getattr(cfg, "rule_xattn_layers", "all") != "all":
            mc["rule_xattn_layers"] = cfg.rule_xattn_layers
    elif getattr(cfg, "rule_tokens", False):   # (absent: no unified live game-rule tokens)
        mc["rule_tokens"] = True
    if getattr(cfg, "ctx_xattn", False):
        mc["ctx_xattn"] = True
        mc["ctx_xattn_layers"] = getattr(cfg, "ctx_xattn_layers", "0,2,4,6")
    if cfg.readout_tokens > 1 or cfg.readout_readonly:   # (absent: one readout token)
        mc.update({k: getattr(cfg, k) for k in READOUT_KEYS})
    if getattr(cfg, "joker_filters", False):   # (absent: no joker-trigger filters)
        mc.update({k: getattr(cfg, k) for k in FILTER_KEYS})
    if getattr(cfg, "value_feats", False):   # (absent: no injected value features)
        mc.update({k: getattr(cfg, k) for k in VALUE_KEYS})
    if getattr(cfg, "critic_expert", False):   # (absent: no critic expert)
        mc.update({k: getattr(cfg, k) for k in CRITIC_KEYS})
    if getattr(cfg, "critic_stream", False):   # (absent: no critic stream)
        mc.update({k: getattr(cfg, k) for k in STREAM_KEYS})
    if getattr(cfg, "anneal", False):   # (absent: one value head) the anneal's 0/1 win head (+ optional aux_win head)
        aux = [(cfg.deckfix_bins, cfg.deckfix_min, cfg.deckfix_max)] if cfg.anneal_src_split else []
        aux.append((cfg.win_bins, cfg.win_min, cfg.win_max))
        if getattr(cfg, "aux_win_head", False):
            aux.append((cfg.aux_win_bins, cfg.aux_win_min, cfg.aux_win_max))
        mc["value_aux"] = aux
    if getattr(cfg, "critic_trunk_aux", False):
        mc["critic_trunk_aux"] = True
    if getattr(cfg, "critic_separate", False):
        mc["critic_separate"] = True
    if getattr(cfg, "num_enc", "linear") != "linear":
        mc["num_enc"] = cfg.num_enc
    if getattr(cfg, "pair_bias", False):
        mc["pair_bias"] = True
    if getattr(cfg, "rel_attr_bias", False):
        mc["rel_attr_bias"] = True
    if getattr(cfg, "val_res", False):
        mc["val_res"] = True
    if any(getattr(cfg, k, False) for k in PICK_KEYS if k not in ("pick_attn_dim", "pick_init_fix")):
        mc.update({k: getattr(cfg, k) for k in PICK_KEYS})
    if getattr(cfg, "boss_gauntlet", False):   # (absent: no boss-fight inputs)
        mc["fight_obs"] = True
    if getattr(cfg, "ent_enc", "none") != "none":
        mc.update({k: getattr(cfg, k) for k in ENT_ENC_KEYS})
        mc["ent_out_std"] = float(cfg.emb_std) if getattr(cfg, "emb_fix", False) else 1.0
        mc["ent_seed"] = int(cfg.seed)
    return mc


JOKER_KEYS = ("target_token", "joker_experts", "joker_lora_rank", "joker_mlp_dim",
              "joker_expert_layers", "joker_expert_cap")
MOE_KEYS = ("moe_experts", "moe_top_k", "moe_d_ff", "moe_capacity_factor", "moe_router", "moe_balance",
            "moe_bias_rate", "moe_aux_coef", "moe_impl")
HELD_KEYS = ("held_gate", "held_include_shop", "held_d_ff", "held_max", "held_capacity", "held_recompute")
READOUT_KEYS = ("readout_tokens", "readout_mode", "value_readouts", "readout_readonly")
FILTER_KEYS = ("joker_filters", "joker_filter_sels", "joker_filter_gate_bias")
VALUE_KEYS = ("value_feats", "value_mono")
CRITIC_KEYS = ("critic_expert", "critic_kv_stopgrad", "critic_privileged", "critic_priv_draw", "critic_ffn_init",
               "critic_ffn", "critic_attn")
STREAM_KEYS = ("critic_stream", "critic_fork", "critic_ffn_dim", "critic_attn_map", "critic_stopgrad",
               "critic_stream_init", "critic_ffn_add", "critic_sdpa")
ENT_ENC_KEYS = ("ent_enc", "ent_id_dropout", "ent_delta_wd", "ent_shrink_max", "ent_rank", "ent_layers", "ent_heads",
                "ent_role_fix")
PICK_KEYS = ("pick_pair_rank", "pick_pair_exact", "pick_chosen_emb", "pick_lookahead", "pick_attn_dim",
             "pick_set_attn", "pick_gru", "pick_step_key", "pick_init_fix")
EXTRA_KEYS = (STREAM_KEYS + JOKER_KEYS + ("deck_seal_tokens",) + MOE_KEYS + HELD_KEYS + READOUT_KEYS + FILTER_KEYS + VALUE_KEYS
              + CRITIC_KEYS + ("value_aux", "critic_trunk_aux", "critic_separate", "num_enc", "pair_bias", "rel_attr_bias", "val_res",
                 "fight_obs", "deck_mode", "deck_xattn_layers", "deck_rank_fast", "boss_mode", "boss_xattn_layers",
                 "run_tokens", "rule_tokens", "rule_mode", "rule_xattn_layers", "ctx_xattn", "ctx_xattn_layers")
              + PICK_KEYS)
# parameters a model may have that weights from a model without them leave at their init (init_from / warm_start):
# the value token (copied from the readout token), the injected value features (zero weights), the monotone path
NEW_VALUE_PARAMS = ("fight_in.", "readout_x", "v_feat.", "feat_mu", "feat_sd", "mono_w", "critic.", "cstream.", "v_aux.", "cv.", "sep.", "pick_loop.", "pair_bias_mod.", "deck_rank_", "boss_hist_", "run_", "rule_", "ctx_xattn.")
# parameters / buffers stripped by init_from(..., keep_value=False) so a fresh init or critic_init supplies the value head:
VALUE_HEAD_PREFIXES = ("v.", "v_edges", "v_centers", "v_feat.", "feat_mu", "feat_sd", "mono_w", "tilt", "v_aux.")


def is_value_param(name, model):
    """Whether parameter `name` belongs to the value head (kept trainable under freeze_policy=1)."""
    if name.startswith(("v.", "v_feat.", "critic.", "cstream.", "v_aux.", "cv.", "sep.")) or name == "mono_w":
        return True
    return name == "readout_x" and getattr(model, "value_token", False)


def value_spec(mc):
    """A model config's value head: (bins, range of the bins or None). Models saved before value_bins have a
    scalar value."""
    bins = mc.get("value_bins", 0)
    return bins, tuple(mc["value_range"]) if bins else None


def check_value_spec(model, mc, src):
    """Refuse weights saved (src, with model config mc) for another value head than the model's: the same tensor
    shapes can mean another bin range."""
    if value_spec(mc) != model.value_spec:
        raise SystemExit(f"{src} has value head {value_spec(mc)} (bins, range), this run's is {model.value_spec}")


def _make(mc, groups):
    bins, rng = value_spec(mc)
    m = MODELS[mc.get("arch", "policy")](groups, mc["d_model"], mc["layers"], mc["heads"], deck_emb=mc["deck_emb"],
                                         value_bins=bins, value_range=rng,
                                         **{k: mc[k] for k in EXTRA_KEYS if k in mc})
    if mc.get("critic_separate"):   # (the separate critic: the same architecture, no critic of its own; created last)
        m.sep = _make({k: v for k, v in mc.items() if k not in ("critic_separate", "critic_trunk_aux")
                       and k not in STREAM_KEYS and k not in CRITIC_KEYS}, groups)
        m.copy_separate_from_actor()
    if mc.get("ent_enc", "none") != "none":
        from .entity_rl import attach_from_mc
        attach_from_mc(m, mc, skip_text_init=True)
    return m


def load(path, groups, dev="cpu"):
    """A model from a model file ({"model": state dict, "config": model_config}) or a run directory."""
    p = Path(path)
    if p.is_dir():
        p = p / "model.pt" if (p / "model.pt").exists() else p / "ckpt.pt"
    ck = torch.load(p, map_location=dev, weights_only=True)
    mc = ck["config"]
    model = _make(mc, groups).to(dev)
    model.load_state_dict(ck["model"])
    return model, mc


def copy_text_embeddings(model, path, dev):
    """The embedding tables of `path` (text embeddings of the game's cards) copied into the model's."""
    sd = torch.load(path, map_location=dev)
    params = []
    with torch.no_grad():
        for n, m in model.named_modules():
            key = "center.weight" if n == "center.base" else f"{n}.weight"
            if isinstance(m, nn.Embedding) and key in sd:
                m.weight.copy_(sd[key])
                params.append(m.weight)
    print(f"embeddings from {path}: {len(params)} tables", flush=True)
    return params


def rescale_embeddings(model, std):
    """Every nn.Embedding table scaled to element std `std` (its geometry kept; all-zero tables stay zero). Returns the
    number of tables scaled."""
    n, seen = 0, set()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Embedding) and id(m.weight) not in seen:
                seen.add(id(m.weight))
                s = m.weight.float().std()
                if s > 0:
                    m.weight.mul_(std / s)
                    n += 1
    return n


@dataclass
class Net:
    """A run's model with its card-picker call sites (compiled or not) and its text-embedding tables. pick_roll None:
    the rollout's act samples through the model's compiled act_post_fn (compile_act_post=1)."""
    model: nn.Module
    pick_roll: object
    pick_train: object
    emb_params: list = field(default_factory=list)

    def init_from(self, src, groups, dev, keep_value=True):
        """Weights from another run or model file (deck / stake embeddings zeroed if that one had none; joker
        conditioning parameters it had none of keep their init: target vectors random, adapters' B zero).
        With keep_value=False, skip the value-spec check and strip the source's value head so a fresh init or
        critic_init provides it (cross-grid init)."""
        init, mc = load(src, groups, dev)
        sd = init.state_dict()
        if keep_value:
            check_value_spec(self.model, mc, src)
        else:
            sd = {k: v for k, v in sd.items() if not k.startswith(VALUE_HEAD_PREFIXES)}
        missing = self.load_weights(sd, keep_value=keep_value)
        with torch.no_grad():
            for m in (self.model.deck_emb, self.model.stake_emb) if any(k.startswith("deck_emb") for k in missing) else ():
                m.weight.zero_()
        print(f"initialized from {src}" + (" (value head reset)" if not keep_value else ""), flush=True)

    def load_weights(self, sd, keep_value=True):
        """Load a state dict that may lack the joker-conditioning or new value parameters (they keep their init; a
        value token missing from it starts as a copy of the readout token). Returns the missing keys."""
        m = self.model
        missing = m.load_state_dict(sd, strict=False).missing_keys
        allowed = ("deck_emb", "stake_emb", "target_", "jexp.") + NEW_VALUE_PARAMS
        if not keep_value:
            allowed = allowed + VALUE_HEAD_PREFIXES
        assert all(k.startswith(allowed) for k in missing), missing
        if "readout_x" in missing and getattr(m, "value_token", False):
            with torch.no_grad():
                m.readout_x[0].copy_(m.readout)
        if "critic.token" in missing and getattr(m, "critic", None) is not None:   # (a critic expert made from a
            # checkpoint without one: copies of the actor's layers, its FFNs fresh with critic_ffn_init=fresh)
            m.critic.copy_from_actor(m, ffn=m.critic.ffn_init == "copy")
        if getattr(m, "cstream", None) is not None and any(k.startswith("cstream.") for k in missing):
            # (a critic stream added to a checkpoint without one: critic_stream_init from the loaded actor)
            m.cstream.copy_from_actor(m)
        if getattr(m, "sep", None) is not None and any(k.startswith("sep.") for k in missing):
            m.copy_separate_from_actor()   # (a separate critic added to a checkpoint without one: the actor's weights)
        if getattr(m, "cv", None) is not None and any(k.startswith("cv.") for k in missing):
            m.copy_critic_heads()   # (the critic's value heads <- the shared ones, as loaded)
        return missing

    def init_critic(self, path):
        """Value weights from a value-dominance critic file (scratch/vdom/vcritic.py save_critic): kind A1, a
        fine-tuned value head (into model.v); kind A2 with paths=frozen, a value readout token and a head on [its
        state, the injected features] (needs readout_mode=value_token and value_feats, + value_mono if it has a
        monotone path). A2 with paths=copy (per-layer copies of the trunk for the token) does not fit this model."""
        m = self.model
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        with torch.no_grad():
            if ck["kind"] == "A1":
                meta = ck.get("meta") or {}
                if "bins" in meta and "vmin" in meta and "vmax" in meta:
                    spec = (int(meta["bins"]), (float(meta["vmin"]), float(meta["vmax"])))
                    if spec != m.value_spec:
                        raise SystemExit(f"critic_init {path}: value head {spec} (bins, range), this run's is "
                                         f"{m.value_spec}")
                m.v.load_state_dict({k[2:]: t for k, t in sd.items() if k.startswith("v.")})
            elif ck["kind"] == "A2":
                meta = ck["meta"]
                if meta.get("paths") != "frozen":
                    raise SystemExit(f"critic_init {path}: an A2 critic with paths={meta.get('paths')!r}; only "
                                     f"paths=frozen fits (the value token uses the trunk's own layers)")
                if not (getattr(m, "value_token", False) and m.vfeat is not None):
                    raise SystemExit(f"critic_init {path}: an A2 critic needs readout_mode=value_token and value_feats=1")
                if bool(meta.get("mono")) != m.v_mono:
                    raise SystemExit(f"critic_init {path}: mono={meta.get('mono')} but value_mono={m.v_mono}")
                d = m.d
                h1w = sd["h1.weight"]
                if h1w.shape[1] != d + m.vfeat.dim:
                    raise SystemExit(f"critic_init {path}: {h1w.shape[1] - d} features, this model has {m.vfeat.dim}")
                dev = m.readout.device
                m.readout_x[0].copy_(sd["token"].to(dev))
                m.v[0].weight.copy_(h1w[:, :d].to(dev))
                m.v[0].bias.copy_(sd["h1.bias"].to(dev))
                m.v_feat.weight.copy_(h1w[:, d:].to(dev))
                m.v[2].weight.copy_(sd["h2.weight"].to(dev))
                m.v[2].bias.copy_(sd["h2.bias"].to(dev))
                m.feat_mu.copy_(sd["feat_mu"].to(dev))
                m.feat_sd.copy_(sd["feat_sd"].to(dev))
                if m.v_mono:
                    m.mono_w.copy_(sd["mono_w"].to(dev))
            else:
                raise SystemExit(f"critic_init {path}: unknown critic kind {ck['kind']!r}")
        print(f"critic from {path} ({ck['kind']})", flush=True)

    def init_win_head(self, path, readout=True):
        """The 0/1 win head's (value_aux head 1) output layer from an A1 critic file (tools/distill_win_critic.py; a
        2-layer head v.0 / v.2 on the readout state), whose bins and range must be the head's. readout: also its
        first layer (v.0) into the shared value readout, so the win head is exactly the critic's (the source head's
        output layer then reads that readout); without, only the output layer (v.2), on the readout as it is."""
        m = self.model
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("kind") != "A1":
            raise SystemExit(f"win_critic {path}: an A1 critic file, got kind {ck.get('kind')!r}")
        meta = ck.get("meta") or {}
        bins, lo, hi = m.value_aux[-1]
        if "bins" in meta and (int(meta["bins"]), float(meta["vmin"]), float(meta["vmax"])) != (bins, lo, hi):
            raise SystemExit(f"win_critic {path}: head ({meta['bins']}, {meta['vmin']}, {meta['vmax']}), this run's "
                             f"0/1 head is ({bins}, {lo}, {hi})")
        sd = ck["state_dict"]
        with torch.no_grad():
            m.v_aux[-1].load_state_dict({"weight": sd["v.2.weight"], "bias": sd["v.2.bias"]})
            if readout:
                m.v[0].load_state_dict({"weight": sd["v.0.weight"], "bias": sd["v.0.bias"]})
        print(f"0/1 win head from {path}" + (" (with the shared value readout)" if readout else ""), flush=True)

    def probe(self, inputs, amp, opt, greedy):
        """Run every compiled site once on the first observations (the RNG state is kept); greedy: also the greedy
        card picks (evaluation.py), so that compiling them happens, or fails, here and not mid-run."""
        model, (x, mask, spec_t, hctx_t, hctx_np) = self.model, inputs
        rng = torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        t0 = time.time()
        try:
            model.eval()
            a, _, _, pk, sp, pm = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=self.pick_roll)
            if greedy:
                model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=self.pick_roll, greedy=True)
            model(x)
            model.train()
            lp, v, ent = model.evaluate_actions(x, mask, a, sp, pk, pm, amp=amp, pick_fn=self.pick_train)
            if not SP.is_off():
                (lp.float().sum() + v.sum() + ent.float()).backward()
        except Exception as ex:   # noqa: BLE001
            SP.disable(f"probe: {type(ex).__name__}: {str(ex).strip()[:300]}")
        opt.zero_grad()
        model.eval()
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state_all(rng[1])
        print(f"compile probe {time.time() - t0:.1f} s; {SP.summary()}", flush=True)


def _compile(model, cfg, dev):
    """compile=1: torch.compile'd forward / card picker sites (each falls back to eager if compiling fails)."""
    model.len_buckets = cfg.len_buckets
    model.len_round = cfg.len_round or (8 if cfg.len_buckets > 1 or cfg.compile else 1)
    sep = getattr(model, "sep", None)
    if sep is not None:   # (the separate critic's own forward, for the value pass)
        sep.len_buckets, sep.len_round = model.len_buckets, model.len_round
    if not cfg.compile:
        return model.pick_cards, model.pick_cards
    if SP.toolchain_problem():
        print(f"WARNING: compile=1: {SP.toolchain_problem()}; trying anyway", flush=True)
    SP.COMPILE_MODE["mode"] = cfg.compile_mode
    SP.configure()
    _hand_tables(dev), HS._const(dev), HS._spec(dev)
    model.rows_fn = {False: SP.CompiledSite("fwd_roll", model._rows), True: SP.CompiledSite("fwd_train", model._rows)}
    if sep is not None:
        sep.rows_fn = {False: SP.CompiledSite("fwd_value_sep", sep._rows), True: sep._rows}
    pick_train = SP.CompiledSite("pick_train", model.pick_cards)
    if cfg.compile_act_post:   # (act's pick_fn=None selects the fused act_post graph)
        model.act_post_fn = SP.CompiledSite("act_post", model._act_post)
        return None, pick_train
    return SP.CompiledSite("pick_roll", model.pick_cards), pick_train


def _fp8_encoder(model):
    """fp8=1: the encoder's Linear layers (FastEncoderLayer linear1 / linear2 / out_proj, and the attention in_proj
    through a Float8Linear sharing its parameters, kept out of the module tree so the state dict is unchanged) as
    torchao Float8Linear (fp8 matmuls, weights / grads / optimizer states keep their dtype)."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    from torchao.float8.float8_linear import Float8Linear
    from .layers import FastSelfAttention
    enc = model.enc
    fc = Float8LinearConfig(pad_inner_dim=True)   # (the token count, the weight gradient's inner dim, is not a multiple of 16)
    convert_to_float8_training(enc, module_filter_fn=lambda m, fqn: isinstance(m, nn.Linear), config=fc)
    n = sum(isinstance(m, Float8Linear) for m in enc.modules())
    for m in enc.modules():
        if isinstance(m, FastSelfAttention):
            w = m.in_proj_weight
            shell = nn.Linear(w.shape[1], w.shape[0], device=w.device, dtype=w.dtype)
            shell.weight, shell.bias = w, m.in_proj_bias
            m.__dict__["in_proj_fp8"] = Float8Linear.from_float(shell, config=fc)
            n += 1
    print(f"fp8: {n} encoder Linear layers as Float8Linear", flush=True)


def build(cfg, groups, dev):
    """The run's network: built, compiled (compile=1) and given its initial text embeddings (embed_from)."""
    if cfg.model not in MODELS:
        raise SystemExit(f"config: model {cfg.model!r} is not one of {', '.join(MODELS)}")
    model = _make(model_config(cfg), groups).to(dev)
    if getattr(model, "cstream", None) is not None:
        model.critic_rollout = bool(cfg.critic_rollout)
    if getattr(cfg, "ent_exclude", "") and hasattr(model, "set_ent_exclude"):   # (a training option, not saved)
        model.set_ent_exclude(cfg.ent_exclude)
    if cfg.fp8:
        _fp8_encoder(model)
    pick_roll, pick_train = _compile(model, cfg, dev)
    emb = copy_text_embeddings(model, cfg.embed_from, dev) if cfg.embed_from else []
    if getattr(cfg, "emb_fix", False):
        print(f"emb_fix: {rescale_embeddings(model, cfg.emb_std)} embedding tables scaled to std {cfg.emb_std}",
              flush=True)
    if getattr(cfg, "ent_enc", "none") != "none":
        from .entity_rl import attach
        attach(model, cfg)
    return Net(model, pick_roll, pick_train, emb)
