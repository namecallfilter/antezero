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
    if cfg.readout_tokens > 1 or cfg.readout_readonly:   # (absent: one readout token)
        mc.update({k: getattr(cfg, k) for k in READOUT_KEYS})
    if getattr(cfg, "joker_filters", False):   # (absent: no joker-trigger filters)
        mc.update({k: getattr(cfg, k) for k in FILTER_KEYS})
    return mc


JOKER_KEYS = ("target_token", "joker_experts", "joker_lora_rank", "joker_mlp_dim",
              "joker_expert_layers", "joker_expert_cap")
MOE_KEYS = ("moe_experts", "moe_top_k", "moe_d_ff", "moe_capacity_factor", "moe_router", "moe_balance",
            "moe_bias_rate", "moe_aux_coef", "moe_impl")
HELD_KEYS = ("held_gate", "held_include_shop", "held_d_ff", "held_max", "held_capacity", "held_recompute")
READOUT_KEYS = ("readout_tokens", "readout_mode", "value_readouts", "readout_readonly")
FILTER_KEYS = ("joker_filters", "joker_filter_sels", "joker_filter_gate_bias")
EXTRA_KEYS = JOKER_KEYS + ("deck_seal_tokens",) + MOE_KEYS + HELD_KEYS + READOUT_KEYS + FILTER_KEYS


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
    return MODELS[mc.get("arch", "policy")](groups, mc["d_model"], mc["layers"], mc["heads"], deck_emb=mc["deck_emb"],
                                            value_bins=bins, value_range=rng,
                                            **{k: mc[k] for k in EXTRA_KEYS if k in mc})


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
            if isinstance(m, nn.Embedding) and f"{n}.weight" in sd:
                m.weight.copy_(sd[f"{n}.weight"])
                params.append(m.weight)
    print(f"embeddings from {path}: {len(params)} tables", flush=True)
    return params


@dataclass
class Net:
    """A run's model with its card-picker call sites (compiled or not) and its text-embedding tables. pick_roll None:
    the rollout's act samples through the model's compiled act_post_fn (compile_act_post=1)."""
    model: nn.Module
    pick_roll: object
    pick_train: object
    emb_params: list = field(default_factory=list)

    def init_from(self, src, groups, dev):
        """Weights from another run or model file (deck / stake embeddings zeroed if that one had none; joker
        conditioning parameters it had none of keep their init: target vectors random, adapters' B zero)."""
        init, mc = load(src, groups, dev)
        check_value_spec(self.model, mc, src)
        missing = self.model.load_state_dict(init.state_dict(), strict=False).missing_keys
        assert all(k.startswith(("deck_emb", "stake_emb", "target_", "jexp.")) for k in missing), missing
        with torch.no_grad():
            for m in (self.model.deck_emb, self.model.stake_emb) if any(k.startswith("deck_emb") for k in missing) else ():
                m.weight.zero_()
        print(f"initialized from {src}", flush=True)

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
    if not cfg.compile:
        return model.pick_cards, model.pick_cards
    if SP.inductor_crash():
        print(f"WARNING: compile=1: {SP.inductor_crash()}; running eager (identical results, slower)", flush=True)
        return model.pick_cards, model.pick_cards
    if SP.toolchain_problem():
        print(f"WARNING: compile=1: {SP.toolchain_problem()}; trying anyway", flush=True)
    SP.COMPILE_MODE["mode"] = cfg.compile_mode
    SP.configure()
    _hand_tables(dev), HS._const(dev), HS._spec(dev)
    model.rows_fn = {False: SP.CompiledSite("fwd_roll", model._rows), True: SP.CompiledSite("fwd_train", model._rows)}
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
    if cfg.fp8:
        _fp8_encoder(model)
    pick_roll, pick_train = _compile(model, cfg, dev)
    emb = copy_text_embeddings(model, cfg.embed_from, dev) if cfg.embed_from else []
    return Net(model, pick_roll, pick_train, emb)
