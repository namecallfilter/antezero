"""The optimizer: Muon for the hidden matrices + Adam for the rest (or Adam alone), stepped as one."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import speed as SP


class Optimizers:
    """Several optimizers stepped as one (param_groups, state_dict, step, zero_grad)."""

    def __init__(self, *opts):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, d):
        """State saved for a weight that has since gained input columns (Policy.load_state_dict) gets zero columns
        too."""
        for o, s in zip(self.opts, d):
            o.load_state_dict(s)
            for p, st in o.state.items():
                if p.ndim != 2:
                    continue
                for k, v in st.items():
                    if torch.is_tensor(v) and v.ndim == 2 and v.shape[0] == p.shape[0] and v.shape[1] < p.shape[1]:
                        st[k] = F.pad(v, (0, p.shape[1] - v.shape[1]))


    def load_state_dict_prefix(self, d):
        """Load state saved for a model whose parameters were a prefix of each of this one's parameter groups (new
        parameters registered last, e.g. a critic stream added at warm start): the saved parameters' state and the
        groups' hyperparameters; the new parameters start with no state. Returns False (nothing loaded) when the
        saved groups do not fit that way (counts, or a state tensor's shape)."""
        plans = []
        for o, s in zip(self.opts, d):
            cur = o.state_dict()
            if len(s["param_groups"]) != len(cur["param_groups"]):
                return False
            params = [p for g in o.param_groups for p in g["params"]]
            state = {}
            for gs, gc in zip(s["param_groups"], cur["param_groups"]):
                if len(gs["params"]) > len(gc["params"]):
                    return False
                for i_s, i_c in zip(gs["params"], gc["params"]):
                    st = s["state"].get(i_s)
                    if st is None:
                        continue
                    if any(torch.is_tensor(v) and v.ndim > 0 and v.shape != params[i_c].shape for v in st.values()):
                        return False
                    state[i_c] = st
            groups = [{**gs, "params": gc["params"]} for gs, gc in zip(s["param_groups"], cur["param_groups"])]
            plans.append((o, {"state": state, "param_groups": groups}))
        if len(plans) != len(d):
            return False
        for o, sd in plans:
            o.load_state_dict(sd)
        return True


def muon_params(model, cfg, emb_params=()):
    """The parameters Muon optimizes: the 2-D hidden matrices."""
    emb_ids = {id(q) for q in emb_params}
    table_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    heads = ("verb_head.", "glob_head.", "v.", "v_aux.", "readout", "pick_loop.", "pair_bias_mod.",
             "boss_hist_enc.slot_role", "boss_hist_enc.boss_gate", "rule_skip_zone", "run_skip_zone")   # (non-matrix 2D params)
    return [p for n, p in model.named_parameters()
            if p.requires_grad and p.ndim == 2 and not n.removeprefix("sep.").startswith(heads) and "emb" not in n and id(p) not in emb_ids
            and not (cfg.embed_adam and id(p) in table_ids)]


def embedding_tables(model):
    """The trainable nn.Embedding weights (each once)."""
    out, seen = [], set()
    for m in model.modules():
        if isinstance(m, nn.Embedding) and m.weight.requires_grad and id(m.weight) not in seen:
            seen.add(id(m.weight))
            out.append(m.weight)
    return out


def build_optimizer(model, cfg, dev, emb_params=()):
    """Muon for the hidden matrices + Adam for the rest (optimizer=muon), or Adam alone. emb_fix: every embedding
    table in its own Adam group (eps emb_eps, lr_mult emb_lr_mult, read by PPO.begin_update)."""
    if getattr(cfg, "emb_fix", False):
        return _build_optimizer_emb_fix(model, cfg, dev, emb_params)
    emb_ids = {id(q) for q in emb_params}
    fast = {"fused": True} if cfg.fast_opt and dev.type == "cuda" else {"foreach": True} if cfg.fast_opt else {}
    hidden = muon_params(model, cfg, emb_params) if cfg.optimizer == "muon" else []
    h_ids = {id(p) for p in hidden}
    trainable_emb = [p for p in emb_params if p.requires_grad]
    groups = [{"params": [p for p in model.parameters()
                          if p.requires_grad and id(p) not in emb_ids and id(p) not in h_ids]}]
    if trainable_emb:
        groups.append({"params": trainable_emb})
    adam = torch.optim.Adam(groups, lr=cfg.lr, eps=1e-5, **fast)
    if not hidden:
        return Optimizers(adam), emb_ids
    muon = (SP.BatchedMuon if cfg.fast_opt else torch.optim.Muon)(
        hidden, lr=cfg.lr, weight_decay=cfg.muon_wd, adjust_lr_fn="match_rms_adamw")
    return Optimizers(muon, adam), emb_ids


def _build_optimizer_emb_fix(model, cfg, dev, emb_params):
    emb_ids = {id(q) for q in emb_params}                # (the text tables: embed_freeze_updates still applies)
    tables = embedding_tables(model)
    t_ids = {id(p) for p in tables}
    fast = {"fused": True} if cfg.fast_opt and dev.type == "cuda" else {"foreach": True} if cfg.fast_opt else {}
    hidden = muon_params(model, cfg, tables) if cfg.optimizer == "muon" else []
    h_ids = {id(p) for p in hidden}
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in t_ids and id(p) not in h_ids]},
              {"params": tables, "eps": cfg.emb_eps, "lr_mult": cfg.emb_lr_mult}]
    adam = torch.optim.Adam(groups, lr=cfg.lr, eps=1e-5, **fast)
    if not hidden:
        return Optimizers(adam), emb_ids
    muon = (SP.BatchedMuon if cfg.fast_opt else torch.optim.Muon)(
        hidden, lr=cfg.lr, weight_decay=cfg.muon_wd, adjust_lr_fn="match_rms_adamw")
    return Optimizers(muon, adam), emb_ids
