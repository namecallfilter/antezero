"""The learning-rate schedule and the controllers that adapt the step: the KL controller (a factor on the learning
rate) and the entropy controller (the entropy coefficient)."""
import math

import numpy as np


def compute_lr(cfg, update, steps, kl_ctl):
    """The learning rate of update `update`."""
    if cfg.lr_schedule == "exp":
        tau = -cfg.lr_decay_updates / math.log(max(1e-6, cfg.lr_floor / max(1e-6, cfg.lr - cfg.lr_floor)))
        lr = cfg.lr_floor + (cfg.lr - cfg.lr_floor) * math.exp(-update / max(1.0, tau))
    else:
        lr = cfg.lr * (1 - min(1.0, steps / cfg.total_steps)) + 1e-6
    return lr * kl_ctl["m"]


def update_ent_controller(cfg, update, ent, ent_ctl):
    """From update ent_start on: move ent_coef (in log space) to hold the entropy EMA at ent_target."""
    if cfg.ent_target <= 0 or np.isnan(ent):
        return ent_ctl["coef"]
    ent_ctl["ema"] = ent if ent_ctl["ema"] is None else (1 - cfg.ent_ema) * ent_ctl["ema"] + cfg.ent_ema * ent
    if update >= cfg.ent_start:
        step = cfg.ent_gain * (cfg.ent_target - ent_ctl["ema"]) / cfg.ent_target
        ent_ctl["coef"] = float(np.clip(ent_ctl["coef"] * math.exp(step), cfg.ent_coef_min, cfg.ent_coef_max))
    return ent_ctl["coef"]


def update_kl_controller(cfg, update, kl, kl_ctl):
    """From update kl_start on: adjust lr factor based on KL EMA."""
    if cfg.target_kl > 0 and not np.isnan(kl):
        kl_ctl["ema"] = kl if kl_ctl["ema"] is None else (1 - cfg.kl_ema) * kl_ctl["ema"] + cfg.kl_ema * kl
        if update >= cfg.kl_start:
            if kl_ctl["ema"] > cfg.kl_high * cfg.target_kl:
                kl_ctl["m"] *= 1 - cfg.kl_step
            elif kl_ctl["ema"] < cfg.kl_low * cfg.target_kl:
                kl_ctl["m"] = min(cfg.kl_max_factor, kl_ctl["m"] * (1 + cfg.kl_step))
