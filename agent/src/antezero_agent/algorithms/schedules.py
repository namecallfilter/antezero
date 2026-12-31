"""The learning-rate schedule and the controllers that adapt the step: the KL controller (a factor on the learning
rate), the entropy controller (the entropy coefficient) and the gradient-share controller (the value and entropy
coefficients)."""
import math

import numpy as np


def compute_lr(cfg, update, steps, kl_ctl):
    """The learning rate of update `update`."""
    if cfg.lr_schedule == "const":
        lr = cfg.lr
    elif cfg.lr_schedule == "exp":
        if cfg.lr_floor >= cfg.lr:
            lr = cfg.lr
        else:
            denom = math.log(max(1e-6, cfg.lr_floor / max(1e-6, cfg.lr - cfg.lr_floor)))
            tau = -cfg.lr_decay_updates / denom if denom < -1e-9 else float(cfg.lr_decay_updates)
            lr = cfg.lr_floor + (cfg.lr - cfg.lr_floor) * math.exp(-update / max(1.0, tau))
    elif cfg.lr_schedule == "log_rational":
        if cfg.lr_floor >= cfg.lr or cfg.lr_floor <= 0:
            lr = cfg.lr
        else:
            u_max = max(1.0, float(cfg.total_steps) / max(1, cfg.num_envs * cfg.num_steps))
            u_half = max(1.0, float(cfg.lr_decay_updates))
            uu = min(float(update), u_max)
            f = (uu / (uu + u_half)) / (u_max / (u_max + u_half))
            log_s, log_e = math.log10(cfg.lr), math.log10(cfg.lr_floor)
            lr = 10.0 ** (log_s + (log_e - log_s) * f)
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


def update_share_controller(cfg, ctl, n_pg, n_ent, n_vl, active=True):
    """One measurement of the gradient-share controller: trunk gradient norms of the policy loss (n_pg) and of the
    unscaled entropy (n_ent) and value loss (n_vl) on a minibatch. EMAs of their logs (share_ema; the two ratios
    optionally with their own weights share_vf_ema / share_ent_ema) give the
    coefficients that put |vf_coef * grad vl| at share_vf_target * |grad pg| and |ent_coef * grad ent| at
    share_ent_target * |grad pg|; the first measurement sets the coefficients there, later ones move them toward
    there by at most a factor 1 +- share_max_step. vf_coef stays within [share_vf_min, share_vf_max], ent_coef within
    [ent_coef_min, ent_coef_max]. A measurement with a zero or non-finite norm is skipped."""
    if not all(math.isfinite(v) and v > 0 for v in (n_pg, n_ent, n_vl)):
        return
    logs = {"ema_pg": math.log(n_pg), "ema_ent": math.log(n_ent), "ema_vl": math.log(n_vl)}
    first = ctl["n"] == 0
    for k, v in logs.items():
        ctl[k] = v if first else (1 - cfg.share_ema) * ctl[k] + cfg.share_ema * v
    # vf_coef's / ent_coef's own EMAs of log(n_pg / n_vl) and log(n_pg / n_ent), weights share_vf_ema / share_ent_ema.
    # 0 (default): share_ema, and the ratio is taken as ema_pg - ema_x exactly (bit-identical to the shared EMAs).
    # A checkpoint without these keys starts them from the current shared EMAs. A slow EMA starts as a running mean
    # (weight max(w, 1/k) at the k-th measurement): the first measurements of a fresh value head are outliers.
    for key, x, w in (("ema_vf_r", "ema_vl", getattr(cfg, "share_vf_ema", 0)),
                      ("ema_ent_r", "ema_ent", getattr(cfg, "share_ent_ema", 0))):
        if first or not w or ctl.get(key) is None:
            ctl[key] = ctl["ema_pg"] - ctl[x]
        else:
            w = max(w, 1.0 / (ctl["n"] + 1))   # a plain mean of the measurements until the window (~2/w) fills,
            ctl[key] = (1 - w) * ctl[key] + w * (logs["ema_pg"] - logs[x])   # so the first one is not over-weighted
    if not active:   # before share_start: EMAs only; the coefficients stay at the config's values
        ctl["n"] += 1
        return
    first = first and cfg.share_start <= 0   # after a warm-up the first move is step-limited too
    want_vf = cfg.share_vf_target * math.exp(ctl["ema_vf_r"])
    want_ent = cfg.share_ent_target * math.exp(ctl["ema_ent_r"])
    if not first:
        lo, hi = 1 - cfg.share_max_step, 1 + cfg.share_max_step
        want_vf = ctl["vf"] * float(np.clip(want_vf / ctl["vf"], lo, hi))
        want_ent = ctl["ent"] * float(np.clip(want_ent / ctl["ent"], lo, hi))
    ctl["vf"] = float(np.clip(want_vf, cfg.share_vf_min, cfg.share_vf_max))
    if getattr(cfg, "share_ent_ctl", True):
        ctl["ent"] = float(np.clip(want_ent, cfg.ent_coef_min, cfg.ent_coef_max))
    ctl["n"] += 1


def new_snr_mb_ctl(cfg):
    """Initial state for the SNR-triggered minibatch controller (checkpointed in algo.state_dict())."""
    mb = int(cfg.minibatch_size)
    b1 = int(cfg.microbatch_size) if cfg.microbatch_size > 0 else mb
    return {"mb": mb, "b1": min(b1, mb), "b2": mb, "m1": [], "m2": [], "jumps": []}


def estimate_snr_from_moments(m1_mean, m2_mean, b1, b2):
    """Two-scale McCandlish estimator from E[||g_b1||^2] and E[||g_b2||^2] (b1 < b2).
    Returns (sig_at_b2 in [0, 1], b_crit >= 0 or inf); (nan, nan) if inputs are degenerate."""
    if b1 <= 0 or b2 <= b1 or not (math.isfinite(m1_mean) and math.isfinite(m2_mean)) or m2_mean <= 0:
        return float("nan"), float("nan")
    sigma2 = (m1_mean - m2_mean) / (1.0 / b1 - 1.0 / b2)
    if sigma2 <= 0:
        return 1.0, 0.0
    g_true2 = m2_mean - sigma2 / b2
    if g_true2 <= 0:
        return 0.0, float("inf")
    return float(g_true2 / m2_mean), float(sigma2 / g_true2)


def update_snr_mb_controller(cfg, update, m1, m2, b1, b2, ctl, batch_rows):
    """Record one two-scale gradient probe (m1 = ||g_b1||^2, m2 = ||g_b2||^2) and double minibatch_size when both
    the full pooled window (snr_mb_window probes) and its recent half stay below snr_mb_thresh.
    Returns (new_mb, jumped, sig, bcrit_logged)."""
    nan = float("nan")
    cur_mb = int(ctl["mb"])
    cap = min(int(cfg.snr_mb_max), int(batch_rows)) if cfg.snr_mb_max > 0 else int(batch_rows)
    force_at = int(getattr(cfg, "snr_mb_force_at", 0))
    if force_at > 0 and update >= force_at and cur_mb < cap:
        new_mb = min(cur_mb * 2, cap)
        if new_mb > cur_mb and int(batch_rows) % new_mb != 1:
            ctl["mb"] = new_mb
            ctl["b2"] = new_mb
            ctl["m1"], ctl["m2"] = [], []
            ctl.setdefault("jumps", []).append({
                "update": int(update), "from": cur_mb, "to": new_mb,
                "sig": None, "sig_half": None, "bcrit": None, "forced": True,
            })
            return new_mb, True, nan, nan
    if cfg.snr_mb_thresh <= 0:
        return cur_mb, False, nan, nan
    if b1 <= 0 or b2 <= b1 or not (math.isfinite(m1) and math.isfinite(m2)) or m2 <= 0:
        return cur_mb, False, nan, nan
    if int(ctl.get("b1", 0)) != int(b1) or int(ctl.get("b2", 0)) != int(b2):
        ctl["b1"], ctl["b2"] = int(b1), int(b2)
        ctl["m1"], ctl["m2"] = [], []
    W = int(cfg.snr_mb_window)
    ctl["m1"].append(float(m1))
    ctl["m2"].append(float(m2))
    if len(ctl["m1"]) > W:
        ctl["m1"] = ctl["m1"][-W:]
        ctl["m2"] = ctl["m2"][-W:]
    n = len(ctl["m1"])
    min_log = min(W, max(10, W // 4))
    if n < min_log:
        return int(ctl["mb"]), False, nan, nan
    sig, bcrit = estimate_snr_from_moments(sum(ctl["m1"]) / n, sum(ctl["m2"]) / n, b1, b2)
    bcrit_log = bcrit if math.isfinite(bcrit) else nan
    cap = min(int(cfg.snr_mb_max), int(batch_rows)) if cfg.snr_mb_max > 0 else int(batch_rows)
    cur_mb = int(ctl["mb"])
    sig_half = nan
    trigger = False
    if update >= cfg.snr_mb_start and n >= W and cur_mb < cap and sig < cfg.snr_mb_thresh:
        half = max(1, W // 2)
        sig_half, _ = estimate_snr_from_moments(sum(ctl["m1"][-half:]) / half, sum(ctl["m2"][-half:]) / half, b1, b2)
        trigger = sig_half < cfg.snr_mb_thresh
    if trigger:
        new_mb = min(cur_mb * 2, cap)
        if new_mb > cur_mb and int(batch_rows) % new_mb != 1:
            ctl["mb"] = new_mb
            ctl["b2"] = new_mb
            ctl["m1"], ctl["m2"] = [], []
            ctl.setdefault("jumps", []).append({
                "update": int(update), "from": cur_mb, "to": new_mb,
                "sig": float(sig), "sig_half": float(sig_half) if math.isfinite(sig_half) else None,
                "bcrit": float(bcrit) if math.isfinite(bcrit) else None,
                "forced": not (math.isfinite(sig_half) and sig_half < cfg.snr_mb_thresh),
            })
            return new_mb, True, sig, bcrit_log
    return cur_mb, False, sig, bcrit_log
