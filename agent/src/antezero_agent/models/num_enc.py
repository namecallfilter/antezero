"""Periodic numerical encoding (ported from small-arch / 125b: PLR / RealMLP-style SmoothClip + PeriodicNumEncoder)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import symlog


class SmoothClip(nn.Module):
    """RealMLP-style smooth clipping: x / sqrt(1 + (x / c)^2), with learnable per-feature pre-scaling."""

    def __init__(self, n_features, clip=10.0):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n_features))
        self.bias = nn.Parameter(torch.zeros(n_features))
        self.clip = float(clip)

    def forward(self, x):
        z = x * self.scale + self.bias
        return z / torch.sqrt(1.0 + (z / self.clip) ** 2)


class PeriodicNumEncoder(nn.Module):
    """PLR / RealMLP-style learned periodic numerical encoder.

    For each scalar feature j:
        z_j = SmoothClip(symlog(x_j))
        p_j = [z_j, sin(2 pi c_j z_j), cos(2 pi c_j z_j)]     (1 + 2k dims)
        e_j = SiLU(p_j W_j + b_j)                              (per-feature m dims)
    Then flattens e across features and projects to out_dim.
    """

    def __init__(self, n_features, out_dim, k=8, per_feat_dim=8, sigma=0.1, clip=10.0, use_symlog=True):
        super().__init__()
        self.n_features = n_features
        self.k = k
        self.per_feat_dim = per_feat_dim
        self.use_symlog = bool(use_symlog)
        self.prep = SmoothClip(n_features, clip=clip)
        self.freq = nn.Parameter(torch.randn(n_features, k) * sigma)
        in_per = 1 + 2 * k
        # Per-feature linear: (F, in_per, m)
        self.w_f = nn.Parameter(torch.empty(n_features, in_per, per_feat_dim))
        self.b_f = nn.Parameter(torch.zeros(n_features, per_feat_dim))
        nn.init.kaiming_uniform_(self.w_f, a=math.sqrt(5))
        self.proj = nn.Linear(n_features * per_feat_dim, out_dim)

    def forward(self, x):
        z = self.prep(symlog(x) if self.use_symlog else x)
        ang = (2.0 * math.pi) * z[..., None] * self.freq
        feat = torch.cat([z[..., None], torch.sin(ang), torch.cos(ang)], dim=-1)   # (..., F, 1 + 2k)
        # Per-feature projection via einsum: works for both (B, F, ...) and (B, L, F, ...)
        h = F.silu(torch.einsum("...fi,fim->...fm", feat, self.w_f) + self.b_f)
        return self.proj(h.flatten(-2))
