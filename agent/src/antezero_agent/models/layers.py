"""Building blocks of the policy (models/policy.py): a pre-norm Transformer encoder with the parameter names, init and
maths of nn.TransformerEncoder, on scaled_dot_product_attention (faster), plus small helpers (a zero-initialised
bias-free linear, zero-padding a linear's inputs, symlog)."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_inputs(lin, n_in):
    """Grow nn.Linear lin to n_in inputs: the new input columns are zero (no random draws)."""
    w = lin.weight
    if n_in > w.shape[1]:
        lin.weight = nn.Parameter(torch.cat([w.data, w.data.new_zeros(w.shape[0], n_in - w.shape[1])], 1))
        lin.in_features = n_in


class ZeroLinear(nn.Module):
    """nn.Linear without bias that starts at zero, without drawing random numbers (a submodule, so its weight comes
    after the parameters registered before it)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_out, n_in))

    def forward(self, x):
        return F.linear(x, self.weight)


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


class FastSelfAttention(nn.Module):
    """nn.MultiheadAttention's self-attention (batch_first, no dropout) with the same parameters (in_proj_weight,
    in_proj_bias, out_proj), the same init (and random draws, in the same order) and the same maths."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d))
        self.out_proj = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.in_proj_weight)   # (nn.MultiheadAttention._reset_parameters)
        nn.init.zeros_(self.in_proj_bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, pad):
        Bn, L, d = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).view(Bn, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :])
        return self.out_proj(o.transpose(1, 2).reshape(Bn, L, d))


class FastEncoderLayer(nn.Module):
    """nn.TransformerEncoderLayer(d, heads, 4 d, dropout 0, batch_first, norm_first, relu) with the same parameter
    names, registration order and init: x + attn(norm1(x)), then x + linear2(relu(linear1(norm2(x))))."""

    def __init__(self, d, heads):
        super().__init__()
        self.self_attn = FastSelfAttention(d, heads)
        self.linear1 = nn.Linear(d, 4 * d)
        self.linear2 = nn.Linear(4 * d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x, pad, lora=None):
        x = x + self.self_attn(self.norm1(x), pad)
        if lora is None:
            return x + self.linear2(F.relu(self.linear1(self.norm2(x))))
        adapter, layer, route = lora   # (JokerLoRA, its layer index, JokerLoRA.route(...))
        z = self.norm2(x)
        hid = F.relu(adapter.add(self.linear1(z), z, layer, 0, route))
        return x + adapter.add(self.linear2(hid), hid, layer, 1, route)


class FastEncoder(nn.Module):
    """nn.TransformerEncoder of FastEncoderLayers: copies of one layer (as nn.TransformerEncoder deep-copies its
    layer), the same state-dict keys (layers.i.*), forward(src, src_key_padding_mask) with True = padding."""

    def __init__(self, layer, n):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])

    def forward(self, x, src_key_padding_mask, lora=None, route=None):
        """lora (a JokerLoRA) and route (its route(...)): joker-routed adapters on the MLPs of lora.layers."""
        for i, layer in enumerate(self.layers):
            j = -1 if lora is None else lora.slot[i]
            x = layer(x, src_key_padding_mask) if j < 0 else layer(x, src_key_padding_mask, (lora, j, route))
        return x


class JokerLoRA(nn.Module):
    """Per-joker rank-r LoRA adapters on both MLP matrices of some encoder layers, routed by joker id (no learned
    router): a token routed to expert e gets linear1(z) + (z A1[e]) B1[e] and linear2(h) + (h A2[e]) B2[e]; every
    other token only the shared MLP. B starts at zero, so the model starts as the one without adapters.

    The routed tokens of a batch (route) are sorted by expert into tiles of TILE rows, each tile one expert's (an
    expert's last tile is padded with zero rows), so each matrix is one gather of the tile's expert weights + one
    batched matmul over the tiles. Shapes are static given the batch (at most cap routed tokens per row on average;
    tokens beyond the batch's cap * rows get no adapter, route() counts them; cap 0: no limit): no Python loop over jokers, no
    host sync, so it compiles with fullgraph and runs under bf16 autocast.

    Parameters (adapted layers x experts x ...): A1 (d, r), B1 (r, 4d), A2 (4d, r), B2 (r, d) per layer and expert,
    10 d r per layer and expert. 3-D+ tensors: the optimizer puts them in Adam (Muon takes only 2-D matrices)."""
    TILE = 32

    def __init__(self, d, n_layers, layers, n_experts, rank, cap):
        super().__init__()
        self.layers, self.E, self.r, self.cap = list(layers), n_experts, rank, cap
        self.slot = [self.layers.index(i) if i in self.layers else -1 for i in range(n_layers)]
        nl, E = len(self.layers), n_experts

        def a(n_in, n_out):   # LoRA A: nn.Linear's default init (kaiming_uniform a=sqrt(5): U(+-1/sqrt(n_in)))
            return nn.Parameter((torch.rand(nl, E, n_in, n_out) * 2 - 1) / n_in ** 0.5)
        self.A1, self.B1 = a(d, rank), nn.Parameter(torch.zeros(nl, E, rank, 4 * d))
        self.A2, self.B2 = a(4 * d, rank), nn.Parameter(torch.zeros(nl, E, rank, d))

    def route(self, tok, eid, n_rows):
        """The routing of a batch: tok (N,) the routed candidates' flat token indices (row * L + position), eid (N,)
        their expert (-1: not routed); n_rows: the batch's rows. Returns (row_tok, row_ok, tile_e, dropped)."""
        E, T = self.E, self.TILE
        dev = tok.device
        C = min(tok.shape[0], n_rows * self.cap) if self.cap > 0 else tok.shape[0]
        R = (C + E * (T - 1) + T - 1) // T * T
        key = torch.where(eid >= 0, eid, E)
        ks, order = torch.sort(key, stable=True)
        ks, order = ks[:C], order[:C]
        cnt = torch.zeros(E + 1, dtype=torch.long, device=dev).scatter_add_(0, ks, torch.ones_like(ks))[:E]
        pc = (cnt + T - 1) // T * T
        pend = pc.cumsum(0)
        i = torch.arange(C, device=dev)
        kc = ks.clamp(max=E - 1)
        dest = torch.where(ks < E, pend[kc] - pc[kc] + i - (cnt.cumsum(0) - cnt)[kc], R)
        row_tok = torch.zeros(R + 1, dtype=torch.long, device=dev).scatter_(0, dest, tok[order])[:R]
        row_ok = torch.zeros(R + 1, dtype=torch.bool, device=dev).scatter_(0, dest, ks < E)[:R]
        tile_e = torch.searchsorted(pend, torch.arange(0, R, T, device=dev), right=True).clamp(max=E - 1)
        dropped = (eid >= 0).sum() - cnt.sum()
        return row_tok, row_ok, tile_e, dropped

    def add(self, y, x, layer, which, route):
        """y (B, L, n_out) + the adapters' output of the routed tokens of x (B, L, n_in); which 0: (A1, B1), 1: (A2, B2)."""
        row_tok, row_ok, tile_e, _ = route
        A, Bm = (self.A1, self.B1) if which == 0 else (self.A2, self.B2)
        Bn, L, n_in = x.shape
        xr = (x.reshape(Bn * L, n_in).index_select(0, row_tok) * row_ok[:, None].to(x.dtype))
        xr = xr.view(tile_e.shape[0], self.TILE, n_in)
        u = torch.bmm(xr, A[layer].index_select(0, tile_e).to(x.dtype))
        dy = torch.bmm(u, Bm[layer].index_select(0, tile_e).to(x.dtype)).view(-1, y.shape[-1])
        return y.reshape(Bn * L, -1).index_add(0, row_tok, dy.to(y.dtype)).view(Bn, L, -1)

    @torch.no_grad()
    def norms(self):
        """Per adapted layer: the Frobenius norm of its B1 and B2 over all experts (0 at init; grows as they learn)."""
        return {f"jexp_b_norm_l{l}": float((self.B1[i].float().norm() ** 2 + self.B2[i].float().norm() ** 2).sqrt())
                for i, l in enumerate(self.layers)}
