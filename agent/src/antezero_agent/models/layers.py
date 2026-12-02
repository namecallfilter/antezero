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
        adapter, layer, route = lora   # (JokerLoRA / JokerMLP, its layer index, adapter.route(...))
        return x + adapter.apply_mlp(self, self.norm2(x), layer, route)


class FastEncoder(nn.Module):
    """nn.TransformerEncoder of FastEncoderLayers: copies of one layer (as nn.TransformerEncoder deep-copies its
    layer), the same state-dict keys (layers.i.*), forward(src, src_key_padding_mask) with True = padding."""

    def __init__(self, layer, n):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])

    def forward(self, x, src_key_padding_mask, lora=None, route=None):
        """lora (a JokerLoRA or JokerMLP) and route (its route(...)): joker-routed experts on lora.layers."""
        for i, layer in enumerate(self.layers):
            j = -1 if lora is None else lora.slot[i]
            x = layer(x, src_key_padding_mask) if j < 0 else layer(x, src_key_padding_mask, (lora, j, route))
        return x


try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

if _HAS_TRITON:
    @triton.jit
    def _ibmm_fwd_kernel(
        x_ptr, w_ptr, y_ptr, te_ptr, ok_ptr,
        G, T: tl.constexpr, K, M,
        sx_g, sx_t, sx_k,
        sw_e, sw_k, sw_m,
        sy_g, sy_t, sy_m,
        BM: tl.constexpr, BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        m_offs = pid_m * BM + tl.arange(0, BM)
        t_offs = tl.arange(0, T)
        m_mask = m_offs < M
        y_ptrs = y_ptr + pid_g * sy_g + t_offs[:, None] * sy_t + m_offs[None, :] * sy_m
        if tl.load(ok_ptr + pid_g) == 0:
            tl.store(y_ptrs, tl.zeros((T, BM), dtype=tl.float32).to(y_ptr.dtype.element_ty), mask=m_mask[None, :])
            return
        e = tl.load(te_ptr + pid_g).to(tl.int64)
        w_base = w_ptr + e * sw_e
        x_base = x_ptr + pid_g * sx_g
        acc = tl.zeros((T, BM), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k_offs = k0 + tl.arange(0, BK)
            k_mask = k_offs < K
            a = tl.load(x_base + t_offs[:, None] * sx_t + k_offs[None, :] * sx_k, mask=k_mask[None, :], other=0.0)
            b = tl.load(w_base + k_offs[:, None] * sw_k + m_offs[None, :] * sw_m,
                        mask=k_mask[:, None] & m_mask[None, :], other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=m_mask[None, :])

    @triton.jit
    def _ibmm_dw_kernel(
        x_ptr, dy_ptr, dw_ptr, te_ptr, ok_ptr,
        G, T: tl.constexpr, K, M,
        sx_g, sx_t, sx_k,
        sdy_g, sdy_t, sdy_m,
        sdw_e, sdw_k, sdw_m,
        BK: tl.constexpr, BM: tl.constexpr,
    ):
        pid_km = tl.program_id(0)
        pid_g = tl.program_id(1)
        if tl.load(ok_ptr + pid_g) == 0:
            return
        num_m = tl.cdiv(M, BM)
        pid_k = pid_km // num_m
        pid_m = pid_km % num_m
        k_offs = pid_k * BK + tl.arange(0, BK)
        m_offs = pid_m * BM + tl.arange(0, BM)
        t_offs = tl.arange(0, T)
        k_mask = k_offs < K
        m_mask = m_offs < M
        a = tl.load(x_ptr + pid_g * sx_g + t_offs[:, None] * sx_t + k_offs[None, :] * sx_k,
                    mask=k_mask[None, :], other=0.0)
        b = tl.load(dy_ptr + pid_g * sdy_g + t_offs[:, None] * sdy_t + m_offs[None, :] * sdy_m,
                    mask=m_mask[None, :], other=0.0)
        acc = tl.dot(tl.trans(a), b, input_precision="ieee")
        e = tl.load(te_ptr + pid_g).to(tl.int64)
        dw_ptrs = dw_ptr + e * sdw_e + k_offs[:, None] * sdw_k + m_offs[None, :] * sdw_m
        tl.atomic_add(dw_ptrs, acc, mask=k_mask[:, None] & m_mask[None, :])

    def _ibmm_blk(n):
        return 16 if n <= 16 else (32 if n <= 32 else 64)

    @torch.library.custom_op("antezero::ibmm_fwd", mutates_args=())
    def _ibmm_fwd(x: torch.Tensor, w: torch.Tensor, te: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        G, T, K = x.shape
        M = w.shape[2]
        y = torch.empty((G, T, M), device=x.device, dtype=x.dtype)
        if G > 0:
            BM, BK = _ibmm_blk(M), _ibmm_blk(K)
            _ibmm_fwd_kernel[(triton.cdiv(M, BM), G)](
                x, w, y, te, ok, G, T, K, M,
                x.stride(0), x.stride(1), x.stride(2),
                w.stride(0), w.stride(1), w.stride(2),
                y.stride(0), y.stride(1), y.stride(2),
                BM=BM, BK=BK,
            )
        return y

    @_ibmm_fwd.register_fake
    def _(x, w, te, ok):
        return torch.empty((x.shape[0], x.shape[1], w.shape[2]), device=x.device, dtype=x.dtype)

    @torch.library.custom_op("antezero::ibmm_bwd", mutates_args=())
    def _ibmm_bwd(
        x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor, te: torch.Tensor, ok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        G, T, K = x.shape
        E, _, M = w.shape
        dx = torch.empty_like(x)
        dw = torch.zeros((E, K, M), device=x.device, dtype=torch.float32)
        if G > 0:
            BK_x, BM_x = _ibmm_blk(K), _ibmm_blk(M)
            _ibmm_fwd_kernel[(triton.cdiv(K, BK_x), G)](
                dy, w, dx, te, ok, G, T, M, K,
                dy.stride(0), dy.stride(1), dy.stride(2),
                w.stride(0), w.stride(2), w.stride(1),
                dx.stride(0), dx.stride(1), dx.stride(2),
                BM=BK_x, BK=BM_x,
            )
            BK_w, BM_w = _ibmm_blk(K), _ibmm_blk(M)
            _ibmm_dw_kernel[(triton.cdiv(K, BK_w) * triton.cdiv(M, BM_w), G)](
                x, dy, dw, te, ok, G, T, K, M,
                x.stride(0), x.stride(1), x.stride(2),
                dy.stride(0), dy.stride(1), dy.stride(2),
                dw.stride(0), dw.stride(1), dw.stride(2),
                BK=BK_w, BM=BM_w,
            )
        return dx, dw.to(w.dtype)

    @_ibmm_bwd.register_fake
    def _(x, w, dy, te, ok):
        return torch.empty_like(x), torch.empty_like(w)

    def _ibmm_setup(ctx, inputs, output):
        x, w, te, ok = inputs
        ctx.save_for_backward(x, w, te, ok)

    def _ibmm_backward(ctx, grad_out):
        x, w, te, ok = ctx.saved_tensors
        dx, dw = _ibmm_bwd(x, w, grad_out, te, ok)
        return dx, dw, None, None

    _ibmm_fwd.register_autograd(_ibmm_backward, setup_context=_ibmm_setup)


def _indexed_bmm(x, w, tile_e, tile_ok):
    """Batched matmul x[g] @ w[tile_e[g]] without gathering w; skips empty tiles on CUDA via Triton."""
    if _HAS_TRITON and x.is_cuda:
        return _ibmm_fwd(x, w, tile_e, tile_ok)
    return torch.bmm(x, w.index_select(0, tile_e))


class _JokerExpertBase(nn.Module):
    """Shared static-shape tiled routing for joker-ID-routed experts.

    Uses a zero-gather Triton indexed_bmm custom op on CUDA (skips empty tiles, zero weight-gather VRAM, zero CPU-GPU
    sync, fullgraph-compilable) and falls back to torch.bmm on CPU."""
    TILE = 32

    def __init__(self, n_layers, layers, n_experts, cap):
        super().__init__()
        self.layers, self.E, self.cap = list(layers), n_experts, cap
        self.slot = [self.layers.index(i) if i in self.layers else -1 for i in range(n_layers)]

    def _mm_dtype(self, x):
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return x.dtype

    def route(self, tok, eid, n_rows, n_tok=1):
        """The routing of a batch: tok (N,) flat token indices (row * L + pos), eid (N,) expert id (-1: not routed)."""
        E, T = self.E, self.TILE
        dev = tok.device
        C = min(tok.shape[0], n_rows * self.cap) if self.cap > 0 else tok.shape[0]
        R = (C + E * (T - 1) + T - 1) // T * T
        key = torch.where(eid >= 0, eid, E)
        ks, order = torch.sort(key)
        ks, order = ks[:C], order[:C]
        cnt = torch.zeros(E + 1, dtype=torch.long, device=dev).scatter_add_(0, ks, torch.ones_like(ks))[:E]
        pc = (cnt + T - 1) // T * T
        pend = pc.cumsum(0)
        i = torch.arange(C, device=dev)
        kc = ks.clamp(max=E - 1)
        dest = torch.where(ks < E, pend[kc] - pc[kc] + i - (cnt.cumsum(0) - cnt)[kc], R)
        # Spread unused tile rows across valid token indices to avoid atomicAdd contention on token 0.
        base = torch.arange(R + 1, dtype=torch.long, device=dev) % n_tok if n_tok > 1 else torch.zeros(
            R + 1, dtype=torch.long, device=dev)
        row_tok = base.scatter_(0, dest, tok[order])[:R]
        row_ok = torch.zeros(R + 1, dtype=torch.bool, device=dev).scatter_(0, dest, ks < E)[:R]
        tile_e = torch.searchsorted(pend, torch.arange(0, R, T, device=dev), right=True).clamp(max=E - 1)
        tile_ok = row_ok.view(-1, T).any(1)
        dropped = (eid >= 0).sum() - cnt.sum()
        return row_tok, row_ok, tile_e, dropped, tile_ok


class JokerLoRA(_JokerExpertBase):
    """Per-joker rank-r LoRA adapters on both MLP matrices of some encoder layers, routed by joker id (no learned
    router): a token routed to expert e gets linear1(z) + (z A1[e]) B1[e] and linear2(h) + (h A2[e]) B2[e]; every
    other token only the shared MLP. B starts at zero, so the model starts as the one without adapters.

    Parameters (adapted layers x experts x ...): A1 (d, r), B1 (r, 4d), A2 (4d, r), B2 (r, d) per layer and expert,
    10 d r per layer and expert. 4-D tensors: the optimizer puts them in Adam (Muon takes only 2-D matrices)."""

    def __init__(self, d, n_layers, layers, n_experts, rank, cap):
        super().__init__(n_layers, layers, n_experts, cap)
        self.r = rank
        nl, E = len(self.layers), n_experts

        def a(n_in, n_out):   # LoRA A: nn.Linear's default init (kaiming_uniform a=sqrt(5): U(+-1/sqrt(n_in)))
            return nn.Parameter((torch.rand(nl, E, n_in, n_out) * 2 - 1) / n_in ** 0.5)
        self.A1, self.B1 = a(d, rank), nn.Parameter(torch.zeros(nl, E, rank, 4 * d))
        self.A2, self.B2 = a(4 * d, rank), nn.Parameter(torch.zeros(nl, E, rank, d))

    def apply_mlp(self, enc_layer, z, layer, route):
        hid = F.relu(self.add(enc_layer.linear1(z), z, layer, 0, route))
        return self.add(enc_layer.linear2(hid), hid, layer, 1, route)

    def add(self, y, x, layer, which, route):
        """y (B, L, n_out) + the adapters' output of the routed tokens of x (B, L, n_in); which 0: (A1, B1), 1: (A2, B2)."""
        row_tok, row_ok, tile_e, _, tile_ok = route
        A, Bm = (self.A1, self.B1) if which == 0 else (self.A2, self.B2)
        Bn, L, n_in = x.shape
        dt = self._mm_dtype(x)
        xr = (x.reshape(Bn * L, n_in).index_select(0, row_tok).to(dt) * row_ok[:, None].to(dt)).view(
            tile_e.shape[0], self.TILE, n_in)
        u = _indexed_bmm(xr, A[layer].to(dt), tile_e, tile_ok)
        dy = _indexed_bmm(u, Bm[layer].to(dt), tile_e, tile_ok).view(-1, y.shape[-1])
        return y.reshape(Bn * L, -1).index_add(0, row_tok, dy.to(y.dtype)).view(Bn, L, -1)

    @torch.no_grad()
    def norms(self):
        """Per adapted layer: the Frobenius norm of its B1 and B2 over all experts (0 at init; grows as they learn)."""
        return {f"jexp_b_norm_l{l}": float((self.B1[i].float().norm() ** 2 + self.B2[i].float().norm() ** 2).sqrt())
                for i, l in enumerate(self.layers)}


class JokerMLP(_JokerExpertBase):
    """Per-joker full residual MLP experts (DeepSeekMoE-style: always-on shared MLP + routed joker MLP): a token
    routed to expert e gets shared_mlp(z) + relu(z W1[e]) W2[e]; every other token gets shared_mlp(z) only.
    W2 starts at zero, so at init the model is bitwise identical to one without experts (and loads old checkpoints).

    4-D parameters W1 (nl, E, d, d_ff) and W2 (nl, E, d_ff, d) are routed to Adam (Muon takes only 2-D matrices)."""

    def __init__(self, d, n_layers, layers, n_experts, d_ff, cap):
        d_ff = 4 * d if d_ff <= 0 else d_ff
        super().__init__(n_layers, layers, n_experts, cap)
        self.d_ff = d_ff
        nl, E = len(self.layers), n_experts
        self.W1 = nn.Parameter((torch.rand(nl, E, d, d_ff) * 2 - 1) / d ** 0.5)
        self.W2 = nn.Parameter(torch.zeros(nl, E, d_ff, d))

    def apply_mlp(self, enc_layer, z, layer, route):
        y = enc_layer.linear2(F.relu(enc_layer.linear1(z)))
        row_tok, row_ok, tile_e, _, tile_ok = route
        Bn, L, d = z.shape
        dt = self._mm_dtype(z)
        xr = (z.reshape(Bn * L, d).index_select(0, row_tok).to(dt) * row_ok[:, None].to(dt)).view(
            tile_e.shape[0], self.TILE, d)
        h = F.relu(_indexed_bmm(xr, self.W1[layer].to(dt), tile_e, tile_ok))
        dy = _indexed_bmm(h, self.W2[layer].to(dt), tile_e, tile_ok).view(-1, d)
        return y.reshape(Bn * L, d).index_add(0, row_tok, dy.to(y.dtype)).view(Bn, L, d)

    @torch.no_grad()
    def norms(self):
        """Per adapted layer: the Frobenius norm of its W2 over all experts (0 at init; grows as they learn)."""
        return {f"jexp_b_norm_l{l}": float(self.W2[i].float().norm()) for i, l in enumerate(self.layers)}
