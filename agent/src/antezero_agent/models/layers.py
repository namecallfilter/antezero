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


class _AuxLossGrad(torch.autograd.Function):
    """Identity on y; in the backward, gives the auxiliary loss `aux` the gradient w (a scalar tensor), so a
    load-balance loss reaches the router without being plumbed out of the (compiled) forward as an output."""

    @staticmethod
    def forward(ctx, y, aux, w):
        ctx.save_for_backward(w)
        return y.view_as(y)

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return g, w.to(torch.float32).expand(()), None


class TokenMoE(nn.Module):
    """Token-routed mixture of experts on the MLP of some encoder layers (joker_experts=moe, DeepSeekMoE style):
    every real (non-padding) token gets shared_mlp(z) + sum over its top-k routed experts of gate_e * expert_e(z),
    expert_e(z) = relu(z W1[e]) W2[e] (hidden moe_d_ff). Padding tokens are never routed.

    Router: per layer, logits = z Wr (fp32; z = the MLP input norm2(x)); router=joker adds tok_j Wj (tok_j: the
    token's own joker's center embedding if it is a joker card, else 0) + ctx Wc (ctx: the mean center embedding of
    the held jokers, per row), both zero-initialised (so at init it is the plain router) and fed with detached
    embeddings (the router does not move the shared embedding table).
    Gates: softmax over the N logits, the top-k kept and renormalised to sum 1 (k = 1: the raw top-1 probability,
    Switch style, so the router still gets a gradient).
    Balance: bias (loss-free, DeepSeek-V3): a per-layer, per-expert buffer added to the logits for the top-k selection
    only; after each optimizer step (after_step, eager, outside the compiled forward) bias += rate * sign(mean load -
    load) over the real-token selections since the previous step. aux: the Switch loss N * sum_e f_e P_e of each
    forward (f_e: the share of the real tokens' selections, P_e: the mean router probability), given the gradient
    aux_w * rows (aux_w = moe_aux_coef / minibatch rows, set by PPO), i.e. moe_aux_coef * its row-weighted mean.
    Capacity: an expert takes at most ceil(capacity_factor * k * real tokens / N) tokens per forward (in token order);
    the rest are dropped from that expert only (they keep the shared MLP and their other experts). 0: no limit.

    W2 starts at zero, so at init the model equals the one without experts. Parameters are 3-D / 4-D (Adam)."""
    TILE = 32
    NS = 5   # stats columns after the N loads: dropped, real tokens, top-1 gate sum, aux sum, forwards

    def __init__(self, d, n_layers, layers, n_experts=16, top_k=2, d_ff=64, capacity_factor=2.0, router="plain",
                 balance="bias", bias_rate=1e-3, aux_coef=1e-2):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"moe_top_k {top_k}: 1 .. moe_experts ({n_experts})")
        self.layers, self.E, self.k, self.d_ff = list(layers), n_experts, top_k, d_ff
        self.slot = [self.layers.index(i) if i in self.layers else -1 for i in range(n_layers)]
        self.cf, self.router, self.balance = float(capacity_factor), router, balance
        self.bias_rate, self.aux_coef = float(bias_rate), float(aux_coef)
        nl, E = len(self.layers), n_experts
        self.Wr = nn.Parameter((torch.rand(nl, E, d) * 2 - 1) / d ** 0.5)
        self.W1 = nn.Parameter((torch.rand(nl, E, d, d_ff) * 2 - 1) / d ** 0.5)
        self.W2 = nn.Parameter(torch.zeros(nl, E, d_ff, d))
        if router == "joker":
            self.Wj = nn.Parameter(torch.zeros(nl, E, d))
            self.Wc = nn.Parameter(torch.zeros(nl, E, d))
        self.register_buffer("bias", torch.zeros(nl, E))
        self.register_buffer("acc", torch.zeros(nl, E + self.NS), persistent=False)   # since the last step
        self.register_buffer("log_acc", torch.zeros(nl, E + self.NS), persistent=False)   # since the last stats()
        self.register_buffer("aux_w", torch.zeros(()), persistent=False)

    def _mm_dtype(self, x):
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return x.dtype

    def gates(self, z, layer, ctx):
        """Router of layer `layer` on z (B, L, d): (probs (B*L, N) fp32, top-k experts (B*L, k), gates (B*L, k))."""
        keep, jtok, jctx = ctx
        Bn, L, d = z.shape
        with torch.autocast(z.device.type, enabled=False):
            logits = z.reshape(-1, d).float() @ self.Wr[layer].float().t()
            if self.router == "joker":
                lj = jtok.reshape(-1, d).float() @ self.Wj[layer].float().t()
                lc = jctx.float() @ self.Wc[layer].float().t()
                logits = (lj.view(Bn, L, -1) + lc[:, None] + logits.view(Bn, L, -1)).view(Bn * L, -1)
        probs = logits.softmax(-1)
        score = logits + self.bias[layer] if self.balance == "bias" else logits
        idx = score.topk(self.k, -1).indices
        top = probs.gather(1, idx)
        g = top / top.sum(-1, keepdim=True) if self.k > 1 else top
        return probs, idx, g

    def route(self, idx, keep_f, n_real):
        """Static-shape tiled routing of the selections idx (B*L, k) of the real tokens keep_f (B*L,): (row_tok,
        row_ok, row_asg (the flat selection of each row; B*L*k: none), tile_e, tile_ok, loads before capacity (N,),
        loads kept (N,))."""
        E, T, k = self.E, self.TILE, self.k
        dev = idx.device
        n_tok = idx.shape[0]
        A = n_tok * k
        R = (A + E * (T - 1) + T - 1) // T * T
        key = torch.where(keep_f[:, None], idx, E).reshape(-1)
        ks, order = torch.sort(key, stable=True)
        cnt_all = torch.zeros(E + 1, dtype=torch.long, device=dev).scatter_add_(0, ks, torch.ones_like(ks))[:E]
        kc = ks.clamp(max=E - 1)
        start = cnt_all.cumsum(0) - cnt_all
        pos = torch.arange(A, device=dev) - start[kc]
        if self.cf > 0:
            cap = torch.ceil(n_real.float() * (self.cf * k / E)).long()
            cnt = cnt_all.clamp(max=cap)
        else:
            cnt = cnt_all
        ok = (ks < E) & (pos < cnt[kc])
        pc = (cnt + T - 1) // T * T
        pend = pc.cumsum(0)
        dest = torch.where(ok, pend[kc] - pc[kc] + pos, R)
        row_asg = torch.full((R + 1,), A, dtype=torch.long, device=dev).scatter_(0, dest, order)[:R]
        row_ok = row_asg < A
        # unused rows point at spread-out tokens (no atomicAdd contention on token 0); their outputs are zeroed
        row_tok = torch.where(row_ok, row_asg // k, torch.arange(R, device=dev) % n_tok)
        tile_e = torch.searchsorted(pend, torch.arange(0, R, T, device=dev), right=True).clamp(max=E - 1)
        tile_ok = row_ok.view(-1, T).any(1)
        return row_tok, row_ok, row_asg, tile_e, tile_ok, cnt_all, cnt

    def apply_mlp(self, enc_layer, z, layer, ctx):
        y = enc_layer.linear2(F.relu(enc_layer.linear1(z)))
        keep = ctx[0]
        Bn, L, d = z.shape
        keep_f = keep.reshape(-1)
        n_real = keep_f.sum()
        probs, idx, g = self.gates(z, layer, ctx)
        row_tok, row_ok, row_asg, tile_e, tile_ok, cnt_all, cnt = self.route(idx, keep_f, n_real)
        dt = self._mm_dtype(z)
        g_ext = torch.cat([g.reshape(-1), g.new_zeros(1)])
        row_g = g_ext.index_select(0, row_asg)
        xr = (z.reshape(Bn * L, d).index_select(0, row_tok).to(dt) * row_ok[:, None].to(dt)).view(
            tile_e.shape[0], self.TILE, d)
        h = F.relu(_indexed_bmm(xr, self.W1[layer].to(dt), tile_e, tile_ok))
        dy = _indexed_bmm(h, self.W2[layer].to(dt), tile_e, tile_ok).view(-1, d) * row_g[:, None].to(dt)
        out = y.reshape(Bn * L, d).index_add(0, row_tok, dy.to(y.dtype)).view(Bn, L, d)
        if self.training:
            kf = keep_f.float()
            nr = n_real.float().clamp(min=1)
            aux = torch.zeros((), device=z.device)
            if self.balance == "aux":
                f = cnt_all.float() / (nr * self.k)
                P = (probs * kf[:, None]).sum(0) / nr
                aux = self.E * (f * P).sum()
                out = _AuxLossGrad.apply(out, aux * Bn, self.aux_w)
            with torch.no_grad():
                st = torch.stack([(cnt_all - cnt).sum().float(), n_real.float(), (g.max(-1).values * kf).sum(),
                                  aux.detach(), torch.ones((), device=z.device)])
                self.acc[layer].add_(torch.cat([cnt_all.float(), st]))
        return out

    @torch.no_grad()
    def after_step(self):
        """After an optimizer step (eager, no CPU-GPU sync): the bias balancer's update from the loads since the
        previous step, and those loads into the logging accumulator."""
        load = self.acc[:, :self.E]
        if self.balance == "bias" and self.bias_rate > 0:
            self.bias.add_(self.bias_rate * torch.sign(load.mean(1, keepdim=True) - load))
        self.log_acc.add_(self.acc)
        self.acc.zero_()

    @torch.no_grad()
    def norms(self):
        """Per MoE layer, over the training forwards since the last call: the expert load distribution (entropy in
        nats, max and min share), the share of selections dropped by the capacity, the mean top-1 gate, the bias
        norm, the norm of W2 (and the aux loss with balance=aux); the full load vectors of the first and last MoE
        layers when N <= 16. Resets the accumulator."""
        a = self.log_acc.double().cpu()
        self.log_acc.zero_()
        E, m = self.E, {}
        bn = self.bias.float().norm(dim=1).cpu()
        w2 = self.W2.float().flatten(1).norm(dim=1).cpu()
        for i, l in enumerate(self.layers):
            load, (drop, n, g1, aux, nf) = a[i, :E], a[i, E:].tolist()
            tot = float(load.sum())
            p = load / tot if tot > 0 else torch.full((E,), float("nan"), dtype=torch.float64)
            m[f"moe_load_ent_l{l}"] = float(-(p * p.clamp(min=1e-12).log()).sum()) if tot > 0 else float("nan")
            m[f"moe_load_max_l{l}"], m[f"moe_load_min_l{l}"] = float(p.max()), float(p.min())
            m[f"moe_drop_l{l}"] = drop / tot if tot > 0 else float("nan")
            m[f"moe_gate1_l{l}"] = g1 / n if n > 0 else float("nan")
            m[f"moe_bias_norm_l{l}"] = float(bn[i])
            m[f"jexp_b_norm_l{l}"] = float(w2[i])
            if self.balance == "aux":
                m[f"moe_aux_l{l}"] = aux / nf if nf > 0 else float("nan")
            if E <= 16 and i in (0, len(self.layers) - 1):
                m.update({f"moe_load_l{l}_e{e}": float(p[e]) for e in range(E)})
        return m
