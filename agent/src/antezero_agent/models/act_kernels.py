"""Forward-only fused Triton kernels for the encoder in act() (no gradients, fixed weights for a whole rollout)."""
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _mlp3_kernel(
        x_ptr, z_ptr, wo_ptr, bo_ptr, g_ptr, s_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, gn_ptr, sn_ptr, y_ptr, n_ptr, T, eps,
        M: tl.constexpr, PROJ: tl.constexpr, NORM: tl.constexpr, BT: tl.constexpr, BM: tl.constexpr,
    ):
        """For BT tokens of width D = 384 (three 128-wide blocks): u = x (+ z Wo + bo with PROJ), then
        y = u + relu(norm(u) W1 + b1) W2 + b2, and with NORM also the next layer's norm1(y), in bf16. Weights are (in, out), bf16. The hidden states never leave the chip."""
        D: tl.constexpr = 384
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        tm = (t < T)[:, None]
        r = (t.to(tl.int64) * D)[:, None]
        c = tl.arange(0, 128)
        c0, c1, c2 = c[None, :], c[None, :] + 128, c[None, :] + 256
        u0 = tl.load(x_ptr + r + c0, mask=tm, other=0.0)
        u1 = tl.load(x_ptr + r + c1, mask=tm, other=0.0)
        u2 = tl.load(x_ptr + r + c2, mask=tm, other=0.0)
        if PROJ:
            for k in tl.static_range(0, D, 128):
                z = tl.load(z_ptr + r + k + c0, mask=tm, other=0.0)
                wp = wo_ptr + (k + c)[:, None] * D
                u0 = tl.dot(z, tl.load(wp + c0), u0)
                u1 = tl.dot(z, tl.load(wp + c1), u1)
                u2 = tl.dot(z, tl.load(wp + c2), u2)
            u0 += tl.load(bo_ptr + c0)
            u1 += tl.load(bo_ptr + c1)
            u2 += tl.load(bo_ptr + c2)
        mean = (tl.sum(u0, 1) + tl.sum(u1, 1) + tl.sum(u2, 1)) / D
        v0, v1, v2 = u0 - mean[:, None], u1 - mean[:, None], u2 - mean[:, None]
        rs = (1.0 / tl.sqrt((tl.sum(v0 * v0, 1) + tl.sum(v1 * v1, 1) + tl.sum(v2 * v2, 1)) / D + eps))[:, None]
        n0 = (v0 * rs * tl.load(g_ptr + c0) + tl.load(s_ptr + c0)).to(w1_ptr.dtype.element_ty)
        n1 = (v1 * rs * tl.load(g_ptr + c1) + tl.load(s_ptr + c1)).to(w1_ptr.dtype.element_ty)
        n2 = (v2 * rs * tl.load(g_ptr + c2) + tl.load(s_ptr + c2)).to(w1_ptr.dtype.element_ty)
        mm = tl.arange(0, BM)
        for m in range(0, M, BM):
            w1 = w1_ptr + c[:, None] * M + m + mm[None, :]
            h = tl.dot(n0, tl.load(w1))
            h = tl.dot(n1, tl.load(w1 + 128 * M), h)
            h = tl.dot(n2, tl.load(w1 + 256 * M), h)
            h = tl.maximum(h + tl.load(b1_ptr + m + mm)[None, :], 0.0).to(w2_ptr.dtype.element_ty)
            w2 = w2_ptr + (m + mm)[:, None] * D
            u0 = tl.dot(h, tl.load(w2 + c0), u0)
            u1 = tl.dot(h, tl.load(w2 + c1), u1)
            u2 = tl.dot(h, tl.load(w2 + c2), u2)
        u0 += tl.load(b2_ptr + c0)
        u1 += tl.load(b2_ptr + c1)
        u2 += tl.load(b2_ptr + c2)
        tl.store(y_ptr + r + c0, u0, mask=tm)
        tl.store(y_ptr + r + c1, u1, mask=tm)
        tl.store(y_ptr + r + c2, u2, mask=tm)
        if NORM:
            mean = (tl.sum(u0, 1) + tl.sum(u1, 1) + tl.sum(u2, 1)) / D
            u0, u1, u2 = u0 - mean[:, None], u1 - mean[:, None], u2 - mean[:, None]
            rs = (1.0 / tl.sqrt((tl.sum(u0 * u0, 1) + tl.sum(u1 * u1, 1) + tl.sum(u2 * u2, 1)) / D + eps))[:, None]
            tl.store(n_ptr + r + c0, (u0 * rs * tl.load(gn_ptr + c0) + tl.load(sn_ptr + c0)).to(n_ptr.dtype.element_ty), mask=tm)
            tl.store(n_ptr + r + c1, (u1 * rs * tl.load(gn_ptr + c1) + tl.load(sn_ptr + c1)).to(n_ptr.dtype.element_ty), mask=tm)
            tl.store(n_ptr + r + c2, (u2 * rs * tl.load(gn_ptr + c2) + tl.load(sn_ptr + c2)).to(n_ptr.dtype.element_ty), mask=tm)

    @torch.library.custom_op("antezero::act_mlp", mutates_args=())
    def _act_mlp(x: torch.Tensor, z: torch.Tensor, wo: torch.Tensor, bo: torch.Tensor, g: torch.Tensor,
                 s: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
                 gn: torch.Tensor, sn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return mlp_block(x, z, (wo, bo, g, s, w1, b1, w2, b2), gn, sn)

    @_act_mlp.register_fake
    def _(x, z, wo, bo, g, s, w1, b1, w2, b2, gn, sn):
        return torch.empty_like(x), torch.empty_like(z if gn.shape[0] else z[:0])


def mlp_block(x, z, w, gn, sn, bt=32, bm=64, warps=4, stages=1):
    """x (T, 384) fp32 the residual stream, z (T, 384) bf16 the attention output before its projection, w: (wo, bo, g2,
    s2, w1, b1, w2, b2), gn / sn: the next layer's norm1 (empty: none). Returns (the layer's output (T, 384) fp32, its
    norm1 for the next layer (T, 384) bf16, empty without gn)."""
    T, M, norm = x.shape[0], w[4].shape[1], gn.shape[0] > 0
    y, n = torch.empty_like(x), torch.empty_like(z if norm else z[:0])
    if T > 0:
        _mlp3_kernel[(-(-T // bt),)](x, z, *w, gn, sn, y, n, T, 1e-5, M=M, PROJ=True, NORM=norm, BT=bt, BM=bm,
                                     num_warps=warps, num_stages=stages)
    return y, n


class ActWeights:
    """The encoder's weights as act()'s kernels read them, copied in place when they may have changed (so a compiled
    graph keeps the same tensors): matrices bf16 (qkv (out, in), the others (in, out)), biases and norms fp32."""

    def __init__(self):
        self.key, self.w = None, None

    @staticmethod
    def supports(enc):
        a = enc.layers[0].self_attn
        return HAS_TRITON and a.in_proj_weight.is_cuda and a.in_proj_weight.shape[1] == 384 and not enc.val_res

    @torch.no_grad()
    def refresh(self, enc):
        """Copies the weights if any changed since the last copy (their autograd version counters / storage)."""
        ps = list(enc.parameters())
        key = [(p._version, p.data_ptr()) for p in ps]
        if key == self.key:
            return
        new = [t for i in range(len(enc.layers)) for t in self._layer(enc, i)]
        if self.w is None:
            self.w = [t.clone(memory_format=torch.contiguous_format) for t in new]
        else:
            torch._foreach_copy_(self.w, new)
        self.key = key

    N = 12   # tensors per layer

    @staticmethod
    def _layer(enc, i):
        ly, b, f = enc.layers[i], torch.bfloat16, torch.float32
        a = ly.self_attn
        nx = enc.layers[i + 1].norm1 if i + 1 < len(enc.layers) else None
        none = ly.norm1.weight.new_empty(0)
        return [a.in_proj_weight.to(b), a.in_proj_bias.to(b), a.out_proj.weight.t().to(b), a.out_proj.bias.to(f),
                ly.norm2.weight.to(f), ly.norm2.bias.to(f), ly.linear1.weight.t().to(b), ly.linear1.bias.to(f),
                ly.linear2.weight.t().to(b), ly.linear2.bias.to(f),
                none if nx is None else nx.weight.to(f), none if nx is None else nx.bias.to(f)]
