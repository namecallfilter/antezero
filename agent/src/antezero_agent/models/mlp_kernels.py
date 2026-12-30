"""Fused Triton kernels for the encoder's MLPs, layer norms and residual adds (FastEncoder.packed), with hand-written
backwards. The same maths as the separate ops; the gain is in passes over GPU memory: a residual add reads each token
once together with the layer norm after it, and relu (and its mask, in the backward) is applied inside the matmul before
the 4d-wide states are written."""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

ROWS = 16   # tokens per tile of the add + norm kernels
MM_ROWS = 128   # of the matmul kernels

if HAS_TRITON:
    @triton.jit
    def _add_norm_fwd_kernel(x_ptr, a_ptr, c_ptr, w_ptr, b_ptr, y_ptr, n_ptr, T, eps, D: tl.constexpr, BD: tl.constexpr,
                             BT: tl.constexpr):
        i = tl.program_id(0) * BT + tl.arange(0, BT)
        c = tl.arange(0, BD)
        cm = c < D
        m = (i < T)[:, None] & cm[None, :]
        p = i.to(tl.int64)[:, None] * D + c[None, :]
        y = (tl.load(x_ptr + p, mask=m, other=0.0) + tl.load(a_ptr + p, mask=m, other=0.0).to(tl.float32)
             + tl.load(c_ptr + c, mask=cm, other=0.0)[None, :])
        xc = tl.where(m, y - (tl.sum(y, 1) / D)[:, None], 0.0)
        s = tl.rsqrt(tl.sum(xc * xc, 1) / D + eps)
        w = tl.load(w_ptr + c, mask=cm, other=0.0)
        b = tl.load(b_ptr + c, mask=cm, other=0.0)
        tl.store(y_ptr + p, y, mask=m)
        tl.store(n_ptr + p, (xc * s[:, None] * w[None, :] + b[None, :]).to(n_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _add_norm_bwd_kernel(y_ptr, w_ptr, dy_ptr, dn_ptr, dx_ptr, da_ptr, dc_ptr, dw_ptr, db_ptr, T, eps,
                             D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
        g = tl.program_id(0)
        i = g * BT + tl.arange(0, BT)
        c = tl.arange(0, BD)
        cm = c < D
        m = (i < T)[:, None] & cm[None, :]
        p = i.to(tl.int64)[:, None] * D + c[None, :]
        y = tl.load(y_ptr + p, mask=m, other=0.0)
        dn = tl.load(dn_ptr + p, mask=m, other=0.0).to(tl.float32)
        xc = tl.where(m, y - (tl.sum(y, 1) / D)[:, None], 0.0)
        s = tl.rsqrt(tl.sum(xc * xc, 1) / D + eps)[:, None]
        xh = xc * s
        tl.store(dw_ptr + g * D + c, tl.sum(dn * xh, 0), mask=cm)
        tl.store(db_ptr + g * D + c, tl.sum(dn, 0), mask=cm)
        u = dn * tl.load(w_ptr + c, mask=cm, other=0.0)[None, :]
        u = u - (tl.sum(u, 1) / D)[:, None] - xh * (tl.sum(u * xh, 1) / D)[:, None]
        dx = tl.load(dy_ptr + p, mask=m, other=0.0) + u * s
        tl.store(dc_ptr + g * D + c, tl.sum(tl.where(m, dx, 0.0), 0), mask=cm)
        tl.store(dx_ptr + p, dx, mask=m)
        tl.store(da_ptr + p, dx.to(da_ptr.dtype.element_ty), mask=m)

    def _tiles(T):
        return ((T + ROWS - 1) // ROWS,)

    @torch.library.custom_op("antezero::add_norm", mutates_args=())
    def _add_norm_op(x: torch.Tensor, a: torch.Tensor, c: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float,
                     ) -> tuple[torch.Tensor, torch.Tensor]:
        T, D = x.shape
        y, n = torch.empty_like(x), torch.empty_like(a)
        if T > 0:
            _add_norm_fwd_kernel[_tiles(T)](x, a, c, w, b, y, n, T, eps, D=D, BD=triton.next_power_of_2(D), BT=ROWS)
        return y, n

    @_add_norm_op.register_fake
    def _(x, a, c, w, b, eps):
        return torch.empty_like(x), torch.empty_like(a)

    @torch.library.custom_op("antezero::add_norm_bwd", mutates_args=())
    def _add_norm_bwd(y: torch.Tensor, w: torch.Tensor, dy: torch.Tensor, dn: torch.Tensor, eps: float,
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(dx, da, (3, D): the gradients of c and of the norm's weight and bias)."""
        T, D = y.shape
        dx, da = torch.empty_like(y), torch.empty_like(dn)
        g = torch.empty((3, *_tiles(T), D), device=y.device, dtype=torch.float32)
        if T > 0:
            _add_norm_bwd_kernel[_tiles(T)](y, w, dy.contiguous(), dn.contiguous(), dx, da, g[0], g[1], g[2], T, eps,
                                            D=D, BD=triton.next_power_of_2(D), BT=ROWS)
        return dx, da, g.sum(1)

    @_add_norm_bwd.register_fake
    def _(y, w, dy, dn, eps):
        return torch.empty_like(y), torch.empty_like(dn), torch.empty((3, w.shape[0]), device=w.device, dtype=torch.float32)

    def _add_norm_setup(ctx, inputs, output):
        ctx.save_for_backward(output[0], inputs[3])
        ctx.eps = inputs[5]

    def _add_norm_backward(ctx, dy, dn):
        y, w = ctx.saved_tensors
        dx, da, g = _add_norm_bwd(y, w, dy, dn, ctx.eps)
        return dx, da, g[0], g[1], g[2], None

    _add_norm_op.register_autograd(_add_norm_backward, setup_context=_add_norm_setup)

    @triton.jit
    def _relu_mm_kernel(a_ptr, w_ptr, b_ptr, o_ptr, k_ptr, s_ptr, M, wn, wk, BWD: tl.constexpr, N: tl.constexpr,
                        K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """One tile of a (M, K) @ w (K, N; strides wk, wn). Forward: o = relu(a w + b), and k the bits of o > 0, 8
        columns to a byte. BWD: o = a w where k's bit is set, else 0, and s (tiles of rows, N) its column sums."""
        g = tl.program_id(0)
        i = g * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BN + tl.arange(0, BN)
        im = i < M
        ii = i.to(tl.int64)[:, None]
        c = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            a = tl.load(a_ptr + ii * K + (k0 + c)[None, :], mask=im[:, None], other=0.0)
            acc = tl.dot(a, tl.load(w_ptr + (k0 + c)[:, None] * wk + j[None, :] * wn), acc)
        kp = k_ptr + ii * (N // 8) + (tl.program_id(1) * (BN // 8) + tl.arange(0, BN // 8))[None, :]
        bit = tl.arange(0, 8)[None, None, :]
        if BWD:
            on = (tl.reshape(tl.load(kp, mask=im[:, None], other=0).to(tl.int32), (BM, BN // 8, 1)) >> bit) & 1
            o = tl.where(tl.reshape(on, (BM, BN)) > 0, acc, 0.0).to(o_ptr.dtype.element_ty)
            tl.store(s_ptr + g * N + j, tl.sum(o.to(tl.float32), 0))
        else:
            o = tl.maximum(acc + tl.load(b_ptr + j)[None, :], 0.0).to(o_ptr.dtype.element_ty)
            by = tl.reshape((o > 0).to(tl.int32), (BM, BN // 8, 8)) << bit
            tl.store(kp, tl.sum(by, 2).to(tl.uint8), mask=im[:, None])
        tl.store(o_ptr + ii * N + j[None, :], o, mask=im[:, None])

    def _pow2(n, cap):
        """The largest power of two that divides n, at most cap."""
        return min(n & -n, cap)

    def _relu_mm(bwd, a, w, wn, wk, N, b, o, k, s):
        M, K = a.shape
        BN = _pow2(N, 256)
        if M > 0:
            _relu_mm_kernel[(-(-M // MM_ROWS), N // BN)](a, w, b, o, k, s, M, wn, wk, BWD=bwd, N=N, K=K, BM=MM_ROWS,
                                                         BN=BN, BK=_pow2(K, 64), num_stages=3, num_warps=8)

    @torch.library.custom_op("antezero::relu_mlp", mutates_args=())
    def _relu_mlp_op(n: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(m, r = relu(w1 n + b1), the bits of r > 0)."""
        N = w1.shape[0]
        r = torch.empty((n.shape[0], N), device=n.device, dtype=n.dtype)
        k = torch.empty((n.shape[0], N // 8), device=n.device, dtype=torch.uint8)
        _relu_mm(False, n, w1.to(n.dtype), w1.shape[1], 1, N, b1, r, k, b1)
        return F.linear(r, w2.to(n.dtype)), r, k

    @_relu_mlp_op.register_fake
    def _(n, w1, b1, w2):
        T, N = n.shape[0], w1.shape[0]
        return (torch.empty((T, w2.shape[0]), device=n.device, dtype=n.dtype),
                torch.empty((T, N), device=n.device, dtype=n.dtype),
                torch.empty((T, N // 8), device=n.device, dtype=torch.uint8))

    @torch.library.custom_op("antezero::relu_mlp_bwd", mutates_args=())
    def _relu_mlp_bwd(n: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, r: torch.Tensor, k: torch.Tensor,
                      dm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(dn, dw1, db1, dw2)."""
        N = w1.shape[0]
        g = torch.empty_like(r)
        s = torch.empty((-(-n.shape[0] // MM_ROWS), N), device=n.device, dtype=torch.float32)
        _relu_mm(True, dm, w2.to(n.dtype), 1, N, N, w2, g, k, s)
        return g @ w1.to(n.dtype), (g.t() @ n).to(w1.dtype), s.sum(0), (dm.t() @ r).to(w2.dtype)

    @_relu_mlp_bwd.register_fake
    def _(n, w1, w2, r, k, dm):
        return (torch.empty_like(n), torch.empty_like(w1),
                torch.empty((w1.shape[0],), device=n.device, dtype=torch.float32), torch.empty_like(w2))

    def _relu_mlp_setup(ctx, inputs, output):
        n, w1, _, w2 = inputs
        ctx.save_for_backward(n, w1, w2, output[1], output[2])

    def _relu_mlp_backward(ctx, dm, _dr, _dk):
        return _relu_mlp_bwd(*ctx.saved_tensors, dm.contiguous())

    _relu_mlp_op.register_autograd(_relu_mlp_backward, setup_context=_relu_mlp_setup)


def add_norm(x, a, c, norm):
    """(y, n): y = x + a + c in x's dtype, fp32 (x, a (T, D); c (D,), the bias of the linear that made a), and n =
    norm(y) in a's dtype, norm an nn.LayerNorm. All in fp32, as autocast runs the norm, and cast once."""
    return _add_norm_op(x, a, c, norm.weight, norm.bias, norm.eps)


def relu_mlp(n, lin1, lin2):
    """lin2(relu(lin1(n))) without lin2's bias, for tokens n (T, d), in n's dtype (as autocast casts the weights)."""
    if n.dtype.itemsize == 2 and n.shape[1] % 16 == 0:
        return _relu_mlp_op(n, lin1.weight, lin1.bias, lin2.weight)[0]
    return F.linear(F.relu(lin1(n)), lin2.weight)   # (fp32 tiles would not fit the GPU's shared memory)
