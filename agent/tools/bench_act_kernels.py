"""Synthetic microbenchmark of act()'s encoder pieces: 1,024 rows of 28-54 tokens, d 384, 12 heads, bf16, no gradients."""
import sys
import time

import torch
import torch.nn.functional as F

from antezero_agent.models import act_kernels as K
from antezero_agent.models.layers import FastEncoder, FastEncoderLayer, _packed_attn

torch.manual_seed(0)
dev = torch.device("cuda")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
n = (38.5 + 4 * torch.randn(B)).round().long().clamp(28, 54)
off = torch.cat([torch.zeros(1, dtype=torch.long), n.cumsum(0)]).int().to(dev)
T = int(n.sum())
enc = FastEncoder(FastEncoderLayer(384, 12), 8).to(dev)
ly = enc.layers[0]
A = K.ActWeights()
A.refresh(enc)
wq, bq, *rest = A.w[:K.ActWeights.N]
x = torch.randn(T, 384, device=dev)
z = torch.randn(T, 384, device=dev).bfloat16()
xn = x.bfloat16()
at = ly.self_attn


def t(name, f, it=30):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        a = time.perf_counter()
        for _ in range(it):
            f()
        torch.cuda.synchronize()
    ms = (time.perf_counter() - a) * 1e3 / it
    print(f"{name:52s} {ms:8.4f} ms", flush=True)
    return ms


def lib(x, z):
    u = x + at.out_proj(z)
    return u + ly.linear2(F.relu(ly.linear1(ly.norm2(u))))


print("tokens", T, "| flops: qkv %.1fG out %.1fG mlp %.1fG" % tuple(2e-9 * T * 384 * k for k in (1152, 384, 3072)))
qkv = F.linear(xn, wq, bq)
h = F.linear(xn, ly.linear1.weight.bfloat16(), ly.linear1.bias.bfloat16())
t("norm (fp32)", lambda: ly.norm1(x))
t("qkv matmul", lambda: F.linear(xn, wq, bq))
t("packed attention", lambda: _packed_attn(qkv, off, 12))
t("out_proj matmul", lambda: at.out_proj(z))
t("linear1 matmul", lambda: ly.linear1(xn))
t("relu", lambda: F.relu(h))
t("linear2 matmul", lambda: ly.linear2(h))
clib = torch.compile(lib, dynamic=True)
t("out_proj .. MLP, library, compiled", lambda: clib(x, z))
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    ref = lib(x, z)
with torch.no_grad():
    exact = x + F.linear(z.float(), at.out_proj.weight, at.out_proj.bias)
    exact = exact + ly.linear2(F.relu(ly.linear1(ly.norm2(exact))))
print("relative error against float32: library %.2e" % float((ref - exact).norm() / exact.norm()))
ncfg = [(32, 64, 4, 1), (32, 64, 4, 2), (32, 64, 4, 3), (32, 32, 4, 1), (32, 32, 4, 2), (32, 128, 8, 2), (64, 128, 8, 2),
        (64, 128, 8, 3), (64, 256, 8, 1), (32, 256, 8, 1), (64, 64, 8, 2), (32, 32, 2, 1), (64, 64, 16, 1), (64, 128, 16, 1)]
for bt, bm, wp, st in ncfg:
    for norm in (0, 1):
        nx = rest[-2:] if norm else [rest[-1][:0]] * 2
        try:
            f = lambda: K.mlp_block(x, z, rest[:-2], *nx, bt, bm, wp, st)   # noqa: B023, E731
            with torch.no_grad():
                y, xn2 = f()
            e = float((y - exact).norm() / exact.norm())
            if norm:
                e = max(e, float((xn2 - enc.layers[1].norm1(exact)).norm() / xn2.float().norm()))
            t(f"fused bt={bt} bm={bm} warps={wp} stages={st} norm={norm} (err {e:.1e})", f)
        except Exception as ex:   # noqa: BLE001
            print(f"fused bt={bt} bm={bm} warps={wp} stages={st}: {type(ex).__name__} {str(ex)[:150]}", flush=True)
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    r = torch.arange(B, device=dev).repeat_interleave(n.to(dev))
    q = (n.to(dev) // 3).clamp(min=4)
    qoff = torch.cat([q.new_zeros(1), q.cumsum(0)]).int()
    pos = torch.arange(T, device=dev) - off[r]
    qidx = torch.nonzero(pos < q[r]).squeeze(1)
    enc.prepare_act()
    old, new = torch.compile(enc.packed, dynamic=True), torch.compile(enc.packed_act, dynamic=True)
    a_, b_ = old(x, off, qoff, qidx), new(x, off, qoff, qidx)
with torch.no_grad():
    c_ = enc.packed(x, off, qoff, qidx)
print("whole encoder, relative error against float32: packed %.2e, packed_act %.2e" % tuple(
    float((v - c_).norm() / c_.norm()) for v in (a_, b_)))
t("whole encoder, packed", lambda: old(x, off, qoff, qidx))
t("whole encoder, packed_act", lambda: new(x, off, qoff, qidx))
