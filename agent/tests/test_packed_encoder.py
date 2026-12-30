"""The padding-free encoder (FastEncoder.packed on _packed_attn, speed.pack_index) against the padded one. CUDA only."""
import pytest
import torch
import torch.nn.functional as F

from antezero_agent import speed as SP
from antezero_agent.models import layers as LY

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and LY.HAS_TRITON), reason="needs CUDA and Triton")
LENS = [1, 5, 31, 32, 33, 40, 63, 64]


@pytest.fixture
def no_tf32():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = old


def _index(lens, nq, L):
    return SP.pack_index(torch.tensor(lens, device="cuda"), sum(lens), torch.tensor(nq, device="cuda"), sum(nq), L)


@pytest.mark.parametrize("sub", [False, True])
def test_packed_attn_matches_sdpa(sub, no_tf32):
    torch.manual_seed(0)
    h, dh = 3, 32
    d = h * dh
    nq = [max(1, n // 2) for n in LENS] if sub else LENS
    _, off, qoff, qidx = _index(LENS, nq, max(LENS))
    qkv = torch.randn(sum(LENS), 3 * d, device="cuda", requires_grad=True)
    g = torch.randn(sum(nq), d, device="cuda")
    o = LY._packed_attn(qkv, off, h, *((qoff, qidx) if sub else ()))
    o.backward(g)
    got, qkv.grad = qkv.grad, None
    outs, s = [], 0
    for n, m in zip(LENS, nq):
        q, k, v = qkv[s:s + n].view(1, n, 3, h, dh).permute(2, 0, 3, 1, 4)
        outs.append(F.scaled_dot_product_attention(q[:, :, :m], k, v).transpose(1, 2).reshape(m, d))
        s += n
    ref = torch.cat(outs)
    ref.backward(g)
    assert torch.allclose(o, ref, atol=2e-5) and torch.allclose(got, qkv.grad, atol=2e-5)


def test_packed_attn_bf16_long_rows():
    """Rows past 64 tokens (bf16 only) against the fp32 maths."""
    torch.manual_seed(0)
    lens = [3, 64, 65, 100, 128]
    _, off, _, _ = _index(lens, lens, 128)
    qkv = torch.randn(sum(lens), 3 * 64, device="cuda").bfloat16().requires_grad_(True)
    g = torch.randn(sum(lens), 64, device="cuda").bfloat16()
    o = LY._packed_attn(qkv, off, 2)
    o.backward(g)
    q32 = qkv.detach().float().requires_grad_(True)
    outs = []
    for part in q32.split(lens):
        q, k, v = part.view(1, -1, 3, 2, 32).permute(2, 0, 3, 1, 4)
        outs.append(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, 64))
    ref = torch.cat(outs)
    ref.backward(g.float())
    for a, b in ((o, ref), (qkv.grad, q32.grad)):
        assert (a.float() - b).norm() <= 1e-2 * b.norm()


def test_packed_encoder_matches_padded(no_tf32):
    torch.manual_seed(1)
    d, L = 64, max(LENS)
    enc = LY.FastEncoder(LY.FastEncoderLayer(d, 2), 3).cuda()
    nq = [max(1, n - 13) for n in LENS]
    flat, off, qoff, qidx = _index(LENS, nq, L)
    B = len(LENS)
    ar = torch.arange(L, device="cuda")[None]
    keep = ar < torch.tensor(LENS, device="cuda")[:, None]
    read = ar < torch.tensor(nq, device="cuda")[:, None]
    x = torch.randn(B, L, d, device="cuda", requires_grad=True)
    g = torch.randn(sum(nq), d, device="cuda")

    def run(y):
        enc.zero_grad()
        x.grad = None
        y.backward(g)
        return [y.detach(), x.grad.clone()] + [p.grad.clone() for p in enc.parameters()]
    ref = run(enc(x, ~keep)[read])
    got = run(enc.packed(x.reshape(-1, d).index_select(0, flat), off, qoff, qidx))
    assert torch.equal(flat, keep.flatten().nonzero()[:, 0]) and torch.equal(flat[qidx], read.flatten().nonzero()[:, 0])
    for a, b in zip(got, ref):
        assert (a - b).norm() <= 2e-5 * b.norm() + 1e-6
