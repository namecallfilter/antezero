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


def test_policy_packed_matches_padded(no_tf32):
    """The policy on real observations: action logits of card-less and legal actions, values and gradients, with the
    row sizes looked up by the forward or given."""
    from antezero_agent import models
    from antezero_agent.config import parse
    from deck_rank_fixtures import GROUPS, SMALL
    from test_rule_tokens import _perturb, _single_obs

    x = torch.cat([_single_obs(deck=d, stake=8, seed=7 + i, rule_obs=True, boss_obs=True)[0]
                   for i, d in enumerate(["b_blue", "b_green", "b_ghost", "b_plasma", "b_red"])]).cuda()
    m = _perturb(models._make(models.model_config(parse(SMALL + ["deck_mode=self_13", "rule_mode=self",
                                                                "boss_mode=seen_tok"])), GROUPS)).cuda().train()
    m.len_buckets, m.len_round = 4, 8
    assert m.packs(x.device)
    keep = m.part(x, "hand")[..., 0] > 0                                     # (hand cards that are there)
    cards = x[:, m.card_off:m.card_off + m.card_rows * m.cf:m.cf] > 0
    slot = torch.cat([torch.ones(len(x), 4, dtype=torch.bool, device="cuda"), cards], 1)
    ok = (m.verb < 0)[None] | slot[:, m.atok]                                # (actions on a card that is there)

    def run(pack, sizes=None):
        m.pack_encoder = pack
        m.zero_grad()
        out = m(x, extra=True, sizes=sizes)
        got = [out[0][ok], out[1], out[2][:, :keep.shape[1]][keep], out[6]]
        sum((g.float() ** 2).sum() for g in got).backward()
        return [g.detach() for g in got] + [p.grad.clone() for p in m.parameters() if p.grad is not None]
    ref = run(False)
    for got in (run(True), run(True, m.row_sizes(x).cpu())):
        assert len(got) == len(ref)
        for a, b in zip(got, ref):
            assert (a - b).norm() <= 1e-4 * b.norm() + 1e-5
