"""Building blocks of the policy (models/policy.py): a pre-norm Transformer encoder with the parameter names, init and
maths of nn.TransformerEncoder, on scaled_dot_product_attention (faster), plus small helpers (a zero-initialised
bias-free linear, zero-padding a linear's inputs, symlog)."""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from . import act_kernels as AK
from .mlp_kernels import add_norm, relu_mlp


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

    def forward(self, x, pad, attn_mask=None, v0=None, return_v=False):
        """attn_mask: an optional (B, 1, L, L) boolean mask (True = may attend) used instead of the padding mask."""
        Bn, L, d = x.shape
        fp8 = self.__dict__.get("in_proj_fp8")   # (fp8=1: a Float8Linear sharing in_proj_weight / in_proj_bias)
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias) if fp8 is None else fp8(x)
        q, k, v = qkv.view(Bn, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        v_raw = v
        if v0 is not None and hasattr(self, "v_res_logit"):
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :] if attn_mask is None else attn_mask)
        out = self.out_proj(o.transpose(1, 2).reshape(Bn, L, d))
        return (out, v_raw) if return_v else out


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

    def forward(self, x, pad, lora=None, attn_mask=None, v0=None, return_v=False):
        if return_v:
            a, v_raw = self.self_attn(self.norm1(x), pad, attn_mask, v0=v0, return_v=True)
        else:
            a = self.self_attn(self.norm1(x), pad) if (attn_mask is None and v0 is None) \
                else self.self_attn(self.norm1(x), pad, attn_mask, v0=v0)
        x = x + a
        if lora is None:
            x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))
        else:
            adapter, layer, route = lora   # (JokerLoRA / JokerMLP, its layer index, adapter.route(...))
            x = x + adapter.apply_mlp(self, self.norm2(x), layer, route)
        return (x, v_raw) if return_v else x


class FastEncoder(nn.Module):
    """nn.TransformerEncoder of FastEncoderLayers: copies of one layer (as nn.TransformerEncoder deep-copies its
    layer), the same state-dict keys (layers.i.*), forward(src, src_key_padding_mask) with True = padding."""

    def __init__(self, layer, n, val_res=False):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])
        self.val_res = bool(val_res)
        if self.val_res:
            for lyr in self.layers[1:]:
                lyr.self_attn.v_res_logit = nn.Parameter(torch.full((1, lyr.self_attn.h, 1, 1), -2.0))

    def forward(self, x, src_key_padding_mask, lora=None, route=None, attn_mask=None):
        """lora (a JokerLoRA or JokerMLP) and route (its route(...)): joker-routed experts on lora.layers. attn_mask:
        an optional (B, 1, L, L) boolean attention mask (True = may attend) in place of the padding mask."""
        v0 = None
        for i, layer in enumerate(self.layers):
            j = -1 if lora is None else lora.slot[i]
            lr = None if j < 0 else (lora, j, route)
            if self.val_res:
                if i == 0:
                    x, v0 = layer(x, src_key_padding_mask, lr, attn_mask, return_v=True)
                else:
                    x = layer(x, src_key_padding_mask, lr, attn_mask, v0=v0)
            else:
                x = layer(x, src_key_padding_mask, lr, attn_mask)
        return x

    def packed(self, x, off, qoff, qidx):
        """forward's maths on padding-free rows (CUDA, Triton): x (T, d) the real tokens of all rows, one row after the
        other, off (B + 1,) int32 where each row starts. Every matmul and norm then runs on real tokens only. The
        result is read at the first qoff[r + 1] - qoff[r] tokens of row r only (qidx (Tq,): their places in x), so the
        last layer computes just those. Returns their states (Tq, d)."""
        last = len(self.layers) - 1
        n = self.layers[0].norm1(x)
        for i, ly in enumerate(self.layers):
            at = ly.self_attn
            qkv = F.linear(n, at.in_proj_weight, at.in_proj_bias)
            if i < last:
                o = _packed_attn(qkv, off, at.h)
            else:
                o, x = _packed_attn(qkv, off, at.h, qoff, qidx), x.index_select(0, qidx)
            x, n = add_norm(x, F.linear(o, at.out_proj.weight), at.out_proj.bias, ly.norm2)
            m = relu_mlp(n, ly.linear1, ly.linear2)
            if i == last:
                return x + m + ly.linear2.bias
            x, n = add_norm(x, m, ly.linear2.bias, self.layers[i + 1].norm1)

    def prepare_act(self):
        """Before a no-grad forward: bring packed_act's copy of the weights up to date. False if it cannot run here."""
        if not AK.ActWeights.supports(self):
            return False
        aw = self.__dict__.setdefault("act_w", AK.ActWeights())
        aw.refresh(self)
        return True

    def packed_act(self, x, off, qoff, qidx):
        """packed for act() (no gradients, bf16; after prepare_act): per layer the library's qkv matmul, the attention
        kernel and one kernel for all the rest, which also gives the next layer's norm1."""
        w, N, last = self.act_w.w, AK.ActWeights.N, len(self.layers) - 1
        h, x = self.layers[0].self_attn.h, x.float()
        n = self.layers[0].norm1(x).to(torch.bfloat16)
        for i in range(last + 1):
            wq, bq, *rest = w[i * N:(i + 1) * N]
            qkv = F.linear(n, wq, bq)
            if i < last:
                z = _packed_attn(qkv, off, h)
            else:
                z, x = _packed_attn(qkv, off, h, qoff, qidx), x.index_select(0, qidx)
            x, n = AK._act_mlp(x, z, *rest)
        return x


N_DRAW_RANKS = 13   # draw-pile rank tokens: ranks 2..14 (Ace high)


class DeckRankEncoder(nn.Module):
    """The draw pile fdeck (B, 120, CARD_F) as 13 rank tokens (B, 13, d), one per rank 2..14 (deck_mode=self_13).

    Per card: e(c) = mlp(attr(c) + card_num([symlog(chips), debuff])), attr(c) the sum of the policy's center / suit
    / edition / seal embeddings of the card, mlp Linear(d, 2d) - GELU - Linear(2d, d): the nonlinearity binds a card's
    attributes before pooling, so decks with the same per-attribute marginals but other conjunctions pool differently.
    Pooled by rank over the present ranked cards (present, has_rank, rank 2..14; a Stone card keeps its rank id but has
    has_rank 0, so it is left out of every rank token yet counted in deck_len):
        p_r = 13 / max(deck_len, 1) * sum_{rank(c) = r} e(c)
    (bounded for any pile: a norm at most 13 max |e|; 13 / deck_len makes a fresh 52-card deck's p_r the mean of the
    rank's 4 embeddings; each card weighs its single-draw probability). Token r = norm(p_r + rank_emb[r] +
    scal([symlog(count_r), count_r / deck_len, suit_counts_r (4) / deck_len, count_r == 0]) + zone), rank_emb the
    policy's rank table (given) and zone a learned draw-rank vector. Empty ranks are tokens like any other.

    Computed exactly but without a matmul per card: mlp[0] is linear, so it is applied to the embedding tables (and
    composed with card_num) once per forward and gathered per card; mlp[2] is linear, so it is applied after pooling,
    to the 13 pooled hidden vectors (sum_c W2 g_c + b2 = W2 sum_c g_c + count b2). Per card only gathers, a GELU and
    rank pooling remain (120 cards x 2d), not 120 x 4 d^2 multiply-adds."""
    SCAL = 7

    def __init__(self, d):
        super().__init__()
        self.card_num = nn.Linear(2, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.scal = nn.Linear(self.SCAL, d)
        self.zone = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = nn.LayerNorm(d)

    @staticmethod
    def ranked(fdeck):
        """(present (B, 120), ranked (B, 120): present with a rank 2..14, rank index (B, 120) 0..12)."""
        present = fdeck[..., 0] > 0
        rank = fdeck[..., 2].long()
        ranked = present & (fdeck[..., 29] > 0.5) & (rank >= 2) & (rank <= 14)
        return present, ranked, (rank - 2).clamp(0, N_DRAW_RANKS - 1)

    def pooled(self, fdeck, tables):
        """(p (B, 13, d) the pooled card embeddings p_r, count (B, 13), suit counts (B, 13, 4), deck_len (B, 1)).
        tables: the (center, suit, edition, seal) embedding weights."""
        Bn, R = fdeck.shape[0], N_DRAW_RANKS
        present, ranked, ri = self.ranked(fdeck)
        ids = fdeck[..., 1:6].long()
        lin1, lin2 = self.mlp[0], self.mlp[2]
        c0 = ids[..., 0].clamp(0, tables[0].shape[0] - 1)
        c2, c3, c4 = ids[..., 2].clamp(0, 5), ids[..., 3].clamp(0, 5), ids[..., 4].clamp(0, 5)
        w0 = F.linear(tables[0], lin1.weight)
        w2 = F.linear(tables[1], lin1.weight)
        w3 = F.linear(tables[2], lin1.weight)
        w4 = F.linear(tables[3], lin1.weight)
        wn = lin1.weight @ self.card_num.weight   # (2d, 2); broadcast products, not a skinny (K = 2) matmul
        bias = lin1.weight @ self.card_num.bias + lin1.bias
        n0, n1 = symlog(fdeck[..., 16]), fdeck[..., 6]
        w = ranked.float()
        n = present.float().sum(1, keepdim=True).clamp(min=1)                       # deck_len (B, 1)
        oh_t = (F.one_hot(ri, R).float() * w[..., None]).transpose(1, 2)            # (B, 13, M)
        cnt = oh_t.sum(-1)
        if HAS_TRITON and fdeck.is_cuda:
            gs = _deck_pool_fwd(
                c0.to(torch.int32), c2.to(torch.int32), c3.to(torch.int32), c4.to(torch.int32),
                ri.to(torch.int32), ranked.to(torch.int8), n0.float(), n1.float(),
                w0, w2, w3, w4, wn[:, 0], wn[:, 1], bias,
            )
        else:
            dt = w0.dtype
            h = (F.embedding(c0, w0) + F.embedding(c2, w2) + F.embedding(c3, w3) + F.embedding(c4, w4)
                 + n0.to(dt)[..., None] * wn[:, 0].to(dt) + n1.to(dt)[..., None] * wn[:, 1].to(dt) + bias.to(dt))
            gs = torch.bmm(oh_t.to(dt), self.mlp[1](h)).float()
        scale = (R / n)[..., None]
        p = F.linear(gs * scale, lin2.weight).float() + (cnt[..., None] * scale) * lin2.bias.float()
        suit = (fdeck[..., 3].long() - 1).clamp(0, 3)
        suit_oh = F.one_hot(suit, 4).float() * (w * (fdeck[..., 3] >= 1).float())[..., None]
        sc = torch.bmm(oh_t, suit_oh)
        return p, cnt, sc, n

    def forward(self, fdeck, tables, rank_emb):
        """fdeck (B, 120, CARD_F); tables the (center, suit, edition, seal) embedding weights; rank_emb (13, d)."""
        p, cnt, sc, n = self.pooled(fdeck, tables)
        scal = torch.cat([symlog(cnt)[..., None], (cnt / n)[..., None], sc / n[..., None], (cnt == 0).float()[..., None]],
                         -1)
        return self.norm(p + rank_emb.float() + self.scal(scal).float() + self.zone.float())


N_BOSSES = 28
BOSS_SLOT_F = 4


class BossHistoryEncoder(nn.Module):
    """Encodes the 28-boss cycle-status observation (B, 28, 4) into 28 tokens (B, 28, d) by reusing the policy's
    shared boss entity embeddings (28, d) + a linear projection of the 4 cycle-status scalars
    [live_in_pool, spent_this_cycle, current_boss, locked_by_min_ante] + a learned zone vector + LayerNorm."""
    SCAL = BOSS_SLOT_F

    def __init__(self, d):
        super().__init__()
        self.scal = nn.Linear(self.SCAL, d)
        self.zone = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, boss_feat, boss_emb):
        """boss_feat (B, 28, 4); boss_emb (28, d) gathered from policy.boss.weight."""
        return self.norm(boss_emb.float()[None] + self.scal(boss_feat).float() + self.zone.float())


class SeenBossTokenEncoder(nn.Module):
    """Single boss-history token in self-attention: a ZeroLinear projection of the 28-bit `spent_this_cycle`
    (excluding current boss) binary vector + a small-init zone vector (std=0.02, matching `blind`).
    Resets automatically when the sim's boss cycle resets; zero interference with `policy.boss.weight`."""

    def __init__(self, d, n_bosses=N_BOSSES):
        super().__init__()
        self.proj = ZeroLinear(n_bosses, d)
        self.zone = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, boss_feat, boss_emb=None):
        seen = ((boss_feat[..., 1] > 0.5) & ~(boss_feat[..., 2] > 0.5)).float()   # (B, 28)
        return (self.proj(seen) + self.zone.float()).unsqueeze(1)                 # (B, 1, d)


class SeenBossConcatEncoder(nn.Module):
    """Single boss-history token projecting `concat_i(seen_i * boss_emb_i.detach())` (28*d -> d) via ZeroLinear
    + small-init zone vector (std=0.02). Uses exact einsum factoring so no (B, 28*d) buffer is materialized,
    and detaches `boss_emb` to avoid rank-1 gradient collapse on `policy.boss.weight`."""

    def __init__(self, d, n_bosses=N_BOSSES):
        super().__init__()
        self.d = d
        self.n_bosses = n_bosses
        self.proj = ZeroLinear(n_bosses * d, d)
        self.zone = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, boss_feat, boss_emb):
        seen = ((boss_feat[..., 1] > 0.5) & ~(boss_feat[..., 2] > 0.5)).float()   # (B, 28)
        w = self.proj.weight.float().view(self.d, self.n_bosses, self.d)
        v = torch.einsum("oid,id->io", w, boss_emb.detach().float())              # (28, d)
        return (torch.matmul(seen, v) + self.zone.float()).unsqueeze(1)           # (B, 1, d)


N_RULES = 13
RULE_SLOT_F = 5


class RuleTokenEncoder(nn.Module):
    """Encodes the 13-slot live game-rules observation (B, 13, 5) into 13 tokens (B, 13, d).

    Each rule slot has a learned rule-identity embedding + a per-rule per-scalar direction table `val_emb`
    (einsummed with symlog([val0, val1, val2, val3]) so every rule's scalars move along their own directions in d-space)
    + a shared zone vector + LayerNorm. Inactive packed slots (present == 0) are masked out before entering the
    Transformer sequence."""

    def __init__(self, d, n_rules=N_RULES, slot_f=RULE_SLOT_F):
        super().__init__()
        self.n_rules = n_rules
        self.n_vals = slot_f - 1
        self.rule_emb = nn.Embedding(n_rules, d)
        self.val_emb = nn.Embedding(n_rules * self.n_vals, d)
        self.zone = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, rule_feat):
        """rule_feat (B, 13, 5) where [..., 0] is present and [..., 1:5] are live rule values."""
        v = symlog(rule_feat[..., 1:]).float()
        w = self.val_emb.weight.float().view(self.n_rules, self.n_vals, -1)
        val_e = (v[..., None] * w[None]).sum(2)
        return self.norm(self.rule_emb.weight.float()[None] + val_e + self.zone.float())


try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False



def packed_attn_max(half):
    """The most tokens a row of _packed_attn may have: its kernels' largest query tile (half: 2-byte qkv; a 128-row
    fp32 tile needs more shared memory than the GPU has)."""
    return 128 if half else 64


if HAS_TRITON:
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
        BK: tl.constexpr, BM: tl.constexpr, CH: tl.constexpr,
    ):
        """dw[te[g]] += x[g]^T dy[g] over a chunk of CH consecutive tiles: tiles come grouped by expert, so the
        partial sum stays in registers and is flushed (one atomic add) only when the expert changes and at the end."""
        pid_km = tl.program_id(0)
        g0 = tl.program_id(1) * CH
        num_m = tl.cdiv(M, BM)
        pid_k = pid_km // num_m
        pid_m = pid_km % num_m
        k_offs = pid_k * BK + tl.arange(0, BK)
        m_offs = pid_m * BM + tl.arange(0, BM)
        t_offs = tl.arange(0, T)
        k_mask = k_offs < K
        m_mask = m_offs < M
        km_mask = k_mask[:, None] & m_mask[None, :]
        acc = tl.zeros((BK, BM), dtype=tl.float32)
        e_cur = tl.load(te_ptr + g0).to(tl.int64)
        for i in range(CH):
            g = g0 + i
            live = g < G
            gl = tl.minimum(g, G - 1)
            e = tl.load(te_ptr + gl).to(tl.int64)
            new = live & (e != e_cur)
            tl.atomic_add(dw_ptr + e_cur * sdw_e + k_offs[:, None] * sdw_k + m_offs[None, :] * sdw_m, acc,
                          mask=km_mask & new)
            acc = tl.where(new, tl.zeros((BK, BM), dtype=tl.float32), acc)
            e_cur = tl.where(new, e, e_cur)
            use = live & (tl.load(ok_ptr + gl) != 0)
            a = tl.load(x_ptr + gl * sx_g + t_offs[:, None] * sx_t + k_offs[None, :] * sx_k,
                        mask=k_mask[None, :] & use, other=0.0)
            b = tl.load(dy_ptr + gl * sdy_g + t_offs[:, None] * sdy_t + m_offs[None, :] * sdy_m,
                        mask=m_mask[None, :] & use, other=0.0)
            acc = tl.dot(tl.trans(a), b, acc, input_precision="ieee")
        tl.atomic_add(dw_ptr + e_cur * sdw_e + k_offs[:, None] * sdw_k + m_offs[None, :] * sdw_m, acc, mask=km_mask)

    _IBMM_DW_CH = 8   # tiles per dw program (fewer atomics; tiles are grouped by expert)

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
            _ibmm_dw_kernel[(triton.cdiv(K, BK_w) * triton.cdiv(M, BM_w), triton.cdiv(G, _IBMM_DW_CH))](
                x, dy, dw, te, ok, G, T, K, M,
                x.stride(0), x.stride(1), x.stride(2),
                dy.stride(0), dy.stride(1), dy.stride(2),
                dw.stride(0), dw.stride(1), dw.stride(2),
                BK=BK_w, BM=BM_w, CH=_IBMM_DW_CH,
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

    @triton.jit
    def _deck_pool_fwd_kernel(
        c0_ptr, c2_ptr, c3_ptr, c4_ptr, ri_ptr, rnk_ptr, n0_ptr, n1_ptr,
        w0_ptr, w2_ptr, w3_ptr, w4_ptr, wn0_ptr, wn1_ptr, bias_ptr,
        gs_ptr,
        B, M: tl.constexpr, D2, R: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Fused gather + GELU + rank-sum pooling for DeckRankEncoder without materializing (B, M, 2d).
        Skips empty/unranked slots uniformly per CTA and run-length accumulates consecutive same-rank cards."""
        pid_d = tl.program_id(0)
        b = tl.program_id(1)
        d_offs = pid_d * BD + tl.arange(0, BD)
        d_mask = d_offs < D2
        wn0 = tl.load(wn0_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wn1 = tl.load(wn1_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        row_off = b * M
        gs_base = gs_ptr + b * R * D2
        z = tl.zeros((BD,), dtype=tl.float32)
        for r in range(R):
            tl.store(gs_base + r * D2 + d_offs, z, mask=d_mask)
        r_cur = -1
        acc = tl.zeros((BD,), dtype=tl.float32)
        INV_SQRT2 = 0.7071067811865476
        for m in range(M):
            idx = row_off + m
            if tl.load(rnk_ptr + idx) != 0:
                r = tl.load(ri_ptr + idx).to(tl.int32)
                c0 = tl.load(c0_ptr + idx).to(tl.int32)
                c2 = tl.load(c2_ptr + idx).to(tl.int32)
                c3 = tl.load(c3_ptr + idx).to(tl.int32)
                c4 = tl.load(c4_ptr + idx).to(tl.int32)
                n0 = tl.load(n0_ptr + idx).to(tl.float32)
                n1 = tl.load(n1_ptr + idx).to(tl.float32)
                h = (tl.load(w0_ptr + c0 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                     + tl.load(w2_ptr + c2 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                     + tl.load(w3_ptr + c3 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                     + tl.load(w4_ptr + c4 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                     + n0 * wn0 + n1 * wn1 + bias)
                g = 0.5 * h * (1.0 + tl.math.erf(h * INV_SQRT2))
                if r == r_cur:
                    acc = acc + g
                else:
                    if r_cur >= 0:
                        prev = tl.load(gs_base + r_cur * D2 + d_offs, mask=d_mask, other=0.0)
                        tl.store(gs_base + r_cur * D2 + d_offs, prev + acc, mask=d_mask)
                    r_cur = r
                    acc = g
        if r_cur >= 0:
            prev = tl.load(gs_base + r_cur * D2 + d_offs, mask=d_mask, other=0.0)
            tl.store(gs_base + r_cur * D2 + d_offs, prev + acc, mask=d_mask)

    @triton.jit
    def _deck_pool_bwd_kernel(
        c0_ptr, c2_ptr, c3_ptr, c4_ptr, ri_ptr, rnk_ptr, n0_ptr, n1_ptr,
        w0_ptr, w2_ptr, w3_ptr, w4_ptr, wn0_ptr, wn1_ptr, bias_ptr,
        dgs_ptr, dw0_ptr, gsmall_ptr,
        B, M: tl.constexpr, D2, R: tl.constexpr, G,
        BD: tl.constexpr,
    ):
        """Recomputing backward for _deck_pool_fwd: run-length accumulates gradients per table ID to avoid atomic
        contention on high-frequency IDs (c_base, suit, edition, seal)."""
        pid_d = tl.program_id(0)
        pid_g = tl.program_id(1)
        d_offs = pid_d * BD + tl.arange(0, BD)
        d_mask = d_offs < D2
        wn0 = tl.load(wn0_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wn1 = tl.load(wn1_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g_base = gsmall_ptr + pid_g * 21 * D2
        acc_wn0 = tl.zeros((BD,), dtype=tl.float32)
        acc_wn1 = tl.zeros((BD,), dtype=tl.float32)
        acc_bias = tl.zeros((BD,), dtype=tl.float32)
        c0_cur = -1
        acc0 = tl.zeros((BD,), dtype=tl.float32)
        c2_cur = -1
        acc2 = tl.zeros((BD,), dtype=tl.float32)
        c3_cur = -1
        acc3 = tl.zeros((BD,), dtype=tl.float32)
        c4_cur = -1
        acc4 = tl.zeros((BD,), dtype=tl.float32)
        INV_SQRT2 = 0.7071067811865476
        INV_SQRT2PI = 0.3989422804014327
        b_start = (B * pid_g) // G
        b_end = (B * (pid_g + 1)) // G
        for b in range(b_start, b_end):
            row_off = b * M
            dgs_base = dgs_ptr + b * R * D2
            for m in range(M):
                idx = row_off + m
                if tl.load(rnk_ptr + idx) != 0:
                    r = tl.load(ri_ptr + idx).to(tl.int32)
                    c0 = tl.load(c0_ptr + idx).to(tl.int32)
                    c2 = tl.load(c2_ptr + idx).to(tl.int32)
                    c3 = tl.load(c3_ptr + idx).to(tl.int32)
                    c4 = tl.load(c4_ptr + idx).to(tl.int32)
                    n0 = tl.load(n0_ptr + idx).to(tl.float32)
                    n1 = tl.load(n1_ptr + idx).to(tl.float32)
                    h = (tl.load(w0_ptr + c0 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                         + tl.load(w2_ptr + c2 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                         + tl.load(w3_ptr + c3 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                         + tl.load(w4_ptr + c4 * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                         + n0 * wn0 + n1 * wn1 + bias)
                    cdf = 0.5 * (1.0 + tl.math.erf(h * INV_SQRT2))
                    pdf = INV_SQRT2PI * tl.math.exp(-0.5 * h * h)
                    dh = tl.load(dgs_base + r * D2 + d_offs, mask=d_mask, other=0.0).to(tl.float32) * (cdf + h * pdf)
                    acc_wn0 = acc_wn0 + dh * n0
                    acc_wn1 = acc_wn1 + dh * n1
                    acc_bias = acc_bias + dh
                    if c0 == c0_cur:
                        acc0 = acc0 + dh
                    else:
                        if c0_cur >= 0:
                            tl.atomic_add(dw0_ptr + c0_cur * D2 + d_offs, acc0, mask=d_mask)
                        c0_cur = c0
                        acc0 = dh
                    if c2 == c2_cur:
                        acc2 = acc2 + dh
                    else:
                        if c2_cur >= 0:
                            p2 = g_base + c2_cur * D2 + d_offs
                            tl.store(p2, tl.load(p2, mask=d_mask, other=0.0) + acc2, mask=d_mask)
                        c2_cur = c2
                        acc2 = dh
                    if c3 == c3_cur:
                        acc3 = acc3 + dh
                    else:
                        if c3_cur >= 0:
                            p3 = g_base + (6 + c3_cur) * D2 + d_offs
                            tl.store(p3, tl.load(p3, mask=d_mask, other=0.0) + acc3, mask=d_mask)
                        c3_cur = c3
                        acc3 = dh
                    if c4 == c4_cur:
                        acc4 = acc4 + dh
                    else:
                        if c4_cur >= 0:
                            p4 = g_base + (12 + c4_cur) * D2 + d_offs
                            tl.store(p4, tl.load(p4, mask=d_mask, other=0.0) + acc4, mask=d_mask)
                        c4_cur = c4
                        acc4 = dh
        if c0_cur >= 0:
            tl.atomic_add(dw0_ptr + c0_cur * D2 + d_offs, acc0, mask=d_mask)
        if c2_cur >= 0:
            p2 = g_base + c2_cur * D2 + d_offs
            tl.store(p2, tl.load(p2, mask=d_mask, other=0.0) + acc2, mask=d_mask)
        if c3_cur >= 0:
            p3 = g_base + (6 + c3_cur) * D2 + d_offs
            tl.store(p3, tl.load(p3, mask=d_mask, other=0.0) + acc3, mask=d_mask)
        if c4_cur >= 0:
            p4 = g_base + (12 + c4_cur) * D2 + d_offs
            tl.store(p4, tl.load(p4, mask=d_mask, other=0.0) + acc4, mask=d_mask)
        tl.store(g_base + 18 * D2 + d_offs, acc_wn0, mask=d_mask)
        tl.store(g_base + 19 * D2 + d_offs, acc_wn1, mask=d_mask)
        tl.store(g_base + 20 * D2 + d_offs, acc_bias, mask=d_mask)

    def _deck_pool_bd(d2):
        return 64 if d2 <= 64 else (128 if d2 <= 128 else 256)

    @torch.library.custom_op("antezero::deck_pool_fwd", mutates_args=())
    def _deck_pool_fwd(
        c0: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor,
        ri: torch.Tensor, rnk: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor,
        w0: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, w4: torch.Tensor,
        wn0: torch.Tensor, wn1: torch.Tensor, bias: torch.Tensor,
    ) -> torch.Tensor:
        Bn, M = c0.shape
        D2 = w0.shape[1]
        gs = torch.empty((Bn, N_DRAW_RANKS, D2), device=w0.device, dtype=torch.float32)
        if Bn > 0:
            BD = _deck_pool_bd(D2)
            _deck_pool_fwd_kernel[(triton.cdiv(D2, BD), Bn)](
                c0.contiguous(), c2.contiguous(), c3.contiguous(), c4.contiguous(),
                ri.contiguous(), rnk.contiguous(), n0.contiguous(), n1.contiguous(),
                w0.contiguous(), w2.contiguous(), w3.contiguous(), w4.contiguous(),
                wn0.contiguous(), wn1.contiguous(), bias.contiguous(),
                gs, Bn, M, D2, N_DRAW_RANKS, BD=BD,
            )
        return gs

    @_deck_pool_fwd.register_fake
    def _(c0, c2, c3, c4, ri, rnk, n0, n1, w0, w2, w3, w4, wn0, wn1, bias):
        return torch.empty((c0.shape[0], N_DRAW_RANKS, w0.shape[1]), device=w0.device, dtype=torch.float32)

    @torch.library.custom_op("antezero::deck_pool_bwd", mutates_args=())
    def _deck_pool_bwd(
        c0: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor,
        ri: torch.Tensor, rnk: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor,
        w0: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, w4: torch.Tensor,
        wn0: torch.Tensor, wn1: torch.Tensor, bias: torch.Tensor,
        dgs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Bn, M = c0.shape
        N0, D2 = w0.shape
        dw0 = torch.zeros((N0, D2), device=w0.device, dtype=torch.float32)
        G = min(128, max(1, Bn))
        gsmall = torch.zeros((G, 21, D2), device=w0.device, dtype=torch.float32)
        if Bn > 0:
            BD = _deck_pool_bd(D2)
            _deck_pool_bwd_kernel[(triton.cdiv(D2, BD), G)](
                c0.contiguous(), c2.contiguous(), c3.contiguous(), c4.contiguous(),
                ri.contiguous(), rnk.contiguous(), n0.contiguous(), n1.contiguous(),
                w0.contiguous(), w2.contiguous(), w3.contiguous(), w4.contiguous(),
                wn0.contiguous(), wn1.contiguous(), bias.contiguous(),
                dgs.contiguous(), dw0, gsmall, Bn, M, D2, N_DRAW_RANKS, G, BD=BD,
            )
        return dw0, gsmall.sum(0)

    @_deck_pool_bwd.register_fake
    def _(c0, c2, c3, c4, ri, rnk, n0, n1, w0, w2, w3, w4, wn0, wn1, bias, dgs):
        return (torch.empty(w0.shape, device=w0.device, dtype=torch.float32),
                torch.empty((21, w0.shape[1]), device=w0.device, dtype=torch.float32))

    def _deck_pool_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _deck_pool_backward(ctx, dgs):
        dw0, gs = _deck_pool_bwd(*ctx.saved_tensors, dgs)
        w0, w2, w3, w4, wn0, wn1, bias = ctx.saved_tensors[8:]
        return (None, None, None, None, None, None, None, None,
                dw0.to(w0.dtype), gs[0:6].to(w2.dtype), gs[6:12].to(w3.dtype),
                gs[12:18].to(w4.dtype), gs[18].to(wn0.dtype), gs[19].to(wn1.dtype), gs[20].to(bias.dtype))

    _deck_pool_fwd.register_autograd(_deck_pool_backward, setup_context=_deck_pool_setup)

    @triton.jit
    def _pattn_fwd_kernel(
        qkv_ptr, off_ptr, qoff_ptr, o_ptr, lse_ptr, scale,
        H: tl.constexpr, DH: tl.constexpr, SUB: tl.constexpr, BK: tl.constexpr, BIG: tl.constexpr,
    ):
        """Self-attention of one row and head of a packed batch (see _packed_attn). The tile holds all of the row's
        queries (the smallest of 32 / 64 / 128 that fits them; 128 only with BIG) and loops over blocks of BK keys."""
        r = tl.program_id(0)
        h = tl.program_id(1)
        t0 = tl.load(off_ptr + r).to(tl.int64)
        L = (tl.load(off_ptr + r + 1).to(tl.int64) - t0).to(tl.int32)
        if SUB:
            q0 = tl.load(qoff_ptr + r).to(tl.int64)
            Lq = (tl.load(qoff_ptr + r + 1).to(tl.int64) - q0).to(tl.int32)
        else:
            q0 = t0
            Lq = L
        if Lq <= 32:
            _pattn_fwd_row(qkv_ptr, o_ptr, lse_ptr, scale, h, t0, L, q0, Lq, H, DH, 32, BK)
        elif Lq <= 64 or not BIG:
            _pattn_fwd_row(qkv_ptr, o_ptr, lse_ptr, scale, h, t0, L, q0, Lq, H, DH, 64, BK)
        elif BIG:
            _pattn_fwd_row(qkv_ptr, o_ptr, lse_ptr, scale, h, t0, L, q0, Lq, H, DH, 128, BK)

    @triton.jit
    def _pattn_fwd_row(
        qkv_ptr, o_ptr, lse_ptr, scale, h, t0, L, q0, Lq,
        H: tl.constexpr, DH: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
    ):
        D: tl.constexpr = H * DH
        i = tl.arange(0, BQ)
        im = i < Lq
        c = tl.arange(0, DH)
        q = tl.load(qkv_ptr + (t0 + i)[:, None] * (3 * D) + h * DH + c[None, :], mask=im[:, None], other=0.0)
        m = tl.full((BQ,), -1e30, dtype=tl.float32)
        l = tl.zeros((BQ,), dtype=tl.float32)
        acc = tl.zeros((BQ, DH), dtype=tl.float32)
        for j0 in range(0, L, BK):   # (softmax over the key blocks, kept as a running max and sum)
            j = j0 + tl.arange(0, BK)
            jm = j < L
            kp = qkv_ptr + (t0 + j)[:, None] * (3 * D) + D + h * DH + c[None, :]
            k = tl.load(kp, mask=jm[:, None], other=0.0)
            v = tl.load(kp + D, mask=jm[:, None], other=0.0)
            s = tl.where(jm[None, :], tl.dot(q, tl.trans(k), input_precision="ieee") * scale, -1e30)
            mn = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mn[:, None])
            al = tl.exp(m - mn)
            l = l * al + tl.sum(p, 1)
            acc = tl.dot(p.to(q.dtype), v, acc * al[:, None], input_precision="ieee")
            m = mn
        acc = acc / l[:, None]
        tl.store(o_ptr + (q0 + i)[:, None] * D + h * DH + c[None, :], acc.to(o_ptr.dtype.element_ty), mask=im[:, None])
        tl.store(lse_ptr + (q0 + i) * H + h, m + tl.log(l), mask=im)

    @triton.jit
    def _pattn_bwd_kernel(
        qkv_ptr, off_ptr, qoff_ptr, o_ptr, lse_ptr, do_ptr, g_ptr, scale,
        H: tl.constexpr, DH: tl.constexpr, SUB: tl.constexpr, BK: tl.constexpr, BIG: tl.constexpr,
    ):
        r = tl.program_id(0)
        h = tl.program_id(1)
        t0 = tl.load(off_ptr + r).to(tl.int64)
        L = (tl.load(off_ptr + r + 1).to(tl.int64) - t0).to(tl.int32)
        if SUB:
            q0 = tl.load(qoff_ptr + r).to(tl.int64)
            Lq = (tl.load(qoff_ptr + r + 1).to(tl.int64) - q0).to(tl.int32)
        else:
            q0 = t0
            Lq = L
        if Lq <= 32:
            _pattn_bwd_row(qkv_ptr, o_ptr, lse_ptr, do_ptr, g_ptr, scale, h, t0, L, q0, Lq, H, DH, 32, BK)
        elif Lq <= 64 or not BIG:
            _pattn_bwd_row(qkv_ptr, o_ptr, lse_ptr, do_ptr, g_ptr, scale, h, t0, L, q0, Lq, H, DH, 64, BK)
        elif BIG:
            _pattn_bwd_row(qkv_ptr, o_ptr, lse_ptr, do_ptr, g_ptr, scale, h, t0, L, q0, Lq, H, DH, 128, BK)

    @triton.jit
    def _pattn_bwd_row(
        qkv_ptr, o_ptr, lse_ptr, do_ptr, g_ptr, scale, h, t0, L, q0, Lq,
        H: tl.constexpr, DH: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
    ):
        """The probabilities are computed again from the saved logsumexp. All queries sit in one tile, so each key
        block's dk / dv are complete after its iteration and dq adds up in registers."""
        D: tl.constexpr = H * DH
        i = tl.arange(0, BQ)
        im = i < Lq
        c = tl.arange(0, DH)
        qp = (t0 + i)[:, None] * (3 * D) + h * DH + c[None, :]
        op = (q0 + i)[:, None] * D + h * DH + c[None, :]
        q = tl.load(qkv_ptr + qp, mask=im[:, None], other=0.0)
        do = tl.load(do_ptr + op, mask=im[:, None], other=0.0)
        o = tl.load(o_ptr + op, mask=im[:, None], other=0.0)
        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
        lse = tl.load(lse_ptr + (q0 + i) * H + h, mask=im, other=0.0)
        dq = tl.zeros((BQ, DH), dtype=tl.float32)
        for j0 in range(0, L, BK):
            j = j0 + tl.arange(0, BK)
            jm = j < L
            kp = (t0 + j)[:, None] * (3 * D) + D + h * DH + c[None, :]
            k = tl.load(qkv_ptr + kp, mask=jm[:, None], other=0.0)
            v = tl.load(qkv_ptr + kp + D, mask=jm[:, None], other=0.0)
            p = tl.exp(tl.dot(q, tl.trans(k), input_precision="ieee") * scale - lse[:, None])
            p = tl.where(im[:, None] & jm[None, :], p, 0.0)
            ds = (p * (tl.dot(do, tl.trans(v), input_precision="ieee") - delta[:, None]) * scale).to(q.dtype)
            dv = tl.dot(tl.trans(p.to(q.dtype)), do, input_precision="ieee")
            dk = tl.dot(tl.trans(ds), q, input_precision="ieee")
            dq = tl.dot(ds, k, dq, input_precision="ieee")
            tl.store(g_ptr + kp, dk.to(g_ptr.dtype.element_ty), mask=jm[:, None])
            tl.store(g_ptr + kp + D, dv.to(g_ptr.dtype.element_ty), mask=jm[:, None])
        tl.store(g_ptr + qp, dq.to(g_ptr.dtype.element_ty), mask=im[:, None])

    @torch.library.custom_op("antezero::packed_attn", mutates_args=())
    def _packed_attn_op(qkv: torch.Tensor, off: torch.Tensor, qoff: torch.Tensor, qidx: torch.Tensor, heads: int,
                        ) -> tuple[torch.Tensor, torch.Tensor]:
        T, D = qkv.shape[0], qkv.shape[1] // 3
        sub = qidx.numel() > 0
        n = qidx.numel() if sub else T
        o = torch.empty((n, D), device=qkv.device, dtype=qkv.dtype)
        lse = torch.empty((n, heads), device=qkv.device, dtype=torch.float32)
        if T > 0:
            _pattn_fwd_kernel[(off.numel() - 1, heads)](
                qkv, off, qoff, o, lse, (D // heads) ** -0.5, H=heads, DH=D // heads, SUB=sub, BK=64,
                BIG=qkv.dtype.itemsize == 2, num_stages=1)
        return o, lse

    @_packed_attn_op.register_fake
    def _(qkv, off, qoff, qidx, heads):
        n = qidx.shape[0] if qidx.shape[0] > 0 else qkv.shape[0]
        return (torch.empty((n, qkv.shape[1] // 3), device=qkv.device, dtype=qkv.dtype),
                torch.empty((n, heads), device=qkv.device, dtype=torch.float32))

    @torch.library.custom_op("antezero::packed_attn_bwd", mutates_args=())
    def _packed_attn_bwd(
        qkv: torch.Tensor, off: torch.Tensor, qoff: torch.Tensor, qidx: torch.Tensor, heads: int,
        o: torch.Tensor, lse: torch.Tensor, do: torch.Tensor,
    ) -> torch.Tensor:
        D = qkv.shape[1] // 3
        sub = qidx.numel() > 0
        g = torch.zeros_like(qkv) if sub else torch.empty_like(qkv)   # (tokens that do not query: dq = 0)
        if qkv.shape[0] > 0:
            _pattn_bwd_kernel[(off.numel() - 1, heads)](
                qkv, off, qoff, o, lse, do.contiguous(), g, (D // heads) ** -0.5, H=heads, DH=D // heads, SUB=sub,
                BK=32, BIG=qkv.dtype.itemsize == 2, num_stages=1)
        return g

    @_packed_attn_bwd.register_fake
    def _(qkv, off, qoff, qidx, heads, o, lse, do):
        return torch.empty_like(qkv)

    def _packed_attn_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:4], *output)
        ctx.heads = inputs[4]

    def _packed_attn_backward(ctx, do, _dlse):
        qkv, off, qoff, qidx, o, lse = ctx.saved_tensors
        return _packed_attn_bwd(qkv, off, qoff, qidx, ctx.heads, o, lse, do), None, None, None, None

    _packed_attn_op.register_autograd(_packed_attn_backward, setup_context=_packed_attn_setup)


def _packed_attn(qkv, off, heads, qoff=None, qidx=None):
    """Softmax self-attention within each row of a padding-free batch: qkv (T, 3 d), off (B + 1,) int32 the rows'
    starts, at most packed_attn_max tokens each. With qoff (B + 1,) int32, only the first qoff[r + 1] - qoff[r] tokens of row
    r are queries (qidx (Tq,): their places in qkv). Returns (Tq, d)."""
    none = off.new_empty(0)
    return _packed_attn_op(qkv, off, none if qoff is None else qoff, none if qidx is None else qidx, heads)[0]


def _indexed_bmm(x, w, tile_e, tile_ok):
    """Batched matmul x[g] @ w[tile_e[g]] without gathering w; skips empty tiles on CUDA via Triton."""
    if HAS_TRITON and x.is_cuda:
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


def _topk_idx(score, k):
    """score.topk(k, -1).indices (descending) as k argmax passes, which inductor fuses into a few small reductions
    (torch.topk is a separate sort-based kernel pair); ties may break differently."""
    if k > 4:
        return score.topk(k, -1).indices
    out, s = [], score
    for j in range(k):
        i = s.argmax(-1, keepdim=True)
        out.append(i)
        if j + 1 < k:
            s = s.scatter(1, i, float("-inf"))
    return torch.cat(out, 1)


class _Dispatch(torch.autograd.Function):
    """xr[r] = z[row_tok[r]] (0 for unused rows), with a gather backward: dz[t] = sum_j dxr[dest[t, j]] (each token's
    k rows; dest = R: none), not the scatter-add (index_add) of index_select's backward."""

    @staticmethod
    def forward(ctx, z, row_tok, row_ok, dest):
        ctx.save_for_backward(dest)
        return z.index_select(0, row_tok) * row_ok[:, None].to(z.dtype)

    @staticmethod
    def backward(ctx, gx):
        (dest,) = ctx.saved_tensors
        gxz = torch.cat([gx, gx.new_zeros(1, gx.shape[1])])
        return gxz[dest].sum(1), None, None, None


class _Combine(torch.autograd.Function):
    """out[t] = sum_j g[t, j] * dy[dest[t, j]] (dest = R: a dropped / padding selection, contributes 0), with a
    gather in both directions: a tile row belongs to at most one selection (row_asg), so the gradient of dy is
    gout[row's token] * its gate, not a scatter-add (whose atomics all collide on the dropped selections' row)."""

    @staticmethod
    def forward(ctx, dy, g, dest, row_asg):
        dyz = torch.cat([dy, dy.new_zeros(1, dy.shape[1])])
        ctx.save_for_backward(dyz, g, dest, row_asg)
        return (dyz[dest] * g[..., None]).sum(1)

    @staticmethod
    def backward(ctx, gout):
        dyz, g, dest, row_asg = ctx.saved_tensors
        A, k = g.numel(), g.shape[1]
        a = row_asg.clamp(max=A - 1)
        gr = g.reshape(-1)[a] * (row_asg < A).to(g.dtype)
        d_dy = gout[a // k] * gr[:, None].to(gout.dtype)
        d_g = (gout[:, None, :].to(dyz.dtype) * dyz[dest]).sum(-1).to(g.dtype)
        return d_dy, d_g, None, None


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

    Implementations (moe_impl; the same function, parameters and stats, outputs equal up to float rounding):
    routed (default, sparse): each token computes only its k experts. Sort-free static-shape routing (no host sync,
    shapes depend only on the padded token count): top-k as k fused argmax passes; a selection's slot in its expert's
    queue is the exclusive cumsum of the one-hot selections over tokens (token order, as before); tiles of 32 rows
    per expert run through the indexed-bmm Triton op; dispatch and combine are gathers in both directions
    (_Dispatch, _Combine), no scatter-add atomics.
    dense (reference): every token through all N experts as two matmuls (d x N*d_ff, N*d_ff x d) with the hidden
    units of its unselected / dropped / padding experts multiplied by 0, the capacity applied exactly as in routed.
    N / k times the expert FLOPs and activation memory; slower at d128 x 16 x 64 too. For tests and comparison.

    W2 starts at zero, so at init the model equals the one without experts. Parameters are 3-D / 4-D (Adam)."""
    TILE = 32
    NS = 5   # stats columns after the N loads: dropped, real tokens, top-1 gate sum, aux sum, forwards

    def __init__(self, d, n_layers, layers, n_experts=16, top_k=2, d_ff=64, capacity_factor=2.0, router="plain",
                 balance="bias", bias_rate=1e-3, aux_coef=1e-2, impl="routed"):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"moe_top_k {top_k}: 1 .. moe_experts ({n_experts})")
        if impl not in ("dense", "routed"):
            raise ValueError(f"moe_impl {impl!r}: dense or routed")
        self.impl = impl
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
        idx = _topk_idx(score, self.k)
        top = probs.gather(1, idx)
        g = top / top.sum(-1, keepdim=True) if self.k > 1 else top
        return probs, idx, g

    def route(self, idx, keep_f, n_real):
        """Static-shape tiled routing of the selections idx (B*L, k) of the real tokens keep_f (B*L,), sort-free: a
        selection's place in its expert's queue is the number of earlier real tokens that chose that expert (an
        exclusive cumsum of the one-hot selections over tokens: token order, as a stable sort by expert would give).
        Returns (row_tok, row_ok, row_asg (the flat selection of each row; B*L*k: none), tile_e, tile_ok, loads before
        capacity (N,), loads kept (N,), dest (B*L, k): each selection's row, R if dropped or padding)."""
        E, T, k = self.E, self.TILE, self.k
        dev = idx.device
        n_tok = idx.shape[0]
        A = n_tok * k
        R = (A + E * (T - 1) + T - 1) // T * T
        sel = torch.zeros(n_tok, E, dtype=torch.int32, device=dev).scatter_(1, idx, 1) * keep_f[:, None].to(torch.int32)
        cs = sel.cumsum(0)
        cnt_all = cs[-1].long()
        pos = (cs - sel).gather(1, idx)
        cap = self.capacity(n_real)
        cnt = cnt_all if cap is None else cnt_all.clamp(max=cap)
        ok = keep_f[:, None] & (pos < cnt[idx])
        pc = (cnt + T - 1) // T * T
        pend = pc.cumsum(0)
        dest = torch.where(ok, (pend - pc)[idx] + pos, R)
        row_asg = torch.full((R + 1,), A, dtype=torch.long, device=dev).scatter_(
            0, dest.reshape(-1), torch.arange(A, device=dev))[:R]
        row_ok = row_asg < A
        # unused rows point at spread-out tokens (no atomicAdd contention on token 0); their outputs are zeroed
        row_tok = torch.where(row_ok, row_asg // k, torch.arange(R, device=dev) % n_tok)
        tile_e = torch.searchsorted(pend, torch.arange(0, R, T, device=dev), right=True).clamp(max=E - 1)
        tile_ok = row_ok.view(-1, T).any(1)
        return row_tok, row_ok, row_asg, tile_e, tile_ok, cnt_all, cnt, dest

    def capacity(self, n_real):
        """The per-expert capacity of a forward with n_real real tokens (a 0-d tensor; None: no limit)."""
        return torch.ceil(n_real.float() * (self.cf * self.k / self.E)).long() if self.cf > 0 else None

    def _dense(self, z, layer, idx, g, keep_f, n_real):
        """moe_impl=dense: (the experts' summed gated outputs (B*L, d), loads before capacity (N,), loads kept (N,))."""
        N, d = z.shape[0] * z.shape[1], z.shape[2]
        E, F_ = self.E, self.d_ff
        sel = torch.zeros(N, E, dtype=torch.int32, device=z.device).scatter_(1, idx, 1) * keep_f[:, None].to(torch.int32)
        cnt_all = sel.sum(0).long()
        cap = self.capacity(n_real)
        if cap is not None:   # (a token's place in an expert's queue: the earlier real tokens that selected it)
            sel = sel * ((sel.cumsum(0) - sel) < cap).to(torch.int32)
        cnt = sel.sum(0).long() if cap is not None else cnt_all
        gate = torch.zeros(N, E, dtype=g.dtype, device=z.device).scatter(1, idx, g) * sel.to(g.dtype)
        dt = self._mm_dtype(z)
        w1 = self.W1[layer].to(dt).permute(1, 0, 2).reshape(d, E * F_)
        h = F.relu(z.reshape(N, d).to(dt) @ w1).view(N, E, F_) * gate.to(dt)[..., None]
        return h.view(N, E * F_) @ self.W2[layer].to(dt).reshape(E * F_, d), cnt_all, cnt

    def _routed(self, z, layer, idx, g, keep_f, n_real):
        """moe_impl=routed: as _dense, through the tiled routing and the indexed-bmm op."""
        N, d = z.shape[0] * z.shape[1], z.shape[2]
        row_tok, row_ok, row_asg, tile_e, tile_ok, cnt_all, cnt, dest = self.route(idx, keep_f, n_real)
        dt = self._mm_dtype(z)
        xr = _Dispatch.apply(z.reshape(N, d).to(dt), row_tok, row_ok, dest).view(tile_e.shape[0], self.TILE, d)
        h = F.relu(_indexed_bmm(xr, self.W1[layer].to(dt), tile_e, tile_ok))
        dy = _indexed_bmm(h, self.W2[layer].to(dt), tile_e, tile_ok).view(-1, d)
        return _Combine.apply(dy, g.to(dt), dest, row_asg), cnt_all, cnt

    def apply_mlp(self, enc_layer, z, layer, ctx):
        y = enc_layer.linear2(F.relu(enc_layer.linear1(z)))
        keep = ctx[0]
        Bn, L, d = z.shape
        keep_f = keep.reshape(-1)
        n_real = keep_f.sum()
        probs, idx, g = self.gates(z, layer, ctx)
        f = self._dense if self.impl == "dense" else self._routed
        dy, cnt_all, cnt = f(z, layer, idx, g, keep_f, n_real)
        out = (y.reshape(Bn * L, d) + dy.to(y.dtype)).view(Bn, L, d)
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


def _ibmm_raw(x, w, te, ok):
    """indexed bmm x[g] @ w[te[g]] outside autograd (Triton on CUDA; empty tiles skipped)."""
    if HAS_TRITON and x.is_cuda:
        return _ibmm_fwd(x, w, te, ok)
    return torch.bmm(x, w.index_select(0, te))


def _ibmm_grads(x, w, dy, te, ok):
    """(dx, dw) of _ibmm_raw outside autograd."""
    if HAS_TRITON and x.is_cuda:
        return _ibmm_bwd(x, w, dy, te, ok)
    return (torch.bmm(dy, w.index_select(0, te).transpose(1, 2)),
            torch.zeros_like(w).index_add_(0, te, torch.bmm(x.transpose(1, 2), dy)))


class _HeldExpertIn(torch.autograd.Function):
    """The first expert matmul of the held routing, fused with its dispatch: y = indexed_bmm(xr, w) with xr[r] =
    z[row_tok[r]] (0 for unused rows). xr (R x d) is not saved: the backward gathers it again from z (saved anyway by
    the shared MLP). dz[t] = sum_h live[t, h] * dxr[dc[t, h]] (dc: each (token, held slot) selection's row, clamped;
    live: it is computed), a gather."""

    @staticmethod
    def forward(ctx, z, w, row_tok, row_ok, dc, live, tile_e, tile_ok):
        ctx.save_for_backward(z, w, row_tok, row_ok, dc, live, tile_e, tile_ok)
        xr = (z.index_select(0, row_tok) * row_ok[:, None].to(z.dtype)).view(tile_e.shape[0], -1, z.shape[1])
        return _ibmm_raw(xr, w, tile_e, tile_ok)

    @staticmethod
    def backward(ctx, gy):
        z, w, row_tok, row_ok, dc, live, tile_e, tile_ok = ctx.saved_tensors
        xr = (z.index_select(0, row_tok) * row_ok[:, None].to(z.dtype)).view(tile_e.shape[0], -1, z.shape[1])
        dxr, dw = _ibmm_grads(xr, w, gy.to(xr.dtype).contiguous(), tile_e, tile_ok)
        dxr = dxr.reshape(-1, z.shape[1])
        return (dxr[dc] * live[..., None].to(dxr.dtype)).sum(1), dw, None, None, None, None, None, None


class _HeldExpertOut(torch.autograd.Function):
    """The second expert matmul fused with the combine: dy = indexed_bmm(h, w) (R x d), out[t] = sum_h live[t, h] *
    g[t, h] * dy[dc[t, h]]. Only h is kept for the backward (dy, R x d, is not saved): d_dy is a gather (a row holds
    one selection, row_asg = its flat index t * H + h; N * H: none); with need_g (the softmax gate) the backward
    computes dy again for the gates' gradient."""

    @staticmethod
    def forward(ctx, h, w, g, dc, live, row_asg, tile_e, tile_ok, need_g):
        dy = _ibmm_raw(h, w, tile_e, tile_ok).view(-1, w.shape[2])
        ge = g * live.to(g.dtype)
        ctx.need_g = need_g
        ctx.save_for_backward(h, w, ge, dc, live, row_asg, tile_e, tile_ok)
        return (dy[dc] * ge[..., None]).sum(1)

    @staticmethod
    def backward(ctx, gout):
        h, w, ge, dc, live, row_asg, tile_e, tile_ok = ctx.saved_tensors
        H, A = ge.shape[1], ge.numel()
        a = row_asg.clamp(max=A - 1)
        gr = ge.reshape(-1)[a] * (row_asg < A).to(ge.dtype)
        d_dy = (gout[a // H].to(h.dtype) * gr[:, None].to(h.dtype)).view(h.shape[0], h.shape[1], -1)
        dh, dw = _ibmm_grads(h, w, d_dy, tile_e, tile_ok)
        d_g = None
        if ctx.need_g:
            dy = _ibmm_raw(h, w, tile_e, tile_ok).view(-1, w.shape[2])
            d_g = ((gout[:, None, :].to(dy.dtype) * dy[dc]).sum(-1) * live.to(dy.dtype)).to(ge.dtype)
        return dh, dw, d_g, None, None, None, None, None, None


class HeldMoE(nn.Module):
    """Held-joker routing (joker_experts=held): per-joker experts on the MLP of some encoder layers, where every real
    (non-padding) token of a state goes through the experts of ALL the jokers that state holds:
        out(z) = shared_mlp(z) + sum over the held jokers j of gate_j(z) * relu(z W1[j]) W2[j]   (hidden held_d_ff).
    E.g. with Blueprint held, every hand card, deck, shop, scalar and joker token of that state gets the Blueprint
    expert. A state holding no jokers (and padding tokens, always) gets the shared MLP only.

    Held set (per state, the same for every token and every layer; computed once per forward in route): the distinct
    joker ids among the present joker-slot cards (with include_shop also the jokers on offer in the shop and in an open
    pack), in slot order (jokers, then shop, then pack). A joker held twice (Invisible Joker copies, negatives) routes
    once. Debuffed jokers still route (the debuff is a feature of their card token, so the experts can learn it); a
    face-down joker whose id the observation hides is not routed. At most H = held_max per state (static, for the
    shapes; the extra ones are dropped and counted).
    Gates: softmax (a per-layer router z Wr^T, Wr (N_JOKER, d), fp32, no bias, logits restricted to the held set;
    zero-initialised, so the gate starts uniform over the held jokers); sum (1 each); mean (1 / |held|).
    Capacity (static: the routed rows depend only on the padded token count N = B * L): at most C = held_capacity * N
    (token, held joker) selections per forward (held_capacity 0: C = N * H, which never drops). Whole (state, joker)
    pairs are admitted slot-major (every state's first held joker, then every state's second, ...) while the running
    total of their real tokens fits in C; the rest are dropped (they keep the shared MLP and their other experts) and
    counted (held_routed_frac). With held_capacity >= the most jokers any state holds, nothing is ever dropped.
    Routing reuses TokenMoE's static-shape, sort-free machinery: a selection's place in its expert's queue is an
    exclusive cumsum over states (states' tokens are packed real-first, so a pair takes a contiguous run), tiles of 32
    rows per expert through the indexed-bmm Triton op, dispatch / combine as gathers in both directions. Memory: per
    routed row only the hidden h (held_d_ff) is saved for the backward; the dispatched input is gathered again
    (_HeldExpertIn) and the expert output computed again for the softmax gates' gradient (_HeldExpertOut).
    recompute (held_recompute, default on): the whole expert sum of a layer is activation-checkpointed (nothing per
    routed row is kept; its forward runs again in the backward, about +1/3 expert FLOPs). Without it, compiled
    training keeps ~3-7 KB per token per held layer (the partitioner saves gate and gather intermediates).

    W2 starts at zero, so at init the model equals the one without experts. Parameters are 3-D / 4-D (Adam)."""
    TILE = 32
    NG = 4   # per-forward stats: selections wanted, kept, real tokens, real tokens with >= 1 expert

    def __init__(self, d, n_layers, layers, n_experts, d_ff=64, gate="softmax", held_max=20, capacity=6.0,
                 recompute=True):
        super().__init__()
        if gate not in ("softmax", "sum", "mean"):
            raise ValueError(f"held_gate {gate!r}: softmax, sum or mean")
        self.layers, self.E, self.d_ff, self.gate, self.H = list(layers), n_experts, d_ff, gate, int(held_max)
        self.slot = [self.layers.index(i) if i in self.layers else -1 for i in range(n_layers)]
        self.capq = int(round(float(capacity) * 16))   # (capacity in sixteenths: integer shape arithmetic)
        self.recompute = bool(recompute)
        nl, E = len(self.layers), n_experts
        if gate == "softmax":
            self.Wr = nn.Parameter(torch.zeros(nl, E, d))
        self.W1 = nn.Parameter((torch.rand(nl, E, d, d_ff) * 2 - 1) / d ** 0.5)
        self.W2 = nn.Parameter(torch.zeros(nl, E, d_ff, d))
        self.register_buffer("acc", torch.zeros(self.NG), persistent=False)
        self.register_buffer("acc_ent", torch.zeros(nl, 2), persistent=False)   # entropy sum, routed tokens

    def _mm_dtype(self, x):
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return x.dtype

    def held(self, jid, ok):
        """The held sets of candidate joker ids jid (B, J) (ok: a present, routable joker): (eid (B, H) the distinct
        ids in slot order (0 where empty), valid (B, H), n_all (B,) distinct ids before the held_max cut)."""
        J = jid.shape[1]
        earlier = torch.ones(J, J, dtype=torch.bool, device=jid.device).tril(-1)
        dup = ((jid[:, :, None] == jid[:, None, :]) & ok[:, None, :] & earlier).any(2)
        first = ok & ~dup
        order = torch.argsort((~first).to(torch.int8), dim=1, stable=True)[:, :self.H]
        valid = first.gather(1, order)
        eid = torch.where(valid, jid.gather(1, order), 0)
        return eid, valid, first.sum(1)

    def route(self, jid, ok, keep):
        """The routing of a forward (shared by all its layers): jid / ok (B, J) the candidate joker ids, keep (B, L) the
        packed real-token mask (real tokens first)."""
        E, T, H = self.E, self.TILE, self.H
        dev = keep.device
        Bn, L = keep.shape
        N = Bn * L
        eid, valid, n_all = self.held(jid, ok)
        n_tok = keep.sum(1)
        s = n_tok[:, None] * valid
        C = N * H if self.capq <= 0 or self.capq >= 16 * H else N * self.capq // 16
        R = (C + E * (T - 1) + T - 1) // T * T
        adm = valid & (s.t().reshape(-1).cumsum(0).view(H, Bn).t() <= C)   # (slot-major admission)
        sa = s * adm
        M = torch.zeros(Bn, E, dtype=torch.long, device=dev).scatter_add_(1, eid, sa)
        cnt = M.sum(0)
        pc = (cnt + T - 1) // T * T
        pend = pc.cumsum(0)
        base = (pend - pc)[eid] + (M.cumsum(0) - M).gather(1, eid)   # (B, H): each pair's first row
        live = adm[:, None, :] & keep[:, :, None]   # (B, L, H)
        pos = torch.arange(L, device=dev)[None, :, None]
        dest = torch.where(live, base[:, None, :] + pos, R).view(N, H)
        A = N * H
        row_asg = torch.full((R + 1,), A, dtype=torch.long, device=dev).scatter_(
            0, dest.reshape(-1), torch.arange(A, device=dev))[:R]
        row_ok = row_asg < A
        row_tok = torch.where(row_ok, row_asg // H, torch.arange(R, device=dev) % N)
        tile_e = torch.searchsorted(pend, torch.arange(0, R, T, device=dev), right=True).clamp(max=E - 1)
        tile_ok = row_ok.view(-1, T).any(1)
        if self.training:
            with torch.no_grad():
                st = torch.stack([(n_tok * n_all).sum(), sa.sum(), n_tok.sum(), (n_tok * adm.any(1)).sum()])
                self.acc.add_(st.float())
        return row_tok, row_ok, row_asg, tile_e, tile_ok, dest.clamp(max=R - 1), live.view(N, H), eid, valid, keep

    def gates(self, z, layer, eid, valid):
        """(B, L, H) fp32 gates of the held slots (0 on empty slots)."""
        Bn, L, d = z.shape
        vf = valid.float()
        if self.gate == "sum":
            return vf[:, None, :].expand(Bn, L, -1)
        if self.gate == "mean":
            return (vf / vf.sum(1, keepdim=True).clamp(min=1))[:, None, :].expand(Bn, L, -1)
        with torch.autocast(z.device.type, enabled=False):
            w = self.Wr[layer].float()[eid]   # (B, H, d)
            logits = torch.bmm(z.float(), w.transpose(1, 2)).masked_fill(~valid[:, None, :], -1e30)
        return logits.softmax(-1) * vf[:, None, :]

    def experts(self, z, layer, route):
        """sum over the held jokers j of gate_j * expert_j(z) (B * L, d), in the matmul dtype."""
        row_tok, row_ok, row_asg, tile_e, tile_ok, dc, live, eid, valid, keep = route
        Bn, L, d = z.shape
        N = Bn * L
        g = self.gates(z, layer, eid, valid)
        dt = self._mm_dtype(z)
        h = F.relu(_HeldExpertIn.apply(z.reshape(N, d).to(dt), self.W1[layer].to(dt), row_tok, row_ok, dc, live, tile_e,
                                       tile_ok))
        return _HeldExpertOut.apply(h, self.W2[layer].to(dt), g.reshape(N, -1).to(dt), dc, live, row_asg, tile_e,
                                    tile_ok, self.gate == "softmax")

    def apply_mlp(self, enc_layer, z, layer, route):
        y = enc_layer.linear2(F.relu(enc_layer.linear1(z)))
        Bn, L, d = z.shape
        if self.recompute and torch.is_grad_enabled():
            comb = torch.utils.checkpoint.checkpoint(self.experts, z, layer, route, use_reentrant=False)
        else:
            comb = self.experts(z, layer, route)
        out = (y.reshape(Bn * L, d) + comb.to(y.dtype)).view(Bn, L, d)
        if self.training and self.gate == "softmax":
            with torch.no_grad():
                eid, valid, keep = route[7:]
                g = self.gates(z, layer, eid, valid)
                rt = keep & valid.any(1, keepdim=True)
                ent = -(g * g.clamp(min=1e-30).log()).sum(-1)
                self.acc_ent[layer].add_(torch.stack([(ent * rt).sum(), rt.sum().float()]))
        return out

    @torch.no_grad()
    def norms(self):
        """Over the training forwards since the last call: the share of the wanted (real token, held joker) selections
        that were computed (1: none dropped), the selections per real token, the share of real tokens with >= 1 expert,
        per expert layer the mean softmax gate entropy (nats, over tokens with >= 1 held joker) and W2's norm. Resets."""
        want, kept, real, rtok = self.acc.double().cpu().tolist()
        ent = self.acc_ent.double().cpu()
        self.acc.zero_(), self.acc_ent.zero_()
        nan = float("nan")
        m = {"held_routed_frac": kept / want if want > 0 else nan, "held_sel_per_tok": kept / real if real > 0 else nan,
             "held_tok_frac": rtok / real if real > 0 else nan}
        w2 = self.W2.float().flatten(1).norm(dim=1).cpu()
        for i, l in enumerate(self.layers):
            m[f"jexp_b_norm_l{l}"] = float(w2[i])
            if self.gate == "softmax":
                m[f"held_gate_ent_l{l}"] = float(ent[i, 0] / ent[i, 1]) if ent[i, 1] > 0 else nan
        return m
