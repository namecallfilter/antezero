"""Extra terms of the card-pick loop (Policy.pick_cards): what the picks so far mean for the next one.

Ported from pick-loop (abcdf21) with two additions for emb_fix + Hanging Chad / play-order selection:
- pick_init_fix: scale `ae`, `s_step`, `s_pos` to std=0.02 (matching emb_fix) instead of 0.5.
- pick_step_key: zero-init per-step low-rank candidate key offset (steps 0..4), active even at step k=0 when
  chosen is empty (so step 0 gets its own lead-card key for Hanging Chad / Photograph without sharing static sel_k).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_EXACT = 5
N_HANDS = 13   # _eval_hand's 12 poker hands + 12 "none" (no card chosen)


def _zero(lin):
    nn.init.zeros_(lin.weight)
    if lin.bias is not None:
        nn.init.zeros_(lin.bias)
    return lin


class PickLoop(nn.Module):
    def __init__(self, d, pair_rank=0, pair_exact=False, chosen_emb=False, lookahead=False, attn_dim=32,
                 set_attn=False, gru=False, step_key=False, init_fix=False):
        super().__init__()
        emb_s = 0.02 if init_fix else 0.5
        self.gru = bool(gru)
        if self.gru:
            ds = int(attn_dim)
            self.ds_gru = ds
            self.g_in = nn.Linear(d, ds)
            self.g_ih = nn.Linear(ds, 3 * ds)   # (a GRU cell written out: the fused CUDA GRU cell does not compile)
            self.g_hh = nn.Linear(ds, 3 * ds)
            self.g_out = _zero(nn.Linear(ds, d))
        self.d, self.set_attn = d, bool(set_attn)
        if self.set_attn:
            ds = int(attn_dim)
            self.ds_set = ds
            self.sq = nn.Linear(d, ds, bias=False)
            self.sk = nn.Linear(d, ds, bias=False)
            self.sv = nn.Linear(d, ds, bias=False)
            self.so = _zero(nn.Linear(ds, d))
            self.s_step = nn.Parameter(torch.randn(5, ds) * emb_s)      # s[k]: the candidate's query, by step
            self.s_pos = nn.Parameter(torch.randn(5, 2 * ds) * emb_s)   # (p, p')[j]: a chosen card's key / value
            self.q_step = nn.Embedding(5, d)                            # e[k]: the pointer query, by step (zero)
            nn.init.zeros_(self.q_step.weight)
        self.step_key = bool(step_key)
        if self.step_key:
            ds = int(attn_dim)
            self.sk_v = nn.Linear(d, ds, bias=False)
            self.sk_w = nn.Parameter(torch.zeros(5, d, ds))             # zero-init: step-k candidate key offset
        self.rank, self.exact, self.attn, self.lookahead = int(pair_rank), bool(pair_exact), bool(chosen_emb), \
            bool(lookahead)
        if self.rank:
            self.pu = nn.Linear(d, self.rank, bias=False)
            self.pv = _zero(nn.Linear(d, self.rank, bias=False))
            self.pg = _zero(nn.Linear(d, self.rank))
        if self.exact:
            self.pw = _zero(nn.Linear(d, N_EXACT))
        if self.attn:
            ds = int(attn_dim)
            self.ds = ds
            self.aq = nn.Linear(d, ds, bias=False)
            self.ak = nn.Linear(d, ds, bias=False)
            self.av = nn.Linear(d, ds, bias=False)
            self.ae = nn.Embedding(2, 2 * ds)   # chosen flag -> (key, value) offsets
            nn.init.normal_(self.ae.weight, std=emb_s)
            self.ao = _zero(nn.Linear(ds, d))
        if self.lookahead:
            self.lw = _zero(nn.Linear(d, N_HANDS))

    @staticmethod
    def exact_features(prep):
        """(B, 24, 24, N_EXACT) float pair features of the hand cards from Policy._prep_hand_info."""
        r_idx, s_idx, wild, _, ff_sc = prep
        shortcut = (ff_sc & 1).bool()
        r1, r2 = r_idx[:, :, None], r_idx[:, None, :]
        valid = (r1 > 0) & (r2 > 0)
        lo1, lo2 = torch.where(r1 == 14, 1, r1), torch.where(r2 == 14, 1, r2)
        dr = torch.minimum((r1 - r2).abs(), (lo1 - lo2).abs())
        s1, s2 = s_idx[:, :, None], s_idx[:, None, :]
        same_suit = ((s1 == s2) & (s1 > 0)) | wild[:, :, None] | wild[:, None, :]
        f = torch.stack([r1 == r2, same_suit, dr == 1, (dr == 2) & shortcut[:, None, None], (dr >= 1) & (dr <= 4)], -1)
        return (f & valid[..., None]).float()

    def setup(self, items_h, q0, ok, hand_ok, prep):
        """Per-state context: items_h (B, 24, d), q0 (B, d), ok (B, 24), hand_ok (B,), prep."""
        ctx = {"ok": ok}
        P = None
        if self.rank:
            g = 1.0 + self.pg(q0).float()
            u, v = self.pu(items_h).float(), self.pv(items_h).float()
            P = torch.einsum("bir,bjr->bij", u * g[:, None, :], v) / math.sqrt(self.rank)
        if self.exact and prep is not None:
            w = self.pw(q0).float() * hand_ok[:, None]
            pe = (self.exact_features(prep) * w[:, None, None, :]).sum(-1)
            P = pe if P is None else P + pe
        ctx["P"] = P
        if self.step_key:
            ctx["sk_v"] = self.sk_v(items_h).float()   # (B, 24, ds)
        if self.attn:
            ctx["ak"], ctx["av"] = self.ak(items_h), self.av(items_h)
        if self.set_attn:
            with torch.autocast(items_h.device.type, enabled=False):   # (fp32: shared by both paths' gathers)
                ds = self.ds_set
                hf = items_h.float()
                qs, ks = self.sq(hf), self.sk(hf)
                pk, pv = self.s_pos[:, :ds], self.s_pos[:, ds:]
                r = 1.0 / math.sqrt(ds)
                ctx["sS"] = torch.einsum("bie,bje->bij", qs, ks) * r          # (B, 24 cand, 24 chosen)
                ctx["sA"] = torch.einsum("bie,je->bij", qs, pk) * r           # (B, 24 cand, 5 pick index)
                ctx["sB"] = torch.einsum("ke,bje->bkj", self.s_step, ks) * r  # (B, 5 step, 24 chosen)
                ctx["sT"] = (self.s_step @ pk.t()) * r                        # (5 step, 5 pick index)
                ctx["sV"] = self.sv(hf)                                        # (B, 24, ds)
                ctx["sPV"] = pv                                                # (5, ds)
        if self.lookahead and prep is not None:
            ctx["lw"] = self.lw(q0).float() * hand_ok[:, None]
            ctx["prep"] = prep
        return ctx

    @staticmethod
    def _lead(t, n):
        return t.view(t.shape[0], *([1] * n), *t.shape[1:])

    def gru_init(self, Bn, dev):
        return torch.zeros(Bn, self.ds_gru, device=dev)

    def gru_step(self, g, h_picked, card):
        gi, gh = self.g_ih(self.g_in(h_picked)).float(), self.g_hh(g).float()
        ir, iz, in_ = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        g2 = (1 - z) * torch.tanh(in_ + r * hn) + z * g
        return torch.where(card[:, None], g2, g)

    def query(self, ctx, q, chosen, step, g=None):
        if self.gru:
            q = q + self.g_out(g).to(q.dtype)
        if self.set_attn:
            q = q + self.q_step(step).to(q.dtype)
        if not self.attn:
            return q
        n = chosen.dim() - 2
        e = self.ae(chosen.long())
        ek, ev = e[..., :self.ds], e[..., self.ds:]
        k = self._lead(ctx["ak"], n) + ek
        v = self._lead(ctx["av"], n) + ev
        qs = self.aq(q)
        ok = self._lead(ctx["ok"], n)
        a = ((qs[..., None, :] * k).sum(-1).float() / math.sqrt(self.ds)).masked_fill(~ok, -1e9)
        a = F.softmax(a, -1) * ok.any(-1, keepdim=True)
        out = (a[..., None].to(v.dtype) * v).sum(-2)
        return q + self.ao(out).to(q.dtype)

    def card_bias(self, ctx, chosen, eval_hand, q, pos, step):
        n = chosen.dim() - 2
        out = None
        if ctx["P"] is not None:
            out = (chosen.float()[..., None, :] * self._lead(ctx["P"], n)).sum(-1)
        if self.step_key:
            # Active at every step including k=0 (chosen empty): <W_step[k] (sk_v(h_c)), q_k> / sqrt(d)
            with torch.autocast(q.device.type, enabled=False):
                qf = q.float()
                wk = self.sk_w[step.clamp(0, 4)]                              # (B, *, d, ds)
                qw = torch.einsum("...d,...dr->...r", qf, wk)                 # (B, *, ds)
                sk = (self._lead(ctx["sk_v"], n) * qw[..., None, :]).sum(-1) * (self.d ** -0.5)
            out = sk if out is None else out + sk
        if self.set_attn:
            M = chosen.shape[-1]
            pos = pos.clamp(0, 4)
            any_ch = chosen.any(-1, keepdim=True)
            sA = self._lead(ctx["sA"], n).expand(*chosen.shape, 5)
            S = (self._lead(ctx["sS"], n)
                 + sA.gather(-1, pos[..., None, :].expand(*chosen.shape, M))
                 + ctx["sB"].gather(1, step.reshape(step.shape[0], -1, 1).expand(-1, -1, M))
                 .view(*chosen.shape)[..., None, :]
                 + ctx["sT"][step[..., None], pos][..., None, :])
            a = F.softmax(S.masked_fill(~chosen[..., None, :], -1e9), -1) * any_ch[..., None]
            with torch.autocast(q.device.type, enabled=False):
                qf = q.float()
                qo = qf @ self.so.weight
                vq = (self._lead(ctx["sV"], n) * qo[..., None, :]).sum(-1) + (qo @ ctx["sPV"].t()).gather(-1, pos)
                sa = ((a * vq[..., None, :]).sum(-1) + (qf * self.so.bias).sum(-1, keepdim=True) * any_ch) \
                    * self.d ** -0.5
            out = sa if out is None else out + sa
        if "lw" in ctx:
            lead = chosen.shape[:-1]
            M = chosen.shape[-1]
            m = math.prod(lead[1:])
            flat = chosen.reshape(-1, M)
            cand = flat[:, None, :] | torch.eye(M, dtype=torch.bool, device=chosen.device)
            r_idx, s_idx, wild, need, ff_sc = ctx["prep"]
            reps = m * (M + 1)

            def rep(t):
                return t[:, None].expand(-1, reps, *t.shape[1:]).reshape(-1, *t.shape[1:])
            rows = torch.cat([cand, flat[:, None, :]], 1).reshape(-1, M)
            ht = eval_hand(rows, (rep(r_idx), rep(s_idx), rep(wild), rep(need), rep(ff_sc))).view(-1, M + 1)
            lw = ctx["lw"][:, None].expand(-1, m, -1).reshape(-1, N_HANDS)
            val = lw.gather(1, ht)
            la = (val[:, :M] - val[:, M:]).view(*lead, M)
            out = la if out is None else out + la
        return out
