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
                ctx["sQ"] = qs * r                                     # (B, 24, ds)
                ctx["sK"] = ks                                         # (B, 24, ds)
                ctx["sA"] = torch.einsum("bie,je->bij", qs, pk) * r    # (B, 24 cand, 5 pick index)
                ctx["sT"] = (self.s_step @ pk.t()) * r                 # (5 step, 5 pick index)
                ctx["sV"] = self.sv(hf)                                # (B, 24, ds)
                ctx["sPV"] = pv                                        # (5, ds)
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

    def query(self, ctx, q, chosen, step=None, g=None):
        if self.gru:
            q = q + self.g_out(g).to(q.dtype)
        if self.set_attn:
            if step is None:
                q = q + self.q_step.weight[None].to(q.dtype)
            elif isinstance(step, int):
                q = q + self.q_step.weight[step].to(q.dtype)
            else:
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

    def card_bias_learn(self, ctx, chosen, cc4, ic4, q, lookahead_fn, prep4, hand_state):
        """Exact vectorized card_bias for the 5-step teacher-forced learn path: q (B, 5, d), cc4/ic4 (B, 4)."""
        B, _, M = chosen.shape
        dev = chosen.device
        out = None
        if ctx["P"] is not None or self.set_attn:
            causal = torch.tril(torch.ones(4, 4, dtype=torch.bool, device=dev))
            vmask = ic4[:, None, :] & causal[None, :, :]                      # (B, 4 steps, 4 picked)
        if ctx["P"] is not None:
            P_p = ctx["P"].gather(2, cc4[:, None, :].expand(-1, M, -1))       # (B, M, 4)
            p14 = (P_p[:, None, :, :] * vmask[:, :, None, :].float()).sum(-1) # (B, 4, M)
            out = torch.cat([torch.zeros_like(p14[:, :1]), p14], 1)
        if self.step_key:
            with torch.autocast(dev.type, enabled=False):
                qw = torch.einsum("bkd,kdr->bkr", q.float(), self.sk_w)       # (B, 5, ds)
                sk = (ctx["sk_v"][:, None, :, :] * qw[:, :, None, :]).sum(-1) * (self.d ** -0.5)
            out = sk if out is None else out + sk
        if self.set_attn:
            ds = self.ds_set
            r = 1.0 / math.sqrt(ds)
            idx4 = cc4[..., None].expand(-1, -1, ds)
            ks_p = ctx["sK"].gather(1, idx4)                                  # (B, 4, ds)
            sV_p = ctx["sV"].gather(1, idx4)                                  # (B, 4, ds)
            sS_p = torch.einsum("bie,bje->bij", ctx["sQ"], ks_p)              # (B, M, 4)
            sB_p = torch.einsum("ke,bje->bkj", self.s_step[1:5], ks_p) * r    # (B, 4, 4)
            S = (sS_p + ctx["sA"][:, :, :4])[:, None, :, :] + (sB_p + ctx["sT"][1:5, :4][None])[:, :, None, :]
            any_ch = vmask.any(-1, keepdim=True)                              # (B, 4, 1)
            a = F.softmax(S.masked_fill(~vmask[:, :, None, :], -1e9), -1) * any_ch[:, :, None, :]
            with torch.autocast(dev.type, enabled=False):
                qf = q[:, 1:5].float()
                qo = qf @ self.so.weight                                      # (B, 4, ds)
                vq = (sV_p[:, None, :, :] * qo[:, :, None, :]).sum(-1) + torch.einsum("bke,je->bkj", qo, ctx["sPV"][:4])
                sa14 = ((a * vq[:, :, None, :]).sum(-1) + (qf * self.so.bias).sum(-1, keepdim=True) * any_ch) \
                    * (self.d ** -0.5)
            sa = torch.cat([torch.zeros_like(sa14[:, :1]), sa14], 1)
            out = sa if out is None else out + sa
        if "lw" in ctx:
            lw = ctx["lw"]                                                    # (B, 13)
            la0 = (lw[:, 11] - lw[:, 12])[:, None, None].expand(B, 1, M)
            ht_c, ht_b = lookahead_fn(chosen[:, 1:].reshape(B * 4, M), prep4, hand_state)
            lw4 = lw[:, None].expand(-1, 4, -1).reshape(B * 4, N_HANDS)
            la14 = (lw4.gather(1, ht_c) - lw4.gather(1, ht_b[:, None])).view(B, 4, M)
            la = torch.cat([la0, la14], 1)
            out = la if out is None else out + la
        return out

    def card_bias_step(self, ctx, chosen, k, q, p_acc, picked_ks, picked_sv, picked_ok, lookahead_fn, prep, hand_state):
        """Exact card_bias for a single rollout step k in 0..4: q (B, d)."""
        B, M = chosen.shape
        dev = chosen.device
        out = None
        if ctx["P"] is not None and k > 0:
            out = p_acc
        if self.step_key:
            with torch.autocast(dev.type, enabled=False):
                qw = q.float() @ self.sk_w[k]                                 # (B, ds)
                sk = (ctx["sk_v"] * qw[:, None, :]).sum(-1) * (self.d ** -0.5)
            out = sk if out is None else out + sk
        if self.set_attn and k > 0:
            r = 1.0 / math.sqrt(self.ds_set)
            ks_p = torch.stack(picked_ks, 1)                                  # (B, k, ds)
            sV_p = torch.stack(picked_sv, 1)                                  # (B, k, ds)
            vmask = torch.stack(picked_ok, 1)                                 # (B, k)
            any_ch = vmask.any(-1, keepdim=True)                              # (B, 1)
            sS_p = torch.einsum("bie,bje->bij", ctx["sQ"], ks_p)              # (B, M, k)
            sB_p = torch.einsum("e,bje->bj", self.s_step[k], ks_p) * r        # (B, k)
            S = sS_p + ctx["sA"][:, :, :k] + (sB_p + ctx["sT"][k, :k][None])[:, None, :]
            a = F.softmax(S.masked_fill(~vmask[:, None, :], -1e9), -1) * any_ch[:, :, None]
            with torch.autocast(dev.type, enabled=False):
                qf = q.float()
                qo = qf @ self.so.weight                                      # (B, ds)
                vq = (sV_p * qo[:, None, :]).sum(-1) + (qo @ ctx["sPV"][:k].t())
                sa = ((a * vq[:, None, :]).sum(-1) + (qf * self.so.bias).sum(-1, keepdim=True) * any_ch) \
                    * (self.d ** -0.5)
            out = sa if out is None else out + sa
        if "lw" in ctx:
            lw = ctx["lw"]
            if k == 0:
                la = (lw[:, 11] - lw[:, 12])[:, None].expand(B, M)
            else:
                ht_c, ht_b = lookahead_fn(chosen, prep, hand_state)
                la = lw.gather(1, ht_c) - lw.gather(1, ht_b[:, None])
            out = la if out is None else out + la
        return out
