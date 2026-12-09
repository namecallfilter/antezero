"""The critic expert (critic_expert=1): a dedicated value token that runs beside the policy's encoder.

The value token (and, with critic_privileged=1, the privileged tokens: hidden information only the critic may see)
form a critic stream. In every encoder layer the stream's tokens attend to the keys / values of every real game token
(and to the privileged tokens; the value token's own key is not among them), then go through the critic's FFN. No
game token ever attends to the critic stream, so the policy's outputs are exactly the ones without it (the game
tokens' computation is the encoder's, op for op). The value heads read the value token's final state (after the
critic's final norm). The stream always has its own layer norms.

critic_ffn: replace: the stream's FFN is the critic expert alone (its own linear1 / linear2 per layer); add: the
layer's (actor) FFN + the critic expert, summed (DeepSeek-style shared + routed; the expert's output projection starts
at zero).
critic_attn: shared: the layer's Q / K / V / O projections; own_qo: its own Q and O projections, reading the actor's
game keys / values (still about one token's cost); own: also its own K / V projections over the game tokens (the
actor's normed layer inputs; costs 2 d^2 per game token per layer).
critic_kv_stopgrad=1 (B2): every actor tensor the stream reads (game keys / values / normed inputs, shared weights,
the card / boss embedding tables of the privileged tokens) is detached, so the value loss sends no gradient into any
policy parameter; 0 (B1): it does. With stopgrad, own_qo / own and replace the critic shares no trainable parameter
with the actor.

critic_ffn_init copy: each layer's critic FFN / norms / own projections start as copies of that layer's (the final
norm of the encoder's, the value token of the readout token; copy_from_actor, after the actor's weights are loaded),
so a critic made from a checkpoint without one values every state as that checkpoint's value head (with no privileged
tokens). fresh: the FFNs keep their random init (add: the expert's output projection stays zero either way)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import symlog

PRIV_DRAW = 16      # the env's privileged draw-pile rows (antezero_sim PRIV_DRAW)
PRIV_SCALAR_F = 2   # then: blind being played, next ante's boss id + 1


class CriticExpert(nn.Module):
    def __init__(self, d, n_layers, heads, card_f, stopgrad=False, privileged=False, priv_draw=PRIV_DRAW,
                 ffn="replace", attn="shared"):
        super().__init__()
        self.d, self.h, self.dh = d, heads, d // heads
        self.stopgrad, self.privileged = bool(stopgrad), bool(privileged)
        self.card_f, self.priv_draw = card_f, int(priv_draw)
        if not 0 < self.priv_draw <= PRIV_DRAW:
            raise ValueError(f"critic_priv_draw {priv_draw}: 1 .. {PRIV_DRAW}")
        if ffn not in ("replace", "add") or attn not in ("shared", "own_qo", "own"):
            raise ValueError(f"critic_ffn {ffn!r}: replace | add; critic_attn {attn!r}: shared | own_qo | own")
        self.ffn, self.attn = ffn, attn
        self.ffn_init = "copy"
        self.token = nn.Parameter(torch.zeros(d))
        self.norm1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.linear1 = nn.ModuleList([nn.Linear(d, 4 * d) for _ in range(n_layers)])
        self.linear2 = nn.ModuleList([nn.Linear(4 * d, d) for _ in range(n_layers)])
        if ffn == "add":   # (the expert starts as a no-op on top of the actor's FFN)
            for m in self.linear2:
                nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        self.norm_f = nn.LayerNorm(d)
        if attn != "shared":
            self.q_proj = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
            self.o_proj = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
        if attn == "own":
            self.kv_proj = nn.ModuleList([nn.Linear(d, 2 * d) for _ in range(n_layers)])
        if self.privileged:   # draw-order position embeddings, a "next boss" type vector, a "drawn card" type vector
            self.draw_pos = nn.Parameter(torch.randn(PRIV_DRAW, d) * 0.02)
            self.draw_type = nn.Parameter(torch.randn(d) * 0.02)
            self.boss_type = nn.Parameter(torch.randn(d) * 0.02)

    @property
    def n_priv(self):
        """The privileged columns at the end of the model's input (0 without)."""
        return PRIV_DRAW * self.card_f + PRIV_SCALAR_F if self.privileged else 0

    @torch.no_grad()
    def copy_from_actor(self, policy, ffn=True):
        """Critic norms / own projections <- the encoder's, final norm <- policy.norm, value token <- the readout
        token; ffn: the expert FFNs too (add: linear1 only, linear2 stays zero)."""
        d = self.d
        for i, layer in enumerate(policy.enc.layers):
            a = layer.self_attn
            self.norm1[i].load_state_dict(layer.norm1.state_dict())
            self.norm2[i].load_state_dict(layer.norm2.state_dict())
            if ffn:
                self.linear1[i].load_state_dict(layer.linear1.state_dict())
                if self.ffn == "replace":
                    self.linear2[i].load_state_dict(layer.linear2.state_dict())
            if self.attn != "shared":
                self.q_proj[i].weight.copy_(a.in_proj_weight[:d]), self.q_proj[i].bias.copy_(a.in_proj_bias[:d])
                self.o_proj[i].load_state_dict(a.out_proj.state_dict())
            if self.attn == "own":
                self.kv_proj[i].weight.copy_(a.in_proj_weight[d:]), self.kv_proj[i].bias.copy_(a.in_proj_bias[d:])
        self.norm_f.load_state_dict(policy.norm.state_dict())
        self.token.copy_(policy.readout)

    def priv_tokens(self, policy, priv):
        """The privileged tokens (B, P, d) and which are present (B, P) of the privileged columns priv (B, n_priv):
        the next priv_draw draw-pile cards (embedded as the policy embeds a card, + draw position + type), then the
        next ante's boss (its boss embedding + type)."""
        Bn, cf = priv.shape[0], self.card_f
        fc = priv[:, :PRIV_DRAW * cf].reshape(Bn, PRIV_DRAW, cf)[:, :self.priv_draw]
        sc = priv[:, PRIV_DRAW * cf:]
        ids = fc.long()
        emb = lambda m, i: F.embedding(i, m.weight.detach() if self.stopgrad else m.weight)   # noqa: E731
        num = policy.num
        nw, nb = (num.weight.detach(), num.bias.detach()) if self.stopgrad else (num.weight, num.bias)
        ct = (emb(policy.center, ids[..., 1].clamp(0, policy.center.num_embeddings - 1))
              + emb(policy.rank, ids[..., 2].clamp(0, 15)) + emb(policy.suit, ids[..., 3].clamp(0, 5))
              + emb(policy.edition, ids[..., 4].clamp(0, 5)) + emb(policy.seal, ids[..., 5].clamp(0, 5))
              + F.linear(symlog(fc[..., 6:6 + policy.n_num]), nw[:, :policy.n_num], nb))
        ct = ct + self.draw_pos[:self.priv_draw] + self.draw_type
        boss = emb(policy.boss, sc[:, 1].long().clamp(0, policy.boss.num_embeddings - 1)) + self.boss_type
        toks = torch.cat([ct, boss[:, None]], 1)
        keep = torch.cat([fc[..., 0] > 0, torch.ones(Bn, 1, dtype=torch.bool, device=priv.device)], 1)
        return toks, keep

    def _d(self, t):
        """t detached under stopgrad (an actor tensor the critic stream reads)."""
        return t.detach() if self.stopgrad else t

    def encode(self, enc, x, keep, attn_mask=None, lora=None, route=None, priv=None):
        """The encoder (enc: a FastEncoder) over the game tokens x (B, L, d) (keep (B, L): real tokens; attn_mask as
        FastEncoder's), with the critic stream beside it. Returns (the game tokens' states as enc(x) gives them, the
        value token's state (B, d) after the critic's final norm). priv: (privileged tokens, their keep) or None."""
        Bn, L, d = x.shape
        D, h, dh = self._d, self.h, self.dh
        c = self.token.to(x.dtype).expand(Bn, 1, d)
        ckeep = keep
        if priv is not None:
            c = torch.cat([c, priv[0].to(x.dtype)], 1)
            ckeep = torch.cat([keep, priv[1]], 1)
        P = c.shape[1]
        cmask = ckeep[:, None, None, :].expand(Bn, 1, P, ckeep.shape[1])
        heads = lambda t, n: t.view(Bn, n, -1, h, dh).permute(2, 0, 3, 1, 4)   # noqa: E731  (B, n, k d) -> k x (B, h, n, dh)
        for i, layer in enumerate(enc.layers):
            a = layer.self_attn
            if a.__dict__.get("in_proj_fp8") is not None:
                raise ValueError("critic_expert does not support fp8=1")
            xn = layer.norm1(x)
            q, k, v = heads(F.linear(xn, a.in_proj_weight, a.in_proj_bias), L)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :] if attn_mask is None
                                               else attn_mask)
            x_mid = x + a.out_proj(o.transpose(1, 2).reshape(Bn, L, d))
            j = -1 if lora is None else lora.slot[i]
            if j < 0:
                x_out = x_mid + layer.linear2(F.relu(layer.linear1(layer.norm2(x_mid))))
            else:
                x_out = x_mid + lora.apply_mlp(layer, layer.norm2(x_mid), j, route)
            # the critic stream: attention
            cn = self.norm1[i](c)
            if self.attn == "shared":
                qc = F.linear(cn, D(a.in_proj_weight[:d]), D(a.in_proj_bias[:d]))
            else:
                qc = self.q_proj[i](cn)
            qc = qc.view(Bn, P, h, dh).transpose(1, 2)
            if self.attn == "own":
                w_kv, b_kv = self.kv_proj[i].weight, self.kv_proj[i].bias
                kg, vg = heads(F.linear(D(xn), w_kv, b_kv), L)
            else:
                w_kv, b_kv = D(a.in_proj_weight[d:]), D(a.in_proj_bias[d:])
                kg, vg = D(k), D(v)
            if P > 1:   # (the privileged tokens' keys / values; never the value token's own)
                kc, vc = heads(F.linear(cn[:, 1:], w_kv, b_kv), P - 1)
                kg, vg = torch.cat([kg, kc], 2), torch.cat([vg, vc], 2)
            oc = F.scaled_dot_product_attention(qc, kg, vg, attn_mask=cmask).transpose(1, 2).reshape(Bn, P, d)
            if self.attn == "shared":
                c = c + F.linear(oc, D(a.out_proj.weight), D(a.out_proj.bias))
            else:
                c = c + self.o_proj[i](oc)
            # the critic stream: FFN
            dc = self.linear2[i](F.relu(self.linear1[i](self.norm2[i](c))))
            if self.ffn == "add":
                n2 = F.layer_norm(c, (d,), D(layer.norm2.weight), D(layer.norm2.bias), layer.norm2.eps)
                dc = dc + F.linear(F.relu(F.linear(n2, D(layer.linear1.weight), D(layer.linear1.bias))),
                                   D(layer.linear2.weight), D(layer.linear2.bias))
            c = c + dc
            x = x_out
        return x, self.norm_f(c[:, 0])

    def extra_flops(self, n_layers, n_keys):
        """Multiply-adds per row the critic stream adds to a forward (n_keys: the game tokens it attends)."""
        P = 1 + (self.priv_draw + 1 if self.privileged else 0)
        per_tok = 4 * self.d * self.d + 8 * self.d * self.d * (2 if self.ffn == "add" else 1)
        own_kv = 2 * self.d * self.d * n_keys if self.attn == "own" else 0
        return n_layers * (P * (per_tok + 2 * self.d * (n_keys + P)) + own_kv)
