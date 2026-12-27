"""The critic stream (critic_stream=1): a second residual stream over every game token, beside the encoder's last
critic_fork layers, that only the value head reads.

Layers before the fork are the shared trunk alone. At the fork the critic stream h_c starts as a copy of the actor's
stream h_a (detached with critic_stopgrad=1). Each critic layer i (pre-norm, like the actor's):
    h_c += W_o^c (A_i . W_v^c LN1_c(h_c))                      attention
    h_c += W_2^c relu(W_1^c LN2_c(h_c))  [+ the actor's FFN output of that layer, critic_ffn_add]
critic_attn_map shared: A_i is the actor's own attention probabilities of layer i (softmax(Q K^T / sqrt(dh)) under the
same mask), so the critic has no Q / K projections and no scores of its own. own: the critic has its own Q / K / V
projections and attention (the full cost; for comparison).
No game token ever reads the critic stream and the actor's computation is the encoder's, op for op, so the policy's
outputs do not depend on it (critic_sdpa split: bit for bit; fused: the actor's attention output comes from the same
kernel call as the critic's, equal to rounding; see the tests). The value head reads the critic stream's final state of
the value readout token(s), after the stream's own final norm.

Speed (see critic_sdpa):
- materialize (default; measured fastest on the RTX 5070 Ti, compiled: 106 ms fwd+bwd per 2048-row microbatch at fork
  8 vs 124 fused / 139 split, control 90): P = softmax(Q K^T / sqrt(dh) masked) once, then P V_a and P V_c (P detached
  for the critic under stopgrad); inductor fuses the masked softmax, and at these lengths (L <= ~100, dh 32) two
  batched matmuls beat the memory-efficient attention kernels.
- fused: ONE scaled_dot_product_attention call per layer gives both streams' attention outputs: the shared Q / K
  and V = [V_a, V_c] concatenated along the head dim (B, h, L, 2 dh); the output splits back into A V_a and A V_c.
  No probabilities are materialised. Under critic_stopgrad=1 with gradients on, the critic's half must not send a
  gradient into Q / K, so training uses split there (a fused kernel's backward cannot separate the two); no-grad
  passes (the value pass) are always fused.
- split: the actor's call, then the critic's on detached Q / K (stopgrad) or the same Q / K.
- materialize: the reference: P = softmax(Q K^T / sqrt(dh) masked) once, P V_a and P V_c (P detached for the critic
  under stopgrad).
- The last critic layer computes its output projection and FFN for the value readout rows only (the other tokens'
  final critic states are never read).
- The rollout does not run the stream (Policy.act: critic=False); PPO computes the rollout's values with a separate
  batched no-grad pass before GAE (algorithms/ppo.py value_pass), unless critic_rollout=1.

critic_ffn_add (auto: on iff critic_ffn_dim != the actor's 4 d): the critic layer's FFN update is the actor's FFN
output of that layer (already computed on h_a, so free; detached under stopgrad) + the critic's own MLP on h_c, whose
output projection starts at zero (DeepSeek-style shared + own expert).

Initialisation (critic_stream_init; applied when the model is built and again by load_weights when a checkpoint has no
critic stream, i.e. after the actor's weights are loaded):
- copy: LN1_c / LN2_c <- the actor layer's norm1 / norm2, W_v^c <- the V rows of its in_proj (own: all of in_proj),
  W_o^c <- its out_proj, the final norm <- the policy's final norm. FFN: with critic_ffn_add=0 (needs critic_ffn_dim
  == 4 d) W_1^c / W_2^c <- the actor's linear1 / linear2; with critic_ffn_add=1, W_1^c keeps its random init and W_2^c
  (weight and bias) is zero. Either way h_c == h_a after every critic layer at init (same ops on the same input), so
  the critic's value equals the value head on the actor stream (the checkpoint's value) at step 0.
  (critic_ffn_add=0 with critic_ffn_dim != 4 d cannot copy: W_2^c is zero, the stream then drops the actor's FFN
  updates, and the step-0 value differs; the config refuses that combination.)
- fresh: default LayerNorms, a random W_v^c (own: in_proj), and zero W_o^c and W_2^c: at init the stream is h_a at the
  fork plus (critic_ffn_add) the actor's later FFN outputs; the step-0 value is not the checkpoint's.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CriticLayer(nn.Module):
    def __init__(self, d, heads, ffn_dim, attn_map):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        if attn_map == "shared":
            self.v_proj = nn.Linear(d, d)
        else:
            self.in_proj = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.linear1 = nn.Linear(d, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, d)


class CriticStream(nn.Module):
    def __init__(self, d, n_layers, heads, fork=8, ffn_dim=0, attn_map="shared", stopgrad=True, init="copy",
                 ffn_add="auto", sdpa="materialize"):
        super().__init__()
        ffn_dim = int(ffn_dim) or d
        if int(fork) < 1:
            raise ValueError(f"critic_fork {fork}: >= 1 (a fork past the first layer: every layer)")
        fork = min(int(fork), n_layers)
        if attn_map not in ("shared", "own") or init not in ("copy", "fresh") or sdpa not in (
                "fused", "split", "materialize"):
            raise ValueError(f"critic_attn_map {attn_map!r}: shared | own; critic_stream_init {init!r}: copy | fresh; "
                             f"critic_sdpa {sdpa!r}: fused | split | materialize")
        add = (ffn_dim != 4 * d) if ffn_add in ("auto", None) else bool(int(ffn_add))
        if not add and ffn_dim != 4 * d and init == "copy":
            raise ValueError("critic_ffn_add=0 with critic_stream_init=copy needs critic_ffn_dim = 4 d_model")
        self.d, self.h, self.dh, self.n = d, heads, d // heads, n_layers
        self.fork, self.first, self.ffn_dim = int(fork), n_layers - int(fork), ffn_dim
        self.attn_map, self.stopgrad, self.init, self.ffn_add, self.sdpa = attn_map, bool(stopgrad), init, add, sdpa
        self.layers = nn.ModuleList([CriticLayer(d, heads, ffn_dim, attn_map) for _ in range(self.fork)])
        self.norm = nn.LayerNorm(d)
        self.reset_fresh()

    @torch.no_grad()
    def reset_fresh(self):
        """critic_stream_init=fresh's zero output projections (W_o^c, W_2^c)."""
        for cl in self.layers:
            nn.init.zeros_(cl.out_proj.weight), nn.init.zeros_(cl.out_proj.bias)
            nn.init.zeros_(cl.linear2.weight), nn.init.zeros_(cl.linear2.bias)

    @torch.no_grad()
    def copy_from_actor(self, policy):
        """critic_stream_init=copy (see the module doc); fresh: reset_fresh only."""
        if self.init != "copy":
            self.reset_fresh()
            return
        d = self.d
        for j, cl in enumerate(self.layers):
            layer = policy.enc.layers[self.first + j]
            a = layer.self_attn
            cl.norm1.load_state_dict(layer.norm1.state_dict())
            cl.norm2.load_state_dict(layer.norm2.state_dict())
            if self.attn_map == "shared":
                cl.v_proj.weight.copy_(a.in_proj_weight[2 * d:]), cl.v_proj.bias.copy_(a.in_proj_bias[2 * d:])
            else:
                cl.in_proj.weight.copy_(a.in_proj_weight), cl.in_proj.bias.copy_(a.in_proj_bias)
            cl.out_proj.load_state_dict(a.out_proj.state_dict())
            if self.ffn_add:
                nn.init.zeros_(cl.linear2.weight), nn.init.zeros_(cl.linear2.bias)
            else:
                cl.linear1.load_state_dict(layer.linear1.state_dict())
                cl.linear2.load_state_dict(layer.linear2.state_dict())
        self.norm.load_state_dict(policy.norm.state_dict())

    def _d(self, t):
        return t.detach() if self.stopgrad else t

    def _attend(self, q, k, va, vc, mask):
        """(A V_a, A V_c), each (B, h, L, dh), A the attention probabilities of q / k under mask (critic_sdpa)."""
        D = self._d
        mode = self.sdpa
        if mode == "fused" and self.stopgrad and torch.is_grad_enabled():
            mode = "split"
        if mode == "fused":
            o = F.scaled_dot_product_attention(q, k, torch.cat([va, vc.to(va.dtype)], -1), attn_mask=mask)
            return o[..., :self.dh], o[..., self.dh:]
        if mode == "split":
            oa = F.scaled_dot_product_attention(q, k, va, attn_mask=mask)
            return oa, F.scaled_dot_product_attention(D(q), D(k), vc.to(va.dtype), attn_mask=mask)
        s = (q @ k.transpose(-1, -2)) * self.dh ** -0.5
        p = s.masked_fill(~mask, float("-inf")).softmax(-1).to(va.dtype)
        return p @ va, D(p) @ vc.to(va.dtype)

    def encode(self, enc, x, keep, attn_mask=None, lora=None, route=None, rows=None, run=True):
        """The encoder (enc: a FastEncoder) over x (B, L, d) (keep (B, L): real tokens; attn_mask as FastEncoder's;
        lora / route: the joker experts on the actor's MLPs), with the critic stream beside its last `fork` layers.
        Returns (the actor's final states, exactly enc(x)'s computation; the critic stream's final states of the
        value readout rows (B, R, d) after its final norm, or None when run=False). rows: (B, R) the readout rows'
        positions, None: position 0 (the readout token)."""
        Bn, L, d = x.shape
        h, dh, D = self.h, self.dh, self._d
        pad = ~keep
        mask = keep[:, None, None, :] if attn_mask is None else attn_mask
        for i, layer in enumerate(enc.layers):
            j = -1 if lora is None else lora.slot[i]
            lt = None if j < 0 else (lora, j, route)
            if not run or i < self.first:
                x = layer(x, pad, lt, attn_mask)
                continue
            if i == self.first:
                c = D(x)
            cl = self.layers[i - self.first]
            last = i == self.n - 1
            a = layer.self_attn
            if a.__dict__.get("in_proj_fp8") is not None:
                raise ValueError("critic_stream does not support fp8=1")
            # the actor's attention (FastSelfAttention's ops) and the critic's, sharing its probabilities
            qkv = F.linear(layer.norm1(x), a.in_proj_weight, a.in_proj_bias)
            q, k, v = qkv.view(Bn, L, 3, h, dh).permute(2, 0, 3, 1, 4)
            cn = cl.norm1(c)
            if self.attn_map == "shared":
                vc = cl.v_proj(cn).view(Bn, L, h, dh).transpose(1, 2)
                oa, oc = self._attend(q, k, v, vc, mask)
            else:
                oa = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                qc, kc, vc = cl.in_proj(cn).view(Bn, L, 3, h, dh).permute(2, 0, 3, 1, 4)
                oc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mask)
            x = x + a.out_proj(oa.transpose(1, 2).reshape(Bn, L, d))
            if lt is None:
                fa = layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
            else:
                fa = lora.apply_mlp(layer, layer.norm2(x), j, route)
            x = x + fa
            oc = oc.transpose(1, 2).reshape(Bn, L, d)
            if last:   # (only the value readout rows' final critic states are read)
                if rows is None:
                    oc, c, fa = oc[:, :1], c[:, :1], fa[:, :1]
                else:
                    g = rows[..., None].expand(-1, -1, d)
                    oc, c, fa = oc.gather(1, g), c.gather(1, g), fa.gather(1, g)
            c = c + cl.out_proj(oc)
            dc = cl.linear2(F.relu(cl.linear1(cl.norm2(c))))
            if self.ffn_add:
                dc = dc + D(fa)
            c = c + dc
        return x, (self.norm(c) if run else None)

    def extra_flops(self, n_tok, n_rows=1):
        """Multiply-adds per state the stream adds to a forward (n_tok tokens, n_rows readout rows)."""
        d, f = self.d, self.ffn_dim
        per_layer = (d * d if self.attn_map == "shared" else 3 * d * d) * n_tok
        attn = 2 * d * n_tok * n_tok if self.attn_map == "own" else d * n_tok * n_tok
        rest = (d * d + 2 * d * f)
        return self.fork * (per_layer + attn) + (self.fork - 1) * rest * n_tok + rest * n_rows
