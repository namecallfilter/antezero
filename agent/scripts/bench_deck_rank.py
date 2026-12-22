"""Forward+backward throughput and FLOPs of the deck_mode arms (default with deck_seal_tokens=1, xattn_13, xattn_13_mix,
self_13) on the 136j recipe architecture, B=1024 random-play observations. Run from agent/:
  python scripts/bench_deck_rank.py DEVICE SIZE [compile]   (DEVICE cpu | cuda; SIZE 192x4 | 384x8)
FLOPs (torch.utils.flop_counter, matmuls only) are counted in eager mode only; on cuda the step runs under bf16 autocast."""
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.env import BalatroVecEnv

dev = torch.device(sys.argv[1])
d, L = map(int, sys.argv[2].split("x"))
H = {192: 6, 384: 12}[d]
comp = len(sys.argv) > 3 and sys.argv[3] == "compile"
B = 1024
RECIPE = ["emb_fix=1", "ent_enc=rolemat", "ent_id_dropout=0", "ent_delta_wd=0", "ent_role_fix=1",
          "pick_pair_exact=1", "pick_lookahead=1", "pick_chosen_emb=1", "pick_set_attn=1", "pick_step_key=1",
          "pick_init_fix=1", "reorder_mask=1", "deck_seal_tokens=1", "joker_filters=1", "value_bins=64",
          "value_min=-1", "value_max=31", "embed_from=", "start_pool=", "len_buckets=4",
          f"d_model={d}", f"layers={L}", f"heads={H}", f"compile={int(comp)}"]

torch.manual_seed(0)
env = BalatroVecEnv(B, threads=8)
o, info = env.reset()
g = torch.Generator().manual_seed(0)
for _ in range(60):
    m = torch.from_numpy(info["action_mask"]).bool()
    o, *_, info = env.step(torch.multinomial(m.float(), 1, generator=g).squeeze(1).numpy())
x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1).to(dev)
groups = env.groups

res = {}
for mode in ("default", "xattn_13", "xattn_13_mix", "self_13"):
    torch.manual_seed(0)
    net = models.build(parse(RECIPE + [f"deck_mode={mode}"]), groups, dev)
    m = net.model.train()
    nparam = sum(p.numel() for p in m.parameters())
    lens = m.row_lens(x).float()

    def step():
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = m(x, extra=True)
            loss = out[0].float().mean() + out[1].float().mean() + out[2].float().pow(2).mean()
        loss.backward()
        m.zero_grad(set_to_none=True)
    if not comp:
        with FlopCounterMode(display=False) as fc:
            step()
        flops = fc.get_total_flops()
    else:
        flops = float("nan")
    for _ in range(3):
        step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    n, t0 = 0, time.time()
    while time.time() - t0 < 20 or n < 5:
        step()
        n += 1
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    res[mode] = (B / dt, flops, nparam)
    print(f"{mode:13s} d{d}x{L} {dev.type}{' compile' if comp else ''}: {B / dt:8.0f} samples/s  "
          f"({dt * 1e3:6.1f} ms/step, {n} steps)  fwd+bwd GFLOP/batch {flops / 1e9:7.2f}  params {nparam / 1e6:.2f}M  "
          f"mean row_len {lens.mean():.1f} max {int(lens.max())}", flush=True)
b = res["default"]
for k, (sps, fl, npar) in res.items():
    print(f"  {k:13s} throughput {sps / b[0] - 1:+.1%}  FLOPs {fl / b[1] - 1:+.1%}  params {npar / b[2] - 1:+.1%}")
