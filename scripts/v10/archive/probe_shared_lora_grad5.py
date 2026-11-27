#!/usr/bin/env python
"""Probe v5 (ledger #27): the SP-shard+chunk MoE wrap (bomb-17 fix,
patch_mtp_moe_sp_shard) ACTIVATED — the live-run path v3 never touched
(v3's S=16 fell through the `shard > chunk_rows` guard).

The wrap replaces every MoE forward under model.mtp with slice→chunk-loop→
gather. The live run (S=131072, TP16 → shard 8192 > 2048) ALWAYS takes the
wrapped path; if the shared-expert LoRA grads die here (and were alive in
v3's pass-through), the wrap = the killer, CPU-debuggable.

Run in the training container (world=1, S=4096 > chunk_rows=2048 activates):
  docker exec -e PYTHONPATH=/data/v104/mcore0182-src glm53-train-v104 \
    python3 scripts/v10/tests/probe_shared_lora_grad5.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.cuda.current_device = lambda: "cpu"
os.environ["GLM53_V10_RECOMPUTE"] = "off"
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29683")
os.environ.setdefault("V10_MASTER_PORT", "29683")
import torch.distributed as dist  # noqa: E402
if not dist.is_initialized():
    dist.init_process_group(backend="gloo", init_method="env://",
                            world_size=1, rank=0)
from megatron.core import parallel_state  # noqa: E402
if not parallel_state.model_parallel_is_initialized():
    parallel_state.initialize_model_parallel()

from test_v10_build import TINY_VC, _seed_params  # noqa: E402
from v10_model import build_v10_model  # noqa: E402
from v10_lora import apply_lora  # noqa: E402
from v10_mtp import patch_mtp_moe_sp_shard  # noqa: E402

model, cfg = build_v10_model(vc=dict(TINY_VC), device="cpu", mtp=True)
handled = apply_lora(model, r=8, alpha=16, scope="mtp")
_seed_params(model, seed=404)

# THE DELTA vs v3: the trainer's wrap order (build -> fill -> lora -> wrap)
n_wrap = patch_mtp_moe_sp_shard(model)
print(f"[v5] lora={len(handled)} targets; sp-shard wrap: {n_wrap} MoE layer(s)")

B, S = 1, 4096          # shard=S > chunk_rows=2048 -> the wrapped path ACTIVATES
V = TINY_VC["vocab_size"]
ids = torch.randint(1, V, (B, S))
pos = torch.zeros(B, S, dtype=torch.int64)
labels = torch.roll(ids, -1, dims=1)
mask = torch.ones(B, 1, S, S, dtype=torch.bool).tril()
out = model(input_ids=ids, position_ids=pos, labels=labels, attention_mask=mask)
loss = out[0] if isinstance(out, tuple) else out
val = loss.float().mean()
print(f"[v5] loss={val.item():.4f}")
val.backward()

print("[v5] per-target lora grads:")
shared_dead, ctrl_alive = True, False
for n, p in sorted(model.named_parameters()):
    if "lora_" not in n or not n.startswith("mtp."):
        continue
    g = p.grad
    gn = "None" if g is None else f"{g.norm():.4e}"
    dead = (g is None) or float(g.norm()) == 0.0
    short = n.replace("mtp.layers.0.", "")
    print(f"  {short:62s} grad={gn}")
    if "shared" in n and "lora_B" in n:
        shared_dead = shared_dead and dead
    if "lora_B" in n and "shared" not in n and not dead:
        ctrl_alive = True
print(f"[v5] {'*** LIVE SIGNATURE REPRODUCED (shared dead, others alive) ***' if (shared_dead and ctrl_alive) else 'shared lora_B grads ALIVE with wrap ON'}")
print("[v5] DONE")
