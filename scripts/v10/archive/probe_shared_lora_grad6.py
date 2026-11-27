#!/usr/bin/env python
"""Probe v6 (ledger #27, the pause-window NPU verdict): the live-run factors
on REAL NPU — bf16 params, npu ops, the mcore RNG-tracker checkpoint
(recompute=full), and the V11 grouped-MM experts class.

Four arms (one process per arm, env-gated — run sequentially per
docs/V10_PAUSE_WINDOW.md §2):
  A  RECOMPUTE=off  MM=0   — v3/v5 baseline transplanted to NPU
  B  RECOMPUTE=full MM=0   — + mcore checkpoint w/ RNG tracker
  C  RECOMPUTE=off  MM=1   — + V10GroupedExpertsMM routed experts
  D  RECOMPUTE=full MM=1   — the FULL live replica (TP16 aside)

S=4096 keeps patch_mtp_moe_sp_shard's chunk path ACTIVE (as live).
Verdict rule: shared lora_B == 0.0 exactly while others alive = the live
signature; whichever arm first shows it owns the kill.

Run (training STOPPED, cards free):
  docker exec glm53-train-v104 python3 scripts/v10/tests/probe_shared_lora_grad6.py
  # arms via env: GLM53_V10_PROBE_RECOMPUTE=off|full GLM53_V10_GROUPED_MM=0|1
"""
import os
import sys

import torch
import torch_npu  # noqa: F401  # FIRST: registers npu device + ops

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

# the trainer's init order (v10_trainer L571-574): set_device -> npu_shim.
# The shim routes torch.cuda.* (incl. the RNG tracker's get/set_rng_state)
# to npu — WITHOUT it mcore's save_loss_to_tracker / CheckpointFunction die
# with "Torch not compiled with CUDA enabled" (docker-exec has no entrypoint
# env; torch_npu does NOT auto-alias in this container).
torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
from launch_ce_gate import npu_shim  # noqa: E402
npu_shim()

ARM = (f"recompute={os.environ.get('GLM53_V10_PROBE_RECOMPUTE', 'off')} "
       f"mm={os.environ.get('GLM53_V10_GROUPED_MM', '0')}")
os.environ["GLM53_V10_RECOMPUTE"] = os.environ.get("GLM53_V10_PROBE_RECOMPUTE", "off")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29685")
os.environ.setdefault("V10_MASTER_PORT", "29685")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("RANK", "0")
print(f"[v6] ARM: {ARM}", flush=True)

from test_v10_build import TINY_VC, _seed_params  # noqa: E402
from v10_model import build_v10_model  # noqa: E402
from v10_lora import apply_lora  # noqa: E402
from v10_mtp import patch_mtp_moe_sp_shard  # noqa: E402

model, cfg = build_v10_model(vc=dict(TINY_VC), device="npu", mtp=True)
handled = apply_lora(model, r=8, alpha=16, scope="mtp")
_seed_params(model, seed=404)
# mirror the trainer's mtp-lora surface: base frozen, only lora trainable
# (also satisfies V10GroupedExpertsMM's frozen-routed-experts guard)
for n_, p_ in model.named_parameters():
    if "lora_" not in n_:
        p_.requires_grad_(False)
n_wrap = patch_mtp_moe_sp_shard(model)
print(f"[v6] npu dev={torch.npu.current_device()} lora={len(handled)} "
      f"wrap={n_wrap} dtype={next(model.parameters()).dtype}", flush=True)

B, S = 1, 4096
V = TINY_VC["vocab_size"]
dev = f"npu:{torch.npu.current_device()}"
ids = torch.randint(1, V, (B, S)).to(dev)
pos = torch.zeros(B, S, dtype=torch.int64).to(dev)
labels = torch.roll(ids, -1, dims=1)
mask = torch.ones(B, 1, S, S, dtype=torch.bool).tril().to(dev)
out = model(input_ids=ids, position_ids=pos, labels=labels, attention_mask=mask)
loss = out[0] if isinstance(out, tuple) else out
val = loss.float().mean()
print(f"[v6] loss={val.item():.4f}", flush=True)
val.backward()

print("[v6] per-target lora grads:")
shared_dead, ctrl_alive = True, False
for n, p in sorted(model.named_parameters()):
    if "lora_" not in n or not n.startswith("mtp."):
        continue
    g = p.grad
    gn = "None" if g is None else f"{g.float().norm().item():.4e}"
    dead = (g is None) or float(g.float().norm()) == 0.0
    short = n.replace("mtp.layers.0.", "")
    print(f"  {short:62s} grad={gn}", flush=True)
    if "shared" in n and "lora_B" in n:
        shared_dead = shared_dead and dead
    if "lora_B" in n and "shared" not in n and not dead:
        ctrl_alive = True
verdict = "*** LIVE SIGNATURE REPRODUCED ***" if (shared_dead and ctrl_alive) \
    else "shared lora_B grads ALIVE"
print(f"[v6] {ARM} -> {verdict}", flush=True)
print("[v6] DONE", flush=True)
