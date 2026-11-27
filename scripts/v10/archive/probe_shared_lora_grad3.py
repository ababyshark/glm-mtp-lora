#!/usr/bin/env python
"""Probe v3 (ledger #27): the FULL real MTP block on CPU.

test_v10_mtp's recipe (build_v10_model(mtp=True) + _seed_params + the
GPTModel labels path) + apply_lora(scope='mtp') = the exact V10.5 injection.
This covers everything v2 could not: the real MoELayer (router + dispatcher +
experts + shared experts) inside the real MultiTokenPredictionLayer, driven
through the real model forward + MTP loss.

Live signature = shared fc1/fc2 lora_B == 0 exactly, others alive.
If v3 reproduces it on CPU -> the bug is model-build-level, debuggable here.
If v3 alive -> remaining live-only factors: bf16 / NPU / TP16 / MM experts.

Run in the training container:
  docker exec -e PYTHONPATH=/data/v104/mcore0182-src glm53-train-v104 \
    python3 scripts/v10/tests/probe_shared_lora_grad3.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

# cpu_env equivalent (test_v10_build.cpu_env) — v4 mode: RECOMPUTE=full
# (env GLM53_V10_PROBE_RECOMPUTE) turns ON the mcore RNG-tracker checkpoint,
# the LAST CPU-representable live-run factor. v3 (off) = all targets alive.
torch.cuda.current_device = lambda: "cpu"
os.environ["GLM53_V10_RECOMPUTE"] = os.environ.get("GLM53_V10_PROBE_RECOMPUTE", "off")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29681")
os.environ.setdefault("V10_MASTER_PORT", "29681")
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

model, cfg = build_v10_model(vc=dict(TINY_VC), device="cpu", mtp=True)
handled = apply_lora(model, r=8, alpha=16, scope="mtp")
print(f"[v3] injected {len(handled)} lora targets")
_seed_params(model, seed=404)

B, S = 2, 16
V = TINY_VC["vocab_size"]
ids = torch.randint(1, V, (B, S))
pos = torch.zeros(B, S, dtype=torch.int64)
labels = torch.roll(ids, -1, dims=1)
mask = torch.ones(B, 1, S, S, dtype=torch.bool).tril()
out = model(input_ids=ids, position_ids=pos, labels=labels, attention_mask=mask)
loss = out[0] if isinstance(out, tuple) else out
val = loss.float().mean()
print(f"[v3] loss={val.item():.4f}")
val.backward()

print("[v3] per-target lora grads:")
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
print(f"[v3] {'*** LIVE SIGNATURE REPRODUCED (shared dead, others alive) ***' if (shared_dead and ctrl_alive) else 'shared lora_B grads ALIVE on CPU'}")
print("[v3] DONE")
