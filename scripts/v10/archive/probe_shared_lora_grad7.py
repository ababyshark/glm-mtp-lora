#!/usr/bin/env python
"""Probe v7 (ledger #27, the FINAL discriminator): mirror the TRAINER's MTP
call path exactly (v10_trainer L420-448) under the LIVE replica config
(recompute=full + grouped-MM + SP wrap + frozen base + lora-only).

v6-arm-D died because the GPTModel labels path + frozen base detaches the
whole graph — the TRAINER never uses that path. The trainer calls:
  mtp_out = model.mtp(input_ids=..., position_ids=..., hidden_states=h_prev,
                      attention_mask=None, inference_params=None,
                      embedding=model.embedding)
  d_k = chunk(mtp_out)[-1]; logits = output_layer(d_k); CE -> backward
h_prev comes from the no-grad teacher fwd; here a random stand-in (alive/dead
is the question, not exact magnitudes).

If shared lora_B == 0 exactly here -> the checkpointed trainer path kills the
shared experts (THE live killer, minus TP16). If alive -> TP16 is the last
suspect standing.

  docker exec glm53-train-v104 bash -c 'PYTHONPATH=... GLM53_V10_PROBE_RECOMPUTE=full \
    GLM53_V10_GROUPED_MM=1 python3 probe_shared_lora_grad7.py'
"""
import os
import sys

import torch
import torch_npu  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
from launch_ce_gate import npu_shim  # noqa: E402
npu_shim()

ARM = (f"recompute={os.environ.get('GLM53_V10_PROBE_RECOMPUTE', 'full')} "
       f"mm={os.environ.get('GLM53_V10_GROUPED_MM', '1')}")
os.environ["GLM53_V10_RECOMPUTE"] = os.environ.get("GLM53_V10_PROBE_RECOMPUTE", "full")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29687")
os.environ.setdefault("V10_MASTER_PORT", "29687")
print(f"[v7] ARM: {ARM}", flush=True)

from test_v10_build import TINY_VC, _seed_params  # noqa: E402
from v10_model import build_v10_model  # noqa: E402
from v10_lora import apply_lora  # noqa: E402
from v10_mtp import patch_mtp_moe_sp_shard  # noqa: E402

model, cfg = build_v10_model(vc=dict(TINY_VC), device="npu", mtp=True)
handled = apply_lora(model, r=8, alpha=16, scope="mtp")
_seed_params(model, seed=404)
for n_, p_ in model.named_parameters():      # trainer's mtp-lora surface
    if "lora_" not in n_:
        p_.requires_grad_(False)
n_wrap = patch_mtp_moe_sp_shard(model)
print(f"[v7] npu dev={torch.npu.current_device()} lora={len(handled)} "
      f"wrap={n_wrap}", flush=True)

# ---- the TRAINER path (v10_trainer L420-448), tiny edition ----
B, S = 1, 4096
V = TINY_VC["vocab_size"]
H = TINY_VC["hidden_size"]
dev = f"npu:{torch.npu.current_device()}"
ids = torch.randint(1, V, (B, S)).to(dev)
pos = torch.zeros(B, S, dtype=torch.int64).to(dev)
with torch.no_grad():                        # teacher's h_prev stand-in
    h_prev = (torch.randn(S, B, H, dtype=torch.bfloat16,
                          device=dev) * 0.5)
# THE recompute-graph anchor (v10_trainer L384-386): mcore's full recompute
# drops no-grad inputs from autograd — without this the checkpointed MTP
# output is detached and backward is impossible (the R8 .34 04:10 contract).
h_prev = h_prev.detach().requires_grad_(True)
mtp_out = model.mtp(input_ids=ids, position_ids=pos,
                    hidden_states=h_prev, attention_mask=None,
                    inference_params=None, embedding=model.embedding)
d_k = torch.chunk(mtp_out, 1 + cfg.mtp_num_layers, dim=0)[-1]
n_pos = S - 1
logits, _ = model.output_layer(d_k[:n_pos])
lg = logits.float().reshape(n_pos, -1)
tgt = ids[0, 1:].reshape(-1)
ce = torch.nn.functional.cross_entropy(lg, tgt)
print(f"[v7] ce={ce.item():.4f}", flush=True)
ce.backward()

print("[v7] per-target lora grads:")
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
verdict = "*** LIVE SIGNATURE REPRODUCED (shared dead, others alive) ***" \
    if (shared_dead and ctrl_alive) else "shared lora_B grads ALIVE"
print(f"[v7] {ARM} -> {verdict}", flush=True)
print("[v7] DONE", flush=True)
