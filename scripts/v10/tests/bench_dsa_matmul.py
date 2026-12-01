#!/usr/bin/env python3
"""DSA chunk-body speedup candidate: einsum -> batched matmul (bitwise A/B).

The hot loop (v10_dsa._dsa_sparse_chunk) spends ~1.36s/chunk on NPU while
the actual contraction is ~microseconds: the einsum decomposition permutes
the [H, ch, nk, qk] fp32 operand (537MB at CH=256) repeatedly. The natural
batched-matmul forms need ZERO layout changes:

  scores = einsum('hcd,hcnd->hcn', qf, kg)  ==  matmul(kg, qf.unsqueeze(-1))
  out    = einsum('hcn,hcnd->hcd', probs, vg)
         ==  matmul(vg.transpose(-1, -2), probs.unsqueeze(-1))

This script, on .95's NPU (shapes from the crash forensics: H=2 tp-heads,
nk=2050, dq=qk=128, vd=128, CH=256):
  1. times the current body vs the matmul body (per chunk, 8 reps)
  2. checks fwd outputs + input grads BIT-IDENTICAL between the two
"""
import os
import sys
import time

import torch

# --- npu_shim (mcore-free standalone; pattern from launch_ce_gate.py) ---
torch.cuda.is_available = lambda: True
torch.cuda.current_device = torch.npu.current_device
torch.version.cuda = "11.8"
torch.utils.cpp_extension = None
try:
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
except Exception:
    pass
try:
    torch._dynamo.config.suppress_errors = True
except Exception:
    pass

dev = "npu"
H, CH, NK, DQ, VD = 2, 256, 2050, 128, 128
DTYPE = torch.bfloat16
torch.manual_seed(7)

# operands exactly as the trainer builds them
k3 = torch.randn(H, 131072, DQ, dtype=DTYPE, device=dev)     # [h, S, qk]
v3 = torch.randn(H, 131072, VD, dtype=DTYPE, device=dev)     # [h, S, vd]
q = torch.randn(CH, 1, H, DQ, dtype=DTYPE, device=dev)       # [ch, 1, h, d]
idx = torch.randint(0, 131072, (1, CH, NK), device=dev).to(torch.int32)
scale = DQ ** -0.5


def body_einsum(q_sl, k3, v3, g0, scale):
    qf = q_sl[:, 0].permute(1, 0, 2).float()             # [h, ch, d]
    nk = g0.shape[-1]
    kg = k3[:, g0].float()                               # [h, ch, n, d]
    scores = torch.einsum('hcd,hcnd->hcn', qf, kg) * scale
    probs = torch.softmax(scores, dim=-1).to(DTYPE)
    vg = v3[:, g0]                                       # [h, ch, n, vd]
    out = torch.einsum('hcn,hcnd->hcd', probs, vg)
    return out, kg, vg, probs, scores


def body_matmul(q_sl, k3, v3, g0, scale):
    qf = q_sl[:, 0].permute(1, 0, 2).float()             # [h, ch, d]
    kg = k3[:, g0].float()                               # [h, ch, n, d]
    scores = torch.matmul(kg, qf.unsqueeze(-1)).squeeze(-1) * scale
    probs = torch.softmax(scores, dim=-1).to(DTYPE)
    vg = v3[:, g0]                                       # [h, ch, n, vd]
    out = torch.matmul(vg.transpose(-1, -2),
                       probs.unsqueeze(-1)).squeeze(-1)
    return out, kg, vg, probs, scores


g0 = idx[0]                                              # [ch, nk]

# ---- timing (no grad) ----
def bench(fn, n=8):
    out = fn(q, k3, v3, g0, scale)
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn(q, k3, v3, g0, scale)
    torch.npu.synchronize()
    return (time.time() - t0) / n


t_e = bench(body_einsum)
t_m = bench(body_matmul)
print(f"CHUNK-TIME einsum={t_e*1000:.1f}ms matmul={t_m*1000:.1f}ms "
      f"speedup={t_e/t_m:.2f}x")

# per-fwd projection: 512 chunks x K=5 chain steps
print(f"FWD-PROJ einsum={512*t_e*5/60:.1f}min matmul={512*t_m*5/60:.1f}min")

# ---- bitwise fwd ----
o_e = body_einsum(q, k3, v3, g0, scale)[0]
o_m = body_matmul(q, k3, v3, g0, scale)[0]
same_fwd = torch.equal(o_e, o_m)
print("FWD-BITWISE", "PASS" if same_fwd else "FAIL",
      float((o_e.float() - o_m.float()).abs().max()))

# ---- bitwise grads ----
for tag, fn in (("einsum", body_einsum), ("matmul", body_matmul)):
    qc = q.clone().requires_grad_(True)
    kc = k3.clone().requires_grad_(True)
    vc = v3.clone().requires_grad_(True)
    out = fn(qc, kc, vc, g0, scale)[0]
    out.sum().backward()
    globals()[f"gq_{tag}"] = qc.grad
    globals()[f"gk_{tag}"] = kc.grad
    globals()[f"gv_{tag}"] = vc.grad

for name in ("gq", "gk", "gv"):
    a, b = globals()[f"{name}_einsum"], globals()[f"{name}_matmul"]
    print(f"GRAD-{name}-BITWISE",
          "PASS" if torch.equal(a, b) else "FAIL",
          float((a.float() - b.float()).abs().max()))
print("BENCH-DONE")
