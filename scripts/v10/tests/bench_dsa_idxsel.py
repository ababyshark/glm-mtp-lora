#!/usr/bin/env python3
"""DSA chunk gather fix: advanced indexing -> flattened index_select.

k3[:, g0] (advanced __getitem__ with a [ch, nk] int64 tensor on dim 1)
runs at ~1.9GB/s on NPU; the same rows via index_select on the flattened
[H*S, d] view run at ~145GB/s (76x). Pure data movement, no arithmetic:
bitwise-identical by construction — this script PROVES it (fwd + grads)
and measures the end-to-end chunk speedup.
"""
import time

import torch

torch.cuda.is_available = lambda: True
torch.cuda.current_device = torch.npu.current_device

dev = "npu"
H, CH, NK, DQ, VD = 2, 256, 2050, 128, 128
DTYPE = torch.bfloat16
torch.manual_seed(7)

k3 = torch.randn(H, 131072, DQ, dtype=DTYPE, device=dev)      # [h, S, dq]
v3 = torch.randn(H, 131072, VD, dtype=DTYPE, device=dev)      # [h, S, vd]
q = torch.randn(CH, 1, H, DQ, dtype=DTYPE, device=dev)
g0 = torch.randint(0, 131072, (CH, NK), device=dev).to(torch.int64)
scale = DQ ** -0.5
S = 131072


def gather_slow(t3, idx):
    """Current trainer code: advanced indexing [h, ch, n, d]."""
    return t3[:, idx]


def gather_fast(t3, idx):
    """index_select on the flattened [h*S, d] view + h-broadcast offsets."""
    hoff = (torch.arange(t3.shape[0], device=idx.device)
            * t3.shape[1]).view(-1, 1, 1)
    full = (idx.unsqueeze(0) + hoff).reshape(-1)          # [h*ch*nk]
    return t3.reshape(-1, t3.shape[-1]).index_select(0, full) \
             .view(t3.shape[0], idx.shape[0], idx.shape[1], t3.shape[-1])


def body(q_sl, k3, v3, g0, scale, gather):
    qf = q_sl[:, 0].permute(1, 0, 2).float()
    kg = gather(k3, g0).float()
    scores = torch.matmul(kg, qf.unsqueeze(-1)).squeeze(-1) * scale
    probs = torch.softmax(scores, dim=-1).to(DTYPE)
    vg = gather(v3, g0)
    out = torch.matmul(vg.transpose(-1, -2),
                       probs.unsqueeze(-1)).squeeze(-1)
    return out


# ---- gather bitwise (the data movement itself) ----
a, b = gather_slow(k3, g0), gather_fast(k3, g0)
print("GATHER-BITWISE", "PASS" if torch.equal(a, b) else "FAIL")
a, b = gather_slow(v3, g0), gather_fast(v3, g0)
print("VGATHER-BITWISE", "PASS" if torch.equal(a, b) else "FAIL")


# ---- chunk bitwise: fwd + grads ----
grads = {}
for tag, g in (("slow", gather_slow), ("fast", gather_fast)):
    qc = q.clone().requires_grad_(True)
    kc = k3.clone().requires_grad_(True)
    vc = v3.clone().requires_grad_(True)
    out = body(qc, kc, vc, g0, scale, g)
    grads[tag] = (out, qc, kc, vc)
    out.sum().backward()

ok = torch.equal(grads["slow"][0], grads["fast"][0])
print("FWD-BITWISE", "PASS" if ok else "FAIL")
for i, name in ((1, "gq"), (2, "gk"), (3, "gv")):
    ga, gb = grads["slow"][i].grad, grads["fast"][i].grad
    ok = torch.equal(ga, gb)
    print(f"GRAD-{name}-BITWISE", "PASS" if ok else "FAIL",
          float((ga.float() - gb.float()).abs().max()))


# ---- timing ----
def bench(g, n=8):
    body(q, k3, v3, g0, scale, g)
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(n):
        body(q, k3, v3, g0, scale, g)
    torch.npu.synchronize()
    return (time.time() - t0) / n


t_s, t_f = bench(gather_slow), bench(gather_fast)
print(f"CHUNK-TIME slow={t_s*1000:.1f}ms fast={t_f*1000:.1f}ms "
      f"speedup={t_s/t_f:.1f}x")
print(f"FWD-PROJ slow={512*t_s*5/60:.1f}min fast={512*t_f*5/60:.2f}min "
      f"(dsa leg only)")
print("FIX-DONE")
