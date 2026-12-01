#!/usr/bin/env python3
"""Op-by-op dissection of the DSA chunk body (find the 557ms owner)."""
import time

import torch

torch.cuda.is_available = lambda: True
torch.cuda.current_device = torch.npu.current_device

dev = "npu"
H, CH, NK, DQ, VD = 2, 256, 2050, 128, 128
DTYPE = torch.bfloat16
torch.manual_seed(7)

k3 = torch.randn(H, 131072, DQ, dtype=DTYPE, device=dev)
v3 = torch.randn(H, 131072, VD, dtype=DTYPE, device=dev)
qf = torch.randn(H, CH, DQ, dtype=torch.float32, device=dev)
g0 = torch.randint(0, 131072, (CH, NK), device=dev).to(torch.int64)
scale = DQ ** -0.5


def t(name, fn, n=8):
    fn()
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    ms = (time.time() - t0) / n * 1000
    print(f"OP {name:28s} {ms:8.1f} ms")
    return ms


tot = 0
tot += t("gather kg (bf16 idx)", lambda: k3[:, g0])
kg = k3[:, g0]
tot += t("cast kg -> fp32", lambda: kg.float())
kgf = kg.float()
tot += t("matmul scores", lambda: torch.matmul(kgf, qf.unsqueeze(-1)))
sc = torch.matmul(kgf, qf.unsqueeze(-1)).squeeze(-1)
tot += t("softmax fp32", lambda: torch.softmax(sc, dim=-1))
probs = torch.softmax(sc, dim=-1).to(DTYPE)
tot += t("gather vg (bf16)", lambda: v3[:, g0])
vg = v3[:, g0]
tot += t("cast vg -> fp32", lambda: vg.float())
vgf = vg.float()
tot += t("matmul out", lambda: torch.matmul(vgf.transpose(-1, -2),
                                            probs.unsqueeze(-1)))
# variants
tot2 = 0
tot2 += t("VAR gather idx_select flat",
          lambda: k3.reshape(-1, DQ)[g0.reshape(-1)].view(H, CH, NK, DQ)
          if False else k3[0][g0])
tot2 += t("VAR contiguous softmax",
          lambda: torch.softmax(sc.contiguous(), dim=-1))
print(f"TOTAL-CORE {tot:.1f} ms (variants {tot2:.1f})")
print("DISECT-DONE")
