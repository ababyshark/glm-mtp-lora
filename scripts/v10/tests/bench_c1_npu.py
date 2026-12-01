#!/usr/bin/env python3
"""NPU speed of the C1 legacy-exact backward form (real trainer shapes)."""
import time

import torch

torch.cuda.is_available = lambda: True
torch.cuda.current_device = torch.npu.current_device

dev = "npu"
H, CH, NK, DQ = 2, 256, 2050, 128
DTYPE = torch.bfloat16
torch.manual_seed(7)
S = 131072
h0, h1 = 0, H

k3 = torch.randn(H, S, DQ, dtype=DTYPE, device=dev)
g0 = torch.randint(0, S, (CH, NK), device=dev).to(torch.int64)
go = torch.randn(H, CH, NK, DQ, dtype=DTYPE, device=dev)
ar = torch.arange(h0, h1, device=dev)
ii = ar.view(-1, 1, 1).expand(H, CH, NK)
jj = g0.unsqueeze(0).expand(H, CH, NK)


def t(name, fn, n=8):
    fn()
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    print(f"OP {name:40s} {(time.time()-t0)/n*1000:8.1f} ms")


t("C1 bwd index_put_ expanded (legacy-exact)",
  lambda: torch.zeros_like(k3).index_put_(
      (ii, jj), go, accumulate=True))
t("C1b bwd index_put_ prealloc (reuse buffer)",
  lambda: torch.zeros(H, S, DQ, dtype=DTYPE, device=dev).index_put_(
      (ii, jj), go, accumulate=True))
idx_flat = (g0.reshape(1, -1) +
            (torch.arange(H, device=dev) * S).view(-1, 1)).reshape(-1)
t("C3 bwd index_add flat (non-bitwise ref)",
  lambda: torch.zeros(H * S, DQ, dtype=DTYPE, device=dev).index_add(
      0, idx_flat, go.reshape(-1, DQ)))
print("NPU-BWD-DONE")
