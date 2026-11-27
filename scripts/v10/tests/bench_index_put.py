#!/usr/bin/env python3
"""Is index_put_ (the legacy gather-backward op) fast on NPU?"""
import time

import torch

torch.cuda.is_available = lambda: True
torch.cuda.current_device = torch.npu.current_device

dev = "npu"
H, CH, NK, DQ = 2, 256, 2050, 128
DTYPE = torch.bfloat16
torch.manual_seed(7)
S = 131072

k3 = torch.randn(H, S, DQ, dtype=DTYPE, device=dev)
g0 = torch.randint(0, S, (CH, NK), device=dev).to(torch.int64)
go = torch.randn(H, CH, NK, DQ, dtype=DTYPE, device=dev)


def t(name, fn, n=8):
    fn()
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    print(f"OP {name:34s} {(time.time()-t0)/n*1000:8.1f} ms")


t("fwd gather slow (advanced idx)",
  lambda: k3[:, g0])
t("fwd gather fast (index_select)",
  lambda: k3.reshape(-1, DQ).index_select(
      0, (g0.reshape(1, -1) +
          (torch.arange(H, device=dev)*S).view(-1, 1)).reshape(-1)))
t("bwd index_put_ accumulate (h0:h1, g0)",
  lambda: torch.zeros_like(k3).index_put_(
      (slice(0, H), g0), go, accumulate=True))
t("bwd index_add flat",
  lambda: torch.zeros(H*S, DQ, dtype=DTYPE, device=dev).index_add(
      0, g0.reshape(-1), go.reshape(-1, DQ)))
print("IPUT-DONE")
