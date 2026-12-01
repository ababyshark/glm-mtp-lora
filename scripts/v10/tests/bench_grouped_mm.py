#!/usr/bin/env python
"""Perf smoke: the fused grouped op vs the per-expert python loop at the
REAL GLM-5.3-Flash MoE geometry (E=288, H=6144, f=2048).

Run inside the 92 container:
  PYTHONPATH=... python3 bench_grouped_mm.py
Timing only (no correctness — that's the A/B's job)."""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import v10_grouped_mm as gmm  # noqa: E402
from v10_grouped_mm import V10GroupedExpertsMM  # noqa: E402


def main():
    import torch_npu  # noqa: F401
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    E, H, f = 288, 6144, 2048
    T = int(os.environ.get("T", "32768"))
    class Cfg:
        pass
    c = Cfg()
    c.hidden_size = H
    c.moe_ffn_hidden_size = f
    c.tensor_model_parallel_size = 1
    c.params_dtype = torch.bfloat16
    c.activation_func_clamp_value = 10.0
    m = V10GroupedExpertsMM(E, c).to(dev)
    with torch.no_grad():
        m.w1.uniform_(-0.02, 0.02)
        m.w2.uniform_(-0.02, 0.02)
    m.w1.requires_grad_(False)
    m.w2.requires_grad_(False)
    # skewed routing: multinomial-ish counts summing to T
    torch.manual_seed(11)
    w = torch.rand(E)
    w[3] = 40.0                                 # one hot expert
    cnt = torch.multinomial(w, T, replacement=True)
    counts = torch.bincount(cnt, minlength=E)
    x = (torch.randn(T, H, dtype=torch.bfloat16) * 0.5).to(dev)
    probs = torch.rand(T, dtype=torch.bfloat16).to(dev)
    tpe = counts.to(dev)

    def bench(fn, n=5):
        fn()                                     # warmup
        torch.npu.synchronize()
        t0 = time.time()
        for _ in range(n):
            fn()
        torch.npu.synchronize()
        return (time.time() - t0) / n

    # 1) the fused module (op fwd + swiglu + op fwd)
    t_mm = bench(lambda: m(x, tpe, probs))
    # 2) the equivalent per-expert python loop (SequentialMLP-style math)
    def loop():
        gl = m._group_list(tpe, dev)
        tpe_c = torch.diff(
            gl, prepend=torch.zeros(1, dtype=gl.dtype, device=gl.device))
        s = 0
        outs = []
        for e in range(E):
            cc = int(tpe_c[e])
            if cc:
                y = x[s:s + cc] @ m.w1[e]
                gate, up = y.chunk(2, dim=-1)
                gate = gate.clamp(max=10.0)
                up = up.clamp(min=-10.0, max=10.0)
                inter = torch.nn.functional.silu(gate) * up
                inter = inter * probs[s:s + cc].to(inter.dtype).unsqueeze(-1)
                outs.append(inter @ m.w2[e])
                s += cc
        return torch.cat(outs)
    t_loop = bench(loop)
    # 3) the op alone (fwd, one fc)
    gl = m._group_list(tpe, dev)
    t_op = bench(lambda: gmm._grouped_mm(x, m.w1, gl))
    # 4) the dx backward alone
    xg = x.detach().clone().requires_grad_(True)
    def bwd():
        y = gmm._GroupedMMFn.apply(xg, m.w1, gl)
        y.backward(torch.ones_like(y))
    t_bwd = bench(bwd, n=3)
    print(f"[BENCH] E={E} H={H} f={f} T={T}")
    print(f"[BENCH] module(op x2+swiglu)={t_mm*1e3:.1f}ms  "
          f"loop(288-expert)={t_loop*1e3:.1f}ms  speedup={t_loop/t_mm:.2f}x")
    print(f"[BENCH] op-alone(fc1)={t_op*1e3:.1f}ms  "
          f"op-dx-bwd={t_bwd*1e3:.1f}ms")
    print(f"[BENCH] est per-layer fwd saving = {(t_loop-t_mm)*1e3:.1f}ms "
          f"x 46 layers = {(t_loop-t_mm)*46:.1f}s/step-fwd-half")


if __name__ == "__main__":
    main()
