#!/usr/bin/env python
"""V10GroupedExpertsMM tests — the fused-op grouped MoE.

CPU part: _grouped_mm is mocked with the per-group loop, validating
everything EXCEPT the op call itself: the op-pose plumbing (group_list
construction, weight layout), the swiglu/clamp/probs semantics vs the
SequentialMLP reference, the dx backward, and the frozen guard.

NPU part (--npu): the real torch_npu.npu_grouped_matmul vs the manual
loop — fwd tolerance + the dx backward. Run inside the 92 container:
  python3 test_v10_grouped_mm.py --npu
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import v10_grouped_mm as gmm  # noqa: E402
from v10_grouped_mm import V10GroupedExpertsMM  # noqa: E402


def _mock_grouped_mm(x, w, group_list):
    """CPU stand-in for the fused op: y[t] = x[t] @ w[g(t)] — the op's
    convention (w [E, k, n], x.K == w.dim1). group_list = cumulative ends
    (type 0)."""
    out = x.new_empty((x.shape[0], w.shape[2]))
    tpe = torch.diff(
        group_list,
        prepend=torch.zeros(1, dtype=group_list.dtype,
                            device=group_list.device))
    s = 0
    for e in range(w.shape[0]):
        c = int(tpe[e])
        if c:
            out[s:s + c] = x[s:s + c] @ w[e]
            s += c
    assert s == x.shape[0]
    return out


def _ref_experts(x, counts, w1, w2, probs=None, clamp=10.0):
    """The manual per-expert loop = SequentialMLP semantics (w [in, out])."""
    outs = []
    s = 0
    for e, c in enumerate(counts):
        xe = x[s:s + c]
        y = xe @ w1[e]
        gate, up = y.chunk(2, dim=-1)
        gate = gate.clamp(max=clamp)
        up = up.clamp(min=-clamp, max=clamp)
        inter = torch.nn.functional.silu(gate) * up
        if probs is not None:
            inter = inter * probs[s:s + c].unsqueeze(-1)
        outs.append(inter @ w2[e])
        s += c
    return torch.cat(outs)


def _mod(E=4, H=20, f=8, tp=1):
    class Cfg:
        pass
    c = Cfg()
    c.hidden_size = H
    c.moe_ffn_hidden_size = f
    c.tensor_model_parallel_size = tp
    c.params_dtype = torch.float32          # CPU math in fp32 (NPU: bf16)
    c.activation_func_clamp_value = 10.0
    torch.manual_seed(3)
    m = V10GroupedExpertsMM(E, c)
    with torch.no_grad():
        m.w1.normal_(0, 0.02)
        m.w2.normal_(0, 0.02)
    m.w1.requires_grad_(False)
    m.w2.requires_grad_(False)
    return m


def test_forward_matches_manual_loop():
    m = _mod()
    counts = [3, 0, 5, 2]                    # includes an EMPTY expert
    T = sum(counts)
    x = torch.randn(T, 20, dtype=torch.float32)
    probs = torch.rand(T, dtype=torch.float32)
    orig = gmm._grouped_mm
    gmm._grouped_mm = _mock_grouped_mm
    try:
        out, bias = m(x, torch.tensor(counts), probs)
    finally:
        gmm._grouped_mm = orig
    ref = _ref_experts(x, counts, m.w1, m.w2, probs)
    assert bias is None
    # atol covers fp32 matmul layout-order noise (~1e-8 observed)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_group_list_cumulative_ends():
    m = _mod()
    tpe = torch.tensor([3, 0, 5, 2])
    gl = m._group_list(tpe, torch.device("cpu"))
    assert gl.dtype == torch.int64
    assert gl.tolist() == [3, 3, 8, 10]      # non-decreasing, empty = repeat


def test_backward_dx():
    """The custom Function's dx = dy @ w_e (mock op) — vs the reference."""
    m = _mod()
    counts = [2, 3, 0, 1]
    T = sum(counts)
    x = torch.randn(T, 20, dtype=torch.float32, requires_grad=True)
    orig = gmm._grouped_mm
    gmm._grouped_mm = _mock_grouped_mm
    try:
        gl = m._group_list(torch.tensor(counts), x.device)
        y = gmm._GroupedMMFn.apply(x, m.w1, gl)
        w = torch.randn_like(y)
        y.backward(w)
        dx = x.grad.clone()
    finally:
        gmm._grouped_mm = orig
    # reference: y = x @ w1[e] -> dx[t] = w[t] @ w1[g(t)]^T
    x3 = x.detach().clone().requires_grad_(True)
    y3 = _mock_grouped_mm(x3, m.w1, gl)
    y3.backward(w)
    torch.testing.assert_close(dx, x3.grad, rtol=1e-5, atol=1e-5)


def test_frozen_guard():
    m = _mod()
    m.w1.requires_grad_(True)                # full-param MTP scenario
    try:
        m(torch.randn(4, 20), torch.tensor([1, 1, 1, 1]))
        raised = False
    except RuntimeError as e:
        raised = "FROZEN" in str(e)
    assert raised, "full-param experts must be rejected on the fused path"


def test_spec_wiring_priority():
    """mm_enabled() flag logic (priority over the pad+bmm knob)."""
    old_mm = os.environ.get("GLM53_V10_GROUPED_MM")
    old_g = os.environ.get("GLM53_V10_GROUPED")
    try:
        os.environ["GLM53_V10_GROUPED_MM"] = "1"
        os.environ["GLM53_V10_GROUPED"] = "1"
        assert gmm.mm_enabled() is True
        os.environ.pop("GLM53_V10_GROUPED_MM")
        assert gmm.mm_enabled() is False
    finally:
        for k, v in (("GLM53_V10_GROUPED_MM", old_mm),
                     ("GLM53_V10_GROUPED", old_g)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _npu_ab():
    """The real op vs the manual loop (fwd + dx), NPU."""
    import torch_npu  # noqa: F401
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    E, H, f = 8, 512, 128                    # 2f=256 != H (non-degenerate)
    class Cfg:
        pass
    c = Cfg()
    c.hidden_size = H
    c.moe_ffn_hidden_size = f
    c.tensor_model_parallel_size = 1
    c.params_dtype = torch.bfloat16
    c.activation_func_clamp_value = 10.0
    torch.manual_seed(7)
    m = V10GroupedExpertsMM(E, c).to(dev)
    with torch.no_grad():
        m.w1.normal_(0, 0.02)
        m.w2.normal_(0, 0.02)
    m.w1.requires_grad_(False)
    m.w2.requires_grad_(False)
    counts = [64, 0, 128, 33, 17, 1, 200, 41]
    T = sum(counts)
    x = (torch.randn(T, H, dtype=torch.bfloat16) * 0.5).to(dev)
    probs = torch.rand(T, dtype=torch.bfloat16).to(dev)
    out, _ = m(x, torch.tensor(counts), probs)
    xf, w1f, w2f, pf = (x.float().cpu(), m.w1.float().cpu(),
                        m.w2.float().cpu(), probs.float().cpu())
    ref = _ref_experts(xf, counts, w1f, w2f, pf)
    md = (out.float().cpu() - ref).abs().max().item()
    scale = ref.abs().max().item()
    print(f"[NPU-AB] fwd maxdiff={md:.3e} scale={scale:.3e} "
          f"rel={md / max(scale, 1e-9):.3e}")
    assert md / max(scale, 1e-9) < 3e-2, "fwd tolerance breach"
    # dx backward: y = x @ w1[e] -> dx = dy @ w1[e]^T
    xg = x.detach().clone().requires_grad_(True)
    y = gmm._GroupedMMFn.apply(xg, m.w1,
                               m._group_list(torch.tensor(counts), dev))
    y.backward(torch.ones_like(y))
    dx = xg.grad.float().cpu()
    x2 = xf.clone().requires_grad_(True)
    y2 = _mock_grouped_mm(x2, w1f,
                          torch.tensor([64, 64, 192, 225, 242, 243, 443, 484]))
    y2.sum().backward()
    mdg = (dx - x2.grad).abs().max().item()
    print(f"[NPU-AB] dx maxdiff={mdg:.3e}")
    assert mdg < 5e-2, "dx tolerance breach"
    print("NPU-AB-PASS")


if __name__ == "__main__":
    if "--npu" in sys.argv:
        _npu_ab()
    else:
        test_forward_matches_manual_loop()
        test_group_list_cumulative_ends()
        test_backward_dx()
        test_frozen_guard()
        test_spec_wiring_priority()
        print("CPU-PASS 5/5")
