"""V11 grouped MoE experts — npu_grouped_matmul fwd + custom dx backward.

Ledger #22's real fix (the V10 hangover): V10GroupedExperts (pad+bmm) is
bitwise-correct but 15-20% SLOWER than the sequential loop — the pad/
gather/scatter workspace traffic beats the saved launches. This module
subclasses it and swaps ONLY the fc matmul:

  _grouped_fc: pad+bmm  ->  npu_grouped_matmul (the CANN fused op)

Op pose (probed 2026-11-27 on 910_9391, torch_npu 2.10/CANN 9.2.1):
    torch_npu.npu_grouped_matmul(
        x=[x],               # Tensor[] — BOTH x and weight are LISTS
        weight=[w],          # Tensor[] — the 3D [E, k, n] inside one list
        split_item=3,        # single fused output tensor
        group_list_type=0,   # group_list = cumulative ENDS (non-decreasing,
                             # empty groups = repeated values)
        group_type=0,        # split-M: the x rows grouped
        group_list=gl)[0]    # [E] int64 tensor
  WEIGHT LAYOUT: [E, k, n] (y = x @ w — the op checks x.dim1 == w.dim1) —
  the SAME [in, out] transposed storage as V10GroupedExperts, so the fill
  path (flush_grouped) is IDENTICAL for both variants.

Backward: the bare op has NO registered backward (2026-11-20 probe:
x.grad=None). _GroupedMMFn supplies dx = dy @ w_e^T via the SAME op on
the transposed VIEW (w.transpose(1,2) = [E, n, k], exactly the op's
convention); a per-group matmul loop is the fallback when the kernel
rejects the non-contiguous view. dw is NOT implemented — under MTP-LoRA
the routed experts are FROZEN (v10_lora.py: routed experts never adapted;
step-1 GRAD AUDIT mtp-grads=0). Full-param MTP runs must use the pad+bmm
path (GLM53_V10_GROUPED=1).

Numerics: the op's reduction order differs from the per-expert loop ->
tolerance-class (NOT bitwise). Gates: CPU suite (mock op, bitwise vs the
reference loop) + NPU A/B (fwd/dx maxdiff) + the step-1 cce/cacc canary
(vs 3.523/0.331 baseline) once training restarts.

Env: GLM53_V10_GROUPED_MM=1 selects this class in BOTH the main stack
(v10_model.build_layer_specs) and the MTP block (v10_mtp.build_mtp_block_
spec); takes priority over GLM53_V10_GROUPED=1.
"""
import os

import torch

from v10_grouped_experts import V10GroupedExperts


def mm_enabled():
    """Env knob GLM53_V10_GROUPED_MM=1: swap the pad+bmm experts for the
    fused npu_grouped_matmul variant. Takes priority over the pad+bmm
    knob (GLM53_V10_GROUPED=1)."""
    return os.environ.get("GLM53_V10_GROUPED_MM", "0") == "1"


def _grouped_mm(x, w, group_list):
    """One npu_grouped_matmul call in the probed pose (see module doc).

    x [T, k] contiguous; w [E, k, n]; group_list [E] int64 cumulative
    ends. Returns [T, n]. nn.Parameter must be unwrapped — the op's
    pybind cast rejects Parameter instances.
    """
    import torch_npu
    if isinstance(w, torch.nn.Parameter):
        w = w.detach()                       # plain view, same storage
    return torch_npu.npu_grouped_matmul(
        x=[x], weight=[w], split_item=3, group_list_type=0, group_type=0,
        group_list=group_list)[0]


class _GroupedMMFn(torch.autograd.Function):
    """The differentiable wrapper: op fwd, op-with-transposed-w dx bwd."""

    @staticmethod
    def forward(ctx, x, w, group_list):
        ctx.save_for_backward(w, group_list)
        y = _grouped_mm(x, w, group_list)
        return y

    @staticmethod
    def backward(ctx, dy):
        w, group_list = ctx.saved_tensors
        dy = dy.contiguous()
        E, k, n = w.shape
        if dy.shape[-1] != n:
            raise RuntimeError(
                f"_GroupedMMFn.backward: dy {tuple(dy.shape)} incompatible "
                f"with w {tuple(w.shape)}")
        wT = w.transpose(1, 2)                       # [E, n, k] view
        try:
            dx = _grouped_mm(dy, wT, group_list)
            return dx, None, None
        except Exception:
            pass
        dx = dy.new_empty((dy.shape[0], k))
        tpe = torch.diff(
            group_list,
            prepend=torch.zeros(1, dtype=group_list.dtype,
                                device=group_list.device))
        s = 0
        for e in range(E):
            c = int(tpe[e])
            if c:
                dx[s:s + c] = dy[s:s + c] @ wT[e]
                s += c
        return dx, None, None


class V10GroupedExpertsMM(V10GroupedExperts):
    """Drop-in for SequentialMLP (EP=1, all experts local) — the fused-op
    variant of V10GroupedExperts. Weights/layout/fill identical; ONLY the
    fc matmul swaps pad+bmm -> the op."""

    def _group_list(self, tokens_per_expert, device):
        """[E] int64 cumulative ends on `device` (type-0 contract)."""
        tpe = tokens_per_expert.to(device=device, dtype=torch.int64)
        return torch.cumsum(tpe, dim=0)

    def _grouped_fc(self, x, w, tokens_per_expert):
        """x [T, in] -> per-expert x @ w_e -> [T, out] via the fused op."""
        gl = self._group_list(tokens_per_expert, x.device)
        x = x.contiguous() if not x.is_contiguous() else x
        return _GroupedMMFn.apply(x, w, gl)

    def forward(self, permuted_local_hidden_states, tokens_per_expert,
                permuted_probs=None, **kwargs):
        if self.w1.requires_grad or self.w2.requires_grad:
            # dw not implemented on the fused path (the op's dw form is
            # rejected by aclnnGroupedMatmulV5, ledger #22) — full-param
            # MTP runs must use the pad+bmm path instead.
            raise RuntimeError(
                "V10GroupedExpertsMM requires FROZEN routed experts "
                "(MTP-LoRA). For full-param MTP set GLM53_V10_GROUPED=1 "
                "and unset GLM53_V10_GROUPED_MM.")
        return super().forward(permuted_local_hidden_states,
                               tokens_per_expert, permuted_probs, **kwargs)
