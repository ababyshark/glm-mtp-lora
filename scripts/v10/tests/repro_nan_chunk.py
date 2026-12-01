#!/usr/bin/env python3
"""Minimal repro: chunk body + custom Function + checkpoint -> NaN?"""
import torch

H, CH, NK, DQ, VD = 2, 64, 2050, 128, 128
S = 4096
DTYPE = torch.bfloat16
torch.manual_seed(3)


class _IdxSelGatherKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t3, g0, h0, h1):
        S_ = t3.shape[1]
        hoff = torch.arange(h0, h1, device=g0.device) * S_
        idx = (g0.reshape(1, -1) + hoff.view(-1, 1)).reshape(-1)
        out = t3.reshape(-1, t3.shape[-1]).index_select(0, idx) \
                 .view(h1 - h0, g0.shape[0], g0.shape[1], t3.shape[-1])
        ctx.save_for_backward(g0)
        ctx.dims = (h0, h1, tuple(t3.shape))
        return out

    @staticmethod
    def backward(ctx, go):
        g0, = ctx.saved_tensors
        h0, h1, tshape = ctx.dims
        g = torch.zeros(tshape, dtype=go.dtype, device=go.device)
        ar = torch.arange(h0, h1, device=g0.device)
        ii = ar.view(-1, 1, 1).expand(go.shape[0], go.shape[1],
                                      go.shape[2])
        jj = g0.unsqueeze(0).expand(go.shape[0], go.shape[1], go.shape[2])
        g.index_put_((ii, jj), go, accumulate=True)
        return g, None, None, None


def _fast(t3, g0, hsl):
    return _IdxSelGatherKV.apply(t3, g0, hsl.start, hsl.stop)


def chunk(q_sl, k3, v3, idx, i0, cend, hs, scale, v_dtype):
    sl = slice(i0, cend)
    ch = cend - i0
    gidx = torch.cat([idx[:, sl].clamp(min=0),
                      torch.zeros(1, ch, 1, dtype=idx.dtype,
                                  device=idx.device)], dim=-1)
    g0 = gidx[0]
    qf = q_sl[:, 0].permute(1, 0, 2).float()
    H = k3.shape[0]
    nk = g0.shape[-1]
    scores = torch.empty((H, ch, nk), dtype=torch.float32,
                         device=qf.device)
    out_blk = torch.empty((H, ch, k3.shape[-1] if v3 is k3 else VD),
                          dtype=v_dtype, device=qf.device)
    for h0 in range(0, H, hs):
        hsl = slice(h0, min(h0 + hs, H))
        kg = _fast(k3, g0, hsl).float()
        scores[hsl] = torch.einsum('hcd,hcnd->hcn', qf[hsl], kg) * scale
    probs = torch.softmax(scores, dim=-1).to(v_dtype)
    for h0 in range(0, H, hs):
        hsl = slice(h0, min(h0 + hs, H))
        vg = _fast(v3, g0, hsl)
        out_blk[hsl] = torch.einsum('hcn,hcnd->hcd', probs[hsl], vg)
    return out_blk


# ---- plain grad path ----
k3 = torch.randn(H, S, DQ, dtype=DTYPE, requires_grad=True)
v3 = torch.randn(H, S, VD, dtype=DTYPE, requires_grad=True)
q = torch.randn(CH, 1, H, DQ, dtype=DTYPE, requires_grad=True)
idx = torch.randint(0, S, (1, CH, NK - 1)).to(torch.int32)
out = chunk(q, k3, v3, idx, 0, CH, 1, DQ ** -0.5, DTYPE)
out.sum().backward()
print("PLAIN gk nan?", torch.isnan(k3.grad).any().item(),
      "gv nan?", torch.isnan(v3.grad).any().item(),
      "gq nan?", torch.isnan(q.grad).any().item())

# ---- checkpointed path (non-reentrant, like v2) ----
k3c = k3.detach().clone().requires_grad_(True)
v3c = v3.detach().clone().requires_grad_(True)
qc = q.detach().clone().requires_grad_(True)
outc = torch.utils.checkpoint.checkpoint(
    chunk, qc, k3c, v3c, idx, 0, CH, 1, DQ ** -0.5, DTYPE,
    use_reentrant=False)
outc.sum().backward()
print("CKPT-NR gk nan?", torch.isnan(k3c.grad).any().item(),
      "gv nan?", torch.isnan(v3c.grad).any().item(),
      "gq nan?", torch.isnan(qc.grad).any().item())

# ---- no_grad first pass then recompute (the mcore outer pattern) ----
k3d = k3.detach().clone().requires_grad_(True)
v3d = v3.detach().clone().requires_grad_(True)
qd = q.detach().clone().requires_grad_(True)
with torch.no_grad():
    _ = chunk(qd, k3d, v3d, idx, 0, CH, 1, DQ ** -0.5, DTYPE)
outd = torch.utils.checkpoint.checkpoint(
    chunk, qd, k3d, v3d, idx, 0, CH, 1, DQ ** -0.5, DTYPE,
    use_reentrant=False)
outd.sum().backward()
print("NOGRAD-FIRST gk nan?", torch.isnan(k3d.grad).any().item(),
      "gv nan?", torch.isnan(v3d.grad).any().item())

print("NAN-REPRO-DONE")
