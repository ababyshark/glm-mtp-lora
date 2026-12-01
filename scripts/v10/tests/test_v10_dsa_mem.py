#!/usr/bin/env python
"""V10.5-memfix gate (2026-11-27): the h-sliced gather/einsum in
V10DSAAttention's sparse path must be BIT-IDENTICAL to the legacy
single-shot path, and still match the dense oracle within the
historical tolerance.

Why: the legacy line `kg = k3[:, gidx[0]].float()` materialized
[h, ch, nk, qk] in one shot (~1.5G transient: bf16 gather ~0.5G +
fp32 cast ~1.0G) and OOM'd the 61G die in the backward recompute
(96 Arm-1 run, 2026-11-26 16:55). The fix slices the gather/cast/
einsum over the head axis — a pure batching axis — so every output
element keeps its exact operand values and reduction order.

A/B method: import the OLD implementation from
GLM53_V10_DSA_OLD_PATH (default /data/v104/v10_dsa_orig.py — the
pre-fix deployed copy) and the NEW from the live package; identical
state_dict, identical inputs, sparse path forced, then
torch.equal (bitwise) across ragged/regular chunk sizes and
HSLICE settings.

Run (container, 96 or 95):
  PYTHONPATH=/data/v104/mcore0182-src \
    python3 -m pytest scripts/v10/tests/test_v10_dsa_mem.py -q
"""
import importlib.util
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope="module")
def cpu_env():
    _orig = torch.cuda.current_device
    torch.cuda.current_device = lambda: "cpu"
    os.environ["GLM53_V10_RECOMPUTE"] = "off"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29681")
    os.environ.setdefault("V10_MASTER_PORT", "29681")
    import torch.distributed as dist
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", init_method="env://",
                                world_size=1, rank=0)
    from megatron.core import parallel_state
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel()
    yield
    torch.cuda.current_device = _orig


TINY_VC = dict(
    hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
    q_lora_rank=32, kv_lora_rank=16,
    qk_nope_head_dim=8, qk_rope_head_dim=0, qk_head_dim=8, v_head_dim=8,
    intermediate_size=128, moe_intermediate_size=32,
    n_routed_experts=4, num_experts_per_tok=2, routed_scaling_factor=2.5,
    first_k_dense_replace=1, swiglu_limit=10.0, rms_norm_eps=1e-5,
    index_topk=8, index_n_heads=2, index_head_dim=4, index_kpool=2,
    index_kpool_always_select_tail=True,
    hc_mult=2, hc_eps=1e-6, hc_sinkhorn_iters=5,
    vocab_size=128, num_nextn_predict_layers=1,
    layer_types=["linear_attention", "deepseek_sparse_attention"],
    mlp_layer_types=["dense", "moe"],
    linear_attn_config=dict(num_heads=2, head_dim=8, short_conv_kernel_size=4,
                            gate_lower_bound=-5.0),
    n_shared_experts=1,
)


def _make_cfg():
    from v10_model import v10_transformer_config
    return v10_transformer_config(TINY_VC, num_layers=len(TINY_VC["layer_types"]))


def _seed_params(module, seed=11):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            if p.dtype.is_floating_point:
                p.normal_(0.0, 0.02)
        for b in module.buffers():
            if b.dtype.is_floating_point and not b.all().isfinite():
                b.normal_(0.0, 0.01)


def _load_old_module():
    old_path = os.environ.get(
        "GLM53_V10_DSA_OLD_PATH", "/data/v104/v10_dsa_orig.py")
    spec = importlib.util.spec_from_file_location("v10_dsa_orig", old_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v10_dsa_orig"] = mod
    spec.loader.exec_module(mod)
    return mod


def _attn_pair():
    """(old, new) V10DSAAttention with IDENTICAL weights."""
    import v10_dsa as new_mod
    old_mod = _load_old_module()
    cfg = _make_cfg()
    torch.manual_seed(53)
    attn_new = new_mod.V10DSAAttention(cfg, layer_number=2)
    attn_old = old_mod.V10DSAAttention(cfg, layer_number=2)
    attn_old.load_state_dict(attn_new.state_dict())
    attn_old.eval()
    attn_new.eval()
    return attn_old, attn_new


def _sparse_fwd(attn, x, chunk, hslice=None):
    os.environ["GLM53_V10_DSA_SPARSE_MIN"] = "1"
    os.environ["GLM53_V10_ATTN_CHUNK"] = str(chunk)
    if hslice is not None:
        os.environ["GLM53_V10_DSA_HSLICE"] = str(hslice)
    with torch.no_grad():
        out, _ = attn(x)
    return out


@pytest.mark.parametrize("chunk", [17, 64, 128])
def test_memfix_bitwise_vs_legacy(cpu_env, chunk):
    """The h-sliced path is BIT-IDENTICAL to the legacy single-shot
    gather/einsum on identical weights and inputs."""
    attn_old, attn_new = _attn_pair()
    torch.manual_seed(71)
    x = torch.randn(96, 1, TINY_VC["hidden_size"], dtype=torch.bfloat16)
    out_old = _sparse_fwd(attn_old, x, chunk)          # legacy (no HSLICE)
    out_new = _sparse_fwd(attn_new, x, chunk, hslice=1)
    assert out_old.shape == out_new.shape
    assert torch.equal(out_old, out_new), \
        f"NOT bitwise-equal at chunk={chunk}: " \
        f"max|d|={(out_old.float() - out_new.float()).abs().max()}"


@pytest.mark.parametrize("hslice", [1, 2, 0])
def test_memfix_hslice_variants(cpu_env, hslice):
    """All slice widths agree bitwise with each other (HS=0 = legacy
    single-shot through the NEW code)."""
    attn_old, attn_new = _attn_pair()
    torch.manual_seed(73)
    x = torch.randn(80, 1, TINY_VC["hidden_size"], dtype=torch.bfloat16)
    out_ref = _sparse_fwd(attn_new, x, 64, hslice=0)   # legacy route
    out_v = _sparse_fwd(attn_new, x, 64, hslice=hslice)
    assert torch.equal(out_ref, out_v), f"HS={hslice} drifted"


def test_memfix_dense_oracle(cpu_env):
    """New sparse path still matches the dense-with-mask oracle within
    the historical tolerance (test_dsa_sparse_matches_dense convention).

    Runs in a SUBPROCESS: the dense path (untouched by the memfix) has a
    known process-history sensitivity (scatter race → all -inf rows →
    softmax NaN, per v10_dsa's own 2026-11-19 probe note) when earlier
    tests in the same process have left env/module state; a fresh
    interpreter is the only hermetic context for the oracle.
    """
    import subprocess
    code = (
        "import sys; sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
        "import torch\n"
        "torch.cuda.current_device = lambda: 'cpu'\n"
        "os_ = __import__('os')\n"
        "os_.environ['GLM53_V10_RECOMPUTE'] = 'off'\n"
        "os_.environ.setdefault('MASTER_ADDR', '127.0.0.1')\n"
        "os_.environ['MASTER_PORT'] = '29689'  # NOT inherited (EADDRINUSE)\n"
        "import torch.distributed as dist\n"
        "if not dist.is_initialized():\n"
        "    dist.init_process_group(backend='gloo', "
        "init_method='env://', world_size=1, rank=0)\n"
        "from megatron.core import parallel_state\n"
        "if not parallel_state.model_parallel_is_initialized():\n"
        "    parallel_state.initialize_model_parallel()\n"
        "import v10_dsa\n"
        "from test_v10_dsa_mem import TINY_VC, _make_cfg\n"
        "cfg = _make_cfg()\n"
        "torch.manual_seed(53)\n"
        "attn = v10_dsa.V10DSAAttention(cfg, layer_number=2)\n"
        "attn.eval()\n"
        "torch.manual_seed(77)\n"
        "x = torch.randn(96, 1, TINY_VC['hidden_size'], "
        "dtype=torch.bfloat16)\n"
        "os_.environ['GLM53_V10_DSA_SPARSE_MIN'] = str(1 << 30)\n"
        "with torch.no_grad():\n"
        "    out_dense, _ = attn(x)\n"
        "os_.environ['GLM53_V10_DSA_SPARSE_MIN'] = '1'\n"
        "os_.environ['GLM53_V10_ATTN_CHUNK'] = '17'\n"
        "os_.environ['GLM53_V10_DSA_HSLICE'] = '1'\n"
        "with torch.no_grad():\n"
        "    out_sparse, _ = attn(x)\n"
        "d = (out_dense.float() - out_sparse.float()).abs()\n"
        "print('MAXDIFF', d.max().item())\n"
    ) % (V10, HERE)
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True, timeout=300)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    assert r.returncode == 0, f"subprocess failed: {tail}"
    maxdiff = None
    for line in r.stdout.splitlines():
        if line.startswith("MAXDIFF"):
            maxdiff = float(line.split()[1])
    assert maxdiff is not None, f"no MAXDIFF in output: {tail}"
    assert maxdiff <= 2e-2, f"dense oracle drifted: max|d|={maxdiff}"


def test_memfix_backward_smoke(cpu_env):
    """Grads flow through the h-sliced path and stay finite (the OOM
    happened in THIS path's recompute — the bwd must work)."""
    import v10_dsa as new_mod
    cfg = _make_cfg()
    torch.manual_seed(91)
    attn = new_mod.V10DSAAttention(cfg, layer_number=2)
    x = torch.randn(64, 1, TINY_VC["hidden_size"], dtype=torch.bfloat16,
                    requires_grad=True)
    out, _ = attn(x)
    out.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad.float()).all()
    assert attn.q_b_proj.weight.grad is not None
    g = attn.q_b_proj.weight.grad
    assert torch.isfinite(g.float()).all()


def test_memfix_grad_bitwise_vs_legacy(cpu_env):
    """v2 (per-chunk inner checkpoint, default ON): backward through the
    recomputed kg/vg must produce BIT-IDENTICAL gradients AND outputs to
    the legacy single-shot code. The checkpoint recomputes the identical
    gather values and applies the standard autograd backward ops on them
    — any drift here means the recompute contract is broken.
    """
    attn_old, attn_new = _attn_pair()
    torch.manual_seed(79)
    base = torch.randn(64, 1, TINY_VC["hidden_size"], dtype=torch.bfloat16)
    outs, xgrads, pgrads = {}, {}, {}
    for name, attn in (("old", attn_old), ("new", attn_new)):
        x = base.clone().requires_grad_(True)
        os.environ["GLM53_V10_DSA_SPARSE_MIN"] = "1"
        os.environ["GLM53_V10_ATTN_CHUNK"] = "23"   # ragged chunks
        out, _ = attn(x)
        out.float().sum().backward()
        outs[name] = out.detach()
        xgrads[name] = x.grad
        pgrads[name] = attn.q_b_proj.weight.grad
    assert torch.equal(outs["old"], outs["new"]), \
        f"fwd drifted: max|d|=" \
        f"{(outs['old'].float() - outs['new'].float()).abs().max()}"
    assert torch.equal(xgrads["old"], xgrads["new"]), \
        f"input grad drifted: max|d|=" \
        f"{(xgrads['old'].float() - xgrads['new'].float()).abs().max()}"
    assert torch.equal(pgrads["old"], pgrads["new"]), \
        f"param grad drifted: max|d|=" \
        f"{(pgrads['old'].float() - pgrads['new'].float()).abs().max()}"
