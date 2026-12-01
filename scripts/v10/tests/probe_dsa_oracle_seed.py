#!/usr/bin/env python
"""One-off: dense-vs-sparse max diff for OLD and NEW modules at seeds
41 (historical) and 77 (my oracle test) — is the seed-77 failure
pre-existing tolerance marginality or a memfix regression?"""
import importlib.util
import os
import sys

sys.path.insert(0, "/data/v104/glm-mtp-lora/scripts/v10")
sys.path.insert(0, "/data/v104/glm-mtp-lora/scripts/v10/tests")

import torch
torch.cuda.current_device = lambda: "cpu"   # CPU-safe patch (mcore hardcodes it)
from test_v10_dsa_mem import (TINY_VC, _make_cfg, _load_old_module,
                              _sparse_fwd)

os.environ["GLM53_V10_RECOMPUTE"] = "off"
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29683")
import torch.distributed as dist
if not dist.is_initialized():
    dist.init_process_group(backend="gloo", init_method="env://",
                            world_size=1, rank=0)
from megatron.core import parallel_state
if not parallel_state.model_parallel_is_initialized():
    parallel_state.initialize_model_parallel()

import v10_dsa as new_mod
old_mod = _load_old_module()
cfg = _make_cfg()

for seed_x in (41, 77):
    torch.manual_seed(53)
    attn_new = new_mod.V10DSAAttention(cfg, layer_number=2)
    attn_old = old_mod.V10DSAAttention(cfg, layer_number=2)
    attn_old.load_state_dict(attn_new.state_dict())
    attn_old.eval(); attn_new.eval()
    torch.manual_seed(seed_x)
    x = torch.randn(96, 1, TINY_VC["hidden_size"], dtype=torch.bfloat16)
    os.environ["GLM53_V10_DSA_SPARSE_MIN"] = str(1 << 30)
    with torch.no_grad():
        out_dense, _ = attn_new(x)
    for name, attn in (("old", attn_old), ("new", attn_new)):
        out_sp = _sparse_fwd(attn, x, 17)
        d = (out_dense.float() - out_sp.float()).abs()
        rel = d / out_dense.float().abs().clamp(min=1e-6)
        print(f"seed_x={seed_x} {name}: max|d|={d.max():.3e} "
              f"max_rel={rel.max():.3e} n_over_atol2e-2="
              f"{(d > 2e-2).sum().item()}")
