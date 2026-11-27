#!/usr/bin/env python
"""NPU bitwise A/B: legacy vs h-sliced v10_dsa sparse path, ON THE ACTUAL
NPU KERNELS (.95, idle dies). The CPU A/B (test_v10_dsa_mem.py) proved
bit-identity on CPU; this closes the gap for NPU einsum/matmul tiling,
since the 96 fix-arm run has no --determinism gate.

Run (on .95, container):
  ASCEND_RT_VISIBLE_DEVICES=0 python3 /data/v104/npu_ab_dsa.py
"""
import importlib.util
import os
import sys

import torch
import torch_npu  # noqa: F401  (registers npu device + ops)

torch.npu.set_device(0)
# V8-proven fill_vendor shim (launch_ce_gate.npu_shim): mcore calls
# torch.cuda.* — route to NPU.
torch.cuda.current_device = torch.npu.current_device
torch.cuda.set_device = torch.npu.set_device
torch.cuda.device_count = torch.npu.device_count
torch.cuda.synchronize = torch.npu.synchronize
torch.cuda.get_rng_state = torch.npu.get_rng_state
torch.cuda.set_rng_state = torch.npu.set_rng_state
torch.cuda.manual_seed = torch.npu.manual_seed
torch.cuda.manual_seed_all = torch.npu.manual_seed_all
torch.cuda.default_generators = torch.npu.default_generators
try:
    import torch._dynamo as _dynamo
    _dynamo.config.disable = True
except Exception:
    pass
from megatron.core.jit import disable_jit_fuser
disable_jit_fuser()

sys.path.insert(0, "/data/v104/glm-mtp-lora/scripts/v10")
sys.path.insert(0, "/data/v104/glm-mtp-lora/scripts/v10/tests")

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

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29691")
os.environ["GLM53_V10_RECOMPUTE"] = "off"
import torch.distributed as dist
if not dist.is_initialized():
    dist.init_process_group(backend="hccl", init_method="env://",
                            world_size=1, rank=0)
from megatron.core import parallel_state
if not parallel_state.model_parallel_is_initialized():
    parallel_state.initialize_model_parallel()

from v10_model import v10_transformer_config

# old module (pre-fix, uploaded as /data/v104/v10_dsa_orig.py)
spec = importlib.util.spec_from_file_location(
    "v10_dsa_orig", "/data/v104/v10_dsa_orig.py")
old_mod = importlib.util.module_from_spec(spec)
sys.modules["v10_dsa_orig"] = old_mod
spec.loader.exec_module(old_mod)
import v10_dsa as new_mod  # deployed fixed copy

cfg = v10_transformer_config(TINY_VC, num_layers=len(TINY_VC["layer_types"]))

DEV = "npu"
torch.manual_seed(53)
attn_new = new_mod.V10DSAAttention(cfg, layer_number=2).to(DEV)
attn_old = old_mod.V10DSAAttention(cfg, layer_number=2).to(DEV)
attn_old.load_state_dict(attn_new.state_dict())
attn_old.eval()
attn_new.eval()

results = []
for seed_x in (41, 77, 123):
    for chunk in (17, 64, 512):
        torch.manual_seed(seed_x)
        x = torch.randn(96, 1, TINY_VC["hidden_size"], dtype=torch.bfloat16,
                        device=DEV)
        outs = {}
        for name, attn in (("old", attn_old), ("new_h1", attn_new),
                           ("new_h2", attn_new)):
            if name == "new_h2":
                os.environ["GLM53_V10_DSA_HSLICE"] = "2"
            elif name == "new_h1":
                os.environ["GLM53_V10_DSA_HSLICE"] = "1"
            else:
                os.environ["GLM53_V10_DSA_HSLICE"] = "0"
            os.environ["GLM53_V10_DSA_SPARSE_MIN"] = "1"
            os.environ["GLM53_V10_ATTN_CHUNK"] = str(chunk)
            with torch.no_grad():
                out, _ = attn(x)
            outs[name] = out.cpu()
        eq_oh1 = torch.equal(outs["old"], outs["new_h1"])
        eq_oh2 = torch.equal(outs["old"], outs["new_h2"])
        d = (outs["old"].float() - outs["new_h1"].float()).abs().max().item()
        results.append((seed_x, chunk, eq_oh1, eq_oh2, d))
        print(f"NPUAB seed={seed_x} chunk={chunk} "
              f"old==new_h1:{eq_oh1} old==new_h2:{eq_oh2} max|d|={d:.3e}",
              flush=True)

bad = [r for r in results if not (r[2] and r[3])]
if bad:
    print(f"NPU-AB-FAIL {len(bad)}/{len(results)} cases differ")
    sys.exit(1)
print(f"NPU-AB-PASS {len(results)}/{len(results)} bitwise identical on NPU")

# v2: gradient bitwise — through the inner checkpoint recompute vs legacy
gresults = []
for seed_x in (41, 77):
    torch.manual_seed(seed_x)
    base = torch.randn(96, 1, TINY_VC["hidden_size"], dtype=torch.bfloat16,
                       device=DEV)
    got = {}
    for name, attn in (("old", attn_old), ("new", attn_new)):
        for p in attn.parameters():
            p.grad = None
        x = base.clone().requires_grad_(True)
        os.environ["GLM53_V10_DSA_HSLICE"] = "1"
        os.environ["GLM53_V10_DSA_SPARSE_MIN"] = "1"
        os.environ["GLM53_V10_ATTN_CHUNK"] = "23"
        out, _ = attn(x)
        out.float().sum().backward()
        got[name] = (out.detach().cpu(), x.grad.cpu(),
                     attn.q_b_proj.weight.grad.detach().cpu())
    ok = all(torch.equal(a, b) for a, b in zip(got["old"], got["new"]))
    gresults.append(ok)
    print(f"NPUGRAD seed={seed_x} bitwise:{ok}", flush=True)
if not all(gresults):
    print(f"NPU-GRAD-FAIL {gresults}")
    sys.exit(1)
print(f"NPU-GRAD-PASS {len(gresults)}/{len(gresults)} grads bitwise on NPU")
