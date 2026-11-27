#!/usr/bin/env python
"""V10.5 shared-expert LoRA zero-grad probe (ledger #27).

Reproduces the mtp-lora shared-expert gradient path on CPU with the REAL
megatron-core MLP (SharedExpertMLP with gate=False == plain MLP, verified
against mcore0182-src/moe_module_specs.py + shared_experts.py) and the REAL
v10_lora hooks, then bisects the gradient loss across three arms:

  A  bare forward          — expect grads (path healthy?)
  B  use_reentrant=True    — the mcore layer-checkpoint class (full recompute)
  C  use_reentrant=False   — the modern checkpoint

Each arm reports (1) how many times each target module was CALLED (hook
counter: 1 = forward only, 2 = forward + recompute, 0 = never called) and
(2) the lora_A/lora_B grad norms. The live run's signature = shared fc1/fc2
B == 0.0000 exactly while eh/q_b/kv_b/o_proj train — whatever arm
reproduces that split IS the killer.

Run: python3 probe_shared_lora_grad.py  (CPU, world=1, needs megatron core)
"""
import os
import sys

import torch
import torch.nn as nn

V10 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, V10)

# --- distributed boot (ColumnParallelLinear needs tp groups) ---
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29777")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
torch.distributed.init_process_group("gloo", rank=0, world_size=1)
# CPU probe shim: mcore linears place weights on torch.cuda.current_device();
# the npu stack patches that to NPU, a CPU probe needs it to be the CPU.
# (perform_initialization=False below keeps the _initialize_affine_weight_gpu
# rng-tracker path out of play — same as the live v10_config.)
torch.cuda.current_device = lambda: torch.device("cpu")
from megatron.core import parallel_state  # noqa: E402
parallel_state.initialize_model_parallel(1, 1)

from megatron.core.transformer.mlp import MLP, MLPSubmodules  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear  # noqa: E402

from v10_lora import apply_lora  # noqa: E402

H = 32
cfg = TransformerConfig(
    num_layers=1, hidden_size=H, ffn_hidden_size=64,
    num_attention_heads=4, num_moe_experts=4, moe_ffn_hidden_size=64,
    moe_shared_expert_intermediate_size=64,
    gated_linear_unit=True, add_bias_linear=False,
    bf16=False, params_dtype=torch.float32,
    perform_initialization=False,
    attention_dropout=0.0, hidden_dropout=0.0,
)

# --- the REAL mcore MLP, mounted under mtp-style names ---
mlp = MLP(cfg, MLPSubmodules(linear_fc1=ColumnParallelLinear,
                             linear_fc2=RowParallelLinear))


class FakeMTP(nn.Module):
    """Naming mirrors the live model so apply_lora(scope='mtp') targets
    exactly the 3 modules the live run hooks (eh control + shared fc1/fc2)."""

    def __init__(self, mlp):
        super().__init__()
        inner = nn.Module()
        moe = nn.Module()
        moe.shared_experts = mlp
        inner.mlp = moe
        layer = nn.Module()
        layer.eh_proj = nn.Linear(H, H, bias=False)   # marker + control
        layer.mtp_model_layer = inner
        root = nn.Module()
        root.layers = nn.ModuleList([layer])
        self.mtp = root

    def forward(self, x):
        l = self.mtp.layers[0]
        h = l.eh_proj(x)
        shared_out, _ = l.mtp_model_layer.mlp.shared_experts(h)
        return shared_out + h


model = FakeMTP(mlp)
handled = apply_lora(model, r=8, alpha=16, scope="mtp")
print(f"[probe] injected {len(handled)} targets:")
for h in handled:
    print(f"          {h}")

# --- hook-call counter on the three target modules ---
CALLS = {}
for name, mod in model.named_modules():
    if name.endswith(("eh_proj", "shared_experts.linear_fc1",
                      "shared_experts.linear_fc2")):
        CALLS[name] = 0

        def _count(mod_name):
            def cb(m, i, o):
                CALLS[mod_name] += 1
            return cb
        mod.register_forward_hook(_count(name))


def _grad_report(tag):
    print(f"[probe] {tag}")
    ok = []
    for n, p in sorted(model.named_parameters()):
        if "lora_" not in n:
            continue
        g = p.grad
        gn = "None" if g is None else f"{g.norm():.4e}"
        dead = (g is None) or float(g.norm()) == 0.0
        ok.append((n, gn, dead))
        print(f"          {n.replace('mtp.layers.0.', ''):60s} grad={gn}")
    for k, v in CALLS.items():
        print(f"          calls[{k.replace('mtp.layers.0.', '')}] = {v}")
    shared_dead = all(d for n, _, d in ok if "shared" in n)
    ctrl_alive = any(not d for n, _, d in ok if "eh_proj" in n)
    if shared_dead and ctrl_alive:
        print(f"          *** LIVE SIGNATURE REPRODUCED (shared dead, ctrl alive)")
    return shared_dead and ctrl_alive


x = torch.randn(4, 16, H, requires_grad=True)
fn = lambda t: model(t)

# ---- arm A: bare ----
for p in model.parameters():
    p.grad = None
for k in CALLS:
    CALLS[k] = 0
out = fn(x)
out.sum().backward()
_ = _grad_report("ARM A: bare forward")

# ---- arm B: reentrant checkpoint (mcore full-recompute class) ----
for p in model.parameters():
    p.grad = None
for k in CALLS:
    CALLS[k] = 0
out = torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=True)
out.sum().backward()
_ = _grad_report("ARM B: torch.utils.checkpoint use_reentrant=True")

# ---- arm C: non-reentrant checkpoint ----
for p in model.parameters():
    p.grad = None
for k in CALLS:
    CALLS[k] = 0
out = torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)
out.sum().backward()
_ = _grad_report("ARM C: torch.utils.checkpoint use_reentrant=False")
print("[probe] DONE")
