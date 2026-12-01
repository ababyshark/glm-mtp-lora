#!/usr/bin/env python
"""Probe v2 (ledger #27): pinpoint WHERE the gradient dies on the mcore
ColumnParallelLinear + v10_lora-hook path. Reproduces with an instrumented
inline hook (a faithful copy of v10_lora._make_hook with tensor hooks on
upd/out) so the backward pass prints every grad as it flows.

v1 established: plain nn.Linear + hook -> B grad alive (18.86); mcore
ColumnParallelLinear + hook -> B grad EXACTLY 0, module called, hook fired,
checkpoint irrelevant. v2 answers: is dL/d(new) zero, or is upd's own branch
disconnected?
"""
import os
import sys

import torch
import torch.nn as nn

V10 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, V10)

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29777")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
torch.distributed.init_process_group("gloo", rank=0, world_size=1)
torch.cuda.current_device = lambda: torch.device("cpu")
from megatron.core import parallel_state  # noqa: E402
parallel_state.initialize_model_parallel(1, 1)

from megatron.core.transformer.mlp import MLP, MLPSubmodules  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear  # noqa: E402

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
mlp = MLP(cfg, MLPSubmodules(linear_fc1=ColumnParallelLinear,
                             linear_fc2=RowParallelLinear))
# v1's zero-grad "reproduction" was an ARTIFACT: perform_initialization=False
# leaves torch.empty weights (zero pages) -> fc1 out=0 -> GLU intermediate=0
# -> upstream grads are CORRECTLY zero. Randomize to get a live signal.
torch.manual_seed(7)
for p in mlp.parameters():
    torch.nn.init.normal_(p, std=0.05)
print(f"[v2] fc1 type = {type(mlp.linear_fc1).__name__}")
print(f"[v2] fc1 weight requires_grad = {mlp.linear_fc1.weight.requires_grad}, "
      f"shape={tuple(mlp.linear_fc1.weight.shape)}")
print(f"[v2] fc2 type = {type(mlp.linear_fc2).__name__}")

# instrumented lora (faithful copy of v10_lora._make_hook + tracing)
TRACE = {}


def make_traced_hook(A, B, scale, tag):
    def hook(module, inputs, output):
        x = inputs[0]
        TRACE[f"{tag}.x.req_grad"] = x.requires_grad
        upd = (x @ A.t()) @ B.t() * scale
        out = output[0] if isinstance(output, tuple) else output
        TRACE[f"{tag}.out.grad_fn"] = repr(out.grad_fn)[:60]
        TRACE[f"{tag}.out.type"] = type(out).__name__
        new = out + upd.to(out.dtype)
        TRACE[f"{tag}.new.grad_fn"] = repr(new.grad_fn)[:60]
        upd.register_hook(lambda g: TRACE.update({f"{tag}.upd.grad": f"{g.norm():.3e}"}))
        new.register_hook(lambda g: TRACE.update({f"{tag}.new.grad": f"{g.norm():.3e}"}))
        B.register_hook(lambda g: TRACE.update({f"{tag}.B.grad": f"{g.norm():.3e}"}))
        return (new, output[1]) if isinstance(output, tuple) else new
    return hook


for name, mod, i, o in (("fc1", mlp.linear_fc1, H, 128), ("fc2", mlp.linear_fc2, 64, H)):
    A = nn.Parameter(torch.randn(8, i) * 0.02)
    Bp = nn.Parameter(torch.zeros(o, 8))
    mod.register_parameter("lora_A", A)
    mod.register_parameter("lora_B", Bp)
    mod.register_forward_hook(make_traced_hook(A, Bp, 2.0, name))

x = torch.randn(4, 16, H, requires_grad=True)
out, _ = mlp(x)
print(f"[v2] fwd OK: out={tuple(out.shape)} grad_fn={repr(out.grad_fn)[:60]}")
loss = (out * torch.randn_like(out)).sum()
loss.backward()
print(f"[v2] loss={loss.item():.4f}  TRACE:")
for k in sorted(TRACE):
    print(f"        {k:28s} = {TRACE[k]}")
for n, p in sorted(mlp.named_parameters()):
    if "lora_" in n:
        print(f"[v2] grad {n:14s} = {'None' if p.grad is None else f'{p.grad.norm():.4e}'}")
print("[v2] DONE")
