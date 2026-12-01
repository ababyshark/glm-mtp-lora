#!/usr/bin/env python
"""probe_shared_lora.py — THE canonical shared-expert LoRA grad probe (ledger #27).

One file, all arms — supersedes the v1-v7 chain (scripts/v10/archive/).
The question it answers: does the shared-experts' lora_B receive EXACTLY-zero
gradients (the live #27 signature) while the other 5 targets stay alive, on a
given (device, loss-path, recompute, experts-class, moe-wrap) configuration?

Usage (defaults = the LIVE REPLICA, i.e. archived v7):
  python3 probe_shared_lora.py                       # npu trainer full mm=1 wrap=1
  python3 probe_shared_lora.py --env cpu             # the v3/v5 CPU mode
  python3 probe_shared_lora.py --recompute off       # disable activation ckpt
  python3 probe_shared_lora.py --path labels         # the GPTModel labels path
  python3 probe_shared_lora.py --wrap 0 --mm 0       # bare mcore path

Axis notes (violations raise, not silently mislead):
  --path labels --recompute full  -> RAISES: the decoder checkpoints drop the
      graph when the base is frozen (v6-arm-D artifact); the live never uses
      the labels path — use --path trainer (the v10_trainer L420-448 call).
  --env cpu --mm 1 -> the MM class needs NPU (npu_grouped_matmul).
  --mm 0 on the npu container -> SequentialMLP hits unaliased torch.cuda calls
      (docker-exec has no entrypoint env); use --mm 1 (the live config).

Lesson log (from the v1-v7 chain, see archive/README.md): probe's own init is
a variable (v1); docker exec needs npu_shim + PYTHONPATH prepend (v6); mcore
full recompute drops no-grad inputs (R8 anchor, v7).
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
TESTS = os.path.join(HERE, "tests")
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)

ap = argparse.ArgumentParser()
ap.add_argument("--env", choices=["cpu", "npu"], default="npu")
ap.add_argument("--path", choices=["labels", "trainer"], default="trainer")
ap.add_argument("--recompute", choices=["off", "full"], default="full")
ap.add_argument("--mm", type=int, choices=[0, 1], default=1)
ap.add_argument("--wrap", type=int, choices=[0, 1], default=1)
ap.add_argument("--seed", type=int, default=404)
ap.add_argument("--S", type=int, default=4096,
                help="4096 keeps the SP-wrap chunk path active (as live)")
args = ap.parse_args()

if args.path == "labels" and args.recompute == "full":
    raise SystemExit("labels+full+freeze = detached graph (v6-arm-D artifact); "
                     "the live uses the trainer path — rerun with --path trainer")
if args.env == "cpu" and args.mm == 1:
    raise SystemExit("--mm 1 needs NPU (npu_grouped_matmul); drop --mm or use --env npu")

ARM = (f"env={args.env} path={args.path} recompute={args.recompute} "
       f"mm={args.mm} wrap={args.wrap} S={args.S}")
print(f"[probe] ARM: {ARM}", flush=True)

# ---- environment ----
MASTER_PORT = "29691"
os.environ["GLM53_V10_RECOMPUTE"] = args.recompute
os.environ["GLM53_V10_GROUPED_MM"] = "1" if args.mm else "0"
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ["MASTER_PORT"] = MASTER_PORT
os.environ.setdefault("V10_MASTER_PORT", MASTER_PORT)

if args.env == "npu":
    import torch_npu  # noqa: F401
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    from launch_ce_gate import npu_shim
    npu_shim()                      # docker-exec has no entrypoint env (v6 lesson)
else:
    torch.cuda.current_device = lambda: "cpu"

import torch.distributed as dist  # noqa: E402
if not dist.is_initialized():
    dist.init_process_group(backend="gloo" if args.env == "cpu" else "hccl",
                            init_method="env://", world_size=1, rank=0)
from megatron.core import parallel_state  # noqa: E402
if not parallel_state.model_parallel_is_initialized():
    parallel_state.initialize_model_parallel()

from test_v10_build import TINY_VC, _seed_params  # noqa: E402
from v10_model import build_v10_model  # noqa: E402
from v10_lora import apply_lora  # noqa: E402
from v10_mtp import patch_mtp_moe_sp_shard  # noqa: E402

model, cfg = build_v10_model(vc=dict(TINY_VC), device=args.env, mtp=True)
handled = apply_lora(model, r=8, alpha=16, scope="mtp")
_seed_params(model, seed=args.seed)
if args.path == "trainer":         # the mtp-lora surface (also MM's guard)
    for n_, p_ in model.named_parameters():
        if "lora_" not in n_:
            p_.requires_grad_(False)
n_wrap = patch_mtp_moe_sp_shard(model) if args.wrap else 0
print(f"[probe] lora={len(handled)} wrap={n_wrap} "
      f"dtype={next(model.parameters()).dtype}", flush=True)

# ---- forward/backward ----
B, S = 1, args.S
V = TINY_VC["vocab_size"]
H = TINY_VC["hidden_size"]
if args.env == "npu":
    dev = f"npu:{torch.npu.current_device()}"
else:
    dev = "cpu"
ids = torch.randint(1, V, (B, S)).to(dev)
pos = torch.zeros(B, S, dtype=torch.int64).to(dev)

if args.path == "trainer":
    # the v10_trainer L420-448 call, tiny edition
    with torch.no_grad():
        h_prev = torch.randn(S, B, H, dtype=next(model.parameters()).dtype,
                             device=dev) * 0.5
    if args.recompute != "off":
        h_prev = h_prev.detach().requires_grad_(True)   # R8 anchor (L384-386)
    mtp_out = model.mtp(input_ids=ids, position_ids=pos,
                        hidden_states=h_prev, attention_mask=None,
                        inference_params=None, embedding=model.embedding)
    d_k = torch.chunk(mtp_out, 1 + cfg.mtp_num_layers, dim=0)[-1]
    n_pos = S - 1
    logits, _ = model.output_layer(d_k[:n_pos])
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(n_pos, -1), ids[0, 1:].reshape(-1))
else:
    # the GPTModel labels path (v3/v5/v6; recompute must be off — see header)
    labels = torch.roll(ids, -1, dims=1)
    mask = torch.ones(B, 1, S, S, dtype=torch.bool).tril().to(dev)
    out = model(input_ids=ids, position_ids=pos, labels=labels,
                attention_mask=mask)
    loss = out[0] if isinstance(out, tuple) else out
    loss = loss.float().mean()
print(f"[probe] loss={loss.item():.4f}", flush=True)
loss.backward()

# ---- the report ----
print("[probe] per-target lora grads:")
shared_dead, ctrl_alive = True, False
for n, p in sorted(model.named_parameters()):
    if "lora_" not in n or not n.startswith("mtp."):
        continue
    g = p.grad
    gn = "None" if g is None else f"{g.float().norm().item():.4e}"
    dead = (g is None) or float(g.float().norm()) == 0.0
    short = n.replace("mtp.layers.0.", "")
    print(f"  {short:62s} grad={gn}", flush=True)
    if "shared" in n and "lora_B" in n:
        shared_dead = shared_dead and dead
    if "lora_B" in n and "shared" not in n and not dead:
        ctrl_alive = True
verdict = ("*** LIVE SIGNATURE REPRODUCED (shared dead, others alive) ***"
           if (shared_dead and ctrl_alive) else "shared lora_B grads ALIVE")
print(f"[probe] {ARM} -> {verdict}", flush=True)
print("[probe] DONE", flush=True)
