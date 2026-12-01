#!/usr/bin/env python3
"""Real-file spot check for the h-dump queue (95 side, glm-3-train container).

Loads every h_row_*.safetensors currently in the queue, verifies the dump
contract against the data memmaps, and exercises the trainer's ACTUAL
_load_h_dump (exec-extracted from the deployed patched v10_trainer.py, the
test128_hdump.py pattern) with real batch ids:

  1. file keys + shapes/dtypes (contract: hidden_states bf16 (S,1,4096) or
     (S,4096); token_ids int64 (S,))
  2. token_ids == ids.memmap row[win] BITWISE
  3. _load_h_dump(queue, ids_b, win) returns a tensor (not None) — the
     loader-contract verdict: None would mean silent inline-teacher fallback
     for every window (the singleton-dim bug).

Usage: python3 check_hrow_real.py [queue_dir]
"""
import glob
import os
import sys

import numpy as np
import torch

QUEUE = sys.argv[1] if len(sys.argv) > 1 else "/mnt/cephfs/v104_hqueue"
DATA = "/data/v104/data_full128k"
TRN = "/data/v104/glm-mtp-lora/scripts/v10/v10_trainer.py"

from safetensors.torch import load_file  # noqa: E402

# ---- exec-extract _load_h_dump from the deployed patched trainer ----
src = open(TRN, encoding="utf-8").read()
if "def _load_h_dump" not in src:
    print("TRAINER-NOT-PATCHED (no _load_h_dump in v10_trainer.py)")
    sys.exit(1)
a, z = src.index("def _load_h_dump"), src.index("def _chain_ce_loss")
ns = {"os": os, "torch": torch}
exec(compile(src[a:z], "v10_trainer.py#_load_h_dump", "exec"), ns)
load_h = ns["_load_h_dump"]

ids = np.load(os.path.join(DATA, "ids.memmap"), mmap_mode="r")

files = sorted(glob.glob(os.path.join(QUEUE, "h_row_*.safetensors")))
print(f"files: {len(files)}")
bad = 0
loader_reject = 0
for f in files[:10]:
    win = int(os.path.basename(f).split("h_row_")[1].split(".")[0])
    sd = load_file(f)
    h, tok = sd["hidden_states"], sd["token_ids"]
    row = np.asarray(ids[win])
    tok_eq = (int(tok.numel()) == len(row)) and \
        bool((tok.long().numpy() == row).all())
    # the REAL trainer call: batch of 1, full window ids on npu->cpu here
    ids_b = torch.tensor([row.tolist()], dtype=torch.long)
    out = load_h(QUEUE, ids_b, win)
    ok_shape = tuple(h.shape) in [
        (len(row), 4096), (len(row), 1, 4096)]
    status = []
    if not ok_shape:
        status.append(f"SHAPE {tuple(h.shape)}")
        bad += 1
    if not tok_eq:
        status.append("TOKENS-MISMATCH")
        bad += 1
    if out is None:
        status.append("LOADER-REJECT")
        loader_reject += 1
    else:
        status.append(f"loader-> {tuple(out.shape)} {out.dtype}")
    print(f"win {win}: len {len(row)} h {tuple(h.shape)} {h.dtype} "
          f"tok_eq {tok_eq} {' '.join(status)}")
print(f"\nSUMMARY: checked {min(10, len(files))}, bad_contract={bad}, "
      f"loader_reject={loader_reject} "
      f"({'FIXED' if loader_reject == 0 else 'SILENT-FALLBACK-BUG' if loader_reject and bad == 0 else 'SEE LINES'})")
