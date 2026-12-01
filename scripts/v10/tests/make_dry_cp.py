#!/usr/bin/env python3
"""Dry-run CP generator for the V10.5 stitch->serve->K-bar rehearsal.

Builds /data/v104/dry_cp/cp0_rank{0..15}.pt with ZERO LoRA masters
(A=B=0, fp32) for the 6 MTP-LoRA targets, with shapes derived from the
vendor w8a8-spec tensors exactly as v10_stitch_mtp._merge_mtp_lora
expects (column: A [r,in] B [out/16,r]; row: A [r,in/16] B [out,r];
fc1: A [r,in] B [2*g.shape[0]/16, r]). Zero delta => the stitched
artifact must be BIT-IDENTICAL to the vendor dir, so the served K-bar
must reproduce the 3.521 base anchor — an end-to-end oracle for the
whole verdict chain (never exercised for the v105 arm).
"""
import json
import os
import struct
import sys

import torch

sys.path.insert(0, "/data/v104/glm-mtp-lora/scripts/v10")
import v10_stitch_mtp as st

SRC = "/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec"
OUT = "/data/v104/dry_cp"
N = 16
R = 8          # dummy lora rank
VL = st.VL
VI = st.VI

# rebuild the key->shard map exactly like the stitch does
shards = sorted(f for f in os.listdir(SRC)
                if f.startswith("quant_model_weights-")
                and f.endswith(".safetensors"))
key_home = {}
for fn in shards:
    for k in st.read_header(os.path.join(SRC, fn)):
        if k == "__metadata__":
            continue
        key_home[k] = fn

from safetensors.torch import load_file
_cache = {}


def vendor(key):
    fn = key_home[key]
    if fn not in _cache:
        _cache[fn] = load_file(os.path.join(SRC, fn))
    return _cache[fn][key]


# shape contract per target
specs = []          # (mod_key, A_shape, B_shape)
for mod_rel, vkeys, mode, *rest in st._MTP_LORA_TARGETS:
    special = rest[0] if rest else None
    mod = st.MT + mod_rel
    if special == "fc1":
        g = vendor(VI + vkeys[0])
        a_shp = (R, g.shape[1])
        b_shp = (2 * (g.shape[0] // N), R)
    elif mode == "column":
        v = vendor(VI + vkeys)
        a_shp = (R, v.shape[1])
        b_shp = (v.shape[0] // N, R)
    elif mode == "row":
        v = vendor(VI + vkeys)
        a_shp = (R, v.shape[1] // N)
        b_shp = (v.shape[0], R)
    else:
        raise ValueError(mode)
    specs.append((mod, a_shp, b_shp))
    print(f"DRYCP {mod_rel}: A={a_shp} B={b_shp}", flush=True)

os.makedirs(OUT, exist_ok=True)
for r in range(N):
    shard = {}
    for mod, a_shp, b_shp in specs:
        shard[mod + ".lora_A"] = torch.zeros(a_shp, dtype=torch.float32)
        shard[mod + ".lora_B"] = torch.zeros(b_shp, dtype=torch.float32)
    blob = {"step": 0, "shard": shard}
    torch.save(blob, os.path.join(OUT, f"cp0_rank{r}.pt"))
print(f"DRYCP-DONE {len(specs)} targets x {N} ranks -> {OUT}", flush=True)
