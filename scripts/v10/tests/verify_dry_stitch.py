#!/usr/bin/env python3
"""Dry-run verification: the zero-delta stitched dir must be BIT-IDENTICAL
to the vendor w8a8-spec dir on every layers.45.* key (and the non-45 keys
by symlink identity). Oracle for the stitch leg of the K-bar rehearsal."""
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, "/data/v104/glm-mtp-lora/scripts/v10")
import v10_stitch_mtp as st

SRC = "/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec"
OUT = "/data/v104/dry_serve_v105"

# source key->shard map
src_shards = sorted(f for f in os.listdir(SRC)
                    if f.startswith("quant_model_weights-")
                    and f.endswith(".safetensors"))
src_home = {}
for fn in src_shards:
    for k in st.read_header(os.path.join(SRC, fn)):
        if k == "__metadata__":
            continue
        src_home[k] = fn

out_shards = sorted(f for f in os.listdir(OUT)
                    if f.startswith("quant_model_weights-")
                    and f.endswith(".safetensors"))
out_home = {}
for fn in out_shards:
    for k in st.read_header(os.path.join(OUT, fn)):
        if k == "__metadata__":
            continue
        out_home[k] = fn

assert set(src_home) == set(out_home), \
    f"key sets differ: only-src={len(set(src_home)-set(out_home))} " \
    f"only-out={len(set(out_home)-set(src_home))}"

n_real = n_same = n_diff = 0
diffs = []
for k, out_fn in sorted(out_home.items()):
    src_fn = src_home[k]
    if k.startswith(st.VI):
        a = load_file(os.path.join(SRC, src_fn))[k]
        b = load_file(os.path.join(OUT, out_fn))[k]
        n_real += 1
        if a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b):
            n_same += 1
        else:
            n_diff += 1
            diffs.append((k, str(a.dtype), str(b.dtype), tuple(a.shape),
                          tuple(b.shape)))
    else:
        out_path = os.path.join(OUT, out_fn)
        src_path = os.path.join(SRC, src_fn)
        if os.path.islink(out_path):
            # symlink farm: must point at the source shard
            if os.path.realpath(out_path) != os.path.realpath(src_path):
                n_diff += 1
                diffs.append((k, "link", "link",
                              os.path.realpath(src_path),
                              os.path.realpath(out_path)))
        else:
            # real-copied shard (contains layers.45.*): non-MTP keys must
            # still be BITWISE-equal values through the copy round-trip
            a = load_file(src_path)[k]
            b = load_file(out_path)[k]
            if not (a.dtype == b.dtype and a.shape == b.shape
                    and torch.equal(a, b)):
                n_diff += 1
                diffs.append((k, str(a.dtype), str(b.dtype),
                              tuple(a.shape), tuple(b.shape)))

print(f"DRYVERIFY mtp_keys={n_real} bitwise_same={n_same} "
      f"diff={n_diff} non45={len(out_home) - n_real}")
for d in diffs[:10]:
    print("DIFF", d)
print("DRYVERIFY-PASS" if n_diff == 0 else "DRYVERIFY-FAIL")
