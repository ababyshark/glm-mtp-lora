#!/usr/bin/env python3
"""Where do the 7 missing layers.45 norm-bias keys live? Compare:
- step494 artifact (the dir that SERVED successfully, 3.521-era protocol)
- GLM-5.3-Flash (original, likely BF16 with all keys)
- w8a8-spec (the stitch source — known to lack them)
Print presence + dtype/shape + norm for the found ones."""
import json
import os
import struct

TARGETS = [
    "model.layers.45.hnorm.bias",
    "model.layers.45.enorm.bias",
    "model.layers.45.mtp_block.input_layernorm.bias",
    "model.layers.45.mtp_block.post_attention_layernorm.bias",
    "model.layers.45.mtp_block.self_attn.q_a_layernorm.bias",
    "model.layers.45.mtp_block.self_attn.kv_a_layernorm.bias",
    "model.layers.45.shared_head.norm.bias",
]

for d in ("/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec-mtp5-step494",
          "/mnt/cephfs/weight/GLM-5.3-Flash",
          "/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec"):
    print("DIR", d)
    if not os.path.isdir(d):
        print("  MISSING DIR")
        continue
    key_home = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".safetensors"):
            continue
        with open(os.path.join(d, fn), "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        for k in hdr:
            key_home[k] = (fn, hdr[k].get("dtype"), tuple(hdr[k]["shape"]))
    for t in TARGETS:
        if t in key_home:
            print("  FOUND", t, key_home[t])
        else:
            print("  absent", t)
    # any other layers.45 keys that step494 has but w8a8-spec lacks?
    if "step494" in d:
        print("  step494 layers.45 key count:",
              sum(1 for k in key_home if "layers.45" in k))
