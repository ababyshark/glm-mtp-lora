#!/usr/bin/env python3
"""Final check: the 7 injected bias keys exist in the dry artifact."""
import json
import os
import struct

d = "/data/v104/dry_serve_v105"
want = {
    "model.language_model.layers.45.hnorm.bias",
    "model.language_model.layers.45.enorm.bias",
    "model.language_model.layers.45.input_layernorm.bias",
    "model.language_model.layers.45.post_attention_layernorm.bias",
    "model.language_model.layers.45.self_attn.q_a_layernorm.bias",
    "model.language_model.layers.45.self_attn.kv_a_layernorm.bias",
    "model.language_model.layers.45.shared_head.norm.bias",
}
found = {}
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".safetensors"):
        continue
    with open(os.path.join(d, fn), "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    for k in hdr:
        if k in want:
            found[k] = (hdr[k]["dtype"], tuple(hdr[k]["shape"]), fn)
for k in sorted(want):
    print("OK " if k in found else "MISSING ", k, found.get(k, ""))
print("INJECT", f"{len(found)}/7")
