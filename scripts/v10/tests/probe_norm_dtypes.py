#!/usr/bin/env python3
"""All layers.45 bias keys + norm keys in the ORIGINAL GLM-5.3-Flash (BF16)."""
import json
import os
import struct

d = "/mnt/cephfs/weight/GLM-5.3-Flash"
biases, norms = [], []
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".safetensors"):
        continue
    with open(os.path.join(d, fn), "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    for k in hdr:
        if ".layers.45." not in k:
            continue
        if "bias" in k:
            biases.append((k, hdr[k]["dtype"], tuple(hdr[k]["shape"])))
        elif "norm" in k:
            norms.append((k, hdr[k]["dtype"]))
print("BIAS keys:", len(biases))
for b in biases:
    print("  ", b)
print("NORM weights:", len(norms))
for n_ in sorted(norms):
    print("  ", n_)
