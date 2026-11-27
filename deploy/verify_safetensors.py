#!/usr/bin/env python
"""verify_safetensors.py — post-transfer integrity sweep for a sharded
safetensors checkpoint directory.

Catches the failure mode raw-socket/tar transfers can leave behind: a
TRUNCATED shard that still passes "file count matches" checks (the 2026-
11-27 .92 incident: model-00033.safetensors landed at 561M/4.5G = 12%,
RECV rc=0 — the .96→.92 TCP pipe's early EOF was invisible until
v10_fill's expert load hit "shape '[128, 4096]' is invalid for input of
size 0", 8 minutes into the fill).

Checks per file: header parses, and 8 + header_len + max(data_offsets)
== file size (every declared tensor byte must exist). Bit-flips are NOT
detected (TCP checksums make them ~impossible; md5 against the source
is the stronger check when it's reachable — this sweep is the cheap
always-runnable gate).

Usage: python3 verify_safetensors.py [dir]   (default: the .92 vendor dir)
Exit code 0 = all good; 1 = bad/missing files (listed on stdout).
"""
import json
import os
import struct
import sys


def main(d):
    idx_path = os.path.join(d, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        print(f"NO-INDEX {idx_path}")
        return 1
    idx = json.load(open(idx_path))["weight_map"]
    files = sorted(set(idx.values()))
    bad, zeros = [], []
    for fn in files:
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            bad.append((fn, "MISSING", 0))
            continue
        sz = os.path.getsize(p)
        if sz == 0:
            zeros.append(fn)
            continue
        try:
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            end = hlen + 8
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                end = max(end, hlen + 8 + v["data_offsets"][1])
        except Exception as e:
            bad.append((fn, f"HEAD-ERR {e}", sz))
            continue
        if end != sz:
            bad.append((fn, sz, end))
    print(f"files={len(files)} bad={len(bad)} zeros={len(zeros)}")
    for b in bad:
        print("BAD", b)
    for z in zeros:
        print("ZERO", z)
    print("VERIFY-DONE")
    return 1 if (bad or zeros) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1
                  else "/data/v104/vendor_bf16"))
