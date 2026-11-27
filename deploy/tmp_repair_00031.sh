#!/bin/bash
# Repair model-00031: re-pull from .96, verify, atomic move
set -e
cd /data/v104/vendor_bf16
echo "=== pulling model-00031 from .96 (direct LAN) ==="
time ssh -o ConnectTimeout=10 -o BatchMode=yes 10.100.1.96 "cat /data/v104/vendor_bf16/model-00031.safetensors" > model-00031.safetensors.tmp
sz=$(stat -c %s model-00031.safetensors.tmp)
echo "pulled size: $sz (expect 4831878688)"
if [ "$sz" != "4831878688" ]; then echo "SIZE-MISMATCH, aborting"; exit 1; fi
echo "=== header check ==="
python3 - <<'EOF'
import json, os, struct
p = "/data/v104/vendor_bf16/model-00031.safetensors.tmp"
sz = os.path.getsize(p)
with open(p, "rb") as f:
    (n,) = struct.unpack("<Q", f.read(8)); hdr = json.loads(f.read(n))
need = 8 + n + max(v["data_offsets"][1] for v in hdr.values())
assert need <= sz, f"still truncated: {sz} < {need}"
print(f"header OK: {len(hdr)} keys, need={need} <= size={sz}")
EOF
echo "=== md5 both sides ==="
m92=$(md5sum model-00031.safetensors.tmp | awk '{print $1}')
m96=$(ssh -o ConnectTimeout=10 -o BatchMode=yes 10.100.1.96 "md5sum /data/v104/vendor_bf16/model-00031.safetensors" | awk '{print $1}')
echo "92: $m92"
echo "96: $m96"
if [ "$m92" != "$m96" ]; then echo "MD5-MISMATCH, aborting"; exit 1; fi
mv model-00031.safetensors.tmp model-00031.safetensors
echo "=== REPAIRED + VERIFIED (md5 match) ==="
