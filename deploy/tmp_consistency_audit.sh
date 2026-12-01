#!/bin/bash
# Consistency audit: .92 vendor_bf16 + data_full128k vs .96 (the source)
echo "=== A. .92 vendor_bf16 截断审计（header vs size）==="
python3 - <<'EOF'
import json, os, struct, glob
bad = []
files = sorted(glob.glob("/data/v104/vendor_bf16/model-*.safetensors"))
for p in files:
    sz = os.path.getsize(p)
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8)); hdr = json.loads(f.read(n))
    need = 8 + n + max(v["data_offsets"][1] for v in hdr.values())
    if need > sz:
        bad.append((os.path.basename(p), sz, need))
print(f"A1: {len(files)} shards checked, {len(bad)} truncated")
for b in bad:
    print(f"  TRUNCATED: {b[0]} size={b[1]} need={b[2]}")
EOF

echo "=== B. .92 vs .96 vendor_bf16 逐文件尺寸对比 ==="
cd /data/v104/vendor_bf16
for f in model-*.safetensors model.safetensors.index.json; do
  [ -f "$f" ] && echo "$f $(stat -c %s "$f")"
done | sort > /tmp/v92_vendor.txt
ssh -o ConnectTimeout=10 -o BatchMode=yes 10.100.1.96 'cd /data/v104/vendor_bf16 && for f in model-*.safetensors model.safetensors.index.json; do [ -f "$f" ] && echo "$f $(stat -c %s "$f")"; done | sort' > /tmp/v96_vendor.txt 2>/dev/null
echo "B1: .92 has $(wc -l < /tmp/v92_vendor.txt) entries, .96 has $(wc -l < /tmp/v96_vendor.txt) entries"
diff /tmp/v92_vendor.txt /tmp/v96_vendor.txt > /tmp/vendor_diff.txt && echo "B2: SIZE-IDENTICAL (all files match)" || { echo "B2: DIFFERENCES:"; head -12 /tmp/vendor_diff.txt; }

echo "=== C. data_full128k 是否被碰过 ==="
ls /data/v104/data_full128k/ | wc -l
find /data/v104/data_full128k -maxdepth 1 -newermt "2026-11-27 22:30" | head -3
echo "C1: (空=未被动过)"

echo "=== D. .92 vs .96 data_full128k 尺寸对比 ==="
cd /data/v104/data_full128k
for f in *; do [ -f "$f" ] && echo "$f $(stat -c %s "$f")"; done | sort > /tmp/v92_data.txt
ssh -o ConnectTimeout=10 -o BatchMode=yes 10.100.1.96 'cd /data/v104/data_full128k && for f in *; do [ -f "$f" ] && echo "$f $(stat -c %s "$f")"; done | sort' > /tmp/v96_data.txt 2>/dev/null
echo "D1: .92 has $(wc -l < /tmp/v92_data.txt) files, .96 has $(wc -l < /tmp/v96_data.txt) files"
if diff -q /tmp/v92_data.txt /tmp/v96_data.txt > /dev/null; then echo "D2: SIZE-IDENTICAL"; else echo "D2: DIFFERENCES:"; diff /tmp/v92_data.txt /tmp/v96_data.txt | head -8; fi
echo "=== AUDIT DONE ==="
