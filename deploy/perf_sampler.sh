#!/bin/bash
# perf_sampler.sh — 30s-cadence training observability (ledger #26 fix).
# The user's audit: "no periodic sampling, no numerical records" — this
# builds exactly that. Runs on the .92 HOST (npu-smi + docker access).
# Output: /data/v104/perf/samples.csv (ts, loglines, worker CPU%,
# per-card AICore%, per-card HBM-used) + npu_raw.log (full npu-smi text,
# the parse fallback if column guesses drift).
# Cheap: one npu-smi + one docker-exec ps per 30s.

D=/data/v104/perf
CSV=$D/samples.csv
RAW=$D/npu_raw.log
L=/data/v104/glm-mtp-lora/logs/v104_train_95.log
mkdir -p "$D"
[ -f "$CSV" ] || echo "ts,loglines,worker_cpu_pct,aicore_percard,hbm_used_mb_percard" >> "$CSV"

while true; do
    ts=$(date +%s)
    ll=$(wc -l < "$L" 2>/dev/null || echo 0)
    cpu=$(docker exec glm53-train-v104 bash -c \
        "ps -eo pcpu,args | grep v10_trainer | grep -v grep | \
         awk '{s+=\$1; n++} END {if (n) printf \"%.0f\", s/n; else print 0}'" \
        2>/dev/null || echo -1)
    npu_out=$(npu-smi info 2>/dev/null)
    # per-card rows = the lines carrying the PCI bus address; field $7
    # after the address = AICore util %, $12 = HBM used (with trailing /)
    ai=$(echo "$npu_out" | grep "0000:" | awk '{print $7}' | paste -sd, -)
    hb=$(echo "$npu_out" | grep "0000:" | awk '{gsub(/\//, "", $12); print $12}' | paste -sd, -)
    echo "$ts,$ll,${cpu:- -1},${ai:- -1},${hb:- -1}" >> "$CSV"
    {
        echo "===== ts=$ts"
        echo "$npu_out"
    } >> "$RAW"
    sleep 30
done
