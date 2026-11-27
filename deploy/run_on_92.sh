#!/bin/bash
# deploy/run_on_92.sh — THE canned-query runner on .92 (one file, subcommands).
# Supersedes the tmp_cpcheck2.sh scratch-rewrite pattern (script-explosion fix,
# user directive 2026-11-27: 归档+复用, no more ad-hoc scratch files).
#
# Ship (from the Windows side, once per edit):
#   (Get-Content -Raw run_on_92.sh) -replace "`r","" |
#     ssh devserver "ssh 10.100.1.92 'cat > /data/v104/glm-mtp-lora/deploy/run_on_92.sh'"
# Usage (on .92):  bash run_on_92.sh <cmd> [args]
#
#   heartbeat [K]       training steps tail (K lines, default 3)
#   cp [N]              CP status: latest + rank count (verify: cp N -> 16?)
#   sampler [K]         perf sampler tail rows (K, default 8)
#   serve-health        curl :8001/health
#   bench [TAG]         bench progress + K-bar extraction of finished datasets
#   probe [ARGS...]     the canonical probe (args pass through, e.g. --env cpu)
#   ps                  docker ps one-liner
#   log [FILE] [K]      tail K lines of a log under /data/v104 (default train log)
set -u
ROOT=/data/v104
GIT=$ROOT/glm-mtp-lora
TRAIN_LOG=$GIT/logs/v104_train_95.log

c=${1:-help}; shift || true
case "$c" in
  heartbeat)
    grep -a "step ./500" "$TRAIN_LOG" | tail -n "${1:-3}" ;;
  cp)
    last=$(ls "$ROOT"/saves_v104/ | grep -oE "cp[0-9]+" | sort -V | tail -1)
    n="${1:-${last#cp}}"
    cnt=$(ls "$ROOT"/saves_v104/ | grep -c "cp${n}_rank")
    echo "latest=${last}  cp${n}_ranks=${cnt}/16"
    grep -a "CP saved: step=${n} " "$TRAIN_LOG" | tail -1 ;;
  sampler)
    tail -n "${1:-8}" "$ROOT/perf/samples.csv" ;;
  serve-health)
    curl -s -o /dev/null -w "health=%{http_code}\n" http://127.0.0.1:8001/health ;;
  prep-data)
    # agentbench jsonl = {"messages":[...]} (their unified image accepted it);
    # the stock vllm CustomDataset demands a "prompt" column. One-way convert
    # into OUR namespace (their specbench dir stays read-only):
    python3 <<'EOF'
import json, os, glob
SRC = "/mnt/cephfs/hw/zhujieming/specbench/agentbench_data"
DST = "/data/v104/eval_data"
os.makedirs(DST, exist_ok=True)
for f in sorted(glob.glob(f"{SRC}/*.jsonl")):
    rows, turns = [], set()
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "prompt" not in d and "messages" in d:
                turns.add(len(d["messages"]))
                d["prompt"] = "\n".join(m["content"] for m in d["messages"])
            rows.append(json.dumps(d, ensure_ascii=False))
    name = os.path.basename(f)
    with open(f"{DST}/{name}", "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"{name}: {len(rows)} rows, msg-turns={sorted(turns) if turns else 'native-prompt'}")
EOF
    echo "Bench input ready: $ROOT/eval_data (V105_DATADIR=$ROOT/eval_data)" ;;
  bench)
    tag="${1:-v105cp30}"
    echo "--- master log:"
    tail -n 4 "$ROOT/eval_logs/bench_${tag}_master.log" 2>/dev/null
    echo "--- finished datasets (K-bar vs baseline):"
    python3 - "$tag" <<'EOF'
import json, glob, os, sys
tag = sys.argv[1]
BASE = {"gsm8k_prompt": 4.327, "agentbench_0k_8k": 3.003,
        "agentbench_8k_16k": 3.462, "agentbench_16k_32k": 3.945,
        "agentbench_32k_64k": 3.474, "agentbench_64k_128k": 3.446,
        "agentbench_128k_256k": 3.431}
for f in sorted(glob.glob(f"/data/v104/eval_results/dspark_result_glm53-mtp-{tag}_*.json")):
    with open(f) as fh: d = json.load(fh)
    ds = os.path.basename(f).split(f"{tag}_")[1].rsplit("_2026", 1)[0]
    kb = d.get("spec_decode_acceptance_length")
    base = BASE.get(ds, float("nan"))
    delta = (kb - base) if kb is not None else float("nan")
    print(f"  {ds:22s} Kbar={kb} base={base} delta={delta:+.3f} "
          f"completed={d.get('completed')}/{d.get('num_prompts')}")
EOF
    ;;
  probe)
    exec docker exec glm53-train-v104 bash -c \
      "PYTHONPATH=/data/v104/mcore0182-src:\$PYTHONPATH python3 \
       /data/v104/glm-mtp-lora/scripts/v10/probe_shared_lora.py $*" ;;
  ps)
    docker ps --format "{{.Names}}\t{{.Status}}" ;;
  raw)
    # the ONLY sanctioned escape hatch for ad-hoc commands (no scratch files!)
    exec bash -c "$*" ;;
  log)
    f="${1:-$TRAIN_LOG}"; k="${2:-5}"
    tail -n "$k" "$ROOT/${f#/data/v104/}" 2>/dev/null || tail -n "$k" "$f" ;;
  *)
    grep -E "^#   " "$0" | sed 's/^#   //' ;;
esac
