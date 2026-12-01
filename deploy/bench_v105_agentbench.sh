#!/bin/bash
# V10.5 agentbench runner — our copy of run_vllm_agentbench.sh (user-provided
# harness, 7 datasets) with double-safe naming:
#   - result filenames carry OUR prefix (glm53-mtp-v105) + a timestamp
#   - logs under /data/v104/eval_logs, never their specbench dir
# The shared RESULT_DIR stays the specbench one only if V105_RESULT_DIR is
# explicitly set; default = our own dir (zero chance of touching others).
set -u
BASE_URL="${1:-http://127.0.0.1:8001}"
MODEL=glm-5.3
TAG="${V105_TAG:-v105cp10}"
DATADIR="${V105_DATADIR:-/mnt/cephfs/hw/zhujieming/specbench/agentbench_data}"
RESULT_DIR="${V105_RESULT_DIR:-/data/v104/eval_results}"
LOGD="${V105_EVAL_LOGD:-/data/v104/eval_logs}"
mkdir -p "$RESULT_DIR" "$LOGD"
TS=$(date +%Y%m%d_%H%M%S)
START_TS=$(date +%s)

for ds in gsm8k_prompt agentbench_0k_8k agentbench_8k_16k agentbench_16k_32k \
          agentbench_32k_64k agentbench_64k_128k agentbench_128k_256k; do
  echo "======== bench: ${ds} (tag ${TAG}) ========"
  vllm bench serve \
    --model "${MODEL}" \
    --tokenizer "/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec/" \
    --dataset-name custom \
    --max-concurrency 1 \
    --base-url "${BASE_URL}" \
    --save-result --save-detailed \
    --result-dir "${RESULT_DIR}" \
    --result-filename "dspark_result_glm53-mtp-${TAG}_${ds}_${TS}.json" \
    --dataset-path "${DATADIR}/${ds}.jsonl" \
    --trust-remote-code \
    --num-prompts 50 \
    --no-oversample \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --skip-chat-template \
    --disable-shuffle \
    --custom-output-len 256 \
    --seed 42 \
    > "$LOGD/bench_${TAG}_${ds}.log" 2>&1 \
    || { echo "BENCH FAILED ${ds}"; exit 4; }
done

END_TS=$(date +%s)
TOTAL=$((END_TS - START_TS))
printf "All datasets done. Total: %dh %02dm %02ds (%ds)\n" \
  $((TOTAL/3600)) $(((TOTAL%3600)/60)) $((TOTAL%60)) "${TOTAL}"
echo "K-bar extraction: grep the serve log for spec counters + the result JSONs in $RESULT_DIR"
