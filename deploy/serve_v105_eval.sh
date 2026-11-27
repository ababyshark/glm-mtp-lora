#!/bin/bash
# V10.5 MTP eval serving — specbench integration (harness per user direction).
# Template = launch_glm53_flash_dflash2_68.sh (the Flash backbone flags,
# verified against /mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec) with the draft
# method swapped to deepseek_mtp K=5 (user: "ours is the MTP, not other draft
# models"). ALL names/paths are OURS (user: "don't overwrite others' results"):
#   - our container name (glm53-mtp-eval-v105), never theirs
#   - our logs under /data/v104/eval_logs, never their specbench dir
#   - the model dir = our stitched output (symlink farm; the vendor sources
#     are only ever READ)
# usage: serve_v105_eval.sh <STITCHED_MODEL_DIR> [PORT]
set -euo pipefail
MODEL="${1:?usage: serve_v105_eval.sh <STITCHED_MODEL_DIR> [PORT]}"
PORT="${2:-8001}"
NAME="glm53-mtp-eval-v105"
IMAGE="${IMAGE:-local/glm53-dflash2-unified:80k32k-20261111-v2}"
LOGD="${V105_EVAL_LOGD:-/data/v104/eval_logs}"
mkdir -p "$LOGD"

docker rm -f "$NAME" >/dev/null 2>&1 || true

docker run -d \
  --name "$NAME" \
  --network host \
  --ipc host \
  --shm-size 512g \
  --security-opt label=disable \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /mnt/cephfs:/mnt/cephfs \
  -v /data:/data \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  "$IMAGE" \
  /usr/local/python3.12.16/bin/python -m vllm.entrypoints.cli.main serve "$MODEL" \
    --host 0.0.0.0 --port "$PORT" --max-model-len 512000 \
    --data-parallel-size 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --seed 1024 --served-model-name glm-5.3 \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --trust-remote-code --quantization ascend \
    --kv-cache-dtype auto --gpu-memory-utilization 0.90 \
    --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45 \
    --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64]}' \
    --additional-config '{"multistream_overlap_shared_expert":true}' \
    --api-server-count 1

docker logs -f "$NAME" > "$LOGD/vllm_serve_v105.log" 2>&1 &
echo $! > "$LOGD/vllm_serve_v105.log.pid"
echo "Started $NAME on :$PORT (model $MODEL, log $LOGD/vllm_serve_v105.log)"
echo "Wait for health: curl http://127.0.0.1:$PORT/health"
