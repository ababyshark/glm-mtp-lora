#!/bin/bash
# launch22_noconn_96.sh - [V104 LAUNCH-22] THE CONNECTOR TEST.
# Identical to #21 (production w8a8 artifact + 86-verbatim params + lean env +
# synced tree) MINUS --kv_transfer_config entirely: no ExampleHiddenStates,
# no file queue, no producer role. Spec extract [45] stays.
#   HEALTHY -> the file connector was the wedge (re-plumb dump via mooncake).
#   FROZEN at the same all-gather frame -> 96 machine-level guilt FINAL:
#   same code+artifact+params+env+tree healthy on 86 for 5+ days.
set -u
LOCAL_IP=10.100.1.96
MODEL=/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec
FLA=/usr/local/python3.12.16/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer

export TASK_QUEUE_ENABLE=1
export ASCEND_CUSTOM_OPP_PATH="$FLA:$FLA/op_api/lib"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_IF_IP="$LOCAL_IP"
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=1800
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000

echo "=== LAUNCH-22 no-connector control: $MODEL, UTC $(date -u '+%F %T') ==="
exec python -m vllm.entrypoints.cli.main serve "$MODEL" \
    --host 0.0.0.0 \
    --port 8460 \
    --api-server-count 1 \
    --renderer-num-workers 1 \
    --tensor-parallel-size 16 \
    --distributed-executor-backend mp \
    --data-parallel-size 1 \
    --data-parallel-size-local 1 \
    --data-parallel-backend mp \
    --enable-expert-parallel \
    --max-model-len 131073 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 1 \
    --enable-chunked-prefill \
    --speculative_config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [45]}}}' \
    --quantization ascend \
    --kv-cache-dtype auto \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --served-model-name glm \
    --trust-remote-code \
    --seed 1024 \
    --safetensors-load-strategy prefetch \
    --gpu-memory-utilization 0.80 \
    --enforce-eager \
    --additional-config '{"multistream_overlap_shared_expert": true}' \
    > /data/v104/dump_serve96_v4.log 2>&1
