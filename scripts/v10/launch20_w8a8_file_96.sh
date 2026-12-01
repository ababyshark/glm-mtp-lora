#!/bin/bash
# launch20_w8a8_file_96.sh - [V104 LAUNCH-20 / THE ARTIFACT TEST]
# Serve the PRODUCTION artifact /mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec on 96
# with 86's exact params (the in-service single-node Flash producer recipe) and
# MY file-side dump connector.
#
# Evidence ladder so far: every boot of the vendor-composite artifacts (bf16 /
# w4a8 / step494 + AutoConfig shim + LM-only flags) wedges at fftsplus aicore
# on 96 (#1-15, #19 — env mirror made no difference; GlMoeDsa controls #16/18
# die at ConstantPadNd). The w8a8-spec artifact serves healthy on 81/86/59 for
# 5+ days. Remaining discriminators for this ONE boot:
#   HEALTHY -> the vendor artifacts were the poison all along; machine + my
#     connector + lean env exonerated -> dump line switches to w8a8 teacher
#     (precision accepted by chenhao's production MTP5 line) -> run dump flow.
#   WEDGED (fftsplus) -> 96 machine-level guilt (86 runs this artifact fine on
#     the same stack) -> move the teacher serve to another node.
# Env = 86's /proc/966955/environ exactly (lean: 10 vars), LOCAL_IP adjusted.
# Cmdline = 86 verbatim minus mooncake JSON, plus Example/file queue + my port.
set -u
LOCAL_IP=10.100.1.96
MODEL=/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec
STATE=/mnt/cephfs/v104_hqueue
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

# our extract-mode patch gate (python-level, kernel-independent)
export V104_SKIP_SAMPLER_WARMUP=1

mkdir -p "$STATE"

echo "=== LAUNCH-20 prod-artifact + 86-recipe + file-connector: $MODEL, UTC $(date -u '+%F %T') ==="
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
    --kv_transfer_config '{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": "'"$STATE"'"}}' \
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
    > /data/v104/dump_serve96_v3.log 2>&1
