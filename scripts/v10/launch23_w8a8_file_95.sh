#!/bin/bash
# launch23_w8a8_file_95.sh - [V104 LAUNCH-30] the single-layer [45] return.
# LAUNCH-25 borrowed .78's 7-layer aux list to bisect the KV-group error;
# root cause turned out to be glm5next/cache_config.py (the ascend-side
# glm5 grouping absorbed HiddenStateCacheSpec; .78's ab62d843 version
# isolates it - synced in LAUNCH-29, which booted healthy). With that fix
# in place the aux list is free again: [45] (the v104 loader contract's
# single layer) gives 1.07 GB/window instead of 7.5 GB - the 7-layer
# dump's 7.5 GB gather died on the AiCPU slow path with an aicpu
# execution timeout (507017) 10 min into the D2H. Everything else stays
# the #21 recipe (prod w8a8 artifact, 86-verbatim params, lean env,
# Example file connector -> /mnt/cephfs/v104_hqueue).
set -u
LOCAL_IP=10.100.1.95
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

echo "=== LAUNCH-23 95 migration: $MODEL, UTC $(date -u '+%F %T') ==="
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
    --kv_transfer_config '{"kv_connector": "ExampleHiddenStatesConnector", "engine_id": "v104-95-teacher-01", "kv_buffer_device": "npu", "kv_buffer_size": 1000000000.0, "kv_role": "kv_producer", "kv_rank": 0, "kv_parallel_size": 1, "kv_ip": "127.0.0.1", "kv_port": 14579, "kv_connector_extra_config": {"shared_storage_path": "/mnt/cephfs/v104_hqueue"}}' \
    --additional-config '{"multistream_overlap_shared_expert": true}' \
    > /data/v104/dump_serve95_v1.log 2>&1
