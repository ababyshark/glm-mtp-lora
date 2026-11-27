#!/bin/bash
# control3_glmoe_spec_95.sh - [V104 CONTROL-4] #18 config replayed on 95.
# Purpose: machine-level discriminator. #16/#17/#18 all died on 96 (GlmMoeDsa,
# ConstantPadNd aicore 507015, PC-identical) with production-identical params.
# The same serve on 95 (idle training machine, same container image, STOCK
# vllm tree — no v104hdump patches, they are no-ops for GlMoeDsa anyway):
#   HEALTHY -> 96 machine-level guilt confirmed -> move the dump line off 96.
#   Same wedge -> my config/stack is machine-independent -> different fix.
# Only deltas vs control3_glmoe_spec_96.sh: LOCAL_IP, log filename.
set -u
LOCAL_IP=10.100.1.95
MODEL=/mnt/cephfs/weight/GLM-5.3-w4a8-spec
OUT=/data/v104/cache_control3
STATE=/mnt/cephfs/v104_hqueue_control
NIC=bond0

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC"
export TP_SOCKET_IFNAME="$NIC"
export HCCL_SOCKET_IFNAME="$NIC"
export HCCL_OP_EXPANSION_MODE=AIV
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=20
export HCCL_BUFFSIZE=2048
export HCCL_TRANSFER_TIMEOUT=600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=3600
export ACL_OP_INIT_MODE=1
export ASCEND_A3_ENABLE=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export PYTHONHASHSEED=0
export ENABLE_SPARSE=1
unset ASCEND_ENABLE_USE_FABRIC_MEM ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES

export TMPDIR=/tmp
export ASCEND_WORK_PATH=/data/v104/ascend_work_control3
export TORCHINDUCTOR_CACHE_DIR=$OUT/cache/torchinductor
export VLLM_CACHE_ROOT=$OUT/cache/vllm
export HF_HOME=$OUT/cache/hf
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ASCEND_ENABLE_MLAPO=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$HF_HOME" "$ASCEND_WORK_PATH" "$STATE"

echo "=== CONTROL-4 #18-replay-on-95: $MODEL, UTC $(date -u '+%F %T') ==="
exec python -m vllm.entrypoints.cli.main serve "$MODEL" \
    --speculative_config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [1, 20, 38, 56, 75, 78]}}}' \
    --kv_transfer_config '{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": "'"$STATE"'"}}' \
    --host 0.0.0.0 \
    --port 8463 \
    --safetensors-load-strategy prefetch \
    --data-parallel-size 1 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --seed 1024 \
    --enforce-eager \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 2 \
    --max-model-len 131073 \
    --gpu-memory-utilization 0.86 \
    --quantization ascend \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --trust-remote-code \
    --additional-config '{"enable_flashcomm1": true, "multistream_overlap_shared_expert": true}' \
    > /data/v104/control3_glmoe_spec_95.log 2>&1
