#!/bin/bash
# control3_glmoe_spec_96.sh - [V104 CONTROL-3 / #18] producer-mirror boot on 96.
# = #17 (direct CLI, GlMoeDsa w4a8-spec, DP1/TP16/EP, mnbt 8192, seqs 2,
#   mml 131073, gpu-mem 0.86, enforce-eager, flashcomm1, chunked+prefix)
#   PLUS --speculative_config (extract_hidden_states, eagle_aux [1,20,38,56,75,78])
#   which suppresses the model's built-in deepseek_mtp drafter — exactly like prod
#   PLUS file-side ExampleHiddenStatesConnector (kv_producer -> control queue).
#
# Why: #17 died at startup rendezvous — rank 0 hung >300s inside HCCL comm
#   creation for the BUILT-IN drafter's MoE (w4a8 all-to-all, comm 135); that
#   path is never exercised in prod (prod always overrides the drafter with the
#   extract dummy). #16 (launch_vllm.py wiring, mnbt 32768/seqs 6/gpu 0.75)
#   died at profile_run ConstantPadNd — GlMoeDsa at mnbt 8192 never tested.
#
# Verdict: HEALTH-OK + control-queue file written -> machine + spec machinery +
#   file connector all exonerated on 96 -> next = Flash swap (#19).
#   Same ConstantPadNd wedge -> machinery-level on 96 despite prod-identical
#   software (versions/CANN/driver/firmware/md5 all matched 83/84) -> host-level
#   forensics route.
set -u
LOCAL_IP=10.100.1.96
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
export VLLM_ASCEND_ENABLE_NZ=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_FUSED_MC2=0
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=3600
export ACL_OP_INIT_MODE=1
export ASCEND_A3_ENABLE=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export VLLM_CPU_AFFINITY=1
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

echo "=== CONTROL-3 producer-mirror + spec + file-connector: $MODEL, UTC $(date -u '+%F %T') ==="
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
    > /data/v104/control3_glmoe_spec_96.log 2>&1
