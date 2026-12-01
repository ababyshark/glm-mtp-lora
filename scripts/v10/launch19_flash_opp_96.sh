#!/bin/bash
# launch19_flash_opp_96.sh - [V104 LAUNCH-19] Flash teacher dump serve with the
# PRODUCER env mirror, including ASCEND_CUSTOM_OPP_PATH (fla_npu custom kernels).
#
# THE FINDING: 83/84 producers run with
#   ASCEND_CUSTOM_OPP_PATH=.../fla_npu/opp/vendors/fla_npu_transformer:.../op_api/lib
# (linear-attention/flex kernels registered into CANN). All 17 of our launches
# on 96 ran WITHOUT it — the identical kernel package sits unused on disk in
# glm-5.3-train (md5-verified same as 83). fla_npu is precisely the kernel
# family for glm5next's mamba/KDA/linear-attention stack; stock-CANN fallbacks
# are the prime suspect for the aicore wedges (fftsplus / ConstantPadNd 507015).
#
# Env deltas vs our old launches (producer /proc/<pid>/environ mirror):
#   + ASCEND_CUSTOM_OPP_PATH (the fix candidate)
#   + ASCEND_ENABLE_USE_FABRIC_MEM=1 (prod sets it; pd_pair legacy UNSET it)
#   + VLLM_DISABLE_SHARED_EXPERTS_STREAM=1, VLLM_USE_FASTOKENS=1,
#     ASCEND_AUTO_CONNECT=1, ASCEND_TRANSFER_TIMEOUT=31000,
#     TORCHINDUCTOR_COMPILE_THREADS=1, PYTORCH_NVML_BASED_CUDA_CHECK=1,
#     ATB_MATMUL_SHUFFLE_K_ENABLE=1, ATB_STREAM_SYNC_*=0
#   HCCL_BUFFSIZE 2048->1024; VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS 7200->30000
#   - dropped (dead vars, "Unknown vLLM env var" warnings):
#     VLLM_ASCEND_ENABLE_NZ / _FUSED_MC2 / _MLAPO; also dropped
#     ENABLE_SPARSE / VLLM_CPU_AFFINITY (prod does not set them).
# Serve = our Flash dump wiring (direct CLI + extract spec JSON + file
# connector + LM-only flags + v104hdump patch set), params minimal
# (mnbt 1024/seqs 1 — activation-tightest for bf16 37.5G/die + KV 12.5G).
set -u
LOCAL_IP=10.100.1.96
MODEL=/data/v104/vendor_bf16
OUT=/data/v104/cache_flash
STATE=/mnt/cephfs/v104_hqueue
NIC=bond0
FLA=/usr/local/python3.12.16/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC"
export TP_SOCKET_IFNAME="$NIC"
export HCCL_SOCKET_IFNAME="$NIC"
export HCCL_OP_EXPANSION_MODE=AIV
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=20
export HCCL_BUFFSIZE=1024
export HCCL_TRANSFER_TIMEOUT=600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=3600
export ACL_OP_INIT_MODE=1
export ASCEND_A3_ENABLE=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export PYTHONHASHSEED=0
unset ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ASCEND_CUSTOM_OPP_PATH="$FLA:$FLA/op_api/lib"
export ASCEND_AUTO_CONNECT=1
export ASCEND_TRANSFER_TIMEOUT=31000
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
export PYTORCH_NVML_BASED_CUDA_CHECK=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export ATB_MATMUL_SHUFFLE_K_ENABLE=1
export ATB_STREAM_SYNC_EVERY_RUNNER_ENABLE=0
export ATB_STREAM_SYNC_EVERY_KERNEL_ENABLE=0
export ATB_STREAM_SYNC_EVERY_OPERATION_ENABLE=0
export ATB_COMPARE_TILING_EVERY_KERNEL=0

export TMPDIR=/tmp
export ASCEND_WORK_PATH=/data/v104/ascend_work_flash
export TORCHINDUCTOR_CACHE_DIR=$OUT/cache/torchinductor
export VLLM_CACHE_ROOT=$OUT/cache/vllm
export HF_HOME=$OUT/cache/hf
export VLLM_USE_V2_MODEL_RUNNER=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

# our extract-mode patch gates (EAGLE3 bypass already in the patched tree)
export V104_SKIP_SAMPLER_WARMUP=1

mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$HF_HOME" "$ASCEND_WORK_PATH" "$STATE"

echo "=== LAUNCH-19 Flash + producer-env mirror + fla_npu OPP: $MODEL, UTC $(date -u '+%F %T') ==="
echo "=== ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH ==="
exec python -m vllm.entrypoints.cli.main serve "$MODEL" \
    --speculative_config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [45]}}}' \
    --kv_transfer_config '{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": "'"$STATE"'"}}' \
    --language-model-only \
    --skip-mm-profiling \
    --host 0.0.0.0 \
    --port 8460 \
    --api-server-count 1 \
    --safetensors-load-strategy prefetch \
    --data-parallel-size 1 \
    --tensor-parallel-size 16 \
    --seed 1024 \
    --enforce-eager \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 1 \
    --max-model-len 131073 \
    --gpu-memory-utilization 0.92 \
    --trust-remote-code \
    --additional-config '{"enable_flashcomm1": true, "multistream_overlap_shared_expert": true}' \
    > /data/v104/dump_serve96_v2.log 2>&1
