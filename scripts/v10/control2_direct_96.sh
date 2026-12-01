#!/bin/bash
# control2_direct_96.sh - [V104 CONTROL-2 / Test A] direct-CLI smoke serve on 96.
# Mirrors the IN-SERVICE producer cmdline (83/84: python -m vllm.entrypoints.cli.main
# serve, GlmMoeDsa w4a8-spec, DP1/TP16/EP, mnbt 8192, seqs 2, mml 131073,
# enforce-eager, flashcomm1) MINUS speculative_config/extract plumbing MINUS
# mooncake kv_transfer (96 must not join the 10.100.1.74 producer cluster).
#
# Question answered: does 96's machine+build serve GlmMoeDsa AT ALL via the
# production code path?
#
# Context: control #16 (launch_vllm.py + file backend, 6+2 legacy stack) died
# 06:13:17 UTC with aclnnConstantPadNd NPU error 507015 -> aicore exception
# (chip0/die0) during profile_run dummy forward, AFTER weights loaded 110/110
# and shared-expert validation kernels PASSED. Versions (vllm 0.30.0+empty,
# vllm-ascend 0.30.0), CANN (cann-9.2.1), driver (26.1.1), firmware
# (V100R001C10SPC009B220) and core source md5s are IDENTICAL to 83/84; the
# v104hdump patches are no-ops without extract_hidden_states (this run).
#
# Verdict:
#   HEALTH-OK + 1-token round-trip -> machine exonerated; wedge lives in the
#     speculators/extract plumbing (launch_vllm.py, drafter, file backend) ->
#     rebuild Flash dump serve in production style (direct CLI + native
#     --speculative_config + a file-side connector).
#   aicore wedge again -> 96 machine/device state is the culprit despite
#     identical software -> host-level forensics / different-machine decision.
set -u
LOCAL_IP=10.100.1.96
MODEL=/mnt/cephfs/weight/GLM-5.3-w4a8-spec
OUT=/data/v104/cache_control2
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
export ASCEND_WORK_PATH=/data/v104/ascend_work_control2
export TORCHINDUCTOR_CACHE_DIR=$OUT/cache/torchinductor
export VLLM_CACHE_ROOT=$OUT/cache/vllm
export HF_HOME=$OUT/cache/hf
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ASCEND_ENABLE_MLAPO=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$HF_HOME" "$ASCEND_WORK_PATH"

echo "=== CONTROL-2 direct-CLI smoke: $MODEL on $LOCAL_IP, UTC $(date -u '+%F %T') ==="
exec python -m vllm.entrypoints.cli.main serve "$MODEL" \
    --host 0.0.0.0 \
    --port 8462 \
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
    > /data/v104/control2_direct_96.log 2>&1
