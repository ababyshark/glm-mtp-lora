#!/bin/bash
# V10.4 training on .95 (ceph-node3, container glm-5.3-train, 16 NPU) —
# chenhao-aligned MTP-only chain-CE on the W8A8-spec dequant base.
#   base     = /data/v104/vendor_bf16 — one-time dequant of
#              /mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec
#              (v10_dequant_vendor.py; 38772 tensors, 891 MTP, 134 shards;
#              the stitching target stays the ORIGINAL w8a8-spec dir —
#              this BF16 copy is the TRAINING-side teacher only).
#   data     = /data/v104/data_full128k — FULL-LENGTH rows (user directive
#              2026-11-24: 指定数据 + 最大序列长度 128K = no 4096 windowing;
#              v10_data_arrow.py prep --window 131072 of chenhao's 200k
#              seq128k dataset; rows 10k-131k, loss_mask = response tails,
#              ~1.1% density — the chain-CE path row-selects masked targets
#              BEFORE the head so 131k rows retain ~(625/128) full-vocab
#              chunk graphs instead of ~1024: 81GB -> ~0.4GB per step).
#   recipe   = V10.4 (docs/V10.4_PLAN.md):
#     MTP_ONLY=1 + CHAIN_CE=1 : teacher frozen no_grad, full-param MTP
#     loss: beta-weighted 5-step chain CE, beta=0.6 (chenhao kv_sequence)
#     TV loss OFF (Arm CE); GLM53_V10_TV_W for the Arm TV single-variable
#     LR 1e-5 (chenhao align), warmup 20, clip 1.0, cosine
#     KL/agree/margin/draft lanes OFF (=0)
#   500 steps, CP@10 -> v10_stitch_mtp.py -> w8a8-spec serve -> K-bar.
# Stack = mtpv8-shm (torch_npu 2.10.0.post7, mcore 0.18.2 @
# /data/v104/mcore0182-src, container system python3).
# PRE-FLIGHT INTERLOCK: the production vLLM serve owns the 16 NPUs — the
# launcher REFUSES to start while any NPU card is in use (user must stop
# the serve first; that stop needs an explicit human decision).
set -u
ROOT=/data/v104
VENDOR=${V10_VENDOR_DIR:-$ROOT/vendor_bf16}
ARROW=${GLM53_V10_ARROW_DATA:-$ROOT/data_full128k}
MCORE=${MCORE:-$ROOT/mcore0182-src}   # NOT ${PYTHONPATH:-...}: the container
                                       # env presets PYTHONPATH with CANN paths
PY=${PY:-python3}
GIT_TREE="$(cd "$(dirname "$0")/.." && pwd)"

for d in "$VENDOR" "$ARROW" "$MCORE"; do
  if [ ! -d "$d" ]; then
    echo "[launch_v104_train_95] missing precondition dir: $d" >&2
    exit 1
  fi
done
if [ ! -f "$ARROW/manifest.json" ]; then
  echo "[launch_v104_train_95] arrow prep not done: $ARROW/manifest.json" \
       "(run v10_data_arrow.py prep first)" >&2
  exit 1
fi
if [ ! -f "$VENDOR/model.safetensors.index.json" ]; then
  echo "[launch_v104_train_95] vendor dequant not done: no index.json" >&2
  exit 1
fi

# ---- NPU interlock: refuse to start while any card has live processes ----
# (probed format 2026-11-24: Ascend910B is dual-die — 8 physical cards x
# 2 dies = 16 davinci devices, but the npu-smi process table is per CARD:
# idle = 8x "No running processes found in NPU <i>"; a busy card lists its
# PIDs instead and drops that line)
NPU_CARDS=${NPU_CARDS:-8}
FREE=$(npu-smi info 2>/dev/null | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g' \
       | grep -c "No running processes found in NPU")
if [ "${FREE:-0}" -lt "$NPU_CARDS" ]; then
  echo "[launch_v104_train_95] NPU interlock: only $FREE/$NPU_CARDS cards free —" \
       "live processes are holding NPUs (prod serve?). Stop them first" \
       "(explicit human decision required; see HowTo.md teardown)." >&2
  exit 2
fi

export DISABLE_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TORCHDYNAMO_DISABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# ---- V10.4 surface + loss ----
# V10.5 (2026-11-26, RFC-20261126-001 §1.2): MTP-LoRA arm — run with
#   GLM53_V10_MTP_ONLY=0 GLM53_V10_MTP_LORA=1 [GLM53_V10_MTP_LORA_LR=1e-4]
# (mutual exclusion enforced in v10_trainer.build_trainable; adapters are
# the whole trainable surface, MTP base frozen — optimizer ~0.3-1G/card).
# Defaults below keep the V10.4 full-param arm replay-identical.
export GLM53_V10_MTP_ONLY=${GLM53_V10_MTP_ONLY:-1}
export GLM53_V10_MTP_LORA=${GLM53_V10_MTP_LORA:-0}
export GLM53_V10_MTP_LORA_LR=${GLM53_V10_MTP_LORA_LR:-1e-4}
export GLM53_V10_CHAIN_CE=1
export GLM53_V10_MTP_STEPS=5
export GLM53_V10_BETA=0.6
export GLM53_V10_TV_W=${GLM53_V10_TV_W:-0}
# ---- optimizer (chenhao align) ----
export GLM53_V10_MTP_LR=${GLM53_V10_MTP_LR:-1e-5}
export GLM53_V10_WARMUP=20
export GLM53_V10_COSINE=1
export GLM53_V10_MIN_LR=1e-6
export GLM53_V10_CLIP=1.0
export GLM53_V10_RECOMPUTE=full
# ---- legacy lanes OFF (pure CE arm) ----
export GLM53_MTP_DISTILL_WEIGHT=0
export GLM53_V10_AGREE_W=0
export GLM53_V10_MARGIN_W=0
export GLM53_V10_DRAFT_W=0
export GLM53_V10_TOPK_KL=0
# ---- V10.4 freeze surface: OFF (chenhao full-param counter-evidence;
# V10.3's narrow-domain freeze verdict was for 100-step LoRA+MTP runs) ----
export GLM53_V10_FREEZE_MTP_ROUTER=0
export GLM53_V10_FREEZE_MTP_NORMS=0
export GLM53_V10_FREEZE_EH_PROJ=0

export GLM53_V10_ARROW_DATA=$ARROW
export V10_VENDOR_DIR=$VENDOR
# ---- V10.4 128k memory knobs (run-8 evidence: at the MoE the layer's
# irreducible double-stream boundary (block input view 6.4G + attn-segment
# output 6.4G) + 3.2G collapsed/y + 41G params ≈ 57G resident; the MoE
# dispatch needed one more shave). All value-identical chunk sizes.
# run-18 (2026-11-24, user-approved speedup restart after run-17's 100-120
# min teacher fwd): teacher layer-streaming holds the fwd peak at ~10G with
# ~29G headroom, so the OOM-era chunk shrinkage is rolled back and widened —
# finer chunks were launch/sync-bound (512 attn chunks x 45 layers ≈ 250ms
# each; MoE 16 dispatcher calls/layer each with 2 host syncs). Divisibility:
# 131072 % {1024,8192,2048} = 0; SP shard 8192 % 2048 = 0 (4 MoE calls/layer,
# routed transient ~2.1GiB/call). ----
export GLM53_V10_ATTN_CHUNK=${GLM53_V10_ATTN_CHUNK:-256}   # DSA gather kg/vg (bomb19: at 1024 the chain-k-late kg [4,1024,1025,256] fp32 = 4GiB + vg 2.1G on 56.96G graph; 256 -> 1G+0.5G)
export GLM53_V10_HC_CHUNK=${GLM53_V10_HC_CHUNK:-2048}      # mHC gate fp32 transient
export GLM53_V10_STREAM_CHUNK=${GLM53_V10_STREAM_CHUNK:-8192}  # segment collapse/expand
export GLM53_V10_IDX_CHUNK=${GLM53_V10_IDX_CHUNK:-512}     # DSA indexer block (bomb18: 2048 made the recompute einsum [2048,1,32,32768] fp32 = 8.6GiB; 512 -> 2.1GiB)
export GLM53_V10_KDA_BLOCK=${GLM53_V10_KDA_BLOCK:-64}      # KDA 6-D precompute block
export GLM53_V10_MOE_CHUNK=${GLM53_V10_MOE_CHUNK:-2048}    # MoE rows/call from the rank's SP shard (x16 gather => routed ~2.1GiB/call)
# V11 grouped-mm (commit ec84989): the routed experts via npu_grouped_matmul
# (op fwd + custom dx bwd) — the launch-storm cure, ledger #22's real fix.
# Tolerance-class (bf16 op vs loop: fwd rel ~5e-3, A/B-gated); routed
# experts must stay FROZEN (MTP-LoRA — loud guard otherwise).
export GLM53_V10_GROUPED_MM=${GLM53_V10_GROUPED_MM:-1}     # 1 = fused op; unset/0 + GLM53_V10_GROUPED=1 = pad+bmm; both off = SequentialMLP loop
export GLM53_V10_TEACHER_OFFLOAD=${GLM53_V10_TEACHER_OFFLOAD:-1}  # chain-phase swap (inert when streaming)
export GLM53_V10_TEACHER_STREAM=${GLM53_V10_TEACHER_STREAM:-1}    # per-layer weight streaming: fwd peak ~59G -> ~10G
export V10_OUTPUT_DIR=${V10_OUTPUT_DIR:-$ROOT/saves_v104}
export TMPDIR=${TMPDIR:-$ROOT/tmp}      # NOT /tmp — container rootfs fills
mkdir -p "$TMPDIR" "$V10_OUTPUT_DIR"
export PYTHONPATH=$MCORE:${PYTHONPATH:-}   # mcore first, CANN paths preserved
mkdir -p "$GIT_TREE/logs"
cd "$GIT_TREE"
STEPS=${V10_STEPS:-500}
CPINT=${V10_CP_INTERVAL:-10}   # run-18: 50 -> 10 (early stitchable artifacts; save ~1G/CP, trivial)
V10_LOG=${V10_LOG:-$GIT_TREE/logs/v104_train_95.log}
# V10_SKIP: data-cursor skip on resume — REQUIRED with V10_LOAD_CP. The
# trainer's auto-derive (v10_trainer.py L1049) runs AFTER the batcher
# pre-skip (L783) so it never takes effect: without V10_SKIP the resumed
# loop re-consumes order[0..] (first N windows re-trained, last N of the
# 500-window h stock never seen). V10_SKIP == restored steps (cp30 -> 30).
exec $PY -m torch.distributed.run --nproc_per_node=16 --master_port=29793 \
  scripts/v10/v10_trainer.py \
  --max-steps "$STEPS" --cp-interval "$CPINT" --tp-size 16 --batch-size 1 \
  --vendor "$VENDOR" \
  --output-dir "$V10_OUTPUT_DIR" \
  ${V10_LOAD_CP:+--load-cp "$V10_LOAD_CP"} \
  ${V10_SKIP:+--skip-batches "$V10_SKIP"} \
  > "$V10_LOG" 2>&1
