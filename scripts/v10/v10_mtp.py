"""V10 MTP layer (layers.45) — Glm5Next draft layer on mcore 0.18.2's
MultiTokenPrediction machinery. NON-QUANTIZED clean path (unlike the V8
W4A8 contract, Flash MTP has NO own-embed / NO rot / NO own draft head):

  h = hnorm(hidden);  e = enorm(Emb(t+1))          # main embedding (mcore passes it)
  x = eh_proj(cat([h, e]))                          # combined [4096, 8192]
  h_mtp = MTPInnerLayer(x)                          # DSA attn + MoE, STANDARD residual
  logits = lm_head(final_layernorm(h_mtp))          # shared head = MAIN output_layer

mcore 0.18.2 wiring (probed 2026-11-19):
- MultiTokenPredictionLayer builds enorm/hnorm/eh_proj(=ColumnParallelLinear(2h,h))/final_layernorm
  from its submodules spec; the inner layer from mtp_model_layer spec.
- _concat_embeddings cats (enorm(emb), hnorm(hidden)) = **[e | h]** order —
  and the GLM checkpoint eh_proj is ALREADY [e | h] (diag v2 cell D,
  2026-11-20: raw order draft CE 1.37 vs swapped 12.72 — the earlier [h|e]
  推断 was WRONG; fill swaps OFF by default, GLM53_V10_EH_SWAP=1 to repro).
- final_layernorm == checkpoint shared_head.norm.
- The inner self_attention spec MUST carry params={"attn_mask_type": causal}
  (MultiTokenPredictionLayer SUPPORTED_ATTN_MASK assert).
- Draft head = main output_layer (mcore process_mtp_loss default) ✓ Flash shared-head.
"""
from megatron.core import tensor_parallel
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionBlockSubmodules,
    MultiTokenPredictionLayer,
    MultiTokenPredictionLayerSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.utils import make_viewless_tensor

from v10_modules import GlmRMSNorm


def _patch_mtp_embedding_no_roll():
    """GLM/DSv3 depth-1 convention (diag E4, 2026-11-20): the draft input
    embedding is e(t) — the CURRENT token's embedding — paired with h(t) to
    predict t+1. mcore 0.18.2 _get_embeddings rolls input_ids by -1 (e(t+1)),
    which puts the vendor-trained MTP off-distribution (draft CE 12.72 with
    e(t+1) vs 11.73 with e(t); a trained draft must be ~2-6). This patch
    removes the INPUT roll only — the LABEL roll in process_mtp_loss (-1,
    predict t+1) is correct and stays. Env: GLM53_V10_MTP_E_T=0 disables."""
    import megatron.core.transformer.multi_token_prediction as _mtp_mod

    orig = _mtp_mod.MultiTokenPredictionLayer._get_embeddings
    if getattr(orig, "_v10_no_roll", False):
        return

    def no_roll_embeddings(self, input_ids, position_ids, embedding,
                           hidden_states, packed_seq_params=None,
                           padding_mask=None):
        decoder_input = embedding(input_ids=input_ids, position_ids=position_ids)
        decoder_input = decoder_input[0] if isinstance(decoder_input, tuple) \
            else decoder_input
        hidden_states = make_viewless_tensor(inp=hidden_states,
                                             requires_grad=True, keep_graph=True)
        return input_ids, position_ids, padding_mask, decoder_input, hidden_states

    no_roll_embeddings._v10_no_roll = True
    _mtp_mod.MultiTokenPredictionLayer._get_embeddings = no_roll_embeddings


def _patch_mtp_checkpoint_padding_mask():
    """mcore 0.18.2 (571370c82) bug: MultiTokenPredictionLayer.forward passes
    padding_mask into _checkpointed_forward, whose signature lacks it — fires
    the moment recompute_granularity=full + MTP (V10 T4, 2026-11-20). Flash
    has no padding_mask semantics (always None in V10): dropping the kwarg is
    exactly equivalent."""
    import megatron.core.transformer.multi_token_prediction as _m
    cls = _m.MultiTokenPredictionLayer
    orig = cls._checkpointed_forward
    if getattr(orig, "_v10_padding_mask_fix", False):
        return

    def fixed(self, *args, **kwargs):
        kwargs.pop("padding_mask", None)
        return orig(self, *args, **kwargs)

    fixed._v10_padding_mask_fix = True
    cls._checkpointed_forward = fixed


def patch_mtp_moe_sp_shard(model):
    """V10.4 bomb 17 (run-18, 2026-11-24): 128GiB MoE permute OOM in the MTP
    chain path. The MTP block runs FULL-S (V10DSAAttention.o_proj all-reduces
    — the V10 stack is full-S-replicated by design), but mcore's
    MoEAllGatherTokenDispatcher input contract is the SP SHARD [S/TP, B, H]
    per rank (its internal gather is xTP). Fed the full [S] it gathers x16
    and permutes [16*S*topk, H] = 128GiB at S=131072 -> instant OOM (22.67GiB
    free). The teacher path survives because _segment slices the rank's shard
    before every MoE call (v10_layers.py); the vendor MTP TransformerLayer
    has no such guard. run-17's "stable chain phase" never reached this site
    (killed minutes before the first permute).

    Fix (instance-level — the teacher's own MoE instances are NOT touched):
    wrap every MoE under model.mtp — slice the rank's [S/TP] shard, feed it
    in GLM53_V10_MOE_CHUNK row chunks (routed transients ~0.5GiB/call, same
    as the teacher), gather the outputs back to full-S.

    Gradient-safe: the MoE boundary ops are row-wise, and the upstream
    ColumnParallel backwards all-reduce the zero-padded per-rank input
    grads into the full grad (the same algebra that makes mcore's native
    SP flow correct). Backward recompute re-runs the wrap (deterministic).

    Gate GLM53_V10_MTP_MOE_SP=0 disables. Guard `shard > chunk_rows` keeps
    small-S calls (unit tests, teacher chunk calls S<=2048) pass-through."""
    import os
    import torch

    if os.environ.get("GLM53_V10_MTP_MOE_SP", "1") != "1":
        return 0
    try:
        from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    except Exception:
        return 0
    from megatron.core.parallel_state import (
        get_tensor_model_parallel_group as _tp_group,
        get_tensor_model_parallel_rank as _tp_rank,
        get_tensor_model_parallel_world_size as _tp_size)
    from megatron.core.tensor_parallel.mappings import (
        _gather_along_first_dim)

    chunk_rows = int(os.environ.get("GLM53_V10_MOE_CHUNK", "2048"))
    mtp = getattr(model, "mtp", None)
    if mtp is None:
        return 0
    n = 0
    for m in mtp.modules():
        if isinstance(m, BaseMoELayer) and not getattr(m, "_v10_moe_sp", False):
            orig = m.forward

            def sp_forward(hidden_states, *args, _orig=orig, **kwargs):
                S_ = hidden_states.shape[0]
                tpn = _tp_size()
                shard = S_ // tpn
                if S_ >= tpn and S_ % tpn == 0 and shard > chunk_rows:
                    r = _tp_rank()
                    my = hidden_states[r * shard:(r + 1) * shard]
                    outs, bias, as_tuple = [], None, False
                    for c0 in range(0, shard, chunk_rows):
                        o = _orig(my[c0:c0 + chunk_rows], *args, **kwargs)
                        if isinstance(o, tuple):
                            as_tuple = True
                            bias = o[1]
                            o = o[0]
                        outs.append(o)
                    o_full = _gather_along_first_dim(
                        torch.cat(outs, dim=0), group=_tp_group())
                    # mirror the original return structure exactly — mcore's
                    # _forward_mlp unpacks (output, bias) tuples
                    return (o_full, bias) if as_tuple else o_full
                return _orig(hidden_states, *args, **kwargs)

            m._v10_moe_sp = True
            m.forward = sp_forward
            n += 1
    return n


def _mtp_inner_spec(moe):
    """Standard-residual inner layer: DSA attn + MoE (checkpoint layers.45 has
    input_layernorm/post_attention_layernorm, NO hc_* keys)."""
    from v10_dsa import V10DSAAttention

    attn = ModuleSpec(module=V10DSAAttention,
                      params={"attn_mask_type": AttnMaskType.causal})
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=GlmRMSNorm,
            self_attention=attn,
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=GlmRMSNorm,
            mlp=moe,
            mlp_bda=get_bias_dropout_add,
        ),
    )


def build_mtp_block_spec(num_experts=288):
    """MTP block spec with the Flash draft layer (MoE experts = main stack's)."""
    import os

    from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec

    if os.environ.get("GLM53_V10_MTP_E_T", "1") == "1":
        _patch_mtp_embedding_no_roll()
    _patch_mtp_checkpoint_padding_mask()
    moe = get_moe_module_spec(use_te=False, num_experts=num_experts,
                              moe_grouped_gemm=False)
    from v10_grouped_experts import V10GroupedExperts, grouped_enabled
    from v10_grouped_mm import V10GroupedExpertsMM, mm_enabled
    if mm_enabled():
        # V11 fused-op experts (ledger #22's real fix) — frozen experts
        # under MTP-LoRA only (dw not implemented on the fused path).
        moe.keywords["submodules"].experts = V10GroupedExpertsMM
    elif grouped_enabled():
        # the MTP draft layer is MoE too — same pad+bmm swap (mtp.experts
        # is full-param trainable per the freeze contract)
        moe.keywords["submodules"].experts = V10GroupedExperts
    inner = _mtp_inner_spec(moe)

    mtp_layer_spec = ModuleSpec(
        module=MultiTokenPredictionLayer,
        submodules=MultiTokenPredictionLayerSubmodules(
            enorm=GlmRMSNorm,
            hnorm=GlmRMSNorm,
            eh_proj=tensor_parallel.ColumnParallelLinear,
            mtp_model_layer=inner,
            layer_norm=GlmRMSNorm,          # == checkpoint shared_head.norm
        ),
    )
    return MultiTokenPredictionBlockSubmodules(layer_specs=[mtp_layer_spec])
