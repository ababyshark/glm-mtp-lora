"""V10 Glm5NextLayer — one GLM decoder layer = mHC(attn segment) + mHC(ffn
segment), full custom forward (HF modeling_glm5_next MG:1293-1327 semantics,
parity-validated by the reference project).

Layer I/O: streams [S, B, n*H] between layers (n=4, bf16 throughout the
stream math); the FIRST layer expands the single post-embedding stream
(no-param copy); the LAST layer contracts via unconditional mean (HF
Glm5NextTextHyperHead). MTP layer has NO hc (checkpoint: no hc_* keys) and
is a plain layer — not this module.

Residual semantics: carried by the HC comb streams (NOT a standard
post-layer residual); sublayer outputs are net outputs by construction
(no BDA bypass trick needed — the 0.20-wrapper y_net−collapsed hack is
avoided because this module never uses mcore's TransformerLayer BDA).

Per-segment math (mapping §2.2/2.3):
  pre, post, comb = hc(streams)                  # fp32 gates
  collapsed  = Σ_h pre[h]·streams[h]             # [b,s,h] (cast bf16)
  y          = self_attn(input_layernorm(collapsed))   (or mlp(pre_mlp_ln(...)))
  streams    = post·y + comb^T @ streams         # post/comb cast bf16 first
"""
import os

import torch

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import build_module

from v10_modules import GlmHyperConnectionModule


class Glm5NextLayerSubmodules:
    def __init__(self, input_layernorm=None, self_attention=None,
                 pre_mlp_layernorm=None, mlp=None):
        self.input_layernorm = input_layernorm
        self.self_attention = self_attention
        self.pre_mlp_layernorm = pre_mlp_layernorm
        self.mlp = mlp


class Glm5NextLayer(MegatronModule):
    """GLM Flash decoder layer (mHC dual-gate + attention + mlp)."""

    def __init__(self, config, submodules: Glm5NextLayerSubmodules,
                 layer_number=None, is_first=False, is_last=False, **kwargs):
        super().__init__(config)
        self.config = config
        self.layer_number = layer_number
        self.is_first = is_first
        self.is_last = is_last
        self.n_streams = getattr(config, "glm_mhc_streams", 4)
        self.hidden_size = config.hidden_size

        self.attn_hc = GlmHyperConnectionModule(config)
        self.ffn_hc = GlmHyperConnectionModule(config)
        self.input_layernorm = build_module(
            submodules.input_layernorm, config=config,
            hidden_size=config.hidden_size, eps=config.layernorm_epsilon)
        self.self_attention = build_module(
            submodules.self_attention, config=config, layer_number=layer_number)
        self.pre_mlp_layernorm = build_module(
            submodules.pre_mlp_layernorm, config=config,
            hidden_size=config.hidden_size, eps=config.layernorm_epsilon)
        # 0.18.2 get_moe_module_spec returns functools.partial(MoELayer,
        # submodules=...) (venv snapshot), NOT a ModuleSpec — build_module
        # cannot handle a partial; call it directly. ModuleSpec (dense MLP)
        # goes through build_module normally.
        import functools
        from megatron.core.transformer.spec_utils import ModuleSpec as _MS
        if isinstance(submodules.mlp, _MS):
            self.mlp = build_module(submodules.mlp, config=config)
        elif isinstance(submodules.mlp, functools.partial):
            self.mlp = submodules.mlp(config=config)
        else:  # plain class spec
            self.mlp = build_module(submodules.mlp, config=config)
        if hasattr(self.mlp, "set_layer_number"):
            self.mlp.set_layer_number(layer_number)

    # ------------------------------------------------------------------
    def _expand(self, hidden_states):
        """[s,b,H] single stream -> [s,b,n,h] (pure copy; first layer only)."""
        s, b, h = hidden_states.shape
        return hidden_states.unsqueeze(2).expand(
            s, b, self.n_streams, h).contiguous()

    def _segment(self, streams, hc, norm, sublayer, attention_mask=None,
                 pass_mask=False, chunk_rows=0):
        """One mHC segment: collapse -> norm -> sublayer -> expand-back.

        V10.4 SEQ-FIRST (2026-11-24, .95 run-5 OOM at 59.3G live + 4G fail):
        the layer previously worked in [b,s,...] internally, paying a 6.4GB
        permute+contiguous at EVERY layer entry and exit plus a 1.6GB
        collapsed/y transpose pair per segment (~13GB/layer of pure layout
        copies at S=131072). All the stream ops are per-position, so the
        whole segment runs directly in the mcore [S,B,...] layout — the
        entry view and the exit view are FREE contiguous views now.

        The collapse (pre*streams sum) and expand (post*y + comb@streams)
        are row-chunked (GLM53_V10_STREAM_CHUNK) — identical math, fp32
        accumulate then downcast (the original dtype path), ~2.5G transient.
        """
        s, b, n, h = streams.shape
        pre, post, comb = hc.compute_gates(streams, seq_dim=0)   # [s,b,...]
        chunk = int(os.environ.get("GLM53_V10_STREAM_CHUNK", "16384"))
        collapsed = torch.empty(s, b, h, dtype=streams.dtype,
                                device=streams.device)
        for i0 in range(0, s, chunk):
            sl = slice(i0, min(i0 + chunk, s))
            # fp32 accumulate then downcast — exactly the original's dtype
            # path (pre is fp32; streams bf16 promotes the product to fp32)
            collapsed[sl] = (pre[sl].unsqueeze(-1) * streams[sl]) \
                .sum(dim=2).to(streams.dtype)
        y_in = norm(collapsed)                                 # [s,b,h]
        if chunk_rows and y_in.shape[0] > chunk_rows:
            # V10.4 128k (2026-11-24, .95 runs 7-10 root cause): the mcore
            # MoE dispatcher's input contract is the SP SHARD [S/TP, B, H]
            # per rank (its internal gather is xTP: "[(S/TP)*B, H] ->
            # [S*B*EP, H]"). Feeding the full [S] (this layer is
            # full-S-replicated) made every call gather x16 and route ALL
            # tokens through the EP=1 expert set — the permuted [S*topk, H]
            # = 8GiB at S=131072 AND a 16x-redundant compute. Fix: feed the
            # rank's OWN shard rows, chunk the shard (routed activations
            # stay ~0.5GiB/call), re-gather the outputs to full-S for the
            # expand-back. DENSE MLPs must NOT shard (their RowParallel
            # all-reduce requires all ranks on the SAME rows) — they keep
            # the plain row-chunk path (math identical, replicated input).
            try:
                from megatron.core.transformer.moe.moe_layer import BaseMoELayer
                is_moe = isinstance(sublayer, BaseMoELayer)
            except Exception:
                is_moe = False
            if is_moe:
                from megatron.core.parallel_state import (
                    get_tensor_model_parallel_group as _tp_group,
                    get_tensor_model_parallel_rank as _tp_rank,
                    get_tensor_model_parallel_world_size as _tp_size)
                from megatron.core.tensor_parallel.mappings import (
                    _gather_along_first_dim)
                tpn = _tp_size()
                S_ = y_in.shape[0]
                assert S_ % tpn == 0, \
                    f"MoE SP shard split: S={S_} tp={tpn}"
                shard = S_ // tpn
                r = _tp_rank()
                my = y_in[r * shard:(r + 1) * shard]     # [S/TP, B, H]
                outs = []
                # GLM53_V10_MOE_RECOMPUTE=1 (arm B full-param MTP): wrap each
                # chunk's MoE forward in NON-REENTRANT checkpoint so the ~160
                # experts' routed activations are freed and rebuilt in backward
                # (~3-5GB/card saved at S=131072 — the 11/28 15:04/15:30 OOMs).
                # use_reentrant=False is mandatory: the reentrant flavor drops
                # the whole region when no INPUT requires grad (R8 trap), while
                # the MoE graph here hangs off the WEIGHTS (full-param mode).
                # Frozen-expert arms never set the knob (no graph to save).
                _moe_recompute = os.environ.get(
                    "GLM53_V10_MOE_RECOMPUTE", "0") == "1"
                for c0 in range(0, shard, chunk_rows):
                    xb = my[c0:c0 + chunk_rows]
                    if _moe_recompute and torch.is_grad_enabled():
                        o = torch.utils.checkpoint.checkpoint(
                            lambda t: sublayer(t)[0], xb,
                            use_reentrant=False)
                    else:
                        o, _ = sublayer(xb)
                    outs.append(o)
                y_sbh = _gather_along_first_dim(
                    torch.cat(outs, dim=0), group=_tp_group())  # [S, B, H]
            else:
                outs = []
                for r0 in range(0, y_in.shape[0], chunk_rows):
                    o, _ = sublayer(y_in[r0:r0 + chunk_rows])
                    outs.append(o)
                y_sbh = torch.cat(outs, dim=0)
        elif pass_mask:
            out, _ = sublayer(y_in, attention_mask=attention_mask)
            y_sbh = out
        else:
            out, _ = sublayer(y_in)                            # MLP: no mask arg
            y_sbh = out                                       # [s,b,h]
        post_t = post.to(streams.dtype)
        comb_t = comb.to(streams.dtype)
        new_streams = torch.empty_like(streams)
        for i0 in range(0, s, chunk):
            sl = slice(i0, min(i0 + chunk, s))
            new_streams[sl] = post_t[sl].unsqueeze(-1) * y_sbh[sl] \
                .unsqueeze(2) + torch.matmul(comb_t.transpose(-1, -2)[sl],
                                             streams[sl])
        return new_streams

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        """[S,B,H] (first) or [S,B,n*H] -> (streams [S,B,n*H], bias=None).

        Seq-first throughout: the mcore inter-layer tensor [S,B,n*H] is a
        FREE contiguous view of the streams (no permute copies at either
        boundary)."""
        s, b, nh = hidden_states.shape
        if nh == self.hidden_size:
            streams = self._expand(hidden_states)              # first layer
        else:
            streams = hidden_states.view(s, b, self.n_streams,
                                         self.hidden_size)     # free view

        streams = self._segment(streams, self.attn_hc, self.input_layernorm,
                                self.self_attention, attention_mask,
                                pass_mask=True)
        streams = self._segment(streams, self.ffn_hc, self.pre_mlp_layernorm,
                                self.mlp,
                                chunk_rows=int(os.environ.get(
                                    "GLM53_V10_MOE_CHUNK", "16384")))

        if self.is_last:
            out = GlmHyperConnectionModule.mean_contract(streams)  # [s,b,h]
            return out, None
        return streams.view(s, b, self.n_streams * self.hidden_size), None

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None, **kwargs):
        metadata = metadata or {}
        sd = {}
        for hc_name, hc in (("attn_hc", self.attn_hc), ("ffn_hc", self.ffn_hc)):
            sd.update(make_hc_sharded(hc, f"{prefix}{hc_name}.",
                                      sharded_offsets))
        for name, module in self._modules.items():
            if name in ("attn_hc", "ffn_hc"):
                continue
            if hasattr(module, "sharded_state_dict"):
                sd.update(module.sharded_state_dict(
                    prefix=f"{prefix}{name}.", sharded_offsets=sharded_offsets,
                    metadata=metadata))
        return sd


def make_hc_sharded(hc, prefix, sharded_offsets):
    from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
    return make_sharded_tensors_for_checkpoint(
        {"fn": hc.fn, "base": hc.base, "scale": hc.scale},
        prefix, sharded_offsets=sharded_offsets)
