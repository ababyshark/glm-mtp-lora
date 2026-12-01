#!/usr/bin/env python
"""V10 Phase 2c/4 trainer: LF data + mcore 0.18.2 — the thin glue (V8 skeleton
port; adds NO framework). Flash judgment training = MTP-subtree-only optimizer
(shared draft head = frozen main output_layer; base decoder frozen).

Flow per step (mcore 0.18.2 contract): forward_step -> fwdbwd -> optimizer.step.
Two modes:
  native  : model(labels) -> mcore process_mtp_loss (draft CE at +1)
  recipe  : no_grad decoder -> h0 -> v10_recipe.serving_chain (CE+margin+KL+agree)
            (GLM53_V10_RECIPE=1; the h0-quality diagnostic rides along)

CP = rank-sharded torch.save of the optimizer-managed MTP shard (V8 pattern).
"""
import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from v10_config import vendor_config  # noqa: E402
from v10_fill import fill_model  # noqa: E402
from v10_model import build_v10_model  # noqa: E402
from v10_data import McoreBatcher, load_lf_data  # noqa: E402  (iron rules §6 reuse, V8 verbatim)
from launch_ce_gate import npu_shim  # noqa: E402


def _stamp():
    """Wall-clock stamp for every [v10-trainer] log line (restart/duration
    forensics: the 2000-step run's per-step lines previously carried NO
    timestamp — step-time-vs-wallclock could not be reconciled post hoc)."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def fixed_diag_kernel(logits, tgt, gather_fn, chunk=256):
    """EVAL-FIXED CE/agree over the TARGET horizon (len(tgt) = S-1 rows).
    The chunk loop clamps the LAST chunk to len(tgt) — a range() start bound
    alone lets seg overrun tgt by one and (am == tgt) explodes S vs S-1
    (ledger #23, introduced by the #19 squeeze fix). gather_fn is injected
    (mcore vocab-parallel gather in prod; identity in tests)."""
    n_pos = tgt.shape[0]
    ce_v = 0.0
    n = 0
    am = []
    for s0 in range(0, n_pos, chunk):
        end = min(s0 + chunk, n_pos)
        seg = logits[s0:end]
        full = gather_fn(seg.contiguous()).float()
        lp = torch.log_softmax(full, dim=-1)
        if lp.dim() == 3:
            lp = lp[:, 0]          # B=1: [chunk,1,V] -> [chunk,V]
        t = tgt[s0:end]
        ce_v = ce_v + (-lp.gather(-1, t.unsqueeze(-1)).squeeze(-1)).sum()
        n += t.numel()
        am.append(full.argmax(-1).reshape(-1))
    am = torch.cat(am)
    return (ce_v / max(n, 1)).item(), (am == tgt).float().mean().item()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--yaml", default=None,
                   help="LF data config (V8 keys); required unless "
                        "GLM53_V10_ARROW_DATA is set (V10.4 arrow path)")
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--cp-interval", type=int, default=50)
    p.add_argument("--tp-size", type=int, default=16)
    p.add_argument("--num-layers", type=int, default=None, help="truncation (smoke)")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=None,
                   help="batcher/fwdbwd seq length (default: yaml cutoff_len)")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--load-cp", default=None)
    p.add_argument("--determinism", action="store_true")
    p.add_argument("--diag-every", type=int, default=10,
                   help="native mode: every N steps, log manual full-vocab "
                   "main/draft CE (the raw loss is the self-paired main term "
                   "+ backward-only mtp term — NOT a meaningful curve)")
    p.add_argument("--skip-batches", type=int, default=0)
    p.add_argument("--vendor", default=os.environ.get(
        "V10_VENDOR_DIR", "/mnt/weight2/GLM-5.3-Flash-BF16"))
    return p.parse_args()


def _opt_param_names(model, optimizer):
    managed = set()
    for g in optimizer.param_groups:
        for p in g["params"]:
            managed.add(id(p))
    return {n: p for n, p in model.named_parameters() if id(p) in managed}


def save_cp(model, optimizer, step, out_dir, master=None):
    rank = int(os.environ.get("RANK", "0"))
    os.makedirs(out_dir, exist_ok=True)
    mine = master if master is not None else _opt_param_names(model, optimizer)
    shard = {n: t.detach().cpu() for n, t in mine.items()}
    torch.save({"step": step, "shard": shard,
                "opt": optimizer.state_dict()}, f"{out_dir}/cp{step}_rank{rank}.pt")
    if rank == 0:
        print(f"[v10-trainer {_stamp()}] CP saved: step={step} -> {out_dir}/cp{step}_rank{{0..}}.pt "
              f"({len(shard)} params)", flush=True)


def load_cp(model, optimizer, cp_file, master=None, with_opt=True):
    """with_opt=False: eval-only resume — skips optimizer.load_state_dict
    (AdamW moments would materialize ~3.6GB on GPU for NOTHING: the metric
    pass never calls optimizer.step; the weights still restore via shard →
    master → model)."""
    blob = torch.load(cp_file, weights_only=False)
    shard = blob["shard"]
    mine = master if master is not None else _opt_param_names(model, optimizer)
    missing = [n for n in mine if n not in shard]
    if missing:
        raise KeyError(f"CP shard missing trainable params: {missing[:6]}")
    with torch.no_grad():
        for n, t in mine.items():
            if tuple(t.shape) != tuple(shard[n].shape):
                raise ValueError(f"CP shape mismatch {n}")
            t.copy_(shard[n].to(t.device))
    if with_opt:
        optimizer.load_state_dict(blob["opt"])
    if master is not None:
        pm = dict(model.named_parameters())
        with torch.no_grad():
            for n, t in master.items():
                pm[n].data.copy_(t.to(pm[n].device).to(pm[n].dtype))
    return blob["step"]


def _mtp_frozen(name):
    """V10.3 freeze surface (user verdict 2026-11-23: narrow-domain 100-step
    overwrites scrambled the fragile MTP structures first — router routing
    collapsed, norm drift compounds through the chain). All knobs default to
    "0" (nothing frozen → V10.2 replay stays byte-identical, enforced by
    test_replay_safety_defaults_off); the V10.3 launcher pins them ON
    explicitly. Frozen inside mtp.*:
      router (mlp.router) — GLM53_V10_FREEZE_MTP_ROUTER=1
      every RMSNorm       — GLM53_V10_FREEZE_MTP_NORMS=1 (enorm/hnorm/final/
                            input/pre_mlp/q_a_ln/kv_a_ln/indexer.k_norm)
      eh_proj             — GLM53_V10_FREEZE_EH_PROJ=1 (default OFF: it is the
                            draft's entry projection and one of the real learners)
    Trainable in mtp.*: attention linears + expert MLPs (fc1/fc2). Frozen keys
    are absent from the CP (optimizer-managed set) — the exporter treats
    missing keys as frozen and keeps the training-base value (V10.3 contract)."""
    if os.environ.get("GLM53_V10_FREEZE_MTP_ROUTER", "0") == "1" \
            and ".mlp.router." in name:
        return True
    if os.environ.get("GLM53_V10_FREEZE_MTP_NORMS", "0") == "1" \
            and "norm" in name:
        return True
    if os.environ.get("GLM53_V10_FREEZE_EH_PROJ", "0") == "1" \
            and "eh_proj" in name:
        return True
    return False


def _mtp_grad_bucket(name):
    """R8 audit bucket: SEMANTIC subtree granularity. A single aggregate
    bucket hides a recompute-dropped region behind surviving grads (e.g.
    expert grads silently lost while attention keeps the aggregate >0 —
    the exact R8 failure mode). Splits: self_attention vs .indexer,
    mlp.router vs .shared_experts vs .experts (all 288 routed experts in
    one bucket). Frozen params never reach the audit (requires_grad=False
    → grad None → skipped by the caller), so no bucket is ever frozen-only."""
    parts = name.split(".")
    if len(parts) > 4 and parts[3] == "mtp_model_layer":
        if len(parts) > 5 and parts[5] in ("indexer", "router",
                                           "shared_experts", "experts"):
            return ".".join(parts[:6])
        return ".".join(parts[:5])
    if len(parts) > 3:
        return ".".join(parts[:4])
    return name.rsplit(".", 1)[0]


def _kl_reduce(main_det, draft, tk):
    """KL impl selector (V10.3 2026-11-23): tk>0 → legacy top-k renormalized
    truncation (V10.2 compatibility, unchanged bytes); tk=0 → FULL-vocab
    chunked_vocab_kl. The top-128 renormalization leaks probability mass
    off-distribution (the draft never learns behavior outside the top-128
    support — serving showed exactly that gap). main is the caller-detached
    fixed reference; gradient flows into draft only."""
    if tk > 0:
        from v10_diag import chunked_topk_kl
        return chunked_topk_kl(main_det, draft, topk=tk)
    from v10_diag import chunked_vocab_kl
    return chunked_vocab_kl(main_det, draft)


def _depth_accept(model, ids_b, dec, depths=5, chunk=256):
    """Per-step D1..D5 chained accept proxies on the TRAIN batch (V10.3
    observability, user request 2026-11-23). d15 convention (V10_TRAIN §6b):
    accept_k = P(argmax(draft_k) == ids[t+k]) — vs GOLD corpus; the vs-main
    D1 number is the existing `agree`. Caller owns the roll (no-roll patch:
    e(t+k-1) = embedding(roll(ids, -(k-1)))). dec = the main hidden h^(0)
    already computed by native_loss (no second decoder pass); adds 4 chained
    MTP forwards ≈ +3s/step (~4%). no_grad throughout — observability only.
    Returns [a1..a5] floats (B=1 batch convention, same as eval_d15_40)."""
    from v10_diag import gather_full_logits
    # V10.3 hardening: silent-wrong-observability guards — a config change
    # (B>1 or mtp_num_layers≠1) must FAIL LOUD, not print garbage proxies.
    assert ids_b.shape[0] == 1, \
        f"_depth_accept assumes B=1, got B={ids_b.shape[0]}"
    out = []
    with torch.no_grad():
        S = ids_b.shape[1]
        h_prev = dec
        for k in range(1, depths + 1):
            ids_k = torch.roll(ids_b, shifts=-(k - 1), dims=-1)
            mtp_out = model.mtp(input_ids=ids_k,
                                position_ids=torch.zeros_like(ids_b),
                                hidden_states=h_prev, attention_mask=None,
                                inference_params=None, embedding=model.embedding)
            assert mtp_out.shape[0] == 2 * S, \
                (f"_depth_accept assumes mtp_num_layers=1 "
                 f"({2 * S} rows for S={S}), got {mtp_out.shape[0]}")
            d_k = torch.chunk(mtp_out, 2, dim=0)[-1]
            logits_k, _ = model.output_layer(d_k)
            logits_k = logits_k[0] if isinstance(logits_k, tuple) else logits_k
            if logits_k.dim() == 3:
                logits_k = logits_k[:, 0]                   # B=1
            n_pos = S - k
            tgt = ids_b[0, k:k + n_pos]
            acc_v = 0
            for s0 in range(0, n_pos, chunk):
                end = min(s0 + chunk, n_pos)
                full = gather_full_logits(logits_k[s0:end], dim=-1)
                acc_v += (full.argmax(-1) == tgt[s0:end]).sum()
            out.append(float(acc_v) / max(n_pos, 1))
            h_prev = d_k
    return out


def _teacher_swap(model, to_cpu, dev=None):
    """V10.4 128k: frozen decoder.* params <-> host RAM.

    During the K-step chain the 45-layer teacher params (~37GB/card,
    TP-sharded) are dead weight — the chain only touches embedding (the e
    per step), the mtp subtree and output_layer. Swapping them to host RAM
    frees the HBM the chain graph needs (~16GB saved boundaries + one
    layer's transients); the reload serves the NEXT step's teacher fwd
    (~7s round-trip at 37GB, amortized against minutes-long 131k steps).
    decoder params are frozen + grad-less + optimizer-less — the .data
    swap is safe. embedding/output_layer/mtp stay on device."""
    if to_cpu:
        for p in model.decoder.parameters():
            if p.data.device.type != "cpu":
                p.data = p.data.cpu()
        if hasattr(torch, "npu"):
            try:
                torch.npu.empty_cache()
            except Exception:
                pass
    else:
        for p in model.decoder.parameters():
            if p.data.device.type == "cpu":
                p.data = p.data.to(dev)


class _TeacherLayerStream:
    """V10.4 128k (eleventh OOM, run-11 09:41 HcclAllGather): stream the
    frozen 45-layer teacher weights through HBM LAYER-BY-LAYER.

    The structural fwd floor was ~59G (41G params + double stream boundary
    + segment transients) — every chunk/shave fix bought 1-3G and the
    HCCL/allocator still found the ceiling. The weights are READ-ONLY
    during the teacher fwd, so per-layer host<->device swapping is exact:
    a pre-hook hydrates layer i (~0.93G, ~50ms PCIe) right before its
    compute, the post-hook frees it back to host. Fwd peak drops to
    ~10G (one layer + streams + sublayer transients). After the fwd ALL
    layers sit on host = the chain-phase offload contract, so the
    _teacher_swap offload/reload pair is bypassed (streaming re-hydrates
    per layer on the NEXT fwd). Transfer cost ~2.1s/step, amortized
    against minutes-long 131k steps.

    decoder params are frozen + grad-less + optimizer-less — the .data
    swap is safe; embedding/output_layer/mtp stay device-resident.
    """
    def __init__(self, layers, dev):
        self.dev = dev
        self.cpu = []                       # per layer: [(param, host tensor)]
        for L in layers:
            self.cpu.append(
                [(p, p.data.detach().to("cpu")) for p in L.parameters()])
        for stash in self.cpu:              # host-resident at rest
            for p, c in stash:
                p.data = c

    def _pre(self, idx):
        def hook(module, args):
            for p, c in self.cpu[idx]:
                if p.data.device.type == "cpu":
                    p.data = c.to(self.dev)
        return hook

    def _post(self, idx):
        def hook(module, args, out):
            for p, c in self.cpu[idx]:
                if p.data.device.type != "cpu":
                    p.data = c
        return hook


def _install_teacher_stream(model):
    """Enable layer-streaming for the frozen teacher when
    GLM53_V10_TEACHER_STREAM=1 (default on at any TP>1 build; tests and
    single-rank replay keep it off via the env default in callers).
    Returns the stream object (also stashed as model._layer_stream)."""
    layers = list(getattr(model.decoder, "layers", []) or [])
    if not layers:
        return None
    dev = next(model.parameters()).data.device
    st = _TeacherLayerStream(layers, dev)
    for i, L in enumerate(layers):
        L.register_forward_pre_hook(st._pre(i))
        L.register_forward_hook(st._post(i))
    model._layer_stream = st
    # chain-phase contract: params already host-side after every fwd
    model._teacher_offloaded = True
    model._teacher_dev = dev
    if hasattr(torch, "npu"):
        try:
            torch.npu.empty_cache()
        except Exception:
            pass
    return st


def _load_h_dump(queue, ids_b, row_id):
    """V10.4: precomputed teacher dec from the 96 vllm dump queue.

    File contract (the dump client renames atomically after the vllm
    connector writer closes — existence == complete):
      {queue}/h_row_{row_id:06d}.safetensors
        hidden_states [S, H]  post final-norm (model dtype)
        token_ids [S]         must equal the batch ids bitwise
    Returns [S, B=1, H] on ids_b.device, or None so the caller falls
    back to the inline teacher (training never blocks on the queue).
    """
    if not queue or row_id is None or ids_b.shape[0] != 1:
        return None
    path = os.path.join(queue, f"h_row_{int(row_id):06d}.safetensors")
    if not os.path.exists(path):
        return None
    try:
        from safetensors.torch import load_file as _st_load
        sd = _st_load(path)
        tok, h = sd.get("token_ids"), sd.get("hidden_states")
        if tok is None or h is None:
            return None
        S = ids_b.shape[1]
        # real-file shape: connector writes (S, 1, H) (KV slot's
        # singleton head dim) — squeeze before the contract check;
        # (S, H) test-convention files still pass (2026-11-26 fix:
        # 10/10 real files were silently rejected -> inline fallback)
        if h.dim() == 3 and h.shape[1] == 1:
            h = h[:, 0, :]
        if int(tok.numel()) != S or tuple(h.shape) != (S, h.shape[-1]):
            return None
        if not torch.equal(tok.to(ids_b.device).long(), ids_b[0]):
            return None
        h = h.to(device=ids_b.device)
        return h.view(S, 1, h.shape[-1])
    except Exception:
        return None


def _chain_ce_loss(model, batch, cfg):
    """V10.4 loss — β-weighted K-step chain CE (chenhao kv_sequence
    alignment, user directive 2026-11-24) on the MTP-ONLY surface.

    Geometry (serving replay, E4 no-roll contract — _depth_accept's
    TRAINABLE twin): teacher h(t) = frozen no_grad decoder output; step k
    feeds (h_{k-1}(t), e(ids[t+k-1])) → d_k → logits_k predicts ids[t+k].
    h chains through the draft's OWN outputs (h_prev = d_k) with grad —
    exactly the serving acceptance chain, so step-2..5 losses backprop
    through the step-1..k-1 drafts (a draft that improves the whole chain,
    not just single-step agreement).

    L = Σ_k (β^(k-1)/Σ_j β^j) · CE_k,  CE_k = masked fp32 full-vocab CE of
    logits_k[:S-k] vs ids[k:] (denominator = mask count — chenhao's masked
    convention; loss_mask comes from the arrow data adapter, all-ones if
    the batch carries none).

    Optional TV arm (GLM53_V10_TV_W>0): TV_k = mean 1−Σ_v min(p,q) between
    the DETACHED teacher distribution p = main(h(t+k-1)) and q = draft_k —
    α = Σ min(p,q) is the speculative acceptance rate itself, so TV is the
    direct objective; CE carries the bulk of the gradient (xpress 0.1/0.9
    precedent: pure TV develops switchy/off gradients, CE smooths them).

    Observability (free, no extra forward): model._last_chain_ce = per-step
    [CE_1..CE_K], model._last_chain_acc = per-step argmax accuracy vs gold
    (chenhao's per-step accuracy metrics).
    """
    from v10_diag import chunked_masked_vocab_ce
    K = int(os.environ.get("GLM53_V10_MTP_STEPS", "5"))
    beta = float(os.environ.get("GLM53_V10_BETA", "0.6"))
    tv_w = float(os.environ.get("GLM53_V10_TV_W", "0"))
    assert K >= 1 and K <= 8, f"GLM53_V10_MTP_STEPS out of range: {K}"
    ids_b = batch["input_ids"]                       # [B, S]
    pos_b = batch["position_ids"]
    S = ids_b.shape[1]
    if S <= K:
        raise RuntimeError(f"seq_len {S} too short for K={K} chain")
    # ---- frozen teacher forward (no_grad — the backbone is the training
    # BASE, not a trainee; also frees the 45-layer activations immediately)
    # ---- V10.4 h-dump fast path (RESTORED 2026-11-30, V10_TRAIN §10.5.5):
    # precomputed teacher dec from the 96 vllm dump queue
    # (GLM53_V10_H_QUEUE). The 11-28 strip left only the inline streaming
    # teacher — unvalidated on .92: h0 9.65 (arm B) / 11.03 (arm TV),
    # both garbage. Bitwise token check below; a MISS with the queue set
    # now RAISES (inline fallback known-broken here — loud death beats
    # silent garbage; unset the env only for replay/tests).
    _hq = os.environ.get("GLM53_V10_H_QUEUE", "")
    _rid = batch.get("row_ids") if isinstance(batch, dict) else None
    dec = None
    if _hq:
        dec = _load_h_dump(_hq, ids_b, _rid[0] if _rid else None)
    if dec is not None:
        model._hqueue_hits = getattr(model, "_hqueue_hits", 0) + 1
        if not int(os.environ.get("RANK", "0")):
            print(f"[hqueue] HIT win {_rid[0] if _rid else '?'} "
                  f"(total {model._hqueue_hits})", flush=True)
    else:
        if _hq:
            raise RuntimeError(
                f"[hqueue] MISS win {_rid[0] if _rid else '?'} — stock gap "
                f"or contract fail; inline teacher is KNOWN-BROKEN on .92 "
                f"(h0~11, V10_TRAIN §10.5.5) — refusing silent garbage")
        with torch.no_grad():
            emb = model.embedding(input_ids=ids_b, position_ids=pos_b)
            emb = emb[0] if isinstance(emb, tuple) else emb
            dec = model.decoder(hidden_states=emb, attention_mask=None)
            dec = dec[0] if isinstance(dec, tuple) else dec          # [S, B, H]
    # recompute-graph anchor (same contract as native_loss: mcore's full
    # recompute drops no-grad inputs from autograd — R8, the .34 04:10 run)
    h_prev = dec.detach()
    if os.environ.get("GLM53_V10_RECOMPUTE", "full") != "off":
        h_prev = h_prev.requires_grad_(True)
    # 128k gate reuse: the h0-quality gate slices THIS dec (detached, no
    # graph) instead of re-running the teacher fwd — same batch, same
    # frozen weights, identical signal at any S.
    model._last_dec = dec
    # ---- V10.4 128k teacher offload (see _teacher_swap): frees ~37GB/card
    # for the chain graph; teacher params reload before the next teacher
    # fwd. Disabled below 32k (replay/tests) or via
    # GLM53_V10_TEACHER_OFFLOAD=0. With layer-streaming installed the
    # params are ALREADY host-side after the fwd — the swap pair is inert.
    _do_offload = (os.environ.get("GLM53_V10_TEACHER_OFFLOAD", "1") == "1"
                   and S >= 32768
                   and getattr(model, "_layer_stream", None) is None)
    if _do_offload:
        _dev = h_prev.device
        _teacher_swap(model, True)
    try:
        denom = sum(beta ** j for j in range(K))
        loss = None
        step_ce, step_acc, step_tv = [], [], []
        mask_all = batch.get("loss_mask")                # [B, S] bool or None
        # ---- masked-row SELECTION (V10.4 full-length 128k rows, user
        # directive 2026-11-24): only ~1% of positions are trainable
        # (response tails). Feeding the output layer + full-vocab chunked CE
        # over ALL S rows would retain ~(S/chunk) x [chunk, V] fp32 chunk
        # graphs per step — 81GB/card at S=131072, K=5. Selecting the masked
        # TARGET rows BEFORE the head gives the IDENTICAL scalar (masked
        # mean over selected rows == masked mean over all rows;
        # denominator = mask count, chenhao convention) at ~625 rows, and
        # the chain grad still flows through the FULL d_k via h_prev (the
        # draft's causal context is untouched). B>1 with a mask falls back
        # to the full path (correct, memory-heavy — not our config).
        row_sel = mask_all is not None and ids_b.shape[0] == 1
        for k in range(1, K + 1):
            ids_k = torch.roll(ids_b, shifts=-(k - 1), dims=-1)
            mtp_out = model.mtp(input_ids=ids_k, position_ids=pos_b,
                                hidden_states=h_prev, attention_mask=None,
                                inference_params=None,
                                embedding=model.embedding)
            d_k = torch.chunk(mtp_out, 1 + cfg.mtp_num_layers,
                              dim=0)[-1]          # [S,B,H] grad ✓
            acc_parts = []
            _heavy = False
            if row_sel:
                sel = torch.nonzero(mask_all[0, k:], as_tuple=False).squeeze(-1)
                n_sel = int(sel.numel())
                if n_sel == 0:
                    # no trainable target at this step (response shorter
                    # than k): zero loss term, chain continues through h_prev
                    step_ce.append(0.0)
                    step_acc.append(0.0)
                    h_prev = d_k
                    continue
                d_sel = d_k[sel]                      # [n, B=1, H] grad ✓
                tgt = ids_b[0, sel + k].view(-1, 1).contiguous()  # [n, B]
                # ---- 2026-12-01 step-120 fix (V10_TRAIN §10.5.7): heavy
                # windows (win 125187 masked=8752 = 13x pool median, two
                # deterministic OOM deaths at 58.34G active) cannot fit
                # the retained full-vocab fp32 CE graphs (~2.5MB/row ->
                # ~74G needed). Row-chunk the (head+CE+TV) block with
                # recompute-in-backward (v10_diag.head_ce_tv_recompute,
                # pattern _TvRecomputeFn — NOT torch.utils.checkpoint).
                # Windows <= _CH take the bit-identical fast path below;
                # heavy math is IDENTICAL (same primitives per chunk,
                # masked-mean reweighted by chunk row counts).
                _CH = int(os.environ.get("GLM53_V10_LOSS_ROWS", "2048"))
                _heavy = (n_sel > _CH
                          and os.environ.get("GLM53_V10_LOSS_CHUNK", "1") == "1")
                if _heavy:
                    from v10_diag import head_ce_tv_recompute
                    mref_k = None
                    if tv_w > 0:
                        with torch.no_grad():
                            m_k, _ = model.output_layer(dec[sel + (k - 1)])
                            mref_k = m_k[0] if isinstance(m_k, tuple) \
                                else m_k
                    ce_sum = tv_sum = None
                    corr = tot = 0
                    for c0 in range(0, n_sel, _CH):
                        cN = min(c0 + _CH, n_sel)
                        ce_c, tv_c, corr_c, tot_c = head_ce_tv_recompute(
                            d_sel[c0:cN], tgt[c0:cN],
                            mref_k[c0:cN] if mref_k is not None else None,
                            model.output_layer, tv_w > 0)
                        nc = cN - c0
                        ce_sum = ce_c * nc if ce_sum is None \
                            else ce_sum + ce_c * nc
                        if tv_w > 0:
                            tv_sum = tv_c * nc if tv_sum is None \
                                else tv_sum + tv_c * nc
                        corr += int(corr_c)
                        tot += int(tot_c)
                    ce_k = ce_sum / n_sel
                    acc_parts.append((corr, tot))
                    if tv_w > 0:
                        tv_k = tv_sum / n_sel
                else:
                    logits_k, _ = model.output_layer(d_sel)
                    logits_k = logits_k[0] if isinstance(logits_k, tuple) \
                        else logits_k
                    lg = logits_k.contiguous()            # [n, B, V/tp]
                    ce_k = chunked_masked_vocab_ce(lg, tgt, None,
                                                    acc_out=acc_parts)
            else:
                logits_k, _ = model.output_layer(d_k)
                logits_k = logits_k[0] if isinstance(logits_k, tuple) \
                    else logits_k
                n_pos = S - k
                lg = logits_k[:n_pos].contiguous()    # [n_pos, B, V/tp]
                tgt = ids_b[:, k:].transpose(0, 1).contiguous()  # [n_pos, B]
                mask = None
                if mask_all is not None:
                    mask = mask_all[:, k:].transpose(0, 1).contiguous()
                ce_k = chunked_masked_vocab_ce(lg, tgt, mask,
                                                acc_out=acc_parts)
            w_k = (beta ** (k - 1)) / denom
            loss = w_k * ce_k if loss is None else loss + w_k * ce_k
            step_ce.append(float(ce_k.detach()))
            step_acc.append(sum(c for c, _ in acc_parts)
                            / max(sum(n for _, n in acc_parts), 1))
            # ---- optional TV arm: teacher p at position t+k-1 (verifier
            # rows) vs draft q at t. Aligned row counts: n rows both sides.
            if tv_w > 0:
                if _heavy:
                    # tv_k already computed inside the chunk loop above
                    # (teacher rows loaded once, sliced per chunk)
                    pass
                else:
                    from v10_diag import chunked_vocab_tv
                    # ---- 2026-11-30 OOM fix (V10_TRAIN §10.5.5): teacher
                    # logits on ONLY the rows this k needs (~n rows), not a
                    # full-length [S,1,V/tp] teacher-logit cache (2.47 GiB).
                    # Step 34 broke the 61.27G ceiling: backward's 2.00 GiB
                    # recompute alloc failed with 58.48G active / 778 MiB
                    # free. Head is a per-row matmul -> identical math;
                    # mirrors the draft side's per-k output_layer above.
                    with torch.no_grad():
                        if row_sel:
                            mref, _ = model.output_layer(dec[sel + (k - 1)])
                            mref = mref[0] if isinstance(mref, tuple) \
                                else mref
                            msk = None                     # rows pre-selected
                        else:
                            mref, _ = model.output_layer(
                                dec[k - 1:k - 1 + lg.shape[0]])
                            mref = mref[0] if isinstance(mref, tuple) \
                                else mref
                            msk = mask if mask_all is not None else None
                    tv_k = chunked_vocab_tv(mref.contiguous(), lg, msk)
                loss = loss + tv_w * w_k * tv_k
                step_tv.append(float(tv_k.detach()))
            h_prev = d_k
        model._last_chain_ce = step_ce
        model._last_chain_acc = step_acc
        if step_tv:
            model._last_chain_tv = step_tv
        # single-step reference (legacy diag continuity): step-1 CE ≈ draft CE
        model._last_draft_ce = step_ce[0]
        model._last_main_ce = None
        return loss
    finally:
        # NOTE: no reload here — the BACKWARD still needs the freed HBM
        # (chain graph ~16GB saved boundaries + one layer's transients).
        # The step loop reloads after the optimizer (see the
        # _teacher_offloaded flag), before the next teacher fwd / diag.
        if _do_offload:
            model._teacher_offloaded = True
            model._teacher_dev = _dev


def build_trainable(model):
    """Trainable whitelist (user contract 2026-11-20: 主权重+MTP 都微调;
    V10.3 2026-11-23: mtp router/norms frozen per _mtp_frozen):
    LoRA adapters on the BF16 base decoder (v10_lora.apply_lora) + the MTP
    subtree minus the frozen surface. Base weights themselves stay frozen —
    full-param AdamW on ~300B is physically infeasible (~225G/card); adapters
    merge into the base at export. Returns (handled lora names, n_frozen).

    V10.4 (2026-11-24, GLM53_V10_MTP_ONLY=1): NO LoRA — the trained artifact
    is stitched back into the W8A8-spec serve as MTP-layer tensors only, so
    the backbone must stay bit-exact w8a8-spec (a LoRA delta on the backbone
    cannot be expressed in that serving path without re-quantizing). Trains
    the full MTP subtree (all 891 tensors unless V10.3 freeze knobs pin a
    surface). Default OFF — replay safety: V10.3 behavior byte-identical.

    V10.5 (2026-11-26, RFC-20261126-001 §1.2, GLM53_V10_MTP_LORA=1): MTP
    adapters ONLY — backbone frozen AND the MTP base weights frozen; the
    sole trainable surface is mtp.* lora_A/lora_B (v10_lora.apply_lora
    scope="mtp"). B zero-init ⇒ step0 = vendor MTP exactly (K̄ 3.521
    weights); the low-rank constraint targets the V10.1/V10.2 full-param
    drift failure (V10_TRAIN §11.6). Optimizer memory: ~0.3-1G/card vs
    7.7G/card full-param (the run-21 killer). Export: the CP carries only
    adapter masters; v10_stitch_mtp.py's merge pre-pass folds the delta
    into the FLOAT MTP tensors (no quant floor). Default OFF — V10.3/V10.4
    replay byte-identical."""
    mtp_lora = os.environ.get("GLM53_V10_MTP_LORA", "0") == "1"
    if os.environ.get("GLM53_V10_MTP_ONLY", "0") == "1":
        if mtp_lora:
            raise SystemExit("GLM53_V10_MTP_ONLY=1 and GLM53_V10_MTP_LORA=1 "
                             "are mutually exclusive (full-param vs "
                             "adapter-only MTP training)")
        n_frozen = 0
        for n, p in model.named_parameters():
            if n.startswith("mtp.") and not _mtp_frozen(n):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
                n_frozen += 1
        return [], n_frozen
    if mtp_lora:
        mtp = getattr(model, "mtp", None)
        if mtp is None:
            raise RuntimeError("GLM53_V10_MTP_LORA=1 requires model.mtp "
                               "(build_v10_model(mtp=True))")
        from v10_lora import apply_lora
        handled = apply_lora(mtp, scope="mtp")
        n_frozen = 0
        for n, p in model.named_parameters():
            trainable = n.startswith("mtp.") and "lora_" in n
            p.requires_grad_(trainable)
            if not trainable:
                n_frozen += 1
        return handled, n_frozen
    from v10_lora import apply_lora
    handled = apply_lora(model.decoder)
    n_frozen = 0
    for n, p in model.named_parameters():
        if n.startswith("mtp.") and _mtp_frozen(n):
            p.requires_grad_(False)
            n_frozen += 1
        elif n.startswith("mtp.") or "lora_" in n:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
            n_frozen += 1
    return handled, n_frozen


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dev = torch.device("npu", local_rank)
    npu_shim()

    import torch.distributed as dist
    dist.init_process_group(backend="hccl", init_method="env://")
    from megatron.core import parallel_state
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=args.tp_size)
    world = dist.get_world_size()
    assert world == args.tp_size, f"V10 = TP{args.tp_size}/DP1 (world={world})"
    rank = dist.get_rank()

    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    model_parallel_cuda_manual_seed(1234)

    recipe_mode = os.environ.get("GLM53_V10_RECIPE", "0") == "1"
    mtp_only = os.environ.get("GLM53_V10_MTP_ONLY", "0") == "1"
    mtp_lora = os.environ.get("GLM53_V10_MTP_LORA", "0") == "1"
    chain_ce = os.environ.get("GLM53_V10_CHAIN_CE", "0") == "1"
    if chain_ce and not (mtp_only or mtp_lora):
        raise SystemExit("GLM53_V10_CHAIN_CE=1 requires GLM53_V10_MTP_ONLY=1 "
                         "or GLM53_V10_MTP_LORA=1 (the chain trains the MTP "
                         "surface on a frozen teacher — V10.4/V10.5 design)")
    arrow_dir = os.environ.get("GLM53_V10_ARROW_DATA")
    # seq_len is needed BEFORE the model build (max_sequence_length); the
    # arrow manifest owns it in V10.4, the yaml cutoff_len in the LF path.
    if arrow_dir:
        import json as _json
        _man = _json.load(open(os.path.join(arrow_dir, "manifest.json")))
        seq_len = args.seq_len or _man["window"]
    else:
        if not args.yaml:
            raise SystemExit("--yaml is required unless "
                             "GLM53_V10_ARROW_DATA is set (V10.4 arrow path)")
        import yaml as _yaml
        seq_len = args.seq_len or int(
            _yaml.safe_load(open(args.yaml)).get("cutoff_len", 2048))
    if rank == 0:
        print(f"[v10-trainer {_stamp()}] config: recompute="
              f"{os.environ.get('GLM53_V10_RECOMPUTE', 'full(default)')} "
              f"ce=chunked-gather(no-ckpt) lora_r="
              f"{os.environ.get('GLM53_V10_LORA_R', '16')} "
              f"warmup={os.environ.get('GLM53_V10_WARMUP', '20')} "
              f"clip={os.environ.get('GLM53_V10_CLIP', '1.0')} "
              f"draft_w={os.environ.get('GLM53_V10_DRAFT_W', '1.0')}",
              flush=True)
    if os.environ.get("GLM53_V10_ANOMALY", "0") == "1":
        torch.autograd.set_detect_anomaly(True)
        if int(os.environ.get("LOCAL_RANK", "0")) == 0:
            print(f"[v10-trainer {_stamp()}] anomaly detection ON (GLM53_V10_ANOMALY=1)",
                  flush=True)
    vc = vendor_config()
    nl = args.num_layers or vc["num_hidden_layers"]
    model, cfg = build_v10_model(vc=vc, num_layers=nl, device="npu", mtp=True,
                                 max_seq_len=max(2048, seq_len), tp_size=args.tp_size)
    ledger = fill_model(model, args.vendor, vc, mtp=True, tp_rank=rank,
                        tp_size=args.tp_size, verbose=(rank == 0))
    if ledger["unwritten"] or ledger["unconsumed"]:
        raise RuntimeError(f"fill ledger not clean: "
                           f"unwritten={ledger['unwritten'][:5]} "
                           f"unconsumed={ledger['unconsumed'][:5]}")
    lora_names, n_frozen = build_trainable(model)
    if not lora_names and not mtp_only:
        raise RuntimeError("LoRA injected 0 targets — whitelist/filter bug "
                           "(silent no-op would train mtp-only)")
    if mtp_only and not lora_names:
        # V10.4 contract: MTP-only trains the mtp.* subtree (chain CE); an
        # empty LoRA list is EXPECTED here — the trainable surface is the
        # mtp parameters themselves (asserted nonzero by build_trainable).
        if rank == 0:
            print(f"[v10-trainer {_stamp()}] V10.4 mtp-only: 0 LoRA targets "
                  f"(expected — chain-CE trains the mtp.* subtree)",
                  flush=True)

    # V10.4 bomb 17 (run-18): the vendor MTP TransformerLayer feeds its MoE
    # full-S while mcore's AllGather dispatcher contract is the SP shard —
    # x16 gather + 128GiB permute at S=131072. Install the instance-level
    # shard+chunk wrap on model.mtp's MoE (teacher path untouched).
    from v10_mtp import patch_mtp_moe_sp_shard
    _n_moe_sp = patch_mtp_moe_sp_shard(model)
    if rank == 0:
        print(f"[v10-trainer {_stamp()}] MTP MoE SP-shard wrap: "
              f"{_n_moe_sp} MoE layer(s) (bomb 17 fix)", flush=True)

    # nan-birth locator: per-layer backward tracer — the FIRST layer (walking
    # upstream from the loss) whose incoming grad carries NaN localizes the
    # culprit's backward. Rank0-only, first two hits.
    if os.environ.get("GLM53_V10_BKWD_TRACE", "1") == "1":
        _trace = {"n": 0}

        def _mk_bkwd_hook(idx):
            def hook(m, gi, go):
                if _trace["n"] >= 2:
                    return
                g = go[0] if go else None
                if g is None:
                    return
                if not bool(torch.isfinite(g).all()):
                    _trace["n"] += 1
                    print(f"[v10-trainer {_stamp()}] BKWD-NAN layer{idx}: "
                          f"go has-nan (first hit walking upstream)",
                          flush=True)
            return hook
        for li, layer in enumerate(model.decoder.layers):
            layer.register_full_backward_hook(_mk_bkwd_hook(li))
    if rank == 0:
        _mode = ('recipe' if recipe_mode else 'native')
        if chain_ce:
            _mode += ' mtp-only+chain-ce' if mtp_only else ' mtp-lora+chain-ce'
        print(f"[v10-trainer rank0 {_stamp()}] fill clean ({ledger['n_written']} targets, "
              f"{ledger['n_deferred']} deferred); frozen {n_frozen} base params; "
              f"lora injected: {len(lora_names)} targets; "
              f"mode={_mode}", flush=True)
    model.eval()
    meta_leak = [n for n, t in list(model.named_parameters())
                 if t.device.type == "meta"]
    if meta_leak:
        raise RuntimeError(f"meta tensors leaked past fill: {meta_leak[:8]}")
    torch.npu.empty_cache()

    # Mixed-precision optimizer (user decision 2026-11-20; NPU fused adam
    # REJECTS mixed dtypes — bf16 param + fp32 moment → CheckDtypeValid):
    # fp32 MASTER weights own the true state, fp32 Adam moments step on them,
    # and each step round-trips bf16 model params ← masters. Masters are the
    # CP payload (load restores masters + syncs the bf16 model).
    params_named = [(n, p) for n, p in model.named_parameters()
                    if p.requires_grad]
    params = [p for _, p in params_named]
    n_train = sum(p.numel() for p in params)
    # ---- V10.6 SHARD_OPT (arm B memory fix, 2026-11-28; the 6-launch OOM
    # saga: full-param MTP on replicated EP=1 experts costs masters+moments
    # +fp32 grads ≈ 5.7G/card). The MTP subtree mixes TWO topologies:
    #   TP-sharded tensors (attention linears etc.) — every rank already
    #   holds ONLY its slice; sharding is inherent, owner = the rank itself.
    #   EP=1 replicated experts (identical on all 16) — round-robin i%world
    #   ownership. Distinguished at init by an exact fp64-sum fingerprint
    #   (allgathered; equal sums across ranks ⇒ replicated).
    # Per-rank states shrink to (own TP slices + 1/16 of replicated) — the
    # step-end sync broadcasts ONLY the replicated params from their owners
    # (same collective order on every rank; TP-sharded names need no sync).
    # Clip: sq_sum is allreduced over owned grads — sums to EXACTLY the
    # unsharded per-view norm (TP slices total + replicated once).
    shard_opt = (os.environ.get("GLM53_V10_SHARD_OPT", "0") == "1"
                 and world > 1)
    _owner, _REPLICATED = {}, set()
    if shard_opt:
        _fp = torch.zeros(len(params_named), dtype=torch.float64, device=dev)
        for _i, (_n, _p) in enumerate(params_named):
            _fp[_i] = _p.detach().double().sum()
        _gathered = [torch.zeros_like(_fp) for _ in range(world)]
        dist.all_gather(_gathered, _fp)
        for _i, (_n, _p) in enumerate(params_named):
            if all(int(_gathered[_r][_i].item() == _gathered[0][_i].item())
                   for _r in range(1, world)):
                _REPLICATED.add(_n)
        for _i, (_n, _p) in enumerate(params_named):
            _owner[_n] = (_i % world) if _n in _REPLICATED else rank
        del _fp, _gathered
        if rank == 0:
            _rp = sum(p.numel() for n, p in params_named if n in _REPLICATED)
            print(f"[v10-trainer {_stamp()}] SHARD_OPT: "
                  f"{len(_REPLICATED)}/{len(params_named)} replicated tensors "
                  f"({_rp/1e6:.1f}M params) round-robin over {world} ranks; "
                  f"TP-sharded rest stay rank-local", flush=True)
    master = {n: p.detach().clone().float() for n, p in params_named
              if not shard_opt or _owner[n] == rank}
    # ---- V10.6 CPU_OPT (GLM53_V10_CPU_OPT=1): host-resident fp32 masters
    # (+ auto host AdamW moments — torch places optimizer state on the
    # param's device). The 11/28 fingerprint proved the MTP is ~96%
    # per-rank-distinct (TP expert layout): optimizer states are
    # INHERENTLY local, ~5.3G/card at 442M owned — no cross-rank sharding
    # can fix that. Offload moves masters+moments to host RAM; per-step
    # cost = grad up (1.8G) + master down (1.8G) over PCIe + CPU adam
    # ≈ 2-3s on a 420s step. Cast-back crosses devices via copy_().
    cpu_opt = os.environ.get("GLM53_V10_CPU_OPT", "0") == "1"
    if cpu_opt:
        master = {n: t.cpu() for n, t in master.items()}
    for t in master.values():
        t.requires_grad_(False)
    # LR 分组（专家铁律⑤，2026-11-22）：MTP（学生）的学习率必须高于主模型
    # LoRA（老师），学生适应快于老师变化——否则老师漂移时学生追不上。
    # GLM53_V10_MTP_LR 默认 2e-5（专家建议区间 2e-5~5e-5）。
    mtp_lr = float(os.environ.get("GLM53_V10_MTP_LR", "2e-5"))
    # V10.5 mtp-lora 臂：adapter 就是学生本人——lr 走
    # GLM53_V10_MTP_LORA_LR（默认 1e-4 = 老线 MTP-LoRA 10× 惯例 + LoRA
    # 标准实践；B 零初始化需要比全参更��的 lr 才能在百步量级长出来）。
    # 非本模式下 lora_lr 严格等于 args.lr（老模式输出逐字节不变）。
    lora_lr = (float(os.environ.get("GLM53_V10_MTP_LORA_LR", "1e-4"))
               if mtp_lora else args.lr)
    # 分组必须互斥：mtp.*.lora_* 两个谓语都命中（AdamW 拒绝重复参数）。
    # 先 "lora_" 后 mtp.*——decoder lora 与 mtp 全参的旧分组语义不变。
    lora_master = [master[n] for n, _ in params_named
                   if "lora_" in n and n in master]
    mtp_master = [master[n] for n, _ in params_named
                  if n.startswith("mtp.") and "lora_" not in n
                  and n in master]
    other_master = [master[n] for n, _ in params_named
                    if "lora_" not in n and not n.startswith("mtp.")]
    groups = [{"params": lora_master, "lr": lora_lr, "base_lr": lora_lr}]
    if mtp_master:
        groups.append({"params": mtp_master, "lr": mtp_lr,
                       "base_lr": mtp_lr})
    if other_master:
        groups.append({"params": other_master, "lr": args.lr,
                       "base_lr": args.lr})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95),
                                  weight_decay=0.0)
    n_lora_t = sum(1 for n, _ in params_named if "lora_" in n)
    n_lora_p = sum(p.numel() for n, p in params_named if "lora_" in n)
    # mtp.* 与 "lora_" 互斥计数（mtp-lora 臂的参数只计入 LoRA 侧——
    # 与优化器分组同一逻辑；老模式语义不变）
    n_mtp_t = sum(1 for n, _ in params_named
                  if n.startswith("mtp.") and "lora_" not in n)
    n_mtp_p = sum(p.numel() for n, p in params_named
                  if n.startswith("mtp.") and "lora_" not in n)
    if rank == 0:
        print(f"[v10-trainer rank0 {_stamp()}] trainable: {n_train} ({len(params)} tensors) = "
              f"LoRA {n_lora_p/1e6:.1f}M/{n_lora_t}t + MTP {n_mtp_p/1e6:.1f}M/{n_mtp_t}t "
              f"lr=lora {lora_lr} / mtp {mtp_lr} optimizer=fp32-master"
              f"{' [SHARD_OPT: '
                f'{len(master)}/{len(params_named)} local, '
                f'{sum(t.numel() for t in master.values())/2**20:.0f}M owned]'
                if shard_opt else ''}"
              f"{' [V10.5 mtp-lora: MTP base FROZEN, adapters only — RFC-20261126-001]' if mtp_lora else ''}",
              flush=True)

    if arrow_dir:
        # V10.4 arrow path: pre-materialized windows (v10_data_arrow.prep)
        # + the vendor tokenizer. No LlamaFactory in the process at all.
        from v10_data_arrow import ArrowWindowDataset
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            args.vendor, trust_remote_code=True)
        template = None
        train_ds = ArrowWindowDataset(arrow_dir)
    else:
        tokenizer, template, train_ds = load_lf_data(args.yaml,
                                                     max_samples=args.max_samples)
        import yaml as _yaml
        seq_len = args.seq_len or int(
            _yaml.safe_load(open(args.yaml)).get("cutoff_len", 2048))
    if rank == 0:
        tname = getattr(template, "name", None) or \
            getattr(template, "template_name", "?" if template is None else "?")
        src = f"arrow {arrow_dir}" if arrow_dir else "LF sharegpt"
        print(f"[v10-trainer rank0 {_stamp()}] dataset: {len(train_ds)} samples "
              f"({src}, template={tname}, seq_len={seq_len})", flush=True)
    batcher = McoreBatcher(train_ds, args.batch_size, seq_len, dev)
    # FIXED eval batch (diag on the same tokens every time — kills batch noise
    # so the long-run main/draft CE curves are readable)
    row0 = train_ds[0]
    ids0 = row0["input_ids"] if "input_ids" in row0 else row0
    t0 = torch.tensor(ids0[:seq_len], dtype=torch.long)
    # eval at the ROW's true length: at full-128k rows (V10.4) padding to
    # seq_len would add ~25k pad tokens whose CE pollutes the diag curve
    S0 = t0.shape[0]
    eb = torch.full((1, S0), 0, dtype=torch.long)
    eb[0] = t0
    eval_batch = {"input_ids": eb.to(dev), "labels": eb.to(dev).clone(),
                  "position_ids": torch.arange(S0, device=dev)
                  .unsqueeze(0).contiguous()}
    if rank == 0:
        print(f"[v10-trainer rank0 {_stamp()}] eval batch fixed: {t0.shape[0]}/{seq_len} tokens",
              flush=True)
    for _ in range(args.skip_batches):
        batcher.next_batch()

    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
    fwdbwd = get_forward_backward_func()
    batcher_state = {"last": None}

    _phase_t = {"dec_fwd": 0.0, "mtp_fwd": 0.0, "ce": 0.0}

    def native_loss(model, batch):
        """V10-owned loss (2026-11-20 contract: LoRA(BF16 base) + full-MTP).

        Both terms are next-token CE on the gate-proven DIFFERENTIABLE path
        (mcore gather_from_tensor_model_parallel_region + fp32 softmax — the
        internal vocab_parallel_cross_entropy is blacklisted on the .40 stack,
        error-ledger #10):
          main  = CE(main_logits[t], ids[t+1])   — trains decoder LoRA
          draft = CE(draft_logits[t], ids[t+1])  — vendor convention (h[t], e[t])
        replaces process_mtp_loss (self-paired main term + chained target).
        """
        t_dec0 = time.time()
        ids_b = batch["input_ids"]
        emb = model.embedding(input_ids=ids_b,
                              position_ids=batch["position_ids"])
        emb = emb[0] if isinstance(emb, tuple) else emb
        # reentrant-checkpoint early-out: if NO checkpoint input requires
        # grad, mcore's full-recompute region drops EVERYTHING inside it from
        # autograd (R8: lora-grads=0 mtp-grads=0). The embedding is frozen so
        # emb is a no-grad leaf — mark it to anchor the graph (~67MB emb.grad
        # cost). Only needed WITH recompute; without it the graph builds
        # naturally (torch_npu's recompute free-mechanism is broken —
        # GLM53_V10_RECOMPUTE=off is the default as of 2026-11-20).
        if os.environ.get("GLM53_V10_RECOMPUTE", "full") != "off":
            emb.requires_grad_(True)
        dec = model.decoder(hidden_states=emb, attention_mask=None)
        dec = dec[0] if isinstance(dec, tuple) else dec          # [S, B, H] grad ✓
        _phase_t["dec_fwd"] += time.time() - t_dec0
        main_logits, _ = model.output_layer(dec)
        main_logits = main_logits[0] if isinstance(main_logits, tuple) \
            else main_logits                                     # [S, B, V/tp]
        t_mtp0 = time.time()
        # Teacher/student split (V10.2 audit): the draft-side losses
        # (draft-CE/KL/agree/margin) must NOT backprop into the main LoRA via
        # the shared hidden state — otherwise the "LoRA = slow teacher / MTP =
        # fast student" LR grouping is violated (the MTP alignment loss would
        # drag LoRA too). detach() severs the grad_fn (no path back to LoRA);
        # requires_grad_(True) then marks the detached leaf so mcore's
        # full-recompute checkpoint still builds the backward graph — WITHOUT
        # it the checkpoint sees a no-grad input and drops the whole MTP region
        # from autograd (R8: mtp-grads=0, the .34 04:10 run). main_ce still
        # trains LoRA via main_logits <- dec (untouched). The recipe path
        # detaches base_hidden the same way (v10_recipe.py:116).
        mtp_out = model.mtp(input_ids=ids_b,
                            position_ids=batch["position_ids"],
                            hidden_states=dec.detach().requires_grad_(True),
                            attention_mask=None,
                            inference_params=None, embedding=model.embedding)
        chunks = torch.chunk(mtp_out, 1 + cfg.mtp_num_layers, dim=0)
        draft_logits, _ = model.output_layer(chunks[-1])
        draft_logits = draft_logits[0] if isinstance(draft_logits, tuple) \
            else draft_logits
        _phase_t["mtp_fwd"] += time.time() - t_mtp0

        tgt = ids_b[:, 1:].transpose(0, 1).contiguous()          # [S-1, B]
        t_ce0 = time.time()
        from v10_diag import chunked_full_vocab_ce

        main_ce = chunked_full_vocab_ce(main_logits[:-1].contiguous(), tgt)
        draft_ce = chunked_full_vocab_ce(draft_logits[:-1].contiguous(), tgt)
        _phase_t["ce"] += time.time() - t_ce0
        # T5 proxy (the REAL metric per the contract): draft-vs-main argmax
        # agreement. CHUNKED bf16, no_grad — the fp32 full-vocab materialization
        # here was the B=4 OOM hog (~14.5GB transient, diag 2026-11-20); argmax
        # needs no fp32 and 256-row chunks keep the gather tiny.
        from megatron.core import tensor_parallel
        with torch.no_grad():
            agree_n = agree_d = 0
            CH = 256
            for s0 in range(0, main_logits.shape[0] - 1, CH):
                lm = main_logits[s0:s0 + CH].contiguous()
                ld = draft_logits[s0:s0 + CH].contiguous()
                fm = tensor_parallel.gather_from_tensor_model_parallel_region(lm)
                fd = tensor_parallel.gather_from_tensor_model_parallel_region(ld)
                am_m = fm.argmax(-1)                       # [ch, B] over full V
                am_d = fd.argmax(-1)
                agree_d += (am_m == am_d).sum()
                agree_n += am_m.numel()
            agree = (agree_d / max(agree_n, 1)).item()
        w = float(os.environ.get("GLM53_V10_DRAFT_W", "0"))  # V10.2 专家裁决: gold-CE=0(KL+agree 全词表监督已足够)
        loss = main_ce + w * draft_ce
        # KL(main‖draft) alignment (serving verdict 2026-11-22, §11.4): the
        # corpus-CE-only recipe pulled the draft OFF the target model's
        # distribution — serving K̄ base 3.52 → cp500 2.49 (−29%). The KL
        # anchors the draft to the DETACHED main model's distribution (trains
        # the draft only). Weight = the V5.4 distill weight; 0 = legacy off.
        kl_w = float(os.environ.get("GLM53_MTP_DISTILL_WEIGHT", "0"))
        if kl_w > 0:
            # default 128 = V10.2 replay safety (legacy path byte-identical);
            # the V10.3 launcher pins GLM53_V10_TOPK_KL=0 for full-vocab KL.
            tk = int(os.environ.get("GLM53_V10_TOPK_KL", "128"))
            kl = _kl_reduce(main_logits[:-1].contiguous().detach(),
                            draft_logits[:-1].contiguous(), tk)
            loss = loss + kl_w * kl
            model._last_kl = float(kl.detach())
        # argmax-shaping terms (V8 frozen recipe, §11.4): agree-CE chases the
        # DETACHED main argmax; margin pushes the GOLD above the runner-up.
        # Weights = the V8 verdict (0.5 / 0.3, m=0.5); 0 = off (legacy).
        aw = float(os.environ.get("GLM53_V10_AGREE_W", "0"))
        mw = float(os.environ.get("GLM53_V10_MARGIN_W", "0"))
        mm = float(os.environ.get("GLM53_V10_MARGIN_M", "0.5"))
        if aw > 0 or mw > 0:
            from megatron.core import tensor_parallel as _tp_am
            from v10_diag import chunked_agree_margin
            va = _tp_am.gather_from_tensor_model_parallel_region(
                main_logits[:-1].contiguous()).argmax(-1).detach()  # [S-1, B]
            agree_loss, margin_loss = chunked_agree_margin(
                draft_logits[:-1].contiguous(), va, margin=mm)
            if aw > 0:
                loss = loss + aw * agree_loss
                model._last_agree = float(agree_loss.detach())
            if mw > 0:
                loss = loss + mw * margin_loss
                model._last_margin = float(margin_loss.detach())
        model._last_main_ce = float(main_ce.detach().mean())
        model._last_draft_ce = float(draft_ce.detach().mean())
        model._last_argmax_agree = agree
        # V10.3 per-step D1-D5 accept proxies (train batch, vs gold ids[t+k],
        # d15 §6b convention — the vs-main D1 number is `agree` above).
        # NON-FATAL: observability must never kill training (ledger discipline).
        if os.environ.get("GLM53_V10_DEPTH_DIAG", "1") == "1":
            try:
                model._last_depth_accept = _depth_accept(model, ids_b, dec)
            except Exception as _e:  # noqa: BLE001
                model._last_depth_accept = None
                if not getattr(model, "_depth_diag_warned", False):
                    model._depth_diag_warned = True
                    print(f"[v10-trainer] depth-diag disabled after error: {_e}",
                          flush=True)
        return loss

    def forward_step(data_iterator, model):
        batch, _ = next(data_iterator)
        batcher_state["last"] = batch
        if recipe_mode:
            S_b = batch["input_ids"].shape[1]  # batch-first [B, S]: shape[1] = S (the [1,1,1,1]-mask bug was silent in V8)
            # bool KEEP-mask (True=keep, tril) per causal_ends_from_mask contract
            causal_keep = torch.ones(S_b, S_b, dtype=torch.bool,
                                     device=dev).tril().unsqueeze(0).unsqueeze(0)
            emb = model.embedding(input_ids=batch["input_ids"],
                                  position_ids=batch["position_ids"])
            with torch.no_grad():
                dec = model.decoder(hidden_states=emb,
                                    attention_mask=causal_keep)
            h0 = dec[0] if isinstance(dec, tuple) else dec  # [S, B, H]
            from v10_recipe import serving_chain_recipe_loss
            loss = serving_chain_recipe_loss(model, batch["input_ids"],
                                             batch["labels"], h0)
            with torch.no_grad():
                from megatron.core.tensor_parallel.cross_entropy import (
                    vocab_parallel_cross_entropy)
                lg = model.output_layer(h0)
                lg = lg[0] if isinstance(lg, tuple) else lg
                tgt = batch["input_ids"][:, 1:].transpose(0, 1).contiguous()
                ce_diag = vocab_parallel_cross_entropy(
                    lg[:-1].contiguous(), tgt).mean().item()
            print(f"[v10-trainer {_stamp()}] h0-quality diag: main-head CE={ce_diag:.4f} "
                  f"(~2-4 = h0 OK; ~11 = h0 broken)", flush=True)
        else:
            if chain_ce:
                loss = _chain_ce_loss(model, batch, cfg)
                # iron rule #2 (semantic CE gate, once): the frozen teacher
                # h0 must read the TRAIN text at vendor magnitude — same
                # no_grad vocab_parallel_cross_entropy diag the recipe path
                # uses (metrics only, never the training loss).
                if batcher_state.get("h0_gate") is None:
                    with torch.no_grad():
                        # 128k rows: mcore VCE materializes [S, V] fp32 —
                        # 81GB at S=131072. Slice the TAIL (last 4096 rows:
                        # the response region + recent context; the CE
                        # magnitude signal is fully representative there).
                        # V10.4 offload companion: reuses the chain's own
                        # teacher fwd (model._last_dec — same batch, same
                        # frozen weights) instead of a second 20-min pass.
                        GATE_SLICE = 4096
                        dec_sl = model._last_dec[-(GATE_SLICE + 1):]
                        from megatron.core.tensor_parallel.cross_entropy import (
                            vocab_parallel_cross_entropy)
                        lg_g, _ = model.output_layer(dec_sl)
                        lg_g = lg_g[0] if isinstance(lg_g, tuple) else lg_g
                        tgt_g = batch["input_ids"][:, -(GATE_SLICE):] \
                            .transpose(0, 1).contiguous()    # [4096, B]
                        ce_g = vocab_parallel_cross_entropy(
                            lg_g[:-1].contiguous(), tgt_g).mean().item()
                    batcher_state["h0_gate"] = ce_g
                    print(f"[v10-trainer {_stamp()}] h0-quality gate: "
                          f"main-head CE={ce_g:.4f} (~2-4 = h0 OK; ~11 = h0 "
                          f"broken — STOP and re-run launch_ce_gate)",
                          flush=True)
            else:
                loss = native_loss(model, batch)
        return loss, lambda l: (l, {"loss": float(l.detach().mean())})

    out_dir = args.output_dir or os.path.join(os.path.dirname(HERE),
                                              "saves", "v10_phase2")
    # ---- V10.4 128k teacher layer-streaming (run-11 eleventh OOM): the
    # 41G frozen params stream per layer; fwd peak ~59G -> ~10G. Installed
    # AFTER CP-restore (load_cp reads device tensors) and BEFORE the first
    # teacher fwd. GLM53_V10_TEACHER_STREAM=0 disables (plain resident).
    if os.environ.get("GLM53_V10_TEACHER_STREAM", "1") == "1":
        # ---- V10.4 (runs 13-16, bombs 14/15): warm the TP-group HCCL comm
        # BEFORE the per-rank 42GB host stashing. During that pressure
        # window the rootInfo rendezvous timed out for straggler ranks
        # (EI0015: 14, then 2, then 1 unconnected ranks across runs) —
        # pre-creating the comm makes the install skew harmless (the
        # embedding's reduce reuses the comm; no rendezvous needed).
        # NOTE: read the device BEFORE any stashing (post-install
        # model.parameters() is host-side; a CPU warm-up tensor is the
        # run-15 parameter-error bug).
        try:
            import torch.distributed as dist
            from megatron.core import parallel_state as _ps
            if dist.is_available() and dist.is_initialized():
                _dev = next(model.parameters()).data.device   # pre-install
                for _attempt in range(3):
                    try:
                        dist.barrier()
                        _t = torch.zeros(1, device=_dev)
                        dist.all_reduce(
                            _t, group=_ps.get_tensor_model_parallel_group())
                        del _t
                        dist.barrier()
                        if rank == 0:
                            print(f"[v10-trainer {_stamp()}] HCCL comm "
                                  f"warmed (pre-install, attempt "
                                  f"{_attempt + 1})", flush=True)
                        break
                    except Exception as _we:
                        if rank == 0:
                            print(f"[v10-trainer {_stamp()}] HCCL warm-up "
                                  f"attempt {_attempt + 1} failed: {_we}",
                                  flush=True)
                        time.sleep(20)
                        if _attempt == 2:
                            raise
        except Exception as _e:            # warm-up is best-effort
            if rank == 0:
                print(f"[v10-trainer {_stamp()}] HCCL warm-up skipped: "
                      f"{_e}", flush=True)
        _install_teacher_stream(model)
        if rank == 0:
            print(f"[v10-trainer {_stamp()}] teacher layer-streaming: ON "
                  f"({len(model.decoder.layers)} layers, per-layer host<->dev)",
                  flush=True)
        # arrival hygiene: sync the (skewed) stashing completions before the
        # loop. The comm already exists, so this barrier is cheap safety.
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
        except Exception:
            pass
    start_step = 0
    if args.load_cp:
        cp_file = args.load_cp.replace("{rank}", os.environ.get("RANK", "0"))
        restored = load_cp(model, optimizer, cp_file, master=master)
        if shard_opt:
            # load_cp synced only the locally-owned masters into the model;
            # the non-owned replicated params still hold the init fill —
            # pull the trained values from their owners before step 1.
            with torch.no_grad():
                for _n, _p in params_named:
                    if _n in _REPLICATED:
                        dist.broadcast(_p.data, src=_owner[_n])
            # masters for non-owned replicas don't exist locally; the next
            # optimizer.step() only touches owned ones, so no master sync
            # is needed for correctness.
        start_step = restored
        args.skip_batches = max(args.skip_batches, restored)
        if rank == 0:
            print(f"[v10-trainer {_stamp()}] CP restored: step={restored} <- {cp_file} "
                  f"(loop resumes {start_step + 1}/{args.max_steps})", flush=True)
    model.train()
    for step in range(start_step + 1, args.max_steps + 1):
        t0 = time.time()
        t_fwd_bwd0 = time.time()
        losses = fwdbwd(forward_step_func=forward_step, data_iterator=[batcher],
                        model=[model], num_microbatches=1,
                        seq_length=seq_len, micro_batch_size=args.batch_size)
        t_fwdbwd = time.time() - t_fwd_bwd0
        loss_val = None
        if isinstance(losses, (list, tuple)) and losses:
            e0 = losses[0]
            v = e0.get("loss") if isinstance(e0, dict) else e0
            loss_val = float(v) if not hasattr(v, "item") else v.item()
        elif hasattr(losses, "item"):
            loss_val = float(losses)
        leaks = [n for n, p in model.named_parameters()
                 if not p.requires_grad and p.grad is not None]
        if leaks:
            raise RuntimeError(f"frozen-param grad leaks: {leaks[:6]}")
        det_note = ""
        if args.determinism and step == 1:
            model.eval()
            with torch.no_grad():
                batch = batcher_state["last"]
                if recipe_mode:
                    S_b = batch["input_ids"].shape[1]  # batch-first [B, S]: shape[1] = S (the [1,1,1,1]-mask bug was silent in V8)
                    causal_keep = torch.ones(S_b, S_b, dtype=torch.bool,
                                             device=dev).tril() \
                        .unsqueeze(0).unsqueeze(0)
                    emb = model.embedding(input_ids=batch["input_ids"],
                                          position_ids=batch["position_ids"])
                    dec = model.decoder(hidden_states=emb,
                                        attention_mask=causal_keep)
                    h0 = dec[0] if isinstance(dec, tuple) else dec
                    from v10_recipe import serving_chain_recipe_loss
                    l2 = serving_chain_recipe_loss(model, batch["input_ids"],
                                                   batch["labels"], h0)
                else:
                    l2 = native_loss(model, batch)
                d = abs(float(l2) - loss_val)
            det_note = f" determinism:|d|={d:.3e}({'OK' if d == 0 else 'DRIFT'})"
            model.train()
        t_opt0 = time.time()
        with torch.no_grad():
            sq_sum = 0.0
            nonfinite = 0
            g_lora_sq = g_mtp_sq = 0.0
            g_lora_n = g_mtp_n = 0
            g_sub_sq = {}   # R8 deep audit: grad sq-sum per MTP submodule bucket
            for n, p in params_named:
                g = p.grad
                if g is None:
                    if n in master:
                        master[n].grad = None
                    continue
                if n in master:      # SHARD_OPT: stats only over locally-owned
                    if not bool(torch.isfinite(g).all()):
                        nonfinite += 1   # replicated grads are identical on
                                         # every rank — counting only the
                                         # owner's copy keeps the allreduced
                                         # total exact (a NaN still poisons
                                         # the owner's sq_sum ⇒ gnorm ⇒ skip)
                    gf = g.detach().float()
                    sq = float(gf.pow(2).sum())
                    sq_sum += sq
                    if "lora_" in n:
                        g_lora_sq += sq
                        g_lora_n += 1
                    elif n.startswith("mtp."):
                        g_mtp_sq += sq
                        g_mtp_n += 1
                        bucket = _mtp_grad_bucket(n)
                        g_sub_sq[bucket] = g_sub_sq.get(bucket, 0.0) + sq
                    master[n].grad = gf.cpu() if cpu_opt else gf
                p.grad = None      # BUG FIX: autograd ACCUMULATES p.grad across
                                   # steps — without this the optimizer trains
                                   # on SUM(historical grads) (gnorm 6.4→46
                                   # linear climb, error-ledger #16)
            if shard_opt:
                # Owned-only partials → global: Σ(own TP slices) + replicated
                # counted exactly once across the round-robin = the SAME
                # value the unsharded per-view norm produced.
                _t = torch.tensor([sq_sum, float(nonfinite), g_lora_sq,
                                   g_mtp_sq, float(g_lora_n),
                                   float(g_mtp_n)], device=dev)
                dist.all_reduce(_t)
                sq_sum, nonfinite = float(_t[0]), int(round(float(_t[1])))
                g_lora_sq, g_mtp_sq = float(_t[2]), float(_t[3])
                g_lora_n = int(round(float(_t[4])))
                g_mtp_n = int(round(float(_t[5])))
                if step == 1:
                    # UNIFORM across ranks (an empty local dict must still
                    # join the gather — a rank skipping a collective here
                    # would deadlock the rest); R8 audit buckets union.
                    _kl = [None] * world
                    dist.all_gather_object(_kl, sorted(g_sub_sq))
                    for _k in sorted(set().union(*[set(k) for k in _kl])):
                        _t3 = torch.tensor([g_sub_sq.get(_k, 0.0)], device=dev)
                        dist.all_reduce(_t3)
                        g_sub_sq[_k] = float(_t3[0])
        if step == 1 and rank == 0:
            pm = dict(model.named_parameters())
            frozen_with_grad = [n for n, p in pm.items()
                                if not p.requires_grad and p.grad is not None]
            print(f"[v10-trainer {_stamp()}] GRAD AUDIT step1: lora-grads={g_lora_n} "
                  f"mtp-grads={g_mtp_n} frozen-with-grad={len(frozen_with_grad)} "
                  f"(must be 0) — this run IS "
                  f"{'V10.5 mtp-lora (adapters only)' if mtp_lora else 'LoRA(base)+MTP'}",
                  flush=True)
            if g_mtp_n:
                print(f"[v10-trainer {_stamp()}] R8 SUBMODULE AUDIT (grad-norm per MTP "
                      f"subtree; every bucket must be >0 — a zero bucket = recompute "
                      f"boundary dropped it):", flush=True)
                for b in sorted(g_sub_sq):
                    print(f"[v10-trainer {_stamp()}]   {b}: gnorm={g_sub_sq[b] ** 0.5:.3e}",
                          flush=True)
        if nonfinite and step <= 2 and rank == 0:
            bad = [n for n, _ in params_named
                   if n in master and master[n].grad is not None
                   and not bool(torch.isfinite(master[n].grad).all())]
            print(f"[v10-trainer {_stamp()}] NONFINITE grad owners (first 8): {bad[:8]} "
                  f"total={len(bad)}", flush=True)
        t_opt = time.time() - t_opt0
        gnorm = sq_sum ** 0.5
        # nan-guard (audit recommendation): a non-finite gnorm means the
        # backward poisoned the grads — applying them (clip scale=nan) would
        # destroy ALL masters in one step. Skip the update, keep training.
        if not math.isfinite(gnorm):
            optimizer.zero_grad(set_to_none=True)
            print(f"[v10-trainer {_stamp()}] step {step}: NONFINITE gnorm — "
                  f"optimizer.step SKIPPED (params preserved)", flush=True)
            continue
        warmup = int(os.environ.get("GLM53_V10_WARMUP", "20"))
        min_lr = float(os.environ.get("GLM53_V10_MIN_LR", "1e-6"))
        if warmup > 0 and step <= warmup:
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * step / warmup   # 分组 warmup
        elif os.environ.get("GLM53_V10_COSINE", "1") == "1":
            prog = min(1.0, max(0.0, (step - warmup) / max(1, args.max_steps - warmup)))
            import math as _m
            for g in optimizer.param_groups:
                g["lr"] = min_lr + (g["base_lr"] - min_lr) * 0.5 * (1 + _m.cos(_m.pi * prog))
        clip = float(os.environ.get("GLM53_V10_CLIP", "1.0"))
        if clip > 0:
            if shard_opt:
                # gnorm above is the allreduced GLOBAL norm (identical on
                # every rank) — scale only the locally-owned grads with it;
                # numerically the same clip the unsharded path applies.
                if gnorm > clip:
                    _s = clip / (gnorm + 1e-6)
                    for _m in master.values():
                        if _m.grad is not None:
                            _m.grad.mul_(_s)
            else:
                torch.nn.utils.clip_grad_norm_(
                    [master[n] for n, _ in params_named
                     if master[n].grad is not None],
                    clip)
        optimizer.step()
        with torch.no_grad():
            for n, p in params_named:
                if n in master:          # own TP slice or owned replica
                    p.data.copy_(master[n].data.to(p.dtype))
        if shard_opt:
            # Sync the REPLICATED params: the owner broadcasts its updated
            # bf16 param. TP-sharded names are skipped (owner == self on
            # every rank; broadcasting would smear one rank's slice over
            # the others'). Loop order = params_named, identical on every
            # rank, so the collective sequence matches.
            with torch.no_grad():
                for _n, _p in params_named:
                    if _n in _REPLICATED:
                        dist.broadcast(_p.data, src=_owner[_n])
        optimizer.zero_grad(set_to_none=True)
        # V10.4 teacher reload (see _chain_ce_loss): the backward is done —
        # restore the frozen decoder params for the next teacher fwd /
        # diag / eval. ~4s at 37GB/card, amortized over minutes-long 131k
        # steps.
        if getattr(model, "_teacher_offloaded", False) and \
                getattr(model, "_layer_stream", None) is None:
            _teacher_swap(model, False, model._teacher_dev)
            model._teacher_offloaded = False
            model._last_dec = None
        dt = time.time() - t0
        if rank == 0:
            extra = ""
            if os.environ.get("GLM53_LOSS_DECOMP", "1") == "1":
                extra = f" kl={getattr(model, '_last_kl', None)} " \
                        f"agree={getattr(model, '_last_agree', None)} " \
                        f"margin={getattr(model, '_last_margin', None)}"
            if os.environ.get("GLM53_V10_DEPTH_DIAG", "1") == "1":
                da = getattr(model, "_last_depth_accept", None)
                if da:
                    extra += " dacc=" + "/".join(f"{a:.3f}" for a in da)
            # V10.4 chain observability: per-step CE / argmax-acc vs gold /
            # TV (the numbers chenhao's run logs per step — the trend lines
            # that decide arm continuation)
            ch = getattr(model, "_last_chain_ce", None)
            if ch:
                extra += " cce=" + "/".join(f"{v:.3f}" for v in ch)
                ca = getattr(model, "_last_chain_acc", None)
                if ca:
                    extra += " cacc=" + "/".join(f"{v:.3f}" for v in ca)
                tv = getattr(model, "_last_chain_tv", None)
                if tv:
                    extra += " tv=" + "/".join(f"{v:.3f}" for v in tv)
            batch_s = batcher_state["last"]["input_ids"].shape[1]
            print(f"[v10-trainer {_stamp()}] step {step}/{args.max_steps} "
                  f"loss={loss_val:.4f} ({dt:.1f}s, {args.batch_size * batch_s / dt:.0f} tok/s) "
                  f"S={batch_s} gnorm={gnorm:.3f} "
                  f"fwdbwd={t_fwdbwd:.1f}s opt={t_opt:.2f}s "
                  + (f" NONFINITE_GRADS={nonfinite}" if nonfinite else "")
                  + f" alloc={torch.npu.memory_allocated()/2**30:.1f}G "
                  f"resv={torch.npu.memory_reserved()/2**30:.1f}G "
                  f"ph[dec={_phase_t['dec_fwd']:.1f} "
                  f"mtp={_phase_t['mtp_fwd']:.1f} ce={_phase_t['ce']:.1f}s]"
                  f"{det_note}{extra}", flush=True)
            _phase_t["dec_fwd"] = _phase_t["mtp_fwd"] = _phase_t["ce"] = 0.0
        # native-mode diagnostic: the raw loss pairs logits[t] with labels[t]
        # (self-paired main term + backward-only mtp term) — the MEANINGFUL
        # curves are the manual full-vocab main/draft CEs (diag R5 verdict).
        if not recipe_mode and args.diag_every and step % args.diag_every == 0 \
                and getattr(model, "_last_main_ce", None) is not None:
            # ---- diag (NON-FATAL: any failure here must never kill training) ----
            def _run_diag():
                from v10_diag import lm_head_ce
                # GROUP ACCOUNTING: per-group grad norms from the cast loop
                # (pre-clip, pre-zero_grad) + the lora_B off-zero hard check.
                b_max = max((float(p.detach().abs().max())
                             for n, p in params_named
                             if n.endswith("lora_B")), default=0.0)
                if rank == 0:
                    print(f"[v10-trainer {_stamp()}] diag step {step}: "
                          f"main CE={model._last_main_ce:.4f} "
                          f"draft CE={model._last_draft_ce:.4f} "
                          f"argmax-agree={getattr(model, '_last_argmax_agree', float('nan')):.4f} "
                          f"(train batch — the signal)", flush=True)
                    print(f"[v10-trainer {_stamp()}] diag step {step}: B_moved="
                          f"{'YES' if b_max > 0 else 'NO (INJECTION/WIRING BUG — STOP)'} "
                          f"group-grads(pre-clip): lora={g_lora_sq ** 0.5:.4f} "
                          f"mtp={g_mtp_sq ** 0.5:.4f}", flush=True)
                # EVAL-FIXED (same tokens every diag — the trend), with the
                # argmax agreement (the cleanest T5 proxy, free from the logits)
                with torch.no_grad():
                    emb_e = model.embedding(input_ids=eval_batch["input_ids"],
                                            position_ids=eval_batch["position_ids"])
                    emb_e = emb_e[0] if isinstance(emb_e, tuple) else emb_e
                    dec_e = model.decoder(hidden_states=emb_e, attention_mask=None)
                    dec_e = dec_e[0] if isinstance(dec_e, tuple) else dec_e
                    from megatron.core import tensor_parallel as _tp

                    def _fixed_diag(logits):
                        tgt = eval_batch["input_ids"][0, 1:]
                        return fixed_diag_kernel(
                            logits, tgt,
                            _tp.gather_from_tensor_model_parallel_region)
                    main_logits_e, _ = model.output_layer(dec_e)
                    main_logits_e = main_logits_e[0] if isinstance(main_logits_e, tuple) \
                        else main_logits_e
                    mtp_e = model.mtp(input_ids=eval_batch["input_ids"],
                                      position_ids=eval_batch["position_ids"],
                                      hidden_states=dec_e, attention_mask=None,
                                      inference_params=None, embedding=model.embedding)
                    ch_e = torch.chunk(mtp_e, 1 + cfg.mtp_num_layers, dim=0)
                    draft_logits_e, _ = model.output_layer(ch_e[-1])
                    draft_logits_e = draft_logits_e[0] if isinstance(draft_logits_e, tuple) \
                        else draft_logits_e
                    ce_main_e, _ = _fixed_diag(main_logits_e)
                    ce_draft_e, agree_e = _fixed_diag(draft_logits_e)
                if rank == 0:
                    print(f"[v10-trainer {_stamp()}] diag step {step}: EVAL-FIXED "
                          f"main CE={ce_main_e:.4f} draft CE={ce_draft_e:.4f} "
                          f"argmax-agree={agree_e:.4f} "
                          f"(same tokens every diag — the trend)", flush=True)

            if not recipe_mode and args.diag_every and step % args.diag_every == 0 \
                    and getattr(model, "_last_main_ce", None) is not None:
                try:
                    _run_diag()
                except Exception as _e:
                    print(f"[v10-trainer {_stamp()}] diag FAILED (non-fatal, training "
                          f"continues): {type(_e).__name__}: {_e}", flush=True)
        if step % args.cp_interval == 0 or step == args.max_steps:
            try:
                save_cp(model, optimizer, step, out_dir, master=master)
            except Exception as _e:
                print(f"[v10-trainer {_stamp()}] CP save FAILED (non-fatal, training "
                      f"continues): {type(_e).__name__}: {_e}", flush=True)

    if rank == 0:
        print(f"[v10-trainer {_stamp()}] done", flush=True)


if __name__ == "__main__":
    main()
