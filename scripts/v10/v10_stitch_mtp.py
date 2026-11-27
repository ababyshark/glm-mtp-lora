#!/usr/bin/env python3
"""V10.4 stitch — trained MTP (CP rank-sharded fp32 masters) -> W8A8-spec
serving dir (the chenhao step494 artifact pattern).

V10.4 trains the MTP subtree ONLY (GLM53_V10_MTP_ONLY=1, no LoRA), so the
serving artifact = the ORIGINAL /mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec
directory with the 891 layers.45.* FLOAT tensors replaced by the trained
values and EVERYTHING else (all W8A8_DYNAMIC backbone tensors, scales,
offsets, config/tokenizer/quant description) bit-identical. The trained
draft rides in exactly the format vllm-ascend deepseek_mtp already serves.

V10.5 (2026-11-26, RFC-20261126-001 §1.2): GLM53_V10_MTP_LORA=1 CPs carry
ONLY {mtp.*.lora_A, .lora_B} fp32 masters (MTP base frozen, adapters are
the whole trainable surface). A merge pre-pass folds scale*(B_r@A_r) into
the vendor FLOAT tensors and materializes the per-rank mcore-layout base
weights in rank_params, then the stitch flow below runs UNCHANGED.
Adapters are rank-local (same seed init, per-rank gradients — replicas
drift after step 1): column targets add B_r@A_r to the rank's dim0 shard,
row targets to the rank's dim1 slice, shared-expert fc1 to the [g_r; u_r]
block. The MTP tensors are FLOAT in the w8a8-spec dir — the merged value
is written directly, NO quantization floor (the old W4A8 line's o_proj
0/1.0e8 lesson does not apply). Non-adapted MTP tensors stay ABSENT from
rank_params → the flow keeps the source (vendor) tensor, exactly the
frozen-key contract.

Method (v10_export_serving.py's MTP reverse-mapping, ported to the
w8a8-spec layout — ModelSlim dirs have NO model.safetensors.index.json, the
key->shard map is rebuilt from the 84 shard headers):
  - CP shards cp{step}_rank{r}.pt carry mtp.* fp32 masters per TP rank.
  - mcore->vendor inversion: DSA_MAP + shared/routed experts with
    fc1-uninterleave (rank-interleaved [g_r; u_r]) — the same probed
    contracts (param_shard_mode authority: q_b/kv_b column, o_proj row,
    everything else replicated).
  - Output dir = symlink farm into the source w8a8-spec dir; the shards
    containing layers.45.* are REAL COPIES with the MTP tensors patched
    (int8/f32 W8A8 tensors round-trip byte-identically through
    safetensors load/save; only layers.45.* values change).
  - Frozen-in-CP keys (V10.3 freeze surface) keep the training-base value
    (absent from CP = keep source tensor).

Usage:
  python3 v10_stitch_mtp.py <cp_dir> <out_dir> [--step 500]
Env: V10_STITCH_SRC (source w8a8-spec dir, default the cephfs path),
     V10_TP (16), V10_CP_STEP, GLM53_V10_LORA_ALPHA (merge scale, 32).
"""
import argparse
import json
import os
import struct
import sys

import torch

CKPT = "model.language_model."
VL = 45
MT = "mtp.layers.0."
VI = f"{CKPT}layers.{VL}."
F_LOC = 128

# V10.5 mtp-lora merge table: (module path under mtp.layers.0, vendor key
# relative to VI, mode[, special]). Must stay in lockstep with v10_lora's
# MTP_TARGETS + v10_fill's param_shard_mode authority.
_MTP_LORA_TARGETS = [
    ("eh_proj", "eh_proj.weight", "column"),
    ("mtp_model_layer.self_attention.q_b_proj",
     "self_attn.q_b_proj.weight", "column"),
    ("mtp_model_layer.self_attention.kv_b_proj",
     "self_attn.kv_b_proj.weight", "column"),
    ("mtp_model_layer.self_attention.o_proj",
     "self_attn.o_proj.weight", "row"),
    ("mtp_model_layer.mlp.shared_experts.linear_fc1",
     ("mlp.shared_experts.gate_proj.weight",
      "mlp.shared_experts.up_proj.weight"), "column", "fc1"),
    ("mtp_model_layer.mlp.shared_experts.linear_fc2",
     "mlp.shared_experts.down_proj.weight", "row"),
]


def _merge_mtp_lora(rank_params, vendor_tensor, n_ranks):
    """Fold the CP's mtp.* LoRA adapter masters into the vendor base
    weights, materializing per-rank mcore-layout tensors in rank_params —
    after this pre-pass the stitch flow runs unchanged.

    Math MUST equal v10_lora._make_hook: effective delta = scale*(B@A),
    scale = alpha/r. Adapters are RANK-LOCAL (same-seed init, per-rank
    gradients — replicas drift after step 1; there is no cross-rank sync
    anywhere in the trainer): column adds B_r@A_r to the rank's dim0
    shard, row adds B_r@A_r to the rank's dim1 slice (the hook's TP
    reduce sums exactly these partials). Shared-expert fc1: the vendor
    (gate, up) pair interleaves into the per-rank [g_r; u_r] block.

    r is read from the CP's B shape (self-describing); alpha comes from
    GLM53_V10_LORA_ALPHA (the trainer's knob, default 32). Returns
    (merged module names, per-target delta-norm audit)."""
    alpha = float(os.environ.get("GLM53_V10_LORA_ALPHA", "32"))
    merged, audit = [], []
    for entry in _MTP_LORA_TARGETS:
        mod_rel, vkeys, mode = entry[0], entry[1], entry[2]
        special = entry[3] if len(entry) > 3 else None
        mod = MT + mod_rel
        a_key, b_key = mod + ".lora_A", mod + ".lora_B"
        if a_key not in rank_params[0]:
            continue                      # not adapted → keep vendor tensor
        A = [rank_params[r][a_key].float() for r in range(n_ranks)]
        B = [rank_params[r][b_key].float() for r in range(n_ranks)]
        r_k = A[0].shape[0]
        for r in range(n_ranks):
            assert B[r].shape[-1] == r_k, f"{mod}: B rank-dim mismatch"
        scale = alpha / r_k
        if special == "fc1":
            g = vendor_tensor(VI + vkeys[0]).float()
            u = vendor_tensor(VI + vkeys[1]).float()
            f_loc = g.shape[0] // n_ranks
            for r in range(n_ranks):
                blk = torch.cat([g[r * f_loc:(r + 1) * f_loc],
                                 u[r * f_loc:(r + 1) * f_loc]], 0)
                delta = scale * (B[r] @ A[r])
                rank_params[r][mod + ".weight"] = blk + delta
                audit.append((mod_rel, float(delta.norm())))
        elif mode == "column":
            v = vendor_tensor(VI + vkeys).float()
            ol = v.shape[0] // n_ranks
            for r in range(n_ranks):
                delta = scale * (B[r] @ A[r])
                rank_params[r][mod + ".weight"] = v[r * ol:(r + 1) * ol] + delta
                audit.append((mod_rel, float(delta.norm())))
        elif mode == "row":
            v = vendor_tensor(VI + vkeys).float()
            il = v.shape[1] // n_ranks
            for r in range(n_ranks):
                delta = scale * (B[r] @ A[r])
                rank_params[r][mod + ".weight"] = v[:, r * il:(r + 1) * il] + delta
                audit.append((mod_rel, float(delta.norm())))
        else:
            raise ValueError(mode)
        merged.append(mod_rel)
    # pop the adapter keys — the flow below must only see base weights
    for r in range(n_ranks):
        for k in [k for k in rank_params[r]
                  if ".lora_A" in k or ".lora_B" in k]:
            rank_params[r].pop(k)
    return merged, audit


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    return hdr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cp_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--step", default=os.environ.get("V10_CP_STEP", "500"))
    ap.add_argument("--src", default=os.environ.get(
        "V10_STITCH_SRC",
        "/mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec"))
    ap.add_argument("--tp", type=int,
                    default=int(os.environ.get("V10_TP", "16")))
    args = ap.parse_args()
    N_RANKS = args.tp

    # ---- source key->shard map (ModelSlim layout: no index.json) ----
    shards = sorted(f for f in os.listdir(args.src)
                    if f.startswith("quant_model_weights-")
                    and f.endswith(".safetensors"))
    key_home = {}
    for fn in shards:
        for k in read_header(os.path.join(args.src, fn)):
            if k == "__metadata__":
                continue
            key_home[k] = fn
    mtp_keys = sorted(k for k in key_home if k.startswith(VI))
    mtp_shards = sorted({key_home[k] for k in mtp_keys})
    print(f"[stitch] src={args.src} shards={len(shards)} "
          f"mtp_keys={len(mtp_keys)} mtp_shards={len(mtp_shards)}",
          flush=True)

    from safetensors.torch import load_file
    _cache = {}

    def vendor_tensor(key):
        fn = key_home[key]
        if fn not in _cache:
            _cache[fn] = load_file(os.path.join(args.src, fn))
        return _cache[fn][key]

    # ---- load CP rank shards ----
    rank_params = {}
    for r in range(N_RANKS):
        p = os.path.join(args.cp_dir, f"cp{args.step}_rank{r}.pt")
        blob = torch.load(p, weights_only=False, map_location="cpu")
        assert blob.get("step") == int(args.step), \
            f"cp{args.step}_rank{r}.pt is step {blob.get('step')}"
        rank_params[r] = blob["shard"]
        print(f"[stitch] rank {r}: {len(blob['shard'])} keys", flush=True)

    def get(r, name):
        return rank_params[r][name]

    # ---- V10.5 mtp-lora merge pre-pass (RFC-20261126-001 §1.2) ----
    # A GLM53_V10_MTP_LORA=1 CP carries ONLY {mtp.*.lora_A, .lora_B} fp32
    # masters (the MTP base is frozen). Fold each adapter's delta into the
    # vendor FLOAT tensor and materialize the per-rank base weight, then
    # run the normal stitch flow. Non-adapted MTP tensors stay ABSENT →
    # the flow keeps the source (vendor) tensor — the frozen-key contract.
    lora_keys = sorted(n for n in rank_params[0] if ".lora_A" in n)
    if lora_keys:
        _merged, _m_audit = _merge_mtp_lora(rank_params, vendor_tensor, N_RANKS)
        print(f"[stitch] V10.5 mtp-lora merge: {len(_merged)}/"
              f"{len(lora_keys)} targets ({', '.join(_merged)})", flush=True)
        for _m, _dn in _m_audit:
            print(f"[stitch]   delta_norm {_m}: {_dn:.3e}", flush=True)

    modified = {}
    delta_audit = []

    def put(key, t, component):
        assert key in key_home, f"vendor key not in source: {key}"
        v = vendor_tensor(key)
        assert tuple(t.shape) == tuple(v.shape), \
            f"{key}: vendor {tuple(v.shape)} vs stitch {tuple(t.shape)}"
        modified[key] = t.to(v.dtype).contiguous()
        delta_audit.append((component, key,
                            float((t.float() - v.float()).norm())))

    _skipped = []

    def mtp_simple(mcore_name, vend_rel, component, mode="replicated"):
        if mcore_name not in rank_params[0]:
            _skipped.append(component)
            return
        if mode == "replicated":
            t = get(0, mcore_name).float()
        elif mode == "column":
            t = torch.cat([get(r, mcore_name).float()
                           for r in range(N_RANKS)], 0)
        elif mode == "row":
            t = torch.cat([get(r, mcore_name).float()
                           for r in range(N_RANKS)], 1)
        else:
            raise ValueError(mode)
        put(VI + vend_rel, t, component)

    mtp_simple(MT + "enorm.weight", "enorm.weight", "mtp.enorm")
    mtp_simple(MT + "hnorm.weight", "hnorm.weight", "mtp.hnorm")
    mtp_simple(MT + "eh_proj.weight", "eh_proj.weight", "mtp.eh_proj",
               "column")
    mtp_simple(MT + "final_layernorm.weight", "shared_head.norm.weight",
               "mtp.shared_head.norm")
    mtp_simple(MT + "mtp_model_layer.input_layernorm.weight",
               "input_layernorm.weight", "mtp.input_ln")
    mtp_simple(MT + "mtp_model_layer.pre_mlp_layernorm.weight",
               "post_attention_layernorm.weight", "mtp.pre_mlp_ln")
    mtp_simple(MT + "mtp_model_layer.mlp.router.weight", "mlp.gate.weight",
               "mtp.router")

    IM = "mtp.layers.0.mtp_model_layer.self_attention."
    DSA_MAP = {
        "q_a_proj.weight": "self_attn.q_a_proj.weight",
        "q_a_layernorm.weight": "self_attn.q_a_layernorm.weight",
        "q_b_proj.weight": "self_attn.q_b_proj.weight",
        "kv_a_proj_with_mqa.weight": "self_attn.kv_a_proj_with_mqa.weight",
        "kv_a_layernorm.weight": "self_attn.kv_a_layernorm.weight",
        "kv_b_proj.weight": "self_attn.kv_b_proj.weight",
        "o_proj.weight": "self_attn.o_proj.weight",
        "indexer.linear_wq_b.weight": "self_attn.indexer.wq_b.weight",
        "indexer.linear_wk.weight": "self_attn.indexer.wk.weight",
        "indexer.k_norm.norm.weight": "self_attn.indexer.k_norm.weight",
        "indexer.k_norm.norm.bias": "self_attn.indexer.k_norm.bias",
        "indexer.linear_weights_proj.weight":
            "self_attn.indexer.weights_proj.weight",
        "indexer.index_kpool_compress_gate":
            "self_attn.indexer.index_kpool_compress_gate",
        "indexer.index_kpool_compress_ape":
            "self_attn.indexer.index_kpool_compress_ape",
    }
    for mc, vend in DSA_MAP.items():
        if IM + mc not in rank_params[0]:
            continue
        if vend.endswith("q_b_proj.weight") or vend.endswith("kv_b_proj.weight"):
            mode = "column"
        elif vend.endswith("o_proj.weight"):
            mode = "row"
        else:
            mode = "replicated"
        mtp_simple(IM + mc, vend, f"mtp.dsa.{vend}", mode)

    def fc1_uninterleave(v2f, f_loc, n_ranks):
        rpf = 2 * f_loc
        g = torch.cat([v2f[i * rpf: i * rpf + f_loc]
                       for i in range(n_ranks)], 0)
        u = torch.cat([v2f[i * rpf + f_loc: (i + 1) * rpf]
                       for i in range(n_ranks)], 0)
        return g, u

    se1 = MT + "mtp_model_layer.mlp.shared_experts.linear_fc1.weight"
    se2 = MT + "mtp_model_layer.mlp.shared_experts.linear_fc2.weight"
    if se1 in rank_params[0] and se2 in rank_params[0]:
        sgk = VI + "mlp.shared_experts.gate_proj.weight"
        suk = VI + "mlp.shared_experts.up_proj.weight"
        sdk = VI + "mlp.shared_experts.down_proj.weight"
        fc1_full = torch.cat([get(r, se1).float() for r in range(N_RANKS)], 0)
        sg, su = fc1_uninterleave(fc1_full, F_LOC, N_RANKS)
        put(sgk, sg, "mtp.shared.fc1.gate")
        put(suk, su, "mtp.shared.fc1.up")
        put(sdk, torch.cat([get(r, se2).float() for r in range(N_RANKS)], 1),
            "mtp.shared.fc2")
    else:
        # absent = lora-unadapted / frozen → keep the vendor tensor
        _skipped.append("mtp.shared_experts")

    n_exp = 288
    _exp_absent = 0
    for e in range(n_exp):
        pfx = f"{MT}mtp_model_layer.mlp.experts.local_experts.{e}."
        if pfx + "linear_fc1.weight" not in rank_params[0]:
            # absent = lora-unadapted (default expert exclusion) or frozen
            # → keep the vendor tensor
            _exp_absent += 1
            continue
        vpfx = f"{VI}mlp.experts.{e}."
        fc1_full = torch.cat([get(r, pfx + "linear_fc1.weight").float()
                              for r in range(N_RANKS)], 0)
        g, u = fc1_uninterleave(fc1_full, F_LOC, N_RANKS)
        put(vpfx + "gate_proj.weight", g, "mtp.expert.gate")
        put(vpfx + "up_proj.weight", u, "mtp.expert.up")
        put(vpfx + "down_proj.weight",
            torch.cat([get(r, pfx + "linear_fc2.weight").float()
                       for r in range(N_RANKS)], 1), "mtp.expert.down")
        if e % 64 == 0:
            print(f"[stitch] experts {e}...", flush=True)
    if _exp_absent:
        print(f"[stitch] experts kept-vendor (absent from CP): "
              f"{_exp_absent}/{n_exp}", flush=True)

    # embed (draft has its own embed_tokens: mtp.layers.0.shared_head.embed
    # variant names differ by vendor — probe)
    for cand_mcore, cand_rel in [
            (MT + "shared_head.embed_tokens.weight",
             "shared_head.embed_tokens.weight"),
            (MT + "embed_tokens.weight", "embed_tokens.weight")]:
        if cand_mcore in rank_params[0] and (VI + cand_rel) in key_home:
            put(VI + cand_rel, get(0, cand_mcore).float(), "mtp.embed")

    # ---- vllm-ascend strict loader: inject 7 never-trained norm biases ----
    # Newer vllm builds declare bias params on the GLM5-MTP drafter norms
    # and REFUSE to serve when the checkpoint lacks them ("Following
    # weights were not initialized"). NO GLM-5.3-Flash checkpoint carries
    # these keys (probe-verified against the original BF16 dir: layers.45
    # has exactly 2 bias keys — MoE e_score_correction_bias + indexer
    # k_norm.bias, both already present here). Zeros are the exact
    # bias-free math; each rides the shard already holding its sibling
    # .weight (co-located placement). GLM53_V10_STITCH_INJECT_BIAS=0
    # disables for legacy-vllm targets.
    extra = {}
    if os.environ.get("GLM53_V10_STITCH_INJECT_BIAS", "1") == "1":
        for rel in ("hnorm.weight", "enorm.weight",
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "self_attn.q_a_layernorm.weight",
                    "self_attn.kv_a_layernorm.weight",
                    "shared_head.norm.weight"):
            bkey = VI + rel[:-len(".weight")] + ".bias"
            if bkey not in key_home and (VI + rel) in key_home:
                sib = vendor_tensor(VI + rel)
                extra[bkey] = (key_home[VI + rel],
                               torch.zeros(tuple(sib.shape),
                                           dtype=sib.dtype))
                print(f"[stitch] inject-bias {bkey} "
                      f"zeros{tuple(sib.shape)} {sib.dtype}", flush=True)

    # ---- cross-check: every trainable CP key consumed or consciously kept
    consumed = set()
    for name in rank_params[0]:
        consumed.add(name)
    leftover = [n for n in rank_params[0] if not (
        n.startswith(MT) or n in _skipped)]
    print(f"[stitch] CP keys={len(rank_params[0])} modified={len(modified)} "
          f"skipped={len(set(_skipped))}", flush=True)
    _min_expected = 4 if lora_keys else 100
    if len(modified) + len(set(_skipped)) < _min_expected:
        # sanity: full-param MTP = ~891 tensors; mtp-lora = the ~6 merged
        # targets (+2 shared fc1 halves) — a tiny count under EITHER regime
        # means the mapping missed whole subtrees
        print(f"[stitch] WARNING: only {len(modified)} tensors stitched "
              f"(expected {'~6 merged lora targets' if lora_keys else '~891 minus frozen'})",
              flush=True)

    # ---- write: symlink farm over the source dir ----
    import shutil
    from safetensors.torch import save_file
    os.makedirs(args.out_dir, exist_ok=True)
    for entry in os.listdir(args.src):
        src_p = os.path.join(args.src, entry)
        dst = os.path.join(args.out_dir, entry)
        if os.path.isdir(src_p):
            shutil.copytree(src_p, dst, dirs_exist_ok=True)
        elif entry in mtp_shards:
            shutil.copy2(src_p, dst)             # real copy, patched below
        else:
            if not os.path.exists(dst):
                os.symlink(src_p, dst)
    from collections import defaultdict
    by_file = defaultdict(dict)
    for key, t in modified.items():
        by_file[key_home[key]][key] = t
    for bkey, (fname, zt) in extra.items():
        by_file[fname][bkey] = zt
    for fname, patches in sorted(by_file.items()):
        path = os.path.join(args.out_dir, fname)
        tensors = load_file(path)
        for key, t in patches.items():
            if key not in tensors:          # injected bias keys are new
                print(f"[stitch] +inject {key} into {fname}", flush=True)
            tensors[key] = t
        save_file(tensors, path, metadata={"format": "pt"})
        print(f"[stitch] patched {fname} ({len(patches)} tensors)", flush=True)

    # ---- verify: reload and compare every patched tensor + W8A8 untouched
    n_ok = 0
    for fname, patches in by_file.items():
        back = load_file(os.path.join(args.out_dir, fname))
        orig = load_file(os.path.join(args.src, fname))
        for key, t in patches.items():
            assert torch.equal(back[key], t), f"verify mismatch {key}"
            n_ok += 1
        for key in orig:
            if key in patches:
                continue
            a, b = orig[key], back[key]
            assert a.dtype == b.dtype and a.shape == b.shape \
                and torch.equal(a, b), f"W8A8 tensor touched: {key}"
    print(f"[stitch] VERIFY: {n_ok} MTP tensors bit-exact after roundtrip; "
          f"all non-MTP tensors untouched", flush=True)

    manifest = {
        "source": args.src, "cp_dir": args.cp_dir, "step": int(args.step),
        "mtp_tensors_patched": len(modified),
        "shards_rewritten": sorted(by_file),
        "frozen_kept": sorted(set(_skipped)),
        "delta_norms": {c: sum(1 for x in delta_audit if x[0] == c)
                        for c in {x[0] for x in delta_audit}},
        "mtp_lora": ({"merged_targets": sorted(_merged),
                      "adapter_delta_norms": {m: dn
                                              for m, dn in _m_audit}}
                     if lora_keys else None),
        "injected_bias_keys": sorted(extra),
    }
    with open(os.path.join(args.out_dir, "mtp_stitch_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("\n=== STITCH AUDIT ===")
    comp = {}
    for c, k, dn in delta_audit:
        comp.setdefault(c, []).append(dn)
    for c in sorted(comp):
        v = comp[c]
        print(f"  {c:24s} n={len(v):4d} delta_norm mean={sum(v)/len(v):.3e} "
              f"max={max(v):.3e}")
    print(f"[stitch] DONE -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
