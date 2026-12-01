#!/usr/bin/env python3
"""V10.4 dequant — GLM-5.3-Flash-w8a8-spec (ModelSlim W8A8) -> BF16 vendor
directory that satisfies the v10_fill contract (model.language_model.* keys,
standard HF layout with model.safetensors.index.json).

Verified on the real weights (2026-11-24, .95):
  W8A8_DYNAMIC tensors : I8 [out,in] + weight_scale F32 [out,1]
                         + weight_offset F32 [out,1]
  offset measured ALL-ZERO (symmetric per-channel) ->
     W_bf16 = (W_i8 - offset) * scale   (broadcast over dim 0; the offset
     term is kept in the formula for generality/robustness)
  FLOAT tensors        : byte-exact copy (BF16 / F32 as stored)
  *_scale / *_offset   : dropped (quant metadata, not weights)

Source of truth for the split = quant_model_description.json (key ->
"W8A8_DYNAMIC" | "FLOAT"); keys absent from the description are copied raw
and logged (fail-loud tally at the end).

Output layout (fill reads model.safetensors.index.json -> weight_map):
  <out>/model-000XX-of-000YY.safetensors   (~4-5 GiB each)
  <out>/model.safetensors.index.json
  config.json / tokenizer.json / tokenizer_config.json / chat_template.jinja
  generation_config.json / configuration.json + any other small files copied

Usage:
  python3 v10_dequant_vendor.py --src <w8a8-spec dir> --out <bf16 dir> \
      [--shard-gb 4.5] [--check] [--limit N]
  --check : tally + spot-check only, no writes.
"""
import argparse
import json
import os
import re
import struct
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

COPY_FILES = [
    "config.json", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "generation_config.json", "configuration.json",
    "processor_config.json", "image_processing_glm5_next.py",
]


def _norm_key(k):
    """w8a8-spec -> fresh-BF16 (fill contract) key normalization.
    Diffed 2026-11-24 against /mnt/cephfs/weight/GLM-5.3-Flash (the fresh
    HF BF16, 76108 keys) — the w8a8 tensor payload is IDENTICAL, only these
    names differ (406 renames + 2 skips over 38772 keys):
      1. KDA forget-gate nesting (136 keys / 34 layers):
         self_attn.forget_gate.X -> self_attn.X
      2. hyper-connections are nested modules in w8a8, flat in fresh (270
         keys / 45 layers): .attn_hc.X -> .hc_attn_X, .ffn_hc.X -> .hc_ffn_X
    DSA and MTP(45) layers have neither divergence (verified layer 3/44/45).
    TRAINING-side rename only — serving reads the ORIGINAL w8a8-spec dir
    (symlink farm), never this dequant output."""
    k = k.replace(".self_attn.forget_gate.", ".self_attn.")
    for mod, flat in (("attn_hc", "hc_attn"), ("ffn_hc", "hc_ffn")):
        k = re.sub(rf"\.{mod}\.([a-z]+)\b", rf".{flat}_\1", k)
    return k


def _skip_key(k):
    """MTP tensors the mcore fill contract does NOT consume (the training
    model reads the SHARED embedding + shared output head; the mcore MTP
    module has no own embed/head). Serving keeps the ORIGINAL w8a8 values
    via the stitch symlink farm, so dropping them here is loss-free."""
    return k in (
        "model.language_model.layers.45.embed_tokens.weight",
        "model.language_model.layers.45.shared_head.head.weight",
    )


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    base = 8 + n
    return hdr, base


def load_raw(path, hdr, base, key):
    """Return the raw bytes of one tensor (mmap slice -> contiguous copy)."""
    info = hdr[key]
    s, e = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + s)
        return f.read(e - s)


_DTYPE_NP = {"I8": np.int8, "F32": np.float32}


def _tally_total(weight_map, out_dir):
    """Sum serialized tensor bytes across the written shards (index
    metadata convention)."""
    total = 0
    for fn in sorted(set(weight_map.values())):
        hdr, _ = read_header(os.path.join(out_dir, fn))
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            total += info["data_offsets"][1] - info["data_offsets"][0]
    return total


def load_tensor(path, hdr, base, key):
    dt = hdr[key]["dtype"]
    shape = tuple(hdr[key]["shape"])
    raw = load_raw(path, hdr, base, key)
    if dt == "BF16":
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        return t.view(torch.bfloat16).reshape(shape)
    a = np.frombuffer(raw, dtype=_DTYPE_NP[dt])
    return torch.from_numpy(a.copy()).reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-gb", type=float, default=4.5)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="debug: only first N input shards")
    args = ap.parse_args()

    src = args.src
    desc = json.load(open(os.path.join(src, "quant_model_description.json")))
    quant_keys = {k for k, v in desc.items()
                  if isinstance(v, str) and v == "W8A8_DYNAMIC"}
    float_keys = {k for k, v in desc.items()
                  if isinstance(v, str) and v == "FLOAT"}

    shards = sorted(f for f in os.listdir(src)
                    if f.startswith("quant_model_weights-")
                    and f.endswith(".safetensors"))
    if args.limit:
        shards = shards[:args.limit]
    print(f"[dequant] src={src} shards={len(shards)} "
          f"desc: W8A8={len(quant_keys)} FLOAT={len(float_keys)}", flush=True)

    # ---- pass 1: scan headers, classify every key, spot-check the math ----
    # NOTE: a W8A8 tensor's _scale/_offset may live in a DIFFERENT shard than
    # the weight itself (proven by the .95 run: layers.28.experts.213.down_proj
    # has its scale outside the weight's shard) -> build the GLOBAL key->shard
    # map first, classify from it.
    key_home = {}          # key -> shard filename (any dtype)
    for fn in shards:
        hdr, base = read_header(os.path.join(src, fn))
        for k in hdr:
            if k == "__metadata__":
                continue
            if k in key_home:
                raise RuntimeError(f"key in two shards: {k} "
                                   f"({key_home[k]} and {fn})")
            key_home[k] = fn
    key_plan = {}          # key -> (action, dtype_out)
    n_desc_absent = []
    for k in key_home:
        if _skip_key(k):
            key_plan[k] = ("skip", None)
            continue
        if k.endswith("_scale") or k.endswith("_offset"):
            key_plan[k] = ("skip", None)
            continue
        if k in quant_keys:
            if (k + "_scale") not in key_home:
                raise RuntimeError(f"W8A8 key without scale: {k}")
            if (k + "_offset") not in key_home:
                raise RuntimeError(f"W8A8 key without offset: {k}")
            key_plan[k] = ("dequant", "BF16")
        elif k in float_keys or k not in desc:
            if k not in desc:
                n_desc_absent.append(k)
            key_plan[k] = ("copy", None)
    n_weights = sum(1 for v in key_plan.values() if v[0] != "skip")
    n_dq = sum(1 for v in key_plan.values() if v[0] == "dequant")
    mtp = [k for k in key_plan if ".layers.45." in k and key_plan[k][0] != "skip"]
    visual = [k for k in key_plan
              if ("vision" in k or "visual" in k) and key_plan[k][0] != "skip"]
    # collision guard: normalization must stay injective (a layer having
    # BOTH self_attn.f_b_proj.weight and self_attn.forget_gate.f_b_proj.weight
    # would merge two tensors into one output name)
    norm_seen = {}
    for k in key_plan:
        if key_plan[k][0] == "skip":
            continue
        nk = _norm_key(k)
        if nk in norm_seen:
            raise RuntimeError(f"key normalization collision: {k} and "
                               f"{norm_seen[nk]} both -> {nk}")
        norm_seen[nk] = k
    n_renamed = sum(1 for k in key_plan
                    if key_plan[k][0] != "skip" and _norm_key(k) != k)
    n_skipped = sum(1 for v in key_plan.values() if v[0] == "skip")
    if n_renamed:
        print(f"[dequant] rename: {n_renamed} keys normalized to the "
              f"fresh-BF16 fill contract (forget_gate un-nest + hc flat)",
              flush=True)
    n_skip_norm = sum(1 for k in key_plan
                      if _skip_key(k))
    if n_skip_norm:
        print(f"[dequant] skip: {n_skip_norm} MTP embed/head tensors "
              f"(shared in the training model; serving reads the original)",
              flush=True)
    print(f"[dequant] plan: {n_weights} weight tensors "
          f"({n_dq} dequant, {n_weights - n_dq} copy), "
          f"{len(mtp)} MTP(layers.45) tensors, {len(visual)} visual keys, "
          f"{len(n_desc_absent)} keys absent from description (copied raw)",
          flush=True)
    if n_desc_absent:
        print(f"[dequant] absent-from-desc sample: {n_desc_absent[:8]}",
              flush=True)

    # spot-check: offset==0 & dequant stats on the first W8A8 tensor found
    _hdr_cache = {}

    def _load(key):
        fn = key_home[key]
        if fn not in _hdr_cache:
            _hdr_cache[fn] = read_header(os.path.join(src, fn))
        hdr, base = _hdr_cache[fn]
        return load_tensor(os.path.join(src, fn), hdr, base, key)

    for k in sorted(key_plan):
        if key_plan[k][0] == "dequant":
            off = _load(k + "_offset")
            sc = _load(k + "_scale")
            w = _load(k)
            d = (w.float() - off.float()) * sc.float()
            print(f"[dequant] spot {k}: offset_allzero={bool((off == 0).all())} "
                  f"scale[{float(sc.min()):.2e},{float(sc.max()):.2e}] "
                  f"dequant std={float(d.std()):.5f} "
                  f"absmax={float(d.abs().max()):.4f}", flush=True)
            break

    if args.check:
        print("[dequant] --check: no writes. OK.")
        return

    # ---- pass 2: write BF16 shards ----
    os.makedirs(args.out, exist_ok=True)
    for f in COPY_FILES:
        p = os.path.join(src, f)
        if os.path.exists(p):
            with open(p, "rb") as rh, open(os.path.join(args.out, f), "wb") as wh:
                wh.write(rh.read())

    shard_bytes = int(args.shard_gb * (1024 ** 3))
    cur = {}
    cur_bytes = 0
    out_idx = 1
    weight_map = {}
    t0 = time.time()
    n_done = 0

    def flush_shard():
        nonlocal cur, cur_bytes, out_idx
        if not cur:
            return
        fname = f"model-{out_idx:05d}.safetensors"
        save_file(cur, os.path.join(args.out, fname))
        for k in cur:
            weight_map[k] = fname
        out_idx += 1
        cur = {}
        cur_bytes = 0

    # iterate in a STABLE order (input shard order, header order inside);
    # scale/offset are loaded via key_home (cross-shard, see pass-1 note)
    for fn in shards:
        hdr, base = read_header(os.path.join(src, fn))
        path = os.path.join(src, fn)
        for k in hdr:
            if k == "__metadata__":
                continue
            action, dt_out = key_plan[k]
            if action == "skip":
                continue
            if action == "copy":
                t = load_tensor(path, hdr, base, k)
            else:
                w = load_tensor(path, hdr, base, k)
                sc = _load(k + "_scale")
                of = _load(k + "_offset")
                sc = sc.reshape(-1, 1) if sc.dim() == 1 else sc
                of = of.reshape(-1, 1) if of.dim() == 1 else of
                t = ((w.float() - of.float()) * sc.float()).to(torch.bfloat16)
            sz = t.numel() * t.element_size()
            if cur_bytes + sz > shard_bytes and cur:
                flush_shard()
            cur[_norm_key(k)] = t.contiguous()
            cur_bytes += sz
            n_done += 1
            if n_done % 2000 == 0:
                el = time.time() - t0
                print(f"[dequant] {n_done}/{n_weights} tensors "
                      f"({el:.0f}s, {n_done / max(el, 1):.1f}/s)", flush=True)
    flush_shard()

    index = {"metadata": {"total_size": _tally_total(weight_map, args.out)},
             "weight_map": weight_map}
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)
    print(f"[dequant] DONE: {n_weights} tensors -> {out_idx - 1} shards "
          f"in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
