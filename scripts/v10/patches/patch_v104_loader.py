#!/usr/bin/env python3
"""V10.4 loader patch (95 side): _chain_ce_loss reads precomputed teacher dec
from the 96 dump queue. Two files:
  v10_data.py    — McoreBatcher exposes batch["row_ids"]
  v10_trainer.py — _load_h_dump helper + conditional teacher forward
Edit-time safe for the RUNNING run-21 (python imports are already cached);
run-22 picks the changes up on launch. Backups: *.orig_v104loader.
Run INSIDE the 95 container: python3 /data/v104/patch_v104_loader.py
"""
import py_compile
import shutil

DATA = "/data/v104/glm-mtp-lora/scripts/v10/v10_data.py"
TRN = "/data/v104/glm-mtp-lora/scripts/v10/v10_trainer.py"

# ---- site 1: v10_data.py — row_ids in the batch dict
a1 = (
    "        if mask_list:\n"
    "            lm = torch.zeros(B, S, dtype=torch.bool)\n"
    "            for b, m in enumerate(mask_list):\n"
    "                lm[b, :m.shape[0]] = m\n"
    "            out[\"loss_mask\"] = lm.to(self.device)\n"
    "        return out\n"
)
r1 = (
    "        if mask_list:\n"
    "            lm = torch.zeros(B, S, dtype=torch.bool)\n"
    "            for b, m in enumerate(mask_list):\n"
    "                lm[b, :m.shape[0]] = m\n"
    "            out[\"loss_mask\"] = lm.to(self.device)\n"
    "        # V10.4 h-dump: expose dataset row ids of this batch so the\n"
    "        # trainer can load matching h_row_{id:06d}.safetensors files.\n"
    "        out[\"row_ids\"] = list(idxs)\n"
    "        return out\n"
)

# ---- site 2: v10_trainer.py — the helper (inserted before _chain_ce_loss)
a2 = "def _chain_ce_loss(model, batch, cfg):\n"
r2 = (
    "def _load_h_dump(queue, ids_b, row_id):\n"
    "    \"\"\"V10.4: precomputed teacher dec from the 96 vllm dump queue.\n"
    "\n"
    "    File contract (the dump client renames atomically after the vllm\n"
    "    connector writer closes — existence == complete):\n"
    "      {queue}/h_row_{row_id:06d}.safetensors\n"
    "        hidden_states [S, H]  post final-norm (model dtype)\n"
    "        token_ids [S]         must equal the batch ids bitwise\n"
    "    Returns [S, B=1, H] on ids_b.device, or None so the caller falls\n"
    "    back to the inline teacher (training never blocks on the queue).\n"
    "    \"\"\"\n"
    "    if not queue or row_id is None or ids_b.shape[0] != 1:\n"
    "        return None\n"
    "    path = os.path.join(queue, f\"h_row_{int(row_id):06d}.safetensors\")\n"
    "    if not os.path.exists(path):\n"
    "        return None\n"
    "    try:\n"
    "        from safetensors.torch import load_file as _st_load\n"
    "        sd = _st_load(path)\n"
    "        tok, h = sd.get(\"token_ids\"), sd.get(\"hidden_states\")\n"
    "        if tok is None or h is None:\n"
    "            return None\n"
    "        S = ids_b.shape[1]\n"
    "        # real-file shape: connector writes (S, 1, H) (KV slot's\n"
    "        # singleton head dim) — squeeze before the contract check;\n"
    "        # (S, H) test-convention files still pass (2026-11-26 fix:\n"
    "        # 10/10 real files were silently rejected -> inline fallback)\n"
    "        if h.dim() == 3 and h.shape[1] == 1:\n"
    "            h = h[:, 0, :]\n"
    "        if int(tok.numel()) != S or tuple(h.shape) != (S, h.shape[-1]):\n"
    "            return None\n"
    "        if not torch.equal(tok.to(ids_b.device).long(), ids_b[0]):\n"
    "            return None\n"
    "        h = h.to(device=ids_b.device)\n"
    "        return h.view(S, 1, h.shape[-1])\n"
    "    except Exception:\n"
    "        return None\n"
    "\n"
    "\n"
    "def _chain_ce_loss(model, batch, cfg):\n"
)

# ---- site 3: v10_trainer.py — conditional teacher forward
a3 = (
    "    with torch.no_grad():\n"
    "        emb = model.embedding(input_ids=ids_b, position_ids=pos_b)\n"
    "        emb = emb[0] if isinstance(emb, tuple) else emb\n"
    "        dec = model.decoder(hidden_states=emb, attention_mask=None)\n"
    "        dec = dec[0] if isinstance(dec, tuple) else dec          # [S, B, H]\n"
)
r3 = (
    "    # ---- V10.4 h-dump fast path: precomputed teacher dec from the\n"
    "    # 96 vllm dump queue (GLM53_V10_H_QUEUE). Bitwise token check;\n"
    "    # ANY miss falls back to the inline teacher below — the run never\n"
    "    # blocks on the queue (safety line 2).\n"
    "    _hq = os.environ.get(\"GLM53_V10_H_QUEUE\", \"\")\n"
    "    _rid = batch.get(\"row_ids\") if isinstance(batch, dict) else None\n"
    "    dec = None\n"
    "    if _hq:\n"
    "        dec = _load_h_dump(_hq, ids_b, _rid[0] if _rid else None)\n"
    "    if dec is not None:\n"
    "        model._hqueue_hits = getattr(model, \"_hqueue_hits\", 0) + 1\n"
    "        if not int(os.environ.get(\"RANK\", \"0\")):\n"
    "            print(f\"[hqueue] HIT win {_rid[0] if _rid else '?'} \"\n"
    "                  f\"(total {model._hqueue_hits})\", flush=True)\n"
    "    else:\n"
    "        if _hq and not int(os.environ.get(\"RANK\", \"0\")):\n"
    "            print(f\"[hqueue] MISS win {_rid[0] if _rid else '?'} \"\n"
    "                  f\"-> inline teacher\", flush=True)\n"
    "        with torch.no_grad():\n"
    "            emb = model.embedding(input_ids=ids_b, position_ids=pos_b)\n"
    "            emb = emb[0] if isinstance(emb, tuple) else emb\n"
    "            dec = model.decoder(hidden_states=emb, attention_mask=None)\n"
    "            dec = dec[0] if isinstance(dec, tuple) else dec          # [S, B, H]\n"
)


def patch(path, pairs):
    src = open(path, encoding="utf-8").read()
    for i, (anchor, repl) in enumerate(pairs):
        # idempotence FIRST: a site already carrying the repl text is done
        # (its anchor was consumed by the previous run — counting it again
        # would ANCHOR-FAIL 0x on re-application after a trainer re-sync)
        if repl in src:
            print(f"already patched: {path} site {i}")
            continue
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"ANCHOR-FAIL {path} site {i}: {n}x")
        src = src.replace(anchor, repl, 1)
    bak = path + ".orig_v104loader"
    if not shutil.os.path.exists(bak):
        shutil.copy2(path, bak)
    open(path, "w", encoding="utf-8").write(src)
    py_compile.compile(path, doraise=True)
    print(f"PATCHED-OK {path}")


patch(DATA, [(a1, r1)])
patch(TRN, [(a2, r2), (a3, r3)])
print("LOADER-PATCH-DONE")
