#!/usr/bin/env python3
"""One-off (2026-11-26): add rank-0 hqueue HIT/MISS prints to an
ALREADY-PATCHED trainer (the idempotence check in patch_v104_loader.py
skips re-application, so this migrates the existing r3 block in place).

Why: _hqueue_hits only counted in memory — the 96 Arm-1 run had NO
observable evidence that the h-dump fast path fires (and a MISS would be
silent — exactly the bug class fixed earlier today: 10/10 real files
silently rejected). Now every step logs
  [hqueue] HIT win <id> (total N)     — fast path consumed the dump
  [hqueue] MISS win <id> -> inline teacher  — fallback, visible immediately
(rank 0 only; torchrun sets RANK in each worker env.)

Run INSIDE the container: python3 /data/v104/fix_hqueue_log.py
"""
import py_compile
import shutil

TRN = "/data/v104/glm-mtp-lora/scripts/v10/v10_trainer.py"

A = (
    "    if dec is not None:\n"
    "        model._hqueue_hits = getattr(model, \"_hqueue_hits\", 0) + 1\n"
    "    else:\n"
)
R = (
    "    if dec is not None:\n"
    "        model._hqueue_hits = getattr(model, \"_hqueue_hits\", 0) + 1\n"
    "        if not int(os.environ.get(\"RANK\", \"0\")):\n"
    "            print(f\"[hqueue] HIT win {_rid[0] if _rid else '?'} \"\n"
    "                  f\"(total {model._hqueue_hits})\", flush=True)\n"
    "    else:\n"
    "        if _hq and not int(os.environ.get(\"RANK\", \"0\")):\n"
    "            print(f\"[hqueue] MISS win {_rid[0] if _rid else '?'} \"\n"
    "                  f\"-> inline teacher\", flush=True)\n"
)

src = open(TRN, encoding="utf-8").read()
if R in src:
    print("already fixed")
elif src.count(A) == 1:
    bak = TRN + ".orig_hqlog"
    if not shutil.os.path.exists(bak):
        shutil.copy2(TRN, bak)
    open(TRN, "w", encoding="utf-8").write(src.replace(A, R, 1))
    py_compile.compile(TRN, doraise=True)
    print("HQUEUE-LOG-OK")
else:
    raise SystemExit(f"ANCHOR-FAIL: {src.count(A)}x")
