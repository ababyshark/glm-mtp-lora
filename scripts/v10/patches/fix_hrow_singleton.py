#!/usr/bin/env python3
"""One-off fix (2026-11-26): _load_h_dump rejected every REAL dump file.

Evidence: check_hrow_real.py on 10 real h_row_* files — content correct
(token_ids bitwise-equal to the ids memmap) but LOADER-REJECT x10: the
connector writes hidden_states as (S, 1, H) (the KV slot's "1 head" dim),
while the loader contract-checks (S, H) — so every window silently fell
back to the inline teacher. This squeezes the singleton dim before the
shape check (accepts BOTH (S, 1, H) real files and (S, H) test files).

Run INSIDE the 95 container: python3 /data/v104/fix_hrow_singleton.py
(the same lines are folded into patches/patch_v104_loader.py for future
fresh applications).
"""
import py_compile
import shutil

TRN = "/data/v104/glm-mtp-lora/scripts/v10/v10_trainer.py"

A = (
    "        S = ids_b.shape[1]\n"
    "        if int(tok.numel()) != S or tuple(h.shape) != (S, h.shape[-1]):\n"
    "            return None\n"
)
R = (
    "        S = ids_b.shape[1]\n"
    "        # V10.4 h-dump real-file shape: the connector writes (S, 1, H)\n"
    "        # (the KV slot's singleton head dim); squeeze it before the\n"
    "        # contract check so REAL files pass — 2026-11-26: 10/10 real\n"
    "        # files were silently rejected -> 100% inline fallback. The\n"
    "        # (S, H) test-convention form is still accepted.\n"
    "        if h.dim() == 3 and h.shape[1] == 1:\n"
    "            h = h[:, 0, :]\n"
    "        if int(tok.numel()) != S or tuple(h.shape) != (S, h.shape[-1]):\n"
    "            return None\n"
)

src = open(TRN, encoding="utf-8").read()
if R in src:
    print("already fixed")
elif src.count(A) == 1:
    bak = TRN + ".orig_hrowfix"
    if not shutil.os.path.exists(bak):
        shutil.copy2(TRN, bak)
    open(TRN, "w", encoding="utf-8").write(src.replace(A, R, 1))
    py_compile.compile(TRN, doraise=True)
    print("HROW-FIX-OK")
else:
    raise SystemExit(f"ANCHOR-FAIL: {src.count(A)}x")
