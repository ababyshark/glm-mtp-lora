#!/usr/bin/env python3
"""V10.4 dump client (runs INSIDE 96's glm-5.3-train container).

Feeds ArrowWindowDataset windows to the local vllm dump serve (port 8460,
ExampleHiddenStatesConnector file backend) in McoreBatcher's EXACT order
(torch.Generator().manual_seed(42 + epoch).randperm(n)), renaming each
{req_id}.safetensors to h_row_{win:06d}.safetensors (+ its .lock) so the
95-side loader can address windows by index.

Window true length: the response tail (loss_mask=True) ENDS the window
(prep() END-aligns windows at the segment end = row end), so
true_L = last mask-True index + 1. Windows with L==0 (no trainable target)
are skipped — the 95 loader falls back to inline teacher for them.
The prompt itself is the FULL window (loader contract: bitwise-full
token_ids equality with the training batch).

Resume: existing h_row_*.safetensors are skipped.

Usage:
  python3 v104_dump_client.py --n 60            # steps 0..59 of epoch 0
  python3 v104_dump_client.py --n 40 --start-step 60
Logs: /data/v104/dump_client.log (one line per window: step/win/len/secs)
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np
import torch

QUEUE = "/mnt/cephfs/v104_hqueue"
DATA = "/data/v104/data_full128k"
LOG = "/data/v104/dump_client.log"


def true_window_end(mask_row: np.ndarray) -> int:
    """Window ends at the response tail's last True position (+1)."""
    idx = np.flatnonzero(mask_row)
    if len(idx) == 0:
        return 0
    return int(idx[-1]) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60,
                    help="windows to dump this run (batcher-order steps)")
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--url", default="http://127.0.0.1:8460")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    m = json.load(open(os.path.join(DATA, "manifest.json")))
    n, W = m["n_windows"], m["window"]
    ids = np.load(os.path.join(DATA, "ids.memmap"), mmap_mode="r",
                  allow_pickle=False)
    mask = np.load(os.path.join(DATA, "mask.memmap"), mmap_mode="r",
                   allow_pickle=False)

    # McoreBatcher._reshuffle replication (v10_data.py:76-80)
    g = torch.Generator().manual_seed(42 + args.epoch)
    order = torch.randperm(n, generator=g).tolist()

    os.makedirs(QUEUE, exist_ok=True)
    log = open(LOG, "a", buffering=1)
    url = args.url.rstrip("/") + "/v1/completions"
    done = fail = 0
    for step in range(args.start_step, args.start_step + args.n):
        if step >= n:
            break
        win = order[step]
        dest = os.path.join(QUEUE, f"h_row_{win:06d}.safetensors")
        if os.path.exists(dest):
            print(f"[{step}] win {win} EXISTS skip", file=log)
            done += 1
            continue
        mk = np.asarray(mask[win])
        L = true_window_end(mk)
        if L == 0:
            print(f"[{step}] win {win} NO-MASKED skip", file=log)
            continue
        # FULL window (not [:L]): the 95-side loader checks
        # token_ids bitwise against the batcher's FULL row — a trimmed
        # dump would always fail the length check and fall back inline.
        # Windows are END-aligned, so the trim saved ~nothing anyway.
        ids_win = [int(x) for x in np.asarray(ids[win])]
        # vllm 0.30 completions API: token-id list goes in "prompt"
        # directly ("prompt_token_ids" is rejected with 400 on this build).
        body = json.dumps({"model": "glm", "prompt": ids_win,
                           "max_tokens": 1, "temperature": 0,
                           "ignore_eos": True}).encode()
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type":
                                              "application/json"})
        before = set(os.listdir(QUEUE))
        t0 = time.time()
        try:
            resp = urllib.request.urlopen(req, timeout=args.timeout)
            resp.read()
        except Exception as e:
            print(f"[{step}] win {win} len {L} REQUEST-FAIL {type(e).__name__}"
                  f" {e}", file=log)
            fail += 1
            time.sleep(10)
            continue
        new = [f for f in os.listdir(QUEUE) if f not in before]
        cand = [f for f in new if f.endswith(".safetensors")]
        # The connector flushes the dump when the request's KV blocks are
        # freed, which can lag the HTTP response (gather + D2H + write).
        # Poll up to 10 min: the lock appearing first is normal.
        waited = 0.0
        while not cand and waited < 600:
            time.sleep(5)
            waited += 5
            new = [f for f in os.listdir(QUEUE) if f not in before]
            cand = [f for f in new if f.endswith(".safetensors")]
        if not cand:
            print(f"[{step}] win {win} len {L} NO-FILE (resp ok) "
                  f"new={new[:4]}", file=log)
            fail += 1
            continue
        src = os.path.join(QUEUE, cand[0])
        os.rename(src, dest)
        lock = src + ".lock"
        if os.path.exists(lock):
            os.rename(lock, dest + ".lock")
        el = time.time() - t0
        done += 1
        print(f"[{step}] win {win} len {L} DONE {el:.0f}s "
              f"({done}/{fail} ok/fail)", file=log)
    print(f"[client] finished: done={done} fail={fail}", file=log)


if __name__ == "__main__":
    sys.exit(main())
