#!/usr/bin/env python3
"""V10.4 arrow data — chenhao's 200k seq128k dataset (HF arrow IPC stream:
input_ids int32 / loss_mask bool / seq_len int64) -> windowed training store
for the v10 trainer (GLM53_V10_ARROW_DATA=<prep_dir>).

Windows: RESPONSE-ALIGNED per masked segment. Dataset fact (probed
2026-11-24, 200/200 rows): each row = ~62k context + ONE response tail
(mean ~625 tokens, max ~5k) where loss_mask=True — so a naive head-aligned
W-window carries ~0 trainable positions and the masked CE degenerates to
0/0. Per masked segment (st, en): windows END-ALIGNED at `en` stepping
back by W until `st` is covered — every emitted window contains trainable
positions plus preceding in-row context. The chain loss drops the last k
positions of each window (no cross-window lookahead). Partial windows are
padded (id 0 / mask off); McoreBatcher pads to W with mask OFF.

prep() output layout (deterministic, sequential):
  <out>/ids.memmap    int32 [Nwin, W]
  <out>/mask.memmap   bool  [Nwin, W]
  <out>/manifest.json  {n_windows, window, n_tokens, mask_density,
                        sources: [shard files, rows, token stats]}

ArrowWindowDataset: memmap-backed, __getitem__ -> {"input_ids": int64[W],
"loss_mask": bool[W]}; plugs straight into McoreBatcher (which carries the
mask through when present).

Usage:
  python3 v10_data_arrow.py prep --src <dataset_dir> --out <prep_dir> \
      [--window 4096] [--max-windows 300000] [--max-rows 0]
  python3 v10_data_arrow.py info --src <prep_dir>
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch


def _as_list_array(col):
    import pyarrow as pa
    if isinstance(col, pa.ChunkedArray):
        return pa.concat_arrays(col.chunks)
    return col


def _iter_rows(src_dir, max_rows=0):
    """Yield (input_ids ndarray int32, loss_mask ndarray bool) per arrow row,
    reading shards sequentially (cephfs-friendly). HF datasets cache shards
    are Arrow IPC STREAM format (open_file fails with 'Not an Arrow file' —
    probed on the real 86-shard dataset); raw file-format shards also work.

    Row extraction = offsets/flatten (NOT .as_py(): materializing 128k-token
    python lists per row stalled the prep — offsets slicing is O(1)/row)."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    files = sorted(glob.glob(os.path.join(src_dir, "*.arrow")))
    if not files:
        raise RuntimeError(f"no .arrow shards under {src_dir}")
    n = 0
    for fi, f in enumerate(files):
        try:
            rdr = ipc.open_file(pa.memory_map(f))
            batches = (rdr.get_batch(b) for b in range(rdr.num_record_batches))
        except pa.ArrowInvalid:
            rdr = ipc.open_stream(pa.memory_map(f))
            batches = iter(rdr)
        for tbl in batches:
            ids_c = _as_list_array(tbl["input_ids"])
            mask_c = _as_list_array(tbl["loss_mask"])
            if ids_c.null_count or mask_c.null_count:
                raise RuntimeError(
                    f"nulls in {f} (ids={ids_c.null_count}, "
                    f"mask={mask_c.null_count})")
            ids_np = np.asarray(ids_c.flatten())
            mask_np = np.asarray(mask_c.flatten())
            offs = np.asarray(ids_c.offsets)
            moffs = np.asarray(mask_c.offsets)
            for r in range(tbl.num_rows):
                ids = ids_np[offs[r]:offs[r + 1]]
                mask = mask_np[moffs[r]:moffs[r + 1]]
                if len(ids) != len(mask):
                    raise RuntimeError(
                        f"row {r} of shard {fi}: ids/mask length "
                        f"mismatch {len(ids)} vs {len(mask)}")
                yield ids, mask
                n += 1
                if max_rows and n >= max_rows:
                    return


def _mask_segments(mask):
    """Masked (trainable) segments [(start, end)] of a row. Probed on the
    real dataset (200 rows): EVERY row is one long context + ONE response
    tail at the row end (n_trans=1, 200/200) — but the general form handles
    multi-segment rows too."""
    d = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(d == 1)) + ([0] if bool(mask[0]) else [])
    ends = list(np.flatnonzero(d == -1)) + ([len(mask)] if bool(mask[-1]) else [])
    return list(zip(starts, ends))


def prep(args):
    W = args.window
    os.makedirs(args.out, exist_ok=True)
    ids_path = os.path.join(args.out, "ids.memmap")
    mask_path = os.path.join(args.out, "mask.memmap")
    if os.path.exists(ids_path) and not args.overwrite:
        raise RuntimeError(f"{ids_path} exists (use --overwrite)")
    n_tokens = 0
    n_masked = 0
    n_rows = 0
    n_rows_with_seg = 0
    n_segments = 0
    win_id = 0
    t0 = time.time()
    ids_out = None
    mask_out = None
    win_len = {}          # window length histogram source (partial windows)

    def _ensure(win_id):
        nonlocal ids_out, mask_out
        if ids_out is None:
            ids_out = np.memmap(ids_path, dtype=np.int32,
                                mode="w+", shape=(args.max_windows, W))
            mask_out = np.memmap(mask_path, dtype=bool,
                                 mode="w+", shape=(args.max_windows, W))

    def _emit(ids, mask):
        nonlocal win_id
        if win_id >= args.max_windows:
            return False
        L = len(ids)
        if L < args.min_window or int(mask.sum()) < args.min_masked:
            return True
        _ensure(win_id)
        ids_out[win_id, :L] = ids
        ids_out[win_id, L:] = 0
        mask_out[win_id, :L] = mask
        mask_out[win_id, L:] = False
        win_len[L] = win_len.get(L, 0) + 1
        win_id += 1
        return True

    # RESPONSE-ALIGNED windows (the dataset fact that drives the design:
    # loss_mask marks a SHORT response tail (mean ~625 tok, max ~5k) after a
    # ~62k context; naive head-aligned W-windows would carry ~0 masked
    # targets and the masked CE would be 0/0). Per masked segment: windows
    # END-ALIGNED at the segment end, stepping back by W until the segment
    # start is covered. Partial windows are padded (id 0 / mask off) —
    # McoreBatcher pads to W with mask OFF for the batch.
    for ids, mask in _iter_rows(args.src, args.max_rows):
        n_rows += 1
        n_tokens += len(ids)
        n_masked += int(mask.sum())
        segs = _mask_segments(mask)
        if segs:
            n_rows_with_seg += 1
        n_segments += len(segs)
        for st, en in segs:
            e = en
            while True:
                s0 = max(0, e - W)
                if e - s0 < args.min_window:
                    break
                if not _emit(ids[s0:e], mask[s0:e]):
                    break
                if s0 <= st:
                    break
                e = s0
        if win_id >= args.max_windows:
            break
        if n_rows % 500 == 0:
            el = time.time() - t0
            print(f"[arrow-prep] rows={n_rows} tokens={n_tokens/1e6:.1f}M "
                  f"windows={win_id} ({el:.0f}s)", flush=True)
    if ids_out is not None:
        ids_out.flush()
        mask_out.flush()
    # truncate the memmaps to the real window count (rewrite as exact files)
    if win_id and win_id < args.max_windows:
        del ids_out, mask_out
        ids_full = np.memmap(ids_path, dtype=np.int32, mode="r",
                             shape=(args.max_windows, W))
        m_full = np.memmap(mask_path, dtype=bool, mode="r",
                           shape=(args.max_windows, W))
        np.save(ids_path + ".npy", np.array(ids_full[:win_id]))
        np.save(mask_path + ".npy", np.array(m_full[:win_id]))
        os.remove(ids_path)
        os.remove(mask_path)
        os.rename(ids_path + ".npy", ids_path)
        os.rename(mask_path + ".npy", mask_path)
    manifest = {
        "n_windows": win_id, "window": W, "n_rows_read": n_rows,
        "n_rows_with_segment": n_rows_with_seg,
        "n_segments": n_segments,
        "n_tokens_read": n_tokens,
        "n_masked_tokens": n_masked,
        "mask_density": (n_masked / n_tokens) if n_tokens else 0.0,
        "min_window": args.min_window, "min_masked": args.min_masked,
        "window_len_histogram": dict(sorted(win_len.items())),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[arrow-prep] DONE: {manifest}", flush=True)


def info(args):
    m = json.load(open(os.path.join(args.src, "manifest.json")))
    print(json.dumps(m, indent=1))
    # the prep rewrites the memmaps as .npy files (128B header) — raw
    # np.memmap reads are shifted by 32 int32/128 bool columns; np.load
    # handles the header. Same fix as ArrowWindowDataset.
    ids = np.load(os.path.join(args.src, "ids.memmap"), mmap_mode="r",
                  allow_pickle=False)
    mask = np.load(os.path.join(args.src, "mask.memmap"), mmap_mode="r",
                   allow_pickle=False)
    for r in range(min(4, len(ids))):
        arr = np.asarray(mask[r])
        trans = np.flatnonzero(np.diff(arr.astype(np.int8)))
        print(f"row{r}: len={len(arr)} masked={arr.sum()} "
              f"density={arr.mean():.3f} n_trans={len(trans)} "
              f"trans[:8]={trans[:8].tolist()}")
        print(f"  mask head: {arr[:24].astype(int).tolist()}")
        print(f"  mask tail: {arr[-24:].astype(int).tolist()}")
        print(f"  ids head: {np.asarray(ids[r][:12]).tolist()}")


class ArrowWindowDataset(torch.utils.data.Dataset):
    """memmap-backed window dataset; __getitem__ -> {"input_ids": int64[W],
    "loss_mask": bool[W]} (McoreBatcher consumes input_ids; the mask rides
    along when present)."""

    def __init__(self, prep_dir):
        self.dir = prep_dir
        m = json.load(open(os.path.join(prep_dir, "manifest.json")))
        self.n = m["n_windows"]
        self.W = m["window"]
        # prep truncates the prealloc memmaps via np.save -> the files on
        # disk are .npy (128B header). np.memmap would read raw bytes and
        # shift every window by 32 int32/128 bool columns (probed: win0
        # masked 623 vs 625, first_true=0, phantom transitions). np.load
        # handles the header; mmap_mode="r" keeps zero-copy reads.
        self.ids = np.load(os.path.join(prep_dir, "ids.memmap"),
                           mmap_mode="r", allow_pickle=False)
        self.mask = np.load(os.path.join(prep_dir, "mask.memmap"),
                            mmap_mode="r", allow_pickle=False)
        assert self.ids.shape == (self.n, self.W), \
            f"ids {self.ids.shape} vs manifest ({self.n}, {self.W})"

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"input_ids": torch.from_numpy(
                    np.asarray(self.ids[i], dtype=np.int64)),
                "loss_mask": torch.from_numpy(
                    np.asarray(self.mask[i])).clone()}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prep")
    p1.add_argument("--src", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--window", type=int, default=4096)
    p1.add_argument("--min-window", type=int, default=64)
    p1.add_argument("--min-masked", type=int, default=16,
                    help="drop windows with fewer trainable (masked) "
                         "positions than this")
    p1.add_argument("--max-windows", type=int, default=300000)
    p1.add_argument("--max-rows", type=int, default=0)
    p1.add_argument("--overwrite", action="store_true")
    p1.set_defaults(func=prep)
    p2 = sub.add_parser("info")
    p2.add_argument("--src", required=True)
    p2.set_defaults(func=info)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
