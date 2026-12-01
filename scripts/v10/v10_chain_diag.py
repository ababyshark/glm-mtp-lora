#!/usr/bin/env python
"""V10 chain-information localization diag (E1/E2/E3) — V10_TRAIN §10.5.6.

USER QUESTION (2026-11-30): "为何信息会掉链？有办法确定性定位吗？" — the
MTP chain's per-position acceptance cliffs at pos2->pos3 (19-step mean
alpha = 0.50/0.36/0.19/0.12/0.095, worst per-hop retention 0.53 at hop 3).
This script answers WHERE the loss lives via deterministic single-variable
swaps of the h_prev pathway. Teacher states come from the hqueue — the
dump IS the teacher dec, so NO decoder forward is needed.

Variants (identical windows / weights / rows; ONLY h_prev differs):
  V0 baseline : h_prev chains d_1 -> d_2 -> ... (the training geometry;
                reproduces the cliff)
  V1 oracle   : hop-k h_prev := teacher h rolled by k-1 — every row gets
                the teacher state aligned to its own conditioning
                  E1 verdict: cliff vanishes -> STATE-pathway loss (chain
                  representation drift, module innocent); cliff persists
                  -> single-layer capacity bound
  V2 anchor   : hop-k h_prev := teacher h UNSHIFTED (anchor re-grounding;
                deployable EAGLE-3-style — the anchor state is available
                at serving time on every hop)
                  E2 verdict: cliff flattens -> deployable fix (V11 lead)
  E3 (V0)     : cos/L2 drift of d_k vs rolled teacher h per hop — the
                geometric localization of the worst hop

k=1 is shared by construction (roll by 0 == identity == anchor): all three
variants' k=1 measurements must be IDENTICAL — built-in determinism check.

Measurements per (variant, k) on the masked (trainable) rows:
  a_greedy : P(draft top1 == teacher top1)   (bench-style acceptance)
  a_min    : mean sum_v min(p, q), fp32      (tv-style acceptance)
  cacc     : P(draft top1 == gold ids[t+k])  (training-log continuity)

Weights: VENDOR pristine (the structural question; --cp LoRA restore is a
documented follow-up, needs the trainer's CP loader).

Run (inside glm53-train-v104, at a training pause; arrow dir from the
launch script env):
  cd /data/v104/glm-mtp-lora/scripts/v10 && \
  torchrun --nproc_per_node=16 v10_chain_diag.py \
      --queue /mnt/cephfs/v104_hqueue --arrow $GLM53_V10_ARROW_DATA \
      --wins 73962,11115,56669 \
      --out /data/v104/glm-mtp-lora/logs/v10_chain_diag.json
"""
import argparse
import json
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from launch_ce_gate import npu_shim  # noqa: E402
from v10_diag import gather_full_logits  # noqa: E402


def report(rank, lines):
    if rank == 0:
        for ln in lines:
            print(ln, flush=True)


def load_window(train_ds, queue, win, device):
    """Return (ids_b [1,S] long, mask [S] bool, h [S,1,H]) for hqueue window
    `win`. Locates the dataset row by the BITWISE token contract (primary:
    row index == win; fallback: seeded randperm scan) — fails loud."""
    path = os.path.join(queue, f"h_row_{int(win):06d}.safetensors")
    if not os.path.exists(path):
        raise SystemExit(f"[chain-diag] no hqueue file {path}")
    from safetensors.torch import load_file as _st_load
    sd = _st_load(path)
    tok, h = sd["token_ids"], sd["hidden_states"]
    if h.dim() == 3 and h.shape[1] == 1:
        h = h[:, 0, :]
    S = int(tok.numel())

    candidates = [int(win)]
    try:  # epoch-0 order, same as McoreBatcher._reshuffle / dump client
        g = torch.Generator().manual_seed(42)
        order = torch.randperm(len(train_ds), generator=g).tolist()
        if int(win) < len(order):
            candidates.append(order[int(win)])   # win = position in order
        if int(win) in order:
            candidates.append(order.index(int(win)))  # inverse mapping
    except ValueError:
        pass

    for ci in candidates:
        if ci >= len(train_ds):
            continue
        row = train_ds[ci]
        ids = row["input_ids"][:S]
        if torch.equal(ids, tok.to(ids.dtype).cpu()):
            mask = row["loss_mask"][:S]
            ids_b = ids.to(device).unsqueeze(0).contiguous()
            hh = h.to(device).view(S, 1, h.shape[-1])
            return ids_b, mask.to(device), hh
    raise SystemExit(
        f"[chain-diag] win {win}: no dataset row matches the hqueue "
        f"token contract (tried indices {candidates})")


def head_full(model, states):
    """output_layer on [n,1,H] states -> gathered full-vocab [n,V] fp32."""
    lg, _ = model.output_layer(states)
    lg = lg[0] if isinstance(lg, tuple) else lg
    if lg.dim() == 3:
        lg = lg[:, 0]
    return gather_full_logits(lg.contiguous(), dim=-1).float()


def alpha_stats(model, d_sel, t_sel, gold):
    """(a_greedy, a_min, cacc) between draft d_sel and teacher t_sel,
    both [n,1,H]; gold = target ids [n] long."""
    q = head_full(model, d_sel)
    p = head_full(model, t_sel)
    with torch.no_grad():
        dq, dp = q.argmax(-1), p.argmax(-1)
        a_greedy = float((dq == dp).float().mean())
        cacc = float((dq == gold).float().mean())
        a_min = 0.0
        n = q.shape[0]
        for i in range(0, n, 512):                     # fp32 chunked
            qq = F.softmax(q[i:i + 512], dim=-1)
            pp = F.softmax(p[i:i + 512], dim=-1)
            a_min += float(torch.minimum(qq, pp).sum(-1).sum())
        a_min /= max(n, 1)
    return a_greedy, a_min, cacc


def drift_stats(d_sel, t_sel):
    """E3: per-row cos + relative L2 between draft and teacher states."""
    d = d_sel[:, 0].float()
    t = t_sel[:, 0].float()
    cos = float(F.cosine_similarity(d, t, dim=-1).mean())
    rel = float(((d - t).norm(dim=-1) / t.norm(dim=-1).clamp_min(1e-6)).mean())
    return cos, rel


def run_variant(model, cfg, ids_b, mask, h, name, rank, K=5):
    """One h_prev policy. Returns {k: {...}} + the E3 drift series (V0)."""
    S = ids_b.shape[1]
    pos_b = torch.arange(S, device=ids_b.device).unsqueeze(0).contiguous()
    out, drift = {}, []
    h_prev = h                                     # k=1 anchor for ALL
    for k in range(1, K + 1):
        if name == "V0" and k > 1:
            pass                                    # chain: h_prev = d_{k-1}
        elif name == "V1" and k > 1:
            h_prev = torch.roll(h, shifts=-(k - 1), dims=0)
        elif name == "V2" and k > 1:
            h_prev = h                              # anchor, unshifted
        ids_k = torch.roll(ids_b, shifts=-(k - 1), dims=-1)
        with torch.no_grad():
            mtp_out = model.mtp(input_ids=ids_k, position_ids=pos_b,
                                hidden_states=h_prev, attention_mask=None,
                                inference_params=None,
                                embedding=model.embedding)
            d_k = torch.chunk(mtp_out, 1 + cfg.mtp_num_layers, dim=0)[-1]
            sel = torch.nonzero(mask[k:], as_tuple=False).squeeze(-1)
            n = int(sel.numel())
            if n == 0:
                out[k] = {"n": 0}
                h_prev = d_k
                continue
            d_sel, t_sel = d_k[sel], h[sel + (k - 1)]
            gold = ids_b[0, sel + k]
            a_g, a_m, ca = alpha_stats(model, d_sel, t_sel, gold)
            out[k] = {"n": n, "a_greedy": a_g, "a_min": a_m, "cacc": ca}
            if name == "V0":
                cos, rel = drift_stats(d_sel, t_sel)
                out[k].update({"cos": cos, "rel_l2": rel})
                drift.append((k, cos, rel))
            report(rank, [f"[chain-diag {name}] win k={k} n={n} "
                          f"a_greedy={a_g:.4f} a_min={a_m:.4f} "
                          f"cacc={ca:.4f}"
                          + (f" cos={cos:.4f} rel_l2={rel:.3f}"
                             if name == "V0" else "")])
        h_prev = d_k if name == "V0" else h_prev
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="/mnt/cephfs/v104_hqueue")
    ap.add_argument("--arrow", default=os.environ.get("GLM53_V10_ARROW_DATA"))
    ap.add_argument("--vendor", default=os.environ.get(
        "V10_VENDOR_DIR", "/mnt/weight2/GLM-5.3-Flash-BF16"))
    ap.add_argument("--wins", default="73962,11115,56669")
    ap.add_argument("--out", default="")
    ap.add_argument("--K", type=int, default=5)
    args = ap.parse_args()
    if not args.arrow:
        raise SystemExit("[chain-diag] --arrow / GLM53_V10_ARROW_DATA required")

    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    npu_shim()
    import torch.distributed as dist
    dist.init_process_group(backend="hccl", init_method="env://")
    from megatron.core import parallel_state
    world = int(os.environ["WORLD_SIZE"])
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=world)
    rank = dist.get_rank()

    from v10_config import vendor_config
    from v10_fill import fill_model
    from v10_model import build_v10_model
    from v10_data_arrow import ArrowWindowDataset

    vc = vendor_config()
    train_ds = ArrowWindowDataset(args.arrow)
    model, cfg = build_v10_model(vc=vc, device="npu", mtp=True,
                                 max_seq_len=train_ds.W, tp_size=world)
    ledger = fill_model(model, args.vendor, vc, mtp=True,
                        tp_rank=rank, tp_size=world)
    assert not ledger["unwritten"] and not ledger["unconsumed"]
    model.eval()

    # V10.4 bomb 17 (run-18) — SAME fix as the trainer (v10_trainer.py:719):
    # the vendor MTP TransformerLayer feeds its MoE full-S while mcore's
    # AllGather dispatcher contract is the SP shard — x16 gather + 128 GiB
    # permute at S=131072 (diag run-6 died at exactly this site). Install
    # the instance-level shard+chunk wrap on model.mtp's MoE BEFORE any
    # mtp forward (teacher path untouched; warmup S=128 passes through the
    # wrap's shard>chunk_rows guard and still warms the HCCL comms).
    from v10_mtp import patch_mtp_moe_sp_shard
    n_moe_sp = patch_mtp_moe_sp_shard(model)
    if rank == 0:
        print(f"[chain-diag] MTP MoE SP-shard wrap: {n_moe_sp} layer(s) "
              f"(bomb 17 fix, mirrors trainer)", flush=True)

    # communicator warmup (2026-11-30 run-5 EI0015 fix): the mtp forward
    # lazily creates HCCL communicators (MoE dispatch/reduce paths). In
    # run-5 that creation raced AFTER the decoder offload below and the
    # root-info exchange failed (6 ranks could not connect, EI0015,
    # hcclCommInitRootInfoConfig parameter error). Warm every collective
    # with a tiny S=128 forward while the model is still fully on-device
    # and nothing has been offloaded — all 16 ranks run it in lockstep.
    _dt = next(model.mtp.parameters()).dtype
    _s = 128
    with torch.no_grad():
        model.mtp(input_ids=torch.zeros(1, _s, dtype=torch.long,
                                         device="npu"),
                  position_ids=torch.arange(_s, device="npu").unsqueeze(0),
                  hidden_states=torch.zeros(_s, 1, cfg.hidden_size,
                                            dtype=_dt, device="npu"),
                  attention_mask=None, inference_params=None,
                  embedding=model.embedding)
    del _dt, _s

    # free the frozen decoder from HBM (mirrors trainer _teacher_swap,
    # v10_trainer.py:243): the diag NEVER runs the decoder — teacher states
    # come from the hqueue — but its ~37GB/card of TP-sharded params were
    # the OOM headroom killer at the mtp MoE dispatch gather (16 GiB).
    # embedding/output_layer/mtp stay device-resident.
    for p in model.decoder.parameters():
        if p.data.device.type != "cpu":
            p.data = p.data.cpu()
    try:
        torch.npu.empty_cache()
    except Exception:
        pass

    results = {}
    for win in [int(x) for x in args.wins.split(",") if x.strip()]:
        ids_b, mask, h = load_window(train_ds, args.queue, win,
                                     torch.device("npu"))
        report(rank, [f"[chain-diag] === win {win} S={ids_b.shape[1]} "
                      f"masked={int(mask.sum())} ==="])
        results[win] = {}
        for name in ("V0", "V1", "V2"):
            results[win][name] = run_variant(model, cfg, ids_b, mask, h,
                                             name, rank, K=args.K)

    # ---- summary: per-variant alpha series + verdict helpers (rank 0)
    if rank == 0:
        lines = ["[chain-diag] ===== SUMMARY (mean over windows) ====="]
        for name in ("V0", "V1", "V2"):
            for key in ("a_greedy", "a_min", "cacc"):
                vals = {}
                for win, vr in results.items():
                    for k, m in vr[name].items():
                        if m.get("n", 0) > 0:
                            vals.setdefault(k, []).append(m[key])
                if vals:
                    series = "/".join(f"{sum(v)/len(v):.3f}"
                                      for _, v in sorted(vals.items()))
                    lines.append(f"[chain-diag] {name}.{key}: {series}")
        v0 = results[list(results)[0]]["V0"]
        if any("cos" in m for m in v0.values()):
            cs = {k: m["cos"] for k, m in v0.items() if "cos" in m}
            lines.append("[chain-diag] V0 cos(d_k, teacher h_k): "
                         + "/".join(f"{cs[k]:.3f}" for k in sorted(cs)))
        for ln in lines:
            print(ln, flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(results, f, indent=1)
            print(f"[chain-diag] wrote {args.out}", flush=True)
        # determinism check: k=1 identical across variants
        k1 = {n: next(iter(results.values()))[n].get(1, {}).get("a_min")
              for n in ("V0", "V1", "V2")}
        ok = len(set(k1.values())) == 1
        print(f"[chain-diag] k=1 determinism check (a_min): {k1} -> "
              + ("PASS (identical)" if ok else "FAIL (investigate!)"),
              flush=True)


if __name__ == "__main__":
    main()
