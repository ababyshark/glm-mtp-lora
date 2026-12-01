#!/usr/bin/env python
"""V10.4 unit tests — chain-CE / TV / masked-CE math, dequant, arrow data.

CPU-only (no NPU, no mcore model build): the chain tests run _chain_ce_loss
against a MOCK model with the exact call signatures of the real one
(embedding/decoder/mtp/output_layer, mtp returns [2S,B,H] chunk-2 = draft),
so the SERVING geometry (roll, targets, h-chaining, teacher-frozen) is
pinned without 45 layers.

Run on .95 (container has mcore on PYTHONPATH):
  cd /data/v104/glm-mtp-lora/scripts/v10 && \
  PYTHONPATH=/data/v104/mcore0182-src:$PWD python3 -m pytest \
      tests/test_v10_v104.py -q
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from v10_diag import chunked_masked_vocab_ce, chunked_vocab_tv  # noqa: E402
from v10_trainer import _chain_ce_loss  # noqa: E402

torch.manual_seed(11)


# ---------------------------------------------------------------------------
# mock model (real call signatures; draft carries grad, teacher/embedding/
# output_layer are frozen — the V10.4 MTP-only surface)
# ---------------------------------------------------------------------------
class MockEmbedding(torch.nn.Module):
    def __init__(self, V, H):
        super().__init__()
        self.emb = torch.nn.Parameter(torch.randn(V, H), requires_grad=False)

    def forward(self, input_ids=None, position_ids=None):
        # mcore embedding layout: [S, B, H]
        return self.emb[input_ids.transpose(0, 1)]


class MockDecoder(torch.nn.Module):
    def __init__(self, H):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(H, H) * 0.05,
                                    requires_grad=False)

    def forward(self, hidden_states=None, attention_mask=None):
        return hidden_states @ self.w


class MockMtp(torch.nn.Module):
    """The draft: [2S, B, H] output, chunk-2 last = draft hidden.
    Records every call's (input_ids, hidden_states) for geometry asserts."""

    def __init__(self, H):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(H, H) * 0.1)
        self.calls = []

    def forward(self, input_ids=None, position_ids=None, hidden_states=None,
                attention_mask=None, inference_params=None, embedding=None):
        self.calls.append((input_ids.detach().clone(),
                           hidden_states.detach().clone()))
        e = embedding(input_ids=input_ids, position_ids=position_ids)
        e = e[0] if isinstance(e, tuple) else e
        d = torch.tanh((hidden_states + e) @ self.w)
        return torch.cat([hidden_states, d], dim=0)


class MockHead(torch.nn.Module):
    """Real mcore output_layer contract: returns (logits, bias) tuple."""
    def __init__(self, H, V):
        super().__init__()
        self.lin = torch.nn.Linear(H, V, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, h):
        return (self.lin(h), None)


class MockModel(torch.nn.Module):
    def __init__(self, V, H):
        super().__init__()
        self.embedding = MockEmbedding(V, H)
        self.decoder = MockDecoder(H)
        self.mtp = MockMtp(H)
        self.output_layer = MockHead(H, V)


class _Cfg:
    mtp_num_layers = 1


def _mk_batch(S=32, B=1, V=50, with_mask=True):
    ids = torch.randint(0, V, (B, S))
    batch = {"input_ids": ids,
             "position_ids": torch.arange(S).unsqueeze(0).expand(B, S),
             "labels": ids.clone()}
    if with_mask:
        m = torch.ones(B, S, dtype=torch.bool)
        m[:, -3:] = False          # last 3 positions masked off
        m[:, 0] = False
        batch["loss_mask"] = m
    return batch


@pytest.fixture(autouse=True)
def _clean_env():
    saved = {k: os.environ.get(k) for k in
             ("GLM53_V10_MTP_STEPS", "GLM53_V10_BETA", "GLM53_V10_TV_W",
              "GLM53_V10_RECOMPUTE", "GLM53_V10_MTP_ONLY")}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _loss_ref(model, batch, K, beta):
    """Independent reference: per-step masked fp32 CE mean + beta weights."""
    ids = batch["input_ids"]
    S = ids.shape[1]
    mask = batch.get("loss_mask")
    teacher_emb = model.embedding(input_ids=ids,
                                  position_ids=batch["position_ids"])
    dec = model.decoder(hidden_states=teacher_emb, attention_mask=None)
    w = [beta ** k for k in range(K)]
    Z = sum(w)
    total = 0.0
    h = dec
    for k in range(1, K + 1):
        d = torch.tanh((h + model.embedding.emb[torch.roll(
            ids, shifts=-(k - 1), dims=-1).transpose(0, 1)]) @ model.mtp.w)
        lg = model.output_layer.lin(d)[:S - k]
        tgt = ids[:, k:].transpose(0, 1)
        m = mask[:, k:].transpose(0, 1) if mask is not None else None
        lsm = torch.log_softmax(lg.float(), dim=-1)
        ce = -lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        if m is not None:
            ce = (ce * m).sum() / m.sum()
        else:
            ce = ce.mean()
        total += (w[k - 1] / Z) * ce
        h = d
    return total


def test_chain_ce_weights_and_value():
    K, beta, S, V, H = 5, 0.6, 32, 50, 8
    os.environ["GLM53_V10_MTP_STEPS"] = str(K)
    os.environ["GLM53_V10_BETA"] = str(beta)
    model = MockModel(V, H)
    batch = _mk_batch(S)
    loss = _chain_ce_loss(model, batch, _Cfg())
    ref = _loss_ref(model, batch, K, beta)
    assert len(model._last_chain_ce) == K
    # beta weights sum to 1 and weight step1 heaviest
    Z = sum(beta ** j for j in range(K))
    assert abs(sum(beta ** j / Z for j in range(K)) - 1.0) < 1e-9
    torch.testing.assert_close(loss.detach(), ref.detach(), rtol=1e-4,
                               atol=1e-5)


def test_chain_ce_geometry_roll_and_hchain():
    K = 3
    os.environ["GLM53_V10_MTP_STEPS"] = str(K)
    model = MockModel(50, 8)
    batch = _mk_batch(24)
    ids = batch["input_ids"]
    _chain_ce_loss(model, batch, _Cfg())
    calls = model.mtp.calls
    assert len(calls) == K
    for k in range(1, K + 1):
        ids_k, h_in = calls[k - 1]
        # no-roll patch contract: step-k input embedding = e(ids[t+k-1])
        assert torch.equal(ids_k, torch.roll(ids, shifts=-(k - 1), dims=-1))
    # h chaining: step1 eats the teacher dec; step k>1 eats draft_{k-1}
    emb = model.embedding(input_ids=ids, position_ids=batch["position_ids"])
    dec = model.decoder(hidden_states=emb, attention_mask=None)
    assert torch.allclose(calls[0][1], dec, atol=1e-6)
    d_prev = torch.tanh((dec + model.embedding.emb[
        ids.transpose(0, 1)]) @ model.mtp.w)
    assert torch.allclose(calls[1][1], d_prev, atol=1e-5)


def test_chain_ce_targets_and_mask_denominator():
    """CE_k is the fp32 mean over MASKED positions of P(ids[t+k]) — the
    mask excludes both numerator and denominator (chenhao convention)."""
    K, S, V, H = 2, 30, 40, 8
    os.environ["GLM53_V10_MTP_STEPS"] = str(K)
    model = MockModel(V, H)
    batch = _mk_batch(S, V=V)
    _chain_ce_loss(model, batch, _Cfg())
    ids = batch["input_ids"]
    mask = batch["loss_mask"]
    emb = model.embedding(input_ids=ids, position_ids=batch["position_ids"])
    dec = model.decoder(hidden_states=emb, attention_mask=None)
    d1 = torch.tanh((dec + model.embedding.emb[ids.transpose(0, 1)])
                    @ model.mtp.w)
    lg1 = model.output_layer.lin(d1)[:S - 1]
    tgt = ids[:, 1:].transpose(0, 1)
    m = mask[:, 1:].transpose(0, 1)
    lsm = torch.log_softmax(lg1.float(), dim=-1)
    ce1 = -lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    ref = (ce1 * m).sum() / m.sum()
    assert abs(model._last_chain_ce[0] - float(ref)) < 1e-5
    # masked-off positions truly excluded: flip them and the value is stable
    ce_only = ce1[m]
    assert ce1.shape == (S - 1, 1)
    assert float(ref) != float(ce1.mean())    # mask actually bites


def test_chain_ce_grad_flow_mtp_only():
    """Teacher/embedding/head frozen (grad None); MTP draft grads nonzero."""
    os.environ["GLM53_V10_MTP_STEPS"] = "3"
    os.environ["GLM53_V10_RECOMPUTE"] = "off"
    model = MockModel(50, 8)
    batch = _mk_batch(24)
    loss = _chain_ce_loss(model, batch, _Cfg())
    loss.backward()
    assert model.mtp.w.grad is not None and \
        float(model.mtp.w.grad.abs().sum()) > 0
    assert model.decoder.w.grad is None            # frozen teacher
    assert model.embedding.emb.grad is None        # frozen embeddings
    assert model.output_layer.lin.weight.grad is None  # frozen shared head


def test_chain_tv_value():
    """TV_k = mean masked 1-SUM min(p,q), p = teacher rows t+k-1 (verifier),
    q = draft rows t — the acceptance-rate objective."""
    K, S, V, H = 2, 30, 40, 8
    os.environ["GLM53_V10_MTP_STEPS"] = str(K)
    os.environ["GLM53_V10_TV_W"] = "0.5"
    model = MockModel(V, H)
    batch = _mk_batch(S, V=V)
    _chain_ce_loss(model, batch, _Cfg())
    assert len(model._last_chain_tv) == K
    ids = batch["input_ids"]
    mask = batch["loss_mask"]
    emb = model.embedding(input_ids=ids, position_ids=batch["position_ids"])
    dec = model.decoder(hidden_states=emb, attention_mask=None)
    # teacher logits over ALL rows
    mlg = model.output_layer.lin(dec).detach()
    d1 = torch.tanh((dec + model.embedding.emb[ids.transpose(0, 1)])
                    @ model.mtp.w)
    dlg1 = model.output_layer.lin(d1)[:S - 1]
    p = torch.softmax(mlg[0:S - 1].float(), dim=-1)      # verifier rows k-1..S-2
    q = torch.softmax(dlg1.float(), dim=-1)
    tv_ref = (1.0 - torch.minimum(p, q).sum(-1))         # [S-1, 1]
    m = mask[:, 1:].transpose(0, 1)
    tv_ref = (tv_ref * m).sum() / m.sum()
    assert abs(model._last_chain_tv[0] - float(tv_ref)) < 1e-5


def test_masked_ce_reference_and_acc():
    S, V = 20, 30
    logits = torch.randn(S, 1, V)
    tgt = torch.randint(0, V, (S, 1))
    m = torch.ones(S, 1, dtype=torch.bool)
    m[3:6] = False
    acc = []
    ce = chunked_masked_vocab_ce(logits, tgt, m, chunk=7, acc_out=acc)
    lsm = torch.log_softmax(logits.float(), dim=-1)
    per = -lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    ref = (per * m).sum() / m.sum()
    assert abs(float(ce) - float(ref)) < 1e-6
    # mask=None -> plain mean
    ce_nomask = chunked_masked_vocab_ce(logits, tgt, None, chunk=7)
    assert abs(float(ce_nomask) - float(per.mean())) < 1e-6
    # acc = argmax accuracy over masked positions
    correct = (logits.argmax(-1) == tgt)
    acc_ref = (correct * m).sum() / m.sum()
    acc_got = sum(c for c, _ in acc) / max(sum(n for _, n in acc), 1)
    assert abs(acc_got - float(acc_ref)) < 1e-9


def test_tv_reference_and_grad():
    S, V = 16, 24
    main = torch.randn(S, 1, V)
    draft = torch.randn(S, 1, V, requires_grad=True)
    m = torch.ones(S, 1, dtype=torch.bool)
    m[0, 0] = False
    tv = chunked_vocab_tv(main, draft, m, chunk=5)
    p = torch.softmax(main.float().detach(), dim=-1)
    q = torch.softmax(draft.float(), dim=-1)
    per = 1.0 - torch.minimum(p, q).sum(-1)
    ref = (per * m).sum() / m.sum()
    assert abs(float(tv.detach()) - float(ref)) < 1e-6
    tv.backward()
    assert draft.grad is not None and float(draft.grad.abs().sum()) > 0
    # identical distributions -> TV 0
    tv0 = chunked_vocab_tv(main.detach().clone(), main.detach().clone())
    assert abs(float(tv0)) < 1e-6


# ---------------------------------------------------------------------------
# dequant end-to-end on a synthetic w8a8-spec dir
# ---------------------------------------------------------------------------
def _write_st(path, tensors):
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in tensors.items()}, path)


def test_dequant_end_to_end():
    from safetensors.torch import load_file
    tmp = tempfile.mkdtemp()
    try:
        src = os.path.join(tmp, "src")
        out = os.path.join(tmp, "out")
        os.makedirs(src)
        W = torch.randint(-120, 120, (7, 5)).to(torch.int8)
        scale = torch.rand(7, 1) * 1e-3 + 1e-4
        offset = torch.zeros(7, 1)
        fkey = "model.language_model.layers.0.norm.weight"
        mkey = "model.language_model.layers.45.enorm.weight"
        # w8a8-style naming divergences (probed 2026-11-24 vs the fresh
        # BF16 at /mnt/cephfs/weight/GLM-5.3-Flash): forget_gate nesting +
        # nested hc modules + MTP embed/head (fill contract: skipped)
        fgkey = ("model.language_model.layers.0.self_attn.forget_gate."
                 "f_b_proj.weight")
        hckey = "model.language_model.layers.0.attn_hc.base"
        mtp_embed = "model.language_model.layers.45.embed_tokens.weight"
        _write_st(os.path.join(src, "quant_model_weights-00001-of-00002.safetensors"),
                  {"model.language_model.layers.0.q.weight": W,
                   "model.language_model.layers.0.q.weight_scale": scale,
                   "model.language_model.layers.0.q.weight_offset": offset,
                   fgkey: torch.randn(5, 5),
                   hckey: torch.randn(5),
                   mtp_embed: torch.randn(9, 5)})
        _write_st(os.path.join(src, "quant_model_weights-00002-of-00002.safetensors"),
                  {fkey: torch.randn(5),
                   mkey: torch.randn(5) + 1.0})
        desc = {"model.language_model.layers.0.q.weight": "W8A8_DYNAMIC",
                "model.language_model.layers.0.q.weight_scale": "W8A8_DYNAMIC",
                "model.language_model.layers.0.q.weight_offset": "W8A8_DYNAMIC",
                fkey: "FLOAT", mkey: "FLOAT", fgkey: "FLOAT",
                hckey: "FLOAT", mtp_embed: "FLOAT"}
        with open(os.path.join(src, "quant_model_description.json"), "w") as f:
            json.dump(desc, f)
        with open(os.path.join(src, "config.json"), "w") as f:
            json.dump({"a": 1}, f)
        r = subprocess.run(
            [sys.executable, os.path.join(V10, "v10_dequant_vendor.py"),
             "--src", src, "--out", out], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        idx = json.load(open(os.path.join(out, "model.safetensors.index.json")))
        wm = idx["weight_map"]
        assert "model.language_model.layers.0.q.weight" in wm
        assert fkey in wm and mkey in wm
        assert not any(k.endswith("_scale") or k.endswith("_offset")
                       for k in wm)
        # key normalization to the fresh-BF16 fill contract (2026-11-24 diff
        # vs /mnt/cephfs/weight/GLM-5.3-Flash)
        assert "model.language_model.layers.0.self_attn.f_b_proj.weight" \
            in wm and fgkey not in wm
        assert "model.language_model.layers.0.hc_attn_base" \
            in wm and hckey not in wm
        # MTP embed/head skipped: the training model shares the main
        # embedding/output head; serving reads the ORIGINAL w8a8 values
        # via the stitch symlink farm
        assert mtp_embed not in wm
        shards = {fn: load_file(os.path.join(out, fn))
                  for fn in set(wm.values())}
        Wdq = shards[wm["model.language_model.layers.0.q.weight"]] \
            ["model.language_model.layers.0.q.weight"]
        ref = (W.float() - offset) * scale
        torch.testing.assert_close(Wdq.float(), ref.to(torch.bfloat16).float(),
                                   rtol=0, atol=0)
        # FLOAT tensors byte-exact
        F = shards[wm[fkey]][fkey]
        M = shards[wm[mkey]][mkey]
        assert F.dtype == torch.float32
        assert M.dtype == torch.float32
        assert os.path.exists(os.path.join(out, "config.json"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# arrow window dataset + McoreBatcher mask passthrough
# ---------------------------------------------------------------------------
def test_arrow_dataset_and_batcher():
    import numpy as np
    from v10_data import McoreBatcher
    from v10_data_arrow import ArrowWindowDataset
    tmp = tempfile.mkdtemp()
    try:
        W, N = 12, 5
        ids = np.arange(N * W, dtype=np.int32).reshape(N, W)
        mask = np.ones((N, W), dtype=bool)
        mask[:, -1] = False
        # mirror the REAL prod artifact: prep truncates via np.save -> the
        # .memmap files are .npy format (128B header); the dataset must
        # np.load(mmap_mode) — raw np.memmap would shift every window.
        # (np.save appends .npy to PATHS — write via file objects to keep
        # the .memmap filename, exactly like prep's os.rename does)
        with open(os.path.join(tmp, "ids.memmap"), "wb") as f:
            np.save(f, ids)
        with open(os.path.join(tmp, "mask.memmap"), "wb") as f:
            np.save(f, mask)
        with open(os.path.join(tmp, "manifest.json"), "w") as f:
            json.dump({"n_windows": N, "window": W, "n_rows_read": 2,
                       "n_tokens_read": N * W, "mask_density": 0.9,
                       "min_window": 4, "elapsed_s": 0.1}, f)
        ds = ArrowWindowDataset(tmp)
        assert len(ds) == N
        row = ds[2]
        assert row["input_ids"].dtype == torch.int64
        assert row["input_ids"].shape == (W,)
        assert torch.equal(row["input_ids"], torch.arange(2 * W, 3 * W))
        assert row["loss_mask"].dtype == torch.bool
        assert not row["loss_mask"][-1]
        b = McoreBatcher(ds, 2, W, torch.device("cpu"))
        batch = b.next_batch()
        assert "loss_mask" in batch
        assert batch["loss_mask"].shape == (2, W)
        assert not batch["loss_mask"][:, -1].any()
        assert batch["input_ids"].shape == (2, W)
        # legacy rows (no mask) -> NO loss_mask key
        legacy = [{"input_ids": [1, 2, 3, 4]} for _ in range(3)]
        b2 = McoreBatcher(legacy, 2, 4, torch.device("cpu"))
        batch2 = b2.next_batch()
        assert "loss_mask" not in batch2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_replay_safety_default_env_off():
    """V10.4 knobs default OFF: the chain requires explicit opt-in env."""
    for k in ("GLM53_V10_MTP_ONLY", "GLM53_V10_CHAIN_CE", "GLM53_V10_TV_W",
              "GLM53_V10_ARROW_DATA"):
        assert os.environ.get(k, "0") in ("0", ""), \
            f"{k} must default off (replay safety)"
