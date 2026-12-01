#!/usr/bin/env python
"""V10.5 mtp-lora tests (RFC-20261126-001 §1.2) — scope="mtp" injection
invariants + the stitch merge pre-pass math (CPU, world=1):
  - mtp scope injects exactly the 6 designed targets, never the decoder /
    routed experts / indexer / a-side / norms / router;
  - both root spellings work (model.mtp and the full model);
  - a decoder-root call with scope="mtp" is a LOUD 0 (mis-call guard);
  - default (decoder) scope never touches the mtp subtree (replay safety);
  - B=0 ⇒ EXACT base behavior; grads reach A/B with the base frozen;
  - merged weight == hook math (the export equivalence);
  - the merge pre-pass folds RANK-LOCAL B_r@A_r per shard (replicas drift
    after step 1 — there is no cross-rank sync), interleaves shared fc1,
    pops the adapter keys, and skips un-adapted targets.

The injection tests import v10_lora (megatron on PYTHONPATH — the same
convention as test_v10_lora.py); the merge tests import
v10_stitch_mtp._merge_mtp_lora (torch-only)."""
import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.dirname(HERE)
for p in (V10, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from v10_lora import apply_lora  # noqa: E402
from v10_stitch_mtp import _merge_mtp_lora, VI  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("GLM53_V10_LORA_TARGETS", "GLM53_V10_LORA_EXPERTS",
              "GLM53_V10_LORA_R", "GLM53_V10_LORA_ALPHA",
              "GLM53_V10_MTP_LORA", "GLM53_V10_MTP_ONLY"):
        monkeypatch.delenv(k, raising=False)


def _lin(i, o):
    return nn.Linear(i, o, bias=False)


def _tiny_full_model():
    """decoder + mtp, naming mirroring mcore (MultiTokenPredictionBlock
    under model.mtp; all linears plain nn.Linear — CPU, world=1)."""

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            # ---- decoder layer (must stay untouched by scope="mtp") ----
            dl = nn.Module()
            dsa = nn.Module()
            dsa.q_b_proj = _lin(8, 6)
            dsa.o_proj = _lin(6, 8)
            dl.self_attention = dsa
            dmlp = nn.Module()
            dmlp.linear_fc1 = _lin(8, 6)
            dl.mlp = dmlp
            self.decoder = nn.Module()
            self.decoder.layers = nn.ModuleList([dl])

            # ---- mtp block (mtp.layers.0.*) ----
            layer = nn.Module()
            layer.enorm = _lin(8, 8)          # norm-like: NOT a target
            layer.hnorm = _lin(8, 8)
            layer.eh_proj = _lin(16, 8)
            layer.final_layernorm = _lin(8, 8)
            inner = nn.Module()
            inner.input_layernorm = _lin(8, 8)
            inner.pre_mlp_layernorm = _lin(8, 8)
            sa = nn.Module()
            sa.q_b_proj = _lin(8, 6)
            sa.kv_b_proj = _lin(8, 6)
            sa.o_proj = _lin(6, 8)
            sa.q_a_proj = _lin(8, 4)          # a-side: NOT a target
            idx = nn.Module()
            idx.linear_wq_b = _lin(8, 6)      # indexer: NOT a target
            sa.indexer = idx
            inner.self_attention = sa
            mlp = nn.Module()
            mlp.router = _lin(8, 4)           # router: NOT a target
            sh = nn.Module()
            sh.linear_fc1 = _lin(8, 6)
            sh.linear_fc2 = _lin(6, 8)
            mlp.shared_experts = sh
            mlp.experts = nn.Module()
            mlp.experts.local_experts = nn.ModuleList([
                nn.Module() for _ in range(2)])
            for e_mod in mlp.experts.local_experts:
                e_mod.linear_fc1 = _lin(8, 6)   # routed experts: excluded
                e_mod.linear_fc2 = _lin(6, 8)
            inner.mlp = mlp
            layer.mtp_model_layer = inner
            mtp = nn.Module()
            mtp.layers = nn.ModuleList([layer])
            self.mtp = mtp
    return M()


def _assert_expected_targets(m):
    names = {n for n, _ in m.named_parameters() if "lora_" in n}
    assert len(names) == 12, sorted(names)          # A+B x 6 targets
    assert all(n.startswith("mtp.") for n in names)
    assert not any(n.startswith("decoder.") for n in names)
    for n in names:
        assert ".experts." not in n, n              # routed experts excluded
        assert "indexer" not in n, n
        assert "q_a_proj" not in n, n
        assert "router" not in n, n
        assert "norm" not in n, n
    # the 6 designed modules carry the adapters
    mods = {n.rsplit(".lora_", 1)[0] for n in names}
    assert mods == {
        "mtp.layers.0.eh_proj",
        "mtp.layers.0.mtp_model_layer.self_attention.q_b_proj",
        "mtp.layers.0.mtp_model_layer.self_attention.kv_b_proj",
        "mtp.layers.0.mtp_model_layer.self_attention.o_proj",
        "mtp.layers.0.mtp_model_layer.mlp.shared_experts.linear_fc1",
        "mtp.layers.0.mtp_model_layer.mlp.shared_experts.linear_fc2",
    }, sorted(mods)


def test_mtp_scope_injects_expected_targets():
    m = _tiny_full_model()
    handled = apply_lora(m.mtp, r=4, alpha=8, scope="mtp")
    assert len(handled) == 6, handled
    _assert_expected_targets(m)
    assert apply_lora(m.mtp, r=4, alpha=8, scope="mtp") == [], \
        "double injection must be a no-op"


def test_full_root_spelling():
    m = _tiny_full_model()
    handled = apply_lora(m, r=4, alpha=8, scope="mtp")
    assert len(handled) == 6, handled
    _assert_expected_targets(m)


def test_decoder_root_mtp_scope_is_loud_zero():
    """scope="mtp" on the DECODER root must inject nothing (layers.* names
    are only trusted as MTP when the root carries MTP markers) — the
    trainer's 0-target assertion turns this into an error, not a silent
    no-op."""
    m = _tiny_full_model()
    assert apply_lora(m.decoder, r=4, alpha=8, scope="mtp") == []
    assert not any("lora_" in n for n, _ in m.named_parameters())


def test_decoder_scope_never_touches_mtp():
    """Replay safety: the DEFAULT (decoder) scope leaves the mtp subtree
    alone (V10/V10.3 behavior byte-identical)."""
    m = _tiny_full_model()
    handled = apply_lora(m, r=4, alpha=8)
    assert handled, "decoder targets must still inject"
    assert not any(n.startswith("mtp.") for n, _ in m.named_parameters()
                   if "lora_" in n)


def test_zero_init_b_is_exact_identity():
    m = _tiny_full_model()
    apply_lora(m.mtp, r=4, alpha=8, scope="mtp")
    for lin in (m.mtp.layers[0].eh_proj,
                m.mtp.layers[0].mtp_model_layer.self_attention.q_b_proj,
                m.mtp.layers[0].mtp_model_layer.mlp.shared_experts.linear_fc1):
        x = torch.randn(3, 5, lin.weight.shape[1])
        with torch.no_grad():
            out_wrapped = lin(x)
            out_base = F.linear(x, lin.weight)
        assert torch.equal(out_wrapped, out_base), \
            "B=0 init must leave the base behavior bit-exact"


def test_grads_reach_adapters_base_frozen():
    m = _tiny_full_model()
    apply_lora(m.mtp, r=4, alpha=8, scope="mtp")
    # the trainer's mtp-lora contract: ONLY mtp.* lora params trainable
    for n, p in m.named_parameters():
        p.requires_grad_(n.startswith("mtp.") and "lora_" in n)
    lin = m.mtp.layers[0].mtp_model_layer.self_attention.q_b_proj
    with torch.no_grad():
        lin.lora_B.normal_(0, 0.1)                   # break the zero init
    x = torch.randn(2, 4, 8)
    lin(x).sum().backward()
    assert lin.lora_A.grad is not None and lin.lora_A.grad.abs().sum() > 0
    assert lin.lora_B.grad is not None
    assert lin.weight.grad is None


def test_merge_equals_hook_math():
    """Export equivalence (world=1): the hook computes x@A^T@B^T*scale;
    the merged weight W + scale*(B@A) must give the SAME output."""
    m = _tiny_full_model()
    apply_lora(m.mtp, r=4, alpha=8, scope="mtp")
    for lin in (m.mtp.layers[0].eh_proj,
                m.mtp.layers[0].mtp_model_layer.self_attention.q_b_proj):
        with torch.no_grad():
            lin.lora_A.normal_(0, 0.2)
            lin.lora_B.normal_(0, 0.1)
        scale = 8 / 4
        x = torch.randn(3, 7, lin.weight.shape[1])
        out_hook = lin(x)
        out_merged = F.linear(x, lin.weight + scale * (lin.lora_B @ lin.lora_A))
        assert torch.allclose(out_hook, out_merged, atol=1e-5, rtol=1e-4), \
            "merged weight must reproduce the hook output"


def test_merge_pre_pass_tp2(monkeypatch):
    """The stitch merge pre-pass under a fake TP=2: rank-local B_r@A_r per
    shard (replicas are INDEPENDENT after training — a merge that assumed
    replicated A/B would fail this test), shared-fc1 interleave, adapter-key
    pop, un-adapted targets stay absent."""
    monkeypatch.setenv("GLM53_V10_LORA_ALPHA", "8")
    torch.manual_seed(0)
    n_ranks, r_k = 2, 3
    alpha = 8.0
    scale = alpha / r_k

    vendor = {}
    rank_params = {r: {} for r in range(n_ranks)}
    # independent per-rank adapters (the post-training reality: replicas
    # drift; there is no cross-rank sync anywhere in the trainer)
    def _add(mod_rel, a_list, b_list):
        for r in range(n_ranks):
            rank_params[r][f"mtp.layers.0.{mod_rel}.lora_A"] = a_list[r]
            rank_params[r][f"mtp.layers.0.{mod_rel}.lora_B"] = b_list[r]

    # eh_proj (column): vendor [out, in] = [12, 16]
    v_eh = torch.randn(12, 16)
    A_eh = [torch.randn(r_k, 16) for _ in range(n_ranks)]
    B_eh = [torch.randn(6, r_k) for _ in range(n_ranks)]
    _add("eh_proj", A_eh, B_eh)
    vendor[VI + "eh_proj.weight"] = v_eh

    # o_proj (row): vendor [out, in_total] = [16, 12]
    v_o = torch.randn(16, 12)
    A_o = [torch.randn(r_k, 6) for _ in range(n_ranks)]
    B_o = [torch.randn(16, r_k) for _ in range(n_ranks)]
    _add("mtp_model_layer.self_attention.o_proj", A_o, B_o)
    vendor[VI + "self_attn.o_proj.weight"] = v_o

    # shared fc1 (column + interleave): g/u [8, 16], f_loc=4
    g = torch.randn(8, 16)
    u = torch.randn(8, 16)
    A_f = [torch.randn(r_k, 16) for _ in range(n_ranks)]
    B_f = [torch.randn(8, r_k) for _ in range(n_ranks)]
    _add("mtp_model_layer.mlp.shared_experts.linear_fc1", A_f, B_f)
    vendor[VI + "mlp.shared_experts.gate_proj.weight"] = g
    vendor[VI + "mlp.shared_experts.up_proj.weight"] = u

    merged, audit = _merge_mtp_lora(rank_params, lambda k: vendor[k], n_ranks)

    assert merged == ["eh_proj", "mtp_model_layer.self_attention.o_proj",
                      "mtp_model_layer.mlp.shared_experts.linear_fc1"]
    assert len(audit) == 3 * n_ranks
    # adapter keys popped — the stitch flow must only see base weights
    for r in range(n_ranks):
        assert not any(".lora_A" in k or ".lora_B" in k
                       for k in rank_params[r])
    # un-adapted targets (q_b/kv_b/fc2) stay absent → vendor values kept
    for absent in ("mtp_model_layer.self_attention.q_b_proj.weight",
                   "mtp_model_layer.self_attention.kv_b_proj.weight",
                   "mtp_model_layer.mlp.shared_experts.linear_fc2.weight"):
        assert f"mtp.layers.0.{absent}" not in rank_params[0]

    # column: per-rank dim0 shard + rank-local delta
    for r in range(n_ranks):
        exp = v_eh[r * 6:(r + 1) * 6] + scale * (B_eh[r] @ A_eh[r])
        assert torch.allclose(rank_params[r]["mtp.layers.0.eh_proj.weight"],
                              exp, atol=1e-6)
    # full-space property: cat_r(W_r) == v + cat_r(scale*B_r@A_r)
    full = torch.cat([rank_params[r]["mtp.layers.0.eh_proj.weight"]
                      for r in range(n_ranks)], 0)
    full_exp = v_eh + torch.cat([scale * (B_eh[r] @ A_eh[r])
                                 for r in range(n_ranks)], 0)
    assert torch.allclose(full, full_exp, atol=1e-6)

    # row: per-rank dim1 slice + rank-local delta
    for r in range(n_ranks):
        exp = v_o[:, r * 6:(r + 1) * 6] + scale * (B_o[r] @ A_o[r])
        assert torch.allclose(
            rank_params[r][
                "mtp.layers.0.mtp_model_layer.self_attention.o_proj.weight"],
            exp, atol=1e-6)

    # shared fc1: [g_r; u_r] block + delta (delta splits across gate/up)
    for r in range(n_ranks):
        blk = torch.cat([g[r * 4:(r + 1) * 4], u[r * 4:(r + 1) * 4]], 0)
        exp = blk + scale * (B_f[r] @ A_f[r])
        got = rank_params[r][
            "mtp.layers.0.mtp_model_layer.mlp.shared_experts."
            "linear_fc1.weight"]
        assert torch.allclose(got, exp, atol=1e-6)


def test_build_trainable_mtp_lora(monkeypatch):
    """The trainer branch (needs the full v10 import chain — skip when
    the mcore env is absent)."""
    try:
        from v10_trainer import build_trainable
    except Exception as e:                     # mcore env missing
        pytest.skip(f"v10_trainer import needs the container env: {e}")
    m = _tiny_full_model()
    monkeypatch.setenv("GLM53_V10_MTP_LORA", "1")
    monkeypatch.setenv("GLM53_V10_MTP_ONLY", "0")
    handled, n_frozen = build_trainable(m)
    assert len(handled) == 6
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert len(trainable) == 12
    assert all(n.startswith("mtp.") and "lora_" in n for n in trainable)
    assert n_frozen > 0
    # conflict detection: MTP_ONLY + MTP_LORA is a loud exit
    monkeypatch.setenv("GLM53_V10_MTP_ONLY", "1")
    with pytest.raises(SystemExit):
        build_trainable(_tiny_full_model())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
