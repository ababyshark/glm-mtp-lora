import json
import sys

import torch
from safetensors.torch import load_file

FRESH = "/mnt/cephfs/weight/GLM-5.3-Flash"
DQ = sys.argv[1] if len(sys.argv) > 1 else "/data/v104/vendor_bf16"

fresh_idx = json.load(open(FRESH + "/model.safetensors.index.json"))["weight_map"]
dq_idx = json.load(open(DQ + "/model.safetensors.index.json"))["weight_map"]
cache = {}


def get(base, idx, key):
    fn = idx[key]
    if (base, fn) not in cache:
        cache[(base, fn)] = load_file(base + "/" + fn)
    return cache[(base, fn)][key]


tests = [
    "model.language_model.layers.0.mlp.down_proj.weight",
    "model.language_model.layers.3.self_attn.q_b_proj.weight",
    "model.language_model.layers.10.mlp.experts.5.gate_proj.weight",
    "model.language_model.layers.45.mlp.experts.7.down_proj.weight",
]
for k in tests:
    code = get(FRESH, fresh_idx, k).float()          # bf16 int codes
    sinv = get(FRESH, fresh_idx, k + "_scale_inv").float()
    d = get(DQ, dq_idx, k).float()                   # my dequant
    print(k.split("language_model.")[-1])
    print(f"  code std={code.std():.2f} absmax={code.abs().max():.1f} "
          f"scale_inv shape={tuple(sinv.shape)} "
          f"[{sinv.min():.3e},{sinv.max():.3e}]")
    # fresh reconstruction candidates
    if sinv.numel() == 1:
        fr = code * sinv.reshape(-1, 1)
    elif sinv.dim() == 1 and sinv.numel() == code.shape[0]:
        fr = code * sinv.reshape(-1, 1)
    elif sinv.shape == code.shape:
        fr = code * sinv
    else:
        print(f"  unparsed scale_inv layout {tuple(sinv.shape)} vs "
              f"code {tuple(code.shape)}")
        continue
    rel = ((fr - d).norm() / fr.norm()).item()
    cos = ((fr * d).sum() / (fr.norm() * d.norm())).item()
    print(f"  fresh code*scale_inv vs my dequant: cos={cos:.6f} rel={rel:.4f}")
    print(f"  |fr| p50={fr.abs().quantile(0.5):.4f} "
          f"|d| p50={d.abs().quantile(0.5):.4f}")
