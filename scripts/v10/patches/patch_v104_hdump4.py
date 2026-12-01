#!/usr/bin/env python3
"""V104-HDUMP patch #4: skip the sampler warmup on the dump serve.
Crash: profile_run -> _dummy_sampler_run -> compute_logits (the FIRST
vocab-parallel lm_head execution: [1,4096]x[4096,154880] skinny matmul +
vocab allgather) wedges the device -> aicore timeout (watchdog) on die 0.
The dump serve is greedy max_tokens=1 — the runtime sampler is a 1-row
argmax (0.6MB logits). The sampler warmup contributes nothing we need.
Env-gated: V104_SKIP_SAMPLER_WARMUP=1 (the launch script sets it).
Run INSIDE the 96 container: python3 /data/v104/patch_v104_hdump4.py
"""
import py_compile
import shutil

PATH = "/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py"
ANCHOR = (
    "        mm_config = self.vllm_config.model_config.multimodal_config\n"
    "        if mm_config and mm_config.mm_encoder_only:\n"
    "            # MM Encoder only model no need to run sampler.\n"
    "            return torch.tensor([])\n"
)
REPL = (
    "        mm_config = self.vllm_config.model_config.multimodal_config\n"
    "        if mm_config and mm_config.mm_encoder_only:\n"
    "            # MM Encoder only model no need to run sampler.\n"
    "            return torch.tensor([])\n"
    "        # [V104-HDUMP] dump serve: skip the sampler warmup. The first\n"
    "        # vocab-parallel lm_head run (skinny matmul + vocab allgather)\n"
    "        # wedges the device on this build (aicore timeout, die 0). The\n"
    "        # dump client is greedy max_tokens=1 — runtime sampling is a\n"
    "        # 1-row argmax, ~0.6MB, no warmup needed.\n"
    "        import os as _v104_os\n"
    "        if _v104_os.environ.get(\"V104_SKIP_SAMPLER_WARMUP\") == \"1\":\n"
    "            return torch.tensor([])\n"
)

src = open(PATH, encoding="utf-8").read()
n = src.count(ANCHOR)
if n != 1:
    raise SystemExit(f"ANCHOR-FAIL: found {n}x")
bak = PATH + ".orig_v104hdump4"
if not shutil.os.path.exists(bak):
    shutil.copy2(PATH, bak)
open(PATH, "w", encoding="utf-8").write(src.replace(ANCHOR, REPL, 1))
py_compile.compile(PATH, doraise=True)
print("PATCH4-OK (backup .orig_v104hdump4)")
