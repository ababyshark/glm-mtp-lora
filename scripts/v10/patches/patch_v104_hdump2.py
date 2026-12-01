#!/usr/bin/env python3
"""V104-HDUMP patch #2: the ASCEND runner's own inline EAGLE3 check
(model_runner_v1.py load_model, ~line 4424) — the copy missed by patch #1.
Same conditional bypass: extract_hidden_states + model without SupportsEagle3.
Run INSIDE the 96 container: python3 /data/v104/patch_v104_hdump2.py
"""
import py_compile
import shutil

PATH = "/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py"
ANCHOR = (
    "            if should_configure_aux_hidden_states:\n"
    "                from vllm.model_executor.models.interfaces import supports_eagle3\n"
)
REPL = (
    "            # [V104-HDUMP] extract_hidden_states on a model without the\n"
    "            # EAGLE3 aux interface (glm5next hybrid): the runner's extract\n"
    "            # branch feeds the MAIN post-norm hidden states to the dummy\n"
    "            # draft — no model-side aux capture needed. Skip the check.\n"
    "            if (\n"
    "                self.speculative_config is not None\n"
    "                and self.speculative_config.method == \"extract_hidden_states\"\n"
    "            ):\n"
    "                from vllm.model_executor.models.interfaces import (\n"
    "                    supports_eagle3 as _v104_supports_eagle3,\n"
    "                )\n"
    "                if not _v104_supports_eagle3(self.model):\n"
    "                    should_configure_aux_hidden_states = False\n"
    "            if should_configure_aux_hidden_states:\n"
    "                from vllm.model_executor.models.interfaces import supports_eagle3\n"
)

src = open(PATH, encoding="utf-8").read()
n = src.count(ANCHOR)
if n != 1:
    raise SystemExit(f"ANCHOR-FAIL: found {n}x (need exactly 1)")
bak = PATH + ".orig_v104hdump2"
if not shutil.os.path.exists(bak):
    shutil.copy2(PATH, bak)
open(PATH, "w", encoding="utf-8").write(src.replace(ANCHOR, REPL, 1))
py_compile.compile(PATH, doraise=True)
print("PATCH2-OK (backup .orig_v104hdump2)")
