#!/usr/bin/env python3
"""V104-HDUMP patch #3: forward-output unpack sites.
glm5next returns a plain tensor; with use_aux=True the runner unpacks it as
an (hidden, aux) tuple -> "too many values to unpack (expected 2)".
Fix: a _v104_extract_no_eagle3 flag (set in load_model's patch-2 bypass)
guards both unpack sites; aux stays None and the extract branch's fallback
feeds the main hidden states to the dummy drafter.
Run INSIDE the 96 container: python3 /data/v104/patch_v104_hdump3.py
"""
import py_compile
import shutil

PATH = "/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py"

SITES = [
    # flag set where patch-2 already computes the condition
    (
        "                if not _v104_supports_eagle3(self.model):\n"
        "                    should_configure_aux_hidden_states = False\n",
        "                if not _v104_supports_eagle3(self.model):\n"
        "                    should_configure_aux_hidden_states = False\n"
        "                    self._v104_extract_no_eagle3 = True\n",
    ),
    # site A: real execute path post-process (~2618)
    (
        "            aux_hidden_states = None\n"
        "            if self.use_aux_hidden_state_outputs:\n"
        "                hidden_states, aux_hidden_states = hidden_states\n",
        "            aux_hidden_states = None\n"
        "            # [V104-HDUMP] plain-tensor forward output (no aux tuple)\n"
        "            if self.use_aux_hidden_state_outputs and not getattr(\n"
        "                self, \"_v104_extract_no_eagle3\", False\n"
        "            ):\n"
        "                hidden_states, aux_hidden_states = hidden_states\n",
    ),
    # site B: dummy/profile run (~4283)
    (
        "            if self.use_aux_hidden_state_outputs:\n"
        "                hidden_states, _ = outputs\n"
        "            else:\n"
        "                hidden_states = outputs\n",
        "            # [V104-HDUMP] plain-tensor forward output (no aux tuple)\n"
        "            if self.use_aux_hidden_state_outputs and not getattr(\n"
        "                self, \"_v104_extract_no_eagle3\", False\n"
        "            ):\n"
        "                hidden_states, _ = outputs\n"
        "            else:\n"
        "                hidden_states = outputs\n",
    ),
]

src = open(PATH, encoding="utf-8").read()
for i, (anchor, repl) in enumerate(SITES):
    n = src.count(anchor)
    if n != 1:
        raise SystemExit(f"ANCHOR-FAIL site {i}: found {n}x")
    src = src.replace(anchor, repl, 1)
bak = PATH + ".orig_v104hdump3"
if not shutil.os.path.exists(bak):
    shutil.copy2(PATH, bak)
open(PATH, "w", encoding="utf-8").write(src)
py_compile.compile(PATH, doraise=True)
print("PATCH3-OK (backup .orig_v104hdump3)")
