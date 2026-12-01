#!/usr/bin/env python3
"""V104-HDUMP patch: allow extract_hidden_states on models without the
EAGLE3 aux interface (glm5next hybrid). 3 surgical sites, all conditioned
on (method == extract_hidden_states AND model lacks SupportsEagle3) so the
upstream aux path (deepseek_v32 / the 6+2 producers) is untouched.
Backups: <file>.orig_v104hdump ; verification: anchor found exactly once.
Run INSIDE the 96 container: python3 /data/v104/patch_v104_hdump.py
"""
import py_compile
import shutil

SITES = [
    # (path, anchor, replacement)
    (
        "/vllm-workspace/vllm/vllm/v1/worker/gpu_model_runner.py",
        # site 1: the startup interface check
        "    def _setup_eagle3_aux_hidden_state_outputs(self) -> None:\n"
        "        if not self.use_aux_hidden_state_outputs:\n"
        "            return\n"
        "\n"
        "        if not supports_eagle3(self.get_model()):\n",
        "    def _setup_eagle3_aux_hidden_state_outputs(self) -> None:\n"
        "        if not self.use_aux_hidden_state_outputs:\n"
        "            return\n"
        "\n"
        "        # [V104-HDUMP] extract_hidden_states on a model without the\n"
        "        # EAGLE3 aux interface (e.g. glm5next hybrid): the dummy\n"
        "        # ExtractHiddenStatesModel draft caches the MAIN post-norm\n"
        "        # hidden states supplied by the runner's extract branch —\n"
        "        # no model-side aux capture needed. Skip check + layer setup.\n"
        "        if (\n"
        "            self.speculative_config is not None\n"
        "            and self.speculative_config.method == \"extract_hidden_states\"\n"
        "            and not supports_eagle3(self.get_model())\n"
        "        ):\n"
        "            return\n"
        "\n"
        "        if not supports_eagle3(self.get_model()):\n",
    ),
    (
        "/vllm-workspace/vllm/vllm/v1/worker/gpu/model_runner.py",
        # site 2: the load-time aux layer setup
        "            if self.use_aux_hidden_state_outputs:\n"
        "                assert self.speculative_config is not None\n"
        "                set_eagle3_aux_hidden_state_layers(self.model, self.speculative_config)\n",
        "            if self.use_aux_hidden_state_outputs:\n"
        "                assert self.speculative_config is not None\n"
        "                # [V104-HDUMP] same bypass as _setup_eagle3_aux_hidden_state_outputs\n"
        "                _v104_skip = (\n"
        "                    self.speculative_config.method == \"extract_hidden_states\"\n"
        "                    and not supports_eagle3(self.model)\n"
        "                )\n"
        "                if not _v104_skip:\n"
        "                    set_eagle3_aux_hidden_state_layers(self.model, self.speculative_config)\n",
    ),
    (
        "/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py",
        # site 3: the extract branch aux requirement
        "            if not self.use_aux_hidden_state_outputs or aux_hidden_states is None:\n"
        "                raise ValueError(\n"
        "                    \"aux_hidden_states are required when using `extract_hidden_states`\"\n"
        "                )\n",
        "            if aux_hidden_states is None:\n"
        "                # [V104-HDUMP] model without the EAGLE3 aux interface\n"
        "                # (see _setup_eagle3_aux_hidden_state_outputs bypass):\n"
        "                # feed the MAIN post-norm hidden states (the final\n"
        "                # decoder output) as the single extraction stream.\n"
        "                aux_hidden_states = [hidden_states]\n"
        "            if not self.use_aux_hidden_state_outputs:\n"
        "                raise ValueError(\n"
        "                    \"aux_hidden_states are required when using `extract_hidden_states`\"\n"
        "                )\n",
    ),
]


def main():
    for path, anchor, repl in SITES:
        src = open(path, encoding="utf-8").read()
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"ANCHOR-FAIL {path}: found {n}x (need exactly 1)")
        if "[V104-HDUMP]" in src and anchor not in src:
            print(f"already patched: {path}")
            continue
        bak = path + ".orig_v104hdump"
        if not shutil.os.path.exists(bak):
            shutil.copy2(path, bak)
        open(path, "w", encoding="utf-8").write(src.replace(anchor, repl, 1))
        py_compile.compile(path, doraise=True)
        print(f"PATCHED-OK {path} (backup .orig_v104hdump)")
    print("ALL-SITES-DONE")


if __name__ == "__main__":
    main()
