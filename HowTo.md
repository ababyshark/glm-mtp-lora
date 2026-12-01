# HowTo — 从 clone 到训练 / serving 验收

> 环境权威 = `deps.json`；仓库布局 = `README.md`；本文 = 操作顺序手册。
> 栈：dspark 系容器（aarch64）+ CANN 9.1.0 + 16×Ascend910B 单机 TP16。

---

## 1. 安装

### 1.1 容器与 NPU 栈
```bash
# dspark 系容器内，CANN 运行时（toolkit + nnal/atb）
source /mnt/share_space/l00840580/env.sh          # cann-9.1.0

python3 -m venv /root/venv_v10 && source /root/venv_v10/bin/activate
pip install torch==2.10.0+cpu torch_npu==2.10.0.post4 \
    transformers==5.14.1 safetensors numpy pyyaml pytest
```
版本以此处为准（出处见 `deps.json` §version_baseline_provenance）。

### 1.2 Megatron-Core 0.18.2 源码树（非 pip）
```bash
# upstream Megatron-LM，checkout 到 0.18.2 线的 571370c82
git clone https://github.com/NVIDIA/Megatron-LM.git /root/mcore0182-src
cd /root/mcore0182-src && git checkout 571370c82
export PYTHONPATH=/root/mcore0182-src            # v10 全部脚本经此注入
```

### 1.3 LlamaFactory 源码树（非 pip）
```bash
git clone https://github.com/hiyouga/LlamaFactory.git $LF_TREE
cd $LF_TREE && git checkout 4759a8de             # 上游基线，先打补丁（§2）
export LF_SRC=$LF_TREE/src                       # v10_data.py 运行时注入
export DISABLE_VERSION_CHECK=1                   # 必须（LF 钉 transformers<=5.8）
```

### 1.4 serving 机
vllm-ascend 0.30（BF16 无量化）——仅评测/rollout 需要，训练机可不装。

---

## 2. 打补丁

两棵源码树各有一个补丁，详见 **`patch/README.md`**（内容/来源/md5/已知边界）：

```bash
# mcore：MLA DPA 签名(k_channels/v_channels) + schedules×3 cuda→NPU（昇腾必需）
cd /root/mcore0182-src && patch -p1 --dry-run < $REPO/patch/mc0182_dpa_k_channels.patch
cd /root/mcore0182-src && patch -p1 <           $REPO/patch/mc0182_dpa_k_channels.patch

# LlamaFactory：trl>=1.0 兼容 + glm53 模型/模板注册面（glm5_next_text 模板来源）
cd $LF_TREE && patch -p1 --dry-run < $REPO/patch/llamafactory_4759a8de_to_83788da4.patch
cd $LF_TREE && patch -p1 <           $REPO/patch/llamafactory_4759a8de_to_83788da4.patch
```

注意：V10 对 mcore 的另外两处修复（MTP 输入 no-roll、MTP checkpoint
padding_mask 签名）是**代码内运行时 monkeypatch**（`scripts/v10/v10_mtp.py`），
无需树补丁。

---

## 3. 数据准备

训练语料本体不入库（`.gitignore`），md5/路径/分布记录在 `deps.json` §data_and_eval。

### 3.1 训练集（cmb_eagle_30k）
- 30000 行 sharegpt 格式 jsonl（数学应用题 + 通用 QA，中 34% / 英 66%）
- 权威副本：`/mnt/share_space/l00840580/mtp_git/lf_glm53_qlora_mtp/data/lf_data/cmb_eagle_30k.jsonl`
- 数据目录约定：`--yaml` 的 `dataset_dir` 指向的目录必须同时含
  语料 jsonl 和注册文件 `dataset_info.json`：

```json
{
  "cmb_eagle_30k": {
    "file_name": "cmb_eagle_30k.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "conversations"},
    "tags": {"role_tag": "from", "content_tag": "value",
             "user_tag": "human", "assistant_tag": "assistant"}
  }
}
```

### 3.2 换自己的数据集
① 同格式生成 `<name>.jsonl`；② `dataset_info.json` 加同名条目；
③ `configs/glm53_v10_train.yaml` 改 `dataset: <name>`。
`load_lf_data` 只读 `dataset / dataset_dir / template / cutoff_len /
preprocessing_num_workers` 五个键。

### 3.3 模型与评测数据
| 用途 | 位置 | 说明 |
|---|---|---|
| tokenizer | yaml `model_name_or_path`（默认 `/root/serve_v101_cp100`） | 只取 tokenizer 文件 |
| 训练权重（fill） | `V10_VENDOR_DIR` | GLM-5.3-Flash-BF16 vendor 目录 |
| 382 评测 prompts | 源仓 `reports/v10_eval382/`（三组 197/98/87） | md5 见 deps.json，组间零重叠 |

---

## 4. 自检（训练前）

```bash
python3 -m py_compile scripts/v10/*.py                 # 语法
python3 -m pytest scripts/v10/tests -q                 # CPU 子集应全绿
```
已知限制：**未装 megatron 的机器**全量跑会有 mcore 子集 ERROR + 5 例
失败（dist 泄漏后 `_kl_chunk` 走 megatron 路径）——训练机上全绿，判据见 README。

---

## 5. 启动训练

```bash
bash deploy/launch_v102_train_34.sh   # V10.2 配方，1000 步，CP@100
bash deploy/launch_v102_train_40.sh   # V10.2 .40 臂（MTP LR 1e-5 / draft-CE 0）
bash deploy/launch_v103_train_34.sh   # V10.3 单变量臂，100 步（冻结面+全词表 KL）
```

- launcher 自推导仓库根；可覆盖 env：`PY`（venv python）、`PYTHONPATH`
  （mcore 树）、`V10_VENDOR_DIR`、`V10_OUTPUT_DIR`
- 配方全部经 `GLM53_*` env 注入（逐项见 `deps.json` §key_env）；
  对照臂的数据/seed/order 严格一致（单变量纪律）
- 日志：`logs/<launcher名>.log`；checkpoint：`<output-dir>/cp{N}_rank{rank}.pt`

### 5.1 运行中监控
```bash
python3 scripts/v10/check_train_log.py logs/v102_train_34.log          # 信号分级 CRITICAL/WARN/INFO
python3 scripts/v10/check_train_log.py logs/v102_train_34.log --json   # 机器可读
```
启动后先跑一次 Step0 锚点，此后每 10 步的 EVAL-FIXED 行看**趋势**：
```bash
torchrun --nproc_per_node=16 scripts/v10/eval_step0_baseline.py \
    --yaml configs/glm53_v10_train.yaml        # 见该文件 docstring
```

---

## 6. 导出 serving 目录

```bash
python3 scripts/v10/v10_export_serving.py <rank_shard_dir> <out_dir>
# env: V10_TP=16（默认）、V10_VENDOR_DIR、GLM53_LORA_RANK/ALPHA（16/32）
```

- 原理 = fill 的逆运算：vendor 拷贝 + LoRA 合并 + MTP 子树替换；
  每张量写前 assert 形状 == vendor 目标
- **out_dir 必须放 NFS**（容器 rootfs 会 100% 满，事故陷阱）；
  未修改文件保持 symlink 进 vendor（symlink farm）
- V10.3 起：CP 中缺失键 = 冻结键 = 保训练基值（export 自动跳过并打印清单）

---

## 7. serving 验收（北极星 K̄）

```bash
bash deploy/run_serve_v103.sh    # vllm-ascend serve + 382 三组 bench
python3 scripts/bench_acceptance.py   # A/B 验收（baseline vs CP）
```

- 协议：TP16 / K=5 / seed 1024 / greedy（确定性接受率）
- prompts 目录 env：`V10_BENCH_PROMPTS_DIR`（默认指向源仓 v10_eval382）
- 判据锚点（deps.json §baseline_anchors）：base **K̄=3.521**；V10.1 2.34–2.43；
  V10.3 目标 **3.15–3.28**。所有"有效性"结论只认 serving K̄

---

## 8. 故障排查速查

| 症状 | 首查 |
|---|---|
| fill 报 vendor 键缺失 | `V10_VENDOR_DIR` 是否指向真 BF16 目录 |
| 训练步 mtp-grads=0 | MTP checkpoint 输入 detach 陷阱（已在 v10_trainer 修复，勿回退） |
| 训练无效但探针"改善" | 探针只测训练目标自身——以 serving K̄ 为准（V10_TRAIN §11.5） |
| 容器盘满 | rootfs 陷阱：serving/导出目录一律 NFS + symlink |
| 任何异常信号 | `check_train_log.py`（每条信号对应一次真实事故） |

---

## 9. V10.4 — .95 单机全流程（2026-11-24）

机器 = 10.100.1.95（ceph-node3，16×Ascend910B 双 die = 8 卡 16 设备），
容器 `glm-5.3-train`，全部数据在 **/data/v104**（3.5T NVMe）。V10.4 =
MTP-only 链式 CE（设计 `docs/V10.4_PLAN.md`），基座 = w8a8-spec 反量化。

### 9.1 一次性准备（已完成，勿重跑）

```bash
# mcore 0.18.2 + 补丁（ghfast.top 代理下载，CRLF 陷阱 tr -d "\r"）
ls /data/v104/mcore0182-src/megatron/core/__init__.py
# 反量化 vendor（含键名归一：forget_gate 嵌套 + hc 平铺 + MTP embed/head 跳过）
docker exec glm-5.3-train python3 /data/v104/glm-mtp-lora/scripts/v10/v10_dequant_vendor.py \
    --src /mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec --out /data/v104/vendor_bf16
# 数据窗口化（响应对齐，153,264 窗）
docker exec glm-5.3-train python3 /data/v104/glm-mtp-lora/scripts/v10/v10_data_arrow.py prep \
    --src /mnt/cephfs/datas/200k_glm5.3_flash_seq128k_dataset_15w \
    --out /data/v104/data_win4096 --window 4096
```

注意：`/mnt/cephfs/weight/GLM-5.3-Flash`（无后缀那个）是 **128×128 组量化
导出**（码 + weight_scale_inv），不是真 BF16——只能当键名对照，数值别用。

### 9.2 门禁（顺序不可换）

```bash
cd /data/v104/glm-mtp-lora/scripts/v10
export V10_VENDOR_DIR=/data/v104/vendor_bf16 PYTHONPATH=/data/v104/mcore0182-src
# ① NPU 冒烟（1 卡，4 层截断 + fill + 真文本前向）
python3 -m torch.distributed.run --nproc_per_node=1 npu_smoke.py --layers 4
# ② 语义 CE 门禁（TP16 全模型，CE 均值须落 [1.5, 5.0]）
python3 -m torch.distributed.run --nproc_per_node=16 launch_ce_gate.py --seq 1024
```

### 9.3 启动训练

```bash
docker exec glm-5.3-train bash /data/v104/glm-mtp-lora/deploy/launch_v104_train_95.sh
# 500 步 CP@50 → /data/v104/saves_v104；日志 logs/v104_train_95.log
# 关键 env（launcher 已钉）：MTP_ONLY=1 CHAIN_CE=1 MTP_STEPS=5 BETA=0.6
# TV_W=0（Arm CE 先行）MTP_LR=1e-5；KL/agree/margin/draft 全 0
# 监控：cce=(逐步链式 CE) cacc=(逐步 argmax 命中) tv=
```
陷阱：容器环境**预设了 CANN 的 PYTHONPATH**——launcher 里 mcore 路径
必须用独立 `MCORE` 变量（`${PYTHONPATH:-...}` 的默认值不会生效），
且导出时 mcore 在前、CANN 路径保留在后。

launcher 自带 NPU 互锁（npu-smi 8 卡全闲才启动）。**生产 serve 状态**：
worker 已死（11/08 起僵尸 VLLM::Worker_TP），master 在 .74；若其拉起新
worker 会占卡，训练日志/互锁会显式失败，不静默竞争。

### 9.4 缝合导出 → serving

```bash
docker exec glm-5.3-train python3 /data/v104/glm-mtp-lora/scripts/v10/v10_stitch_mtp.py \
    /data/v104/saves_v104 /data/v104/serve_v104 --step 500
# 原理：原始 w8a8-spec symlink farm + 仅重写含 layers.45.* 的 shard
#（W8A8 张量字节不变，MTP=FLOAT 值替换）；manifest + 逐张量 verify
```

serving 在 `vllm_ascend_0.30.0` 容器（vllm 0.30.0 + vllm-ascend
0.30.0rc1，deepseek_mtp K=5）；K̄ 从 spec-decode 日志统计；prompt 源
`/mnt/cephfs/datasets/val_data/val_3k.csv`（chenhao 的 val 集，本机有）。

## 10. V10.5 — MTP-LoRA 臂（2026-11-26，RFC-20261126-001 §1.2）

语义：`GLM53_V10_MTP_LORA=1` = **只训 MTP 层的 LoRA adapter**（与
`GLM53_V10_MTP_ONLY=1` 全参臂互斥，trainer 内 SystemExit 强制）。
backbone 与 MTP 基座全冻结，可训面 = `mtp.*.lora_A/lora_B`
（6 目标：eh_proj + q_b/kv_b/o_proj + 共享专家 fc1/fc2；路由专家默认
排除）。B 零初始化 ⇒ step0 = vendor MTP 逐位（K̄ 3.521 起点）；
优化器内存 ~0.3-1G/卡（对照全参 7.7G/卡 = run-21 的死因）。

```bash
# 训练（复用 9.3 的 launcher，覆盖两个 env 即可）：
docker exec glm-5.3-train bash -c \
  'GLM53_V10_MTP_ONLY=0 GLM53_V10_MTP_LORA=1 GLM53_V10_MTP_LORA_LR=1e-4 \
   bash /data/v104/glm-mtp-lora/deploy/launch_v104_train_95.sh'
# 注意：MTP_LR(全参组 lr) 在本臂不生效（无全参组）；adapter lr 走
# MTP_LORA_LR（默认 1e-4 = 老线 MTP-LoRA 10× 惯例）。
# h-dump 数据可用时加：GLM53_V10_H_QUEUE=/mnt/cephfs/v104_hqueue
#（loader 已兼容真实文件形状 (S,1,H)，2026-11-26 实测 10/10 接受；
#  任何缺文件/校验失败自动回退 inline teacher，训练不中断）
# 日志锚点：'mode=native mtp-lora+chain-ce'、
# 'trainable: ... LoRA XX.XM/12t + MTP 0.0M/0t ... [V10.5 mtp-lora...]'

# 缝合导出：命令与 9.4 完全相同——stitch 检测到 CP 里的 .lora_A 键会
# 自动先 merge（scale·B_r@A_r 折进 FLOAT 张量）再走原流程：
docker exec glm-5.3-train python3 /data/v104/glm-mtp-lora/scripts/v10/v10_stitch_mtp.py \
    /data/v104/saves_v104 /data/v104/serve_v105 --step 500
# 日志锚点：'V10.5 mtp-lora merge: 6/6 targets' + 每目标 delta_norm；
# 未适配张量（norms/router/a-side/288 路由专家）自动保留 vendor 值。
```

新旋钮登记（`GLM53_V10_MTP_LORA` 系）：
- `GLM53_V10_MTP_LORA`（0/1，默认 0）：MTP-only-LoRA 模式开关；
- `GLM53_V10_MTP_LORA_LR`（默认 1e-4）：adapter 学习率（铁律⑤的
  "学生即 adapter"读法）；
- 复用现有：`GLM53_V10_LORA_R/ALPHA`（r=16 α=32 → scale=2；**stitch
  侧 alpha 必须与训练一致**，r 自 CP 形状读取）、`GLM53_V10_LORA_TARGETS`
  （逗号后缀表，覆盖默认 6 目标）、`GLM53_V10_LORA_EXPERTS=1`
  （把 288 路由专家也纳入 adapter 面，内存↑、路由稳定性风险自负）。

单测（CPU，无需 NPU；.95 容器实测 9/9 通过）：
```bash
docker exec glm-5.3-train bash -c \
  'cd /data/v104/glm-mtp-lora && PYTHONPATH=/data/v104/mcore0182-src:$PYTHONPATH \
   python3 -m pytest scripts/v10/tests/test_v10_mtp_lora.py -q'
```

K̄ A/B 验收（§7 协议，vllm-ascend，**唯一判定量具**；V10.5 复用零改动）：```bash
# 0) 停 h-dump 教师服务（8460，占 16 die）——同一决策解锁训练+验收
# 1) base 复现标定（防环境漂移：h-dump 线动过 .95 的 vllm 文件，补丁
#    虽然条件互斥，重测一次便宜）：
bash deploy/run_serve_v103.sh /mnt/cephfs/weight/GLM-5.3-Flash-w8a8-spec v105base
#    期望复现 K̄≈3.521（382 三组，seed 1024 greedy TP16 K=5）
# 2) Arm-1 训练 → 缝合出 /data/v104/serve_v105 后：
bash deploy/run_serve_v103.sh /data/v104/serve_v105 v105cp
# 3) A/B：bench_acceptance 日志对比（标签 v105base_* vs v105cp_*）
```
torch 直推在本线**不是验收路径**：① 数值不对齐（mcore bf16 vs vllm
W8A8 核，接受率本身依赖数值）；② 引擎语义不可复制（spec-decode 调度
在引擎里，自研=重写引擎）；③ 速度陷阱（h-dump 战史：mcore 前向
~1% MFU，103min/131k 行，vllm 同样 prefill ~10s）。它的合法角色只有
两个：训练内 cce/cacc 免费代理曲线（已内建），merge 数学的单测
（已锁死）。

陷阱备忘（RFC §1.2 实现记录备案）：adapter 是 rank-local 的（A/B 副本
同种子初始化、各 rank 梯度独立、无跨 rank 同步），merge 必须逐 rank
用 `B_r@A_r`；另：若手工改 `v10_trainer` 的优化器分组，注意
`mtp.*.lora_*` 对 `"lora_" in n` 与 `n.startswith("mtp.")` 双谓语命中，
分组必须互斥（AdamW 拒绝重复参数）。

**再同步 .95 陷阱（2026-11-26 实录）**：h-dump loader 补丁
（`_load_h_dump`/`row_ids`）是**直接打在 .95 部署副本**上的，本地仓库
只存 patch 脚本（`scripts/v10/patches/patch_v104_loader.py`）——任何
`v10_trainer.py` 本地→.95 的同步都会**静默抹掉该补丁**。同步后必须
重跑 `docker exec glm-5.3-train python3 /data/v104/patch_v104_loader.py`
（幂等：已打过的站点自动跳过；锚点不匹配会响亮失败），再跑
`/data/v104/test128_hdump.py`（128/128 门）确认。当前 .95 状态：
MTP-LoRA + loader 补丁共存，128/128 + test_v10_mtp_lora 9/9 双绿。
