# RFC-20261126-001：MTP 层 LoRA 微调调研 —— 框架支持现状 + SpecForge DMTP 评估 + 支持成本

> 状态：v1.1 调研记录（2026-11-26 成文；同日 §1.2 代码落地——见该节"实现记录"）。
> 用户裁决（本会话）：本轮方向 = **对 GLM-5.3-Flash 的 MTP 层做 LoRA 微调，LoRA 不应用到主模型**。
> 问题链（四问）：① MTP 层如何微调（外部实践）；② 有没有框架直接支持；
> ③ SpecForge 的 DMTP 能否用于本场景（能否跑起来 + 有无收益）；④ 若要支持需多少工作量。
> 关联：`docs/V10.4_PLAN.md`（环境事实与缝合契约）、`docs/V10.4_HDUMP_VLLM_DESIGN.md`
> （h-dump 线现状）、`scripts/v10/v10_lora.py`（现有 LoRA 机制）、
> `scripts/v10/v10_trainer.py:501-536`（build_trainable / MTP_ONLY）。

---

## 〇、环境事实摘要（继承 V10.4 实测，2026-11-25 状态）

| 项 | 事实 |
|---|---|
| 机器 | .95 ceph-node3，16×Ascend910B（8 卡×2 die = 16 设备，TP16），64G HBM/卡（预算 61.27G），RAM 1005G |
| 容器 | `glm-5.3-train`：Python 3.12.16 / torch 2.10.0+cpu / torch_npu 2.10.0.post7 / CANN 9.2.1 / transformers 5.14.1 / mcore 0.18.2（源码树注入）/ vllm-ascend 0.30 |
| 权重 | `GLM-5.3-Flash-w8a8-spec`（316G，84 shards）：backbone 36468 个 W8A8 张量（per-channel 对称，offset 全零）；**MTP layers.45 全部 891 张量 FLOAT（BF16/F32，未量化）**——LoRA merge 可直接表达的关键 |
| 训练底座 | w8a8 一次性确定性反量化 → BF16 vendor（`/data/v104/vendor_bf16`），teacher 冻结 no_grad |
| 数据 | chenhao 200k seq128k（86 arrow shard，36G，15 万行；schema = input_ids/loss_mask/seq_len；mask 密度 1.1%，回复段在行尾） |
| Loss | β=0.6 / K=5 链式 masked fp32 CE（chenhao 对齐）；TV 旋钮已设计未启用 |
| 北极星 | vllm-ascend 投机解码（deepseek_mtp，K=5）前缀接受长度 K̄；base = 3.521 |
| 现状 | run-21 死于第二十炸（MTP 头 DSA 反传 2G 瞬态 + 57.93G 保留图 > 61.27G 顶）；h-dump 数据线全通（95:8460 健康，131K 整窗 26s/窗）；dump 吞吐方案（A 流水 22-26 天 / B 真长截断 9-15 天）待用户裁决 |
| MTP 层本体 | 单层 layers.45：enorm/hnorm/eh_proj（e(t)\|h(t) 融合）→ 内层残差层（DSA + MoE 288 专家 topk8）→ final_layernorm；embed/lm_head 与主模型共享（冻结）。全层 ~7.4B 参数；TP16 下每卡 480.5M / 599 张量，**~94% 在 288 个路由专家** |

---

## 一、MTP 层 LoRA 方案要点（结论先行）

### 1.1 缝合路径完全兼容（核心判断）

V10.4 §1.2 反对 LoRA 的理由（backbone 的 LoRA delta 无法表达进 w8a8 serving）**只适用于
backbone LoRA**。MTP 的 891 张量在 w8a8-spec 里本来就是 FLOAT——训练后做一次确定性合并
（`W ← W + scale·B·A`，rank 局部可算：column 目标 A 复制/B 分片、row 目标 A 分片/B 复制，
两模式 `B@A` 恰落在本地分片形状上），再走现成 `v10_stitch_mtp.py` 重写 16 个 shard。
**backbone 分毫不动，缝合契约零改动。**

### 1.2 代码落点（与现状的差异）

- `v10_lora.py:88` 现在明确排除 mtp 命名空间（`if "mtp" in name or "indexer" in name: continue`）；
  `v10_trainer.py:515` 的 `GLM53_V10_MTP_ONLY=1` 分支直接跳过 `apply_lora`。
- 新模式（例 `GLM53_V10_MTP_LORA=1`，语义 = MTP_ONLY + adapter-only）：
  - 注入对象 = `apply_lora(model.mtp)`（MTP 块在 decoder 之外），名字过滤改 `mtp.layers.*`；
  - 目标模块 = **eh_proj（e/h 融合门，MTP 专属入口）** + DSA 注意力投影 + 共享专家 fc1/fc2
    （= DEFAULT_TARGETS 的 mtp 作用域镜像）；
  - 路由专家默认排除（沿用设计契约：路由稳定性 + adapter 数量；`LORA_EXPERTS` 旋钮保留）；
  - norms/router 沿 V10.3 冻结旋钮；embed/lm_head 共享冻结（speculators 同款）；
  - hook 式注入的既有优点全保留：fill/stitch 台账键名零破坏、B 零初始化 = step0 逐位等于
    vendor MTP、adapter 自动进 named_parameters/优化器/CP；
  - 导出 = stitch 前加一步 merge（确定性矩阵加法）。

**实现记录（2026-11-26 晚，v1.1 补录）**——§1.2 方案已全部落地，改动四文件：

- `v10_lora.py`：`apply_lora(..., scope="mtp")` 新作用域；`MTP_TARGETS = DEFAULT_TARGETS
  + eh_proj`；名字过滤双拼法（mtp-root `layers.0.*` / 全模型 `mtp.layers.0.*`），mtp-root
  拼法仅当传入根自带 MTP 标记（eh_proj/mtp_model_layer）才被信任——decoder 误传 = 响亮 0，
  由 trainer 的 0-target 断言转成报错。默认 decoder 路径逐字节不变。
- `v10_trainer.py`：`GLM53_V10_MTP_LORA=1` 分支（与 MTP_ONLY 互斥 → SystemExit）；
  链式 CE 门槛放行（mtp_only OR mtp_lora）；**顺手修掉一个真雷**——优化器分组
  `lora_master`/`mtp_master` 谓语对 `mtp.*.lora_*` 双重命中（AdamW 拒绝重复参数），
  改互斥划分；新旋钮 `GLM53_V10_MTP_LORA_LR`（默认 1e-4 = 老线 MTP-LoRA 10× 惯例 +
  LoRA 标准实践，B 零初始化需要大 lr）；trainable 计数打印同步互斥化。
- `v10_stitch_mtp.py`：merge 前置 `_merge_mtp_lora`（CP 含 `.lora_A` 键时自动触发）——
  把 `scale·B_r@A_r` 折进 vendor FLOAT 张量、物化 per-rank mcore 布局基座权重，之后
  stitch 流程原样跑；r 从 CP 的 B 形状自读（自描述），alpha 复用
  `GLM53_V10_LORA_ALPHA`；共享专家/路由专家循环加缺失守护（未适配/冻结 = 保留
  vendor 值）；manifest 新增 `mtp_lora` 审计块（merged 目标 + per-target delta 范数）。
- `tests/test_v10_mtp_lora.py`（新增 9 例，CPU world=1）：目标集/双拼法/误用守卫/
  B=0 逐位等价/梯度仅达 adapter/merge=hook 数学等价/TP=2 分片含共享 fc1 交错/
  build_trainable 分支与互斥。

**实现期发现（写死在代码注释里，此处备案）**：adapter 是 rank-local 的——A/B 副本
同种子初始化但各 rank 梯度不同、训练器无任何跨 rank 同步，step≥1 后副本漂移；
merge 必须用每 rank 自己的 `B_r@A_r`（不能断言跨 rank 相等）。§1.1 的"A 复制/B 分片"
描述指初始化语义；数学上 rank-local 增量仍恰好落在本地分片形状上，结论不变。
（.95 容器 `glm-5.3-train` 实测：test_v10_mtp_lora 9/9 通过。）

### 1.3 数值账

- ✅ 优化器内存：全参 480.5M/卡（fp32 master + Adam m/v ≈ 7.7G/卡）→ r=16 非专家目标
  约 20-60M 参数（≈0.3-1G）——对 run-21 型内存贴顶是实打实余量；
- ✅ 反漂移：LoRA 约束更新直接针对 V10.1/V10.2 失败根因（§11.6 窄域全参覆写 → 灾难性
  遗忘；bisect 定罪 MTP 训练产物）；B 零初始化保证起点 = vendor MTP（K̄ 3.521 的权重）；
- ✅ CP 体积 ~1G/次 → 几十 MB；
- ⚠️ 不提速：单步瓶颈在链式 CE + 反传 + teacher（h-dump 线解决），LoRA 不改变步时；
- ⚠️ 容量风险：排除路由专家后适配面 ~30M/卡；若需拼容量，`LORA_EXPERTS=1` 或调大 r 作单变量臂。

### 1.4 实验路线（沿用单变量纪律）

- Arm-1 = MTP-LoRA + 纯链式 β-CE（chenhao 对齐臂）；
- Arm-2 = 同配置 + KL 或 TV 锚（G-MTP distill-only / LK-loss 依据，`TV_W` 0.5-0.9 取一点）；
- 判据 = 缝合后 serving K̄ vs base 3.521；锚点 = chenhao step494；诊断用 argmax-agree（对主头 argmax 口径）。

### 1.5 仓库内 MTP-LoRA 历史检索（2026-11-26 补录：`grep (?i)lora` 全 docs/ + HowTo.md）

**结论：仓库内存在 MTP-LoRA 先例（老线），但没有任何文档设计过"只针对 MTP 层的
LoRA（主模型完全冻结）"这个精确形态。**

**发现 1 — 老线（V3-V5，lf_glm53_qlora_mtp，W4A8 GLM-5.3 78 层）有 MTP-LoRA 完整设计与实测：**

- `docs/RFC-20261113-001.md` §8.2 / ADR-10（参数参与矩阵）：MTP 块（layers.78）=
  **11 个 fp32-master 全参张量（~1.043B，其中 shared_head.head 即 lm_head 952M 占 89%）**
  + **self_attn.q_b_proj / o_proj 上挂 LoRA r16 α32（fp32 master，合计 ~0.66M，10× lr）**；
  另有 **base-LoRA（layers.60-77，54 组，~20M）联训**（freeze@50，GLM53_BASE_LORA_FREEZE_AT）；
  其余（indexer / 256 路由专家 / shared_experts / q_a、kv_a 侧投影）冻结。
- 环境旋钮名（历史）：`GLM53_MTP_LORA=1`、`SKIP_MTP_LORA`、`GLM53_BASE_LORA_FREEZE_AT=50`。
- `docs/V5_TRAINING_PLAYBOOK.md`：V2 实验 = "V1 + MTP-LoRA(10x lr)"，纯 CE，cp240
  接受率峰值 2.134。
- `docs/OPS_MISTAKES_AND_RULES.md` §四：MTP-LoRA 的 **int8 部署地板** 实测——q_b_proj
  delta 1.26e-3 > 半格点 → 25,135/33.5M 权重生效 ✅；o_proj delta 2.14e-4 < 半格点
  9.2e-4 → **0/1.0 亿，serving=vendor** ❌（"训练了但部署表达不出来"）；及"成熟度
  探针"协议（增量 cos / 范数增长律 / 剂量-响应判噪）。
- **判定**：老线 MTP-LoRA 是**混合参与矩阵的组件**（MTP 上仅 2 个投影用 LoRA、
  11 张量全参、base 还有 LoRA 联训）——不是"只针对 MTP 层的 LoRA"。
- 老线 ↔ Flash 线两个关键差异要防混淆：① 老线 lm_head（shared_head.head）**可训**
  （占 89%），V10.4 Flash 线 draft head = 共享 lm_head **冻结**；② 老线 W4A8 的
  int8 部署地板问题在 Flash 线**不存在**（MTP 张量 FLOAT，merge 直接表达）。

**发现 2 — V10 线（本仓，GLM-5.3-Flash）无任何 MTP-LoRA：**

- `scripts/v10/v10_lora.py:88` 明确排除 mtp 命名空间（LoRA 只打 decoder backbone）；
- V10 ~ V10.3：backbone LoRA（259 目标）+ MTP 全参（7.4B/592 张量）；
- V10.4：`GLM53_V10_MTP_ONLY=1`，LoRA 全关，MTP 全参（每卡 480.5M/599 张量）；
- `docs/V10_EXPORT_SERVING.md` 的 LoRA 合并表（259 对）全部是 decoder 层，无 MTP 行。

**可迁移资产（老线 → 本方案）**：LoRA 注入对机制（q_b/o 目标选择、10× LR、fp32
master）、合并审计去量化域对账范式（`dequant(q')-dequant(q) ≈ B@A×(α/r)`；Flash 线
FLOAT 域直接对账更简单）、成熟度探针/剂量-响应判噪协议（可直接搬给 MTP-LoRA 臂做
"信号 vs 噪音"判读）。加上 V10.4 的缝合约束（backbone 必须冻结、MTP 张量 FLOAT），
拼装即 §1.2 方案——**该拼装形态是本 RFC 新设计，无文档先例**。

---

## 二、外部调研：MTP 层微调的公开实践

| 主题 | 结论 | 来源 |
|---|---|---|
| 标准范式 | convert → train → stitch：抽出原生 MTP 头 → 域数据微调（**只有 MTP 层可训，embed/lm_head 冻结共享**）→ 缝合回 checkpoint。方法学 = FastMTP（训练几何对齐推理几何、单头位置共享、自蒸馏数据） | speculators MTP 算法页；arXiv:2509.18362 |
| Loss | MTP 用自带多步 CE（忽略 `--loss-fn`），步权重 β^(k-1)/Σβ^j，默认 β=0.6（**与 chenhao `kv_sequence.py` 一致**）；可选家族 kl_div（默认）/ tv（1−α 直连接受率但冷启动梯度弱）/ nla（−log α 冷启动）/ lk_hybrid | speculators loss 文档；arXiv:2602.23881 |
| 域适配锚定 | G-MTP 的 "MTP Only (Distill Only)" 模式：冻结微调后的 target，**只用概率蒸馏（KL 到 target 分布）单独训 drafter**（PEFT/LoRA adapter，`mtp_loss_weight=1.0 + mtp_distillation_weight=1.0`）。与 V10 §11.6 教训（纯 CE 窄域 → K̄ 3.52→2.49）互证：draft 微调需要蒸馏锚 | arXiv:2611.25813 + google-research/gemma4-mtp-drafter-domain-adaptation |
| 冻结面/指标 | NeMo freeze-all-then-unfreeze-MTP；训练期指标 tau_sim 判据 = **与主模型自身 argmax 一致，而非 gold label**（主头不完美时两者不同）——与"K̄ 唯一真值、argmax-agree 诊断"同口径 | NVIDIA NeMo AutoModel MTP 配方 |
| 工程 | streaming/chunked CE（峰值 = chunk×V）+ block-sparse attention——本仓 chunked 全词表 CE + 掩码行选 + DSA 稀疏路径已对齐 | Nebius speculator 训练工程帖 |
| LoRA×spec 邻接前例 | NVIDIA Model-Optimizer PR#1060 = LoRA 挂 **base** 与 EAGLE 头协同（保真 KL + logits 概率 detach，AR 2.14→3.06）；sglang PR#28395 = serving 端 LoRA+NEXTN 兼容；**"LoRA 只挂 draft/MTP 头"的公开先例只有 G-MTP PEFT 域适配**，主流 MTP 头微调（speculators/NeMo/chenhao）均为全参 | 各 PR/paper |

---

## 三、框架支持现状：无直接支持（2026-11-26 核查）

**"GLM-5.3-Flash（glm5next）+ MTP 层单独 LoRA + 昇腾"精确组合：无任何框架开箱支持。**
三个过滤器取交集为空：

| 过滤器 | 砍掉的候选 | 留下的 |
|---|---|---|
| 架构族（glm5next：KDA/DSA + 超连接 + MoE MTP） | 主流框架只到 GlmMoeDsa（MLA+DSA+MoE+MTP）；HDUMP 文档实测"GlmMoeDsa 类装不下 Flash 权重，非前缀改名可解" | 仅 V10 自研（4654 行 + 2 个 mcore patch）与 chenhao speculators 深度 fork |
| 训练目标（MTP-only LoRA） | speculators train CLI 无任何 LoRA/PEFT 参数（全参数组逐项核对）；NeMo MTP 配方为全参 | G-MTP PEFT demo（Gemma4，非框架） |
| 硬件（昇腾 910B） | NeMo / MinT-VeRL-Megatron-LM / Model-Optimizer（CUDA/ROCm） | speculators（chenhao fork 已在昇腾 10 节点跑通）；SpecForge（Ascend 支持刚落地，见 §四） |

**邻接事实**：MinT/Mind Lab 2026-04 把 GLM5/GLM5.1（GlmMoeDsa 族）DSA+MTP+LoRA 全栈合进
VeRL / Megatron-LM / Megatron-Bridge / vLLM 上游（已抽验 vLLM PR #35077 真实且 2026-04-22
merged，DeepSeek V3.2/DSA LoRA 修复，Mind Lab 署名）——但目标族 ≠ Flash、栈 = NVIDIA、
LoRA 语境 = 全模型 LoRA（MTP 为辅助 loss 路径），非 MTP-only。

**两条现实路径**：① V10 线最小自研改动（§1.2，推荐）；② chenhao speculators fork 加 LoRA 面
（TrainConfig 是 pydantic 字段式 schema，加参数易；TP 分片正确性 + 合并导出仍需自写，
`v10_lora.py` hook 机制可直接搬）。

---

## 四、SpecForge DMTP 专项评估

### 4.1 DMTP 是什么（纠正名字误会）

DMTP ≠ DeepSeek-MTP 训练。它是**混合 draft 架构**（SGLang/SpecForge 生态，Piggy Shen，
2026-10 发布、11 月 V1.5）：**原生 MTP 保持冻结**只出每轮首候选 T1（前缀验证下首 token 被拒
则整块作废；GLM/Qwen 类"native MTP 训得好"的模型首 token 接受率天然高）；**被训练的是
全新 DFlash/DFlash2 并行 draft**（出 T2–T7）+ conditioning adapter（把预测 T1 的 MTP 隐状态以
零初始化残差融进 T1 embedding）。产物 = 新 draft + 专用 serving 分支（Sylvan820/sglang-dmtp
fork；上游化双 PR 均 open 未合并——详见 §4.5）；发布 checkpoint 仅
Qwen3.6-27B / Qwen3.8-next-120B。

### 4.2 "能否跑起来"三环判定（2026-11-26）

| 环节 | 现状 | 判定 |
|---|---|---|
| 硬件 | ✅ **已通（本轮修正此前结论）**：SpecForge 有官方 Ascend NPU 端到端教程，16 卡 A3 64G 验证（与 .95 同级）：DFlash/DFlash2/EAGLE3.1 训练 + Mooncake 在线分离 + SGLang `--device npu --attention-backend ascend` capture/serving；910B3 EAGLE3.1 实测 1.31-1.38× 端到端加速；栈（CANN 9.1/torch_npu 2.10.0.post6 + SGLang c757c4bb）与本容器同族 | ✅ |
| 模型 | ❌ DMTP 训练/capture 显式只支持 **unquantized、单层、dense、Qwen3.5/Qwen3.6** 原生 MTP；"Unsupported families, **MoE MTP**, or missing weights **fail**"（fail-fast 非打折）。我们的 MTP = 288 专家 MoE + glm5next 族。SGLang 主线在 NVIDIA 上支持 GLM-5.3-Flash（PR #45072 NVFP4 KV / #50276 GLM-5 DSA+MTP on Hopper），但 Ascend × glm5next 组合零验证 | ❌ 硬失败 |
| serving 引擎 | ❌ DMTP 推理 = sglang-dmtp fork（CUDA 基点）× `--device npu` 交集零验证；上游化 PR #50270 **open 未合并、GPU 验证未完成、零性能数据**（§4.5）；我们的生产 serving 与 K̄ 北极星在 **vllm-ascend + deepseek_mtp**，vllm 侧无 DFlash/DMTP 引擎 | ❌ 双重不通 |

### 4.3 收益评估（就算闸全开）

- 官方数据（Qwen3.6-27B，GPU，SGLang）：GSM8K 接受长度 native MTP 4.373 → DMTP(D) 5.074
  （**+16%**）；vs DFlash +17.5%；首 token 接受率 +5.43-12.46pp。量级 = 中等、负载依赖
  （博客自认 chat 负载 DFlash 系不总赢 MTP；我们 382 用例 = 通用混合负载，落在不确定区）；
- DMTP 自述边界："benefit depends on the target's MTP quality and **the cost of the extra MTP
  step**"——NPU TP16 的 launch 开销经济学比 H100 更不利；
- 前置工程（glm5next × SGLang-Ascend capture + MoE MTP 训练面 + DMTP 引擎移植或换栈）
  配不上该收益量级。

### 4.4 能借走的三样东西

1. **capture 契约表述**：`anchor_post_norm_v1`（mtp_hidden 在 MTP final norm 之后/lm_head 之前；
   row 0 = padding 永不选；单文档；"T1 的 predictor state 是**生成它的**状态，不是**消费后**的"）——
   对照 h-dump 线 dec 契约做零成本交叉复核；
2. **零初始化残差的外部佐证**：DMTP V1.5 结论"zero-initialized residuals match direct fusion and
   favor continued fine-tuning"——与 v10_lora B 零初始化同哲学，写 RFC 可引为先例；
3. **首 token 机理互证**：首候选被拒 → 整块作废，与链式 β-CE β=0.6 前重加权互证；K̄ 提升杠杆
   在 k=1。

### 4.5 双 PR 深度核查（2026-11-26 晚补录，GitHub API 实查）

> 注意归属易对调：**#1067 = SpecForge 仓（训练侧）**，**#50270 = SGLang 仓（推理侧）**。
> 两 PR 合起来 = DMTP 上游化的"一条龙两半"。

| | [SpecForge PR #1067](https://github.com/sgl-project/SpecForge/pull/1067) | [SGLang PR #50270](https://github.com/sgl-project/sglang/pull/50270) |
|---|---|---|
| 标题/角色 | "Add plugin-based DMTP capture and training for Qwen3.6"（mtp_hidden capture + dmtp 训练策略） | "[Feat] spec: support DMTP speculative decoding"（DMTP 投机解码引擎） |
| 作者 | jiapingW（SpecForge **collaborator**） | Sylvan820（外部贡献者 = D-MTP 博客作者） |
| 状态 | **open 未合并**，dirty（等 rebase——基线 capture 插件已并入 main，collaborator 11-07 留言） | **open 未合并**，dirty，**CI lint 失败**（bot："cannot be merged until they pass"） |
| 时间线 | 11-02 提交 → 11-07 最后更新（挂 3 周+，0 review） | 11-13 提交 → 11-24 仍在推修（11 commits，0 人工 review） |
| 规模 | +1540/−22，27 文件 | **+4856/−55，31 文件** |
| 自测 | 260 单测 + 真权重 live 集成测试 ✅ | 5 个测试模块仅 2 个 CPU 级可跑（3 个 import 失败）；GPU 正确性 + CUDA graph 命中验证 **pending** |

**训练 PR（#1067）要点与自划边界**：capture 靠插件（不动 SGLang 源码）+ 冻结 MTP 在插件内
用 checkpoint 权重跑 PyTorch 原生实现（不调 SGLang 的 MTP draft worker）；DMTPDraftModel +
dmtp 策略；fusion 参数随 draft checkpoint 保存；修了 Qwen MTP attention 的 transpose bug
（token/head 轴混淆）+ causal SDPA 不物化二次掩码。三条硬边界：① 在线分离训练**未端到端
验证全生命周期**；② **"no trained-model quality or acceptance-rate evaluation is claimed"**
（HF checkpoint 的接受率数字来自 fork 私跑，不在 PR 验证链内）；③ scope 排除 DMTP 推理与
online colocated 训练。模型支持面再次钉死 = **unquantized、单层、dense Qwen3.5/3.6**。

**推理 PR（#50270）要点与红灯**：双锚 `[A, T1, MASK×6]` + 训练 residual 只加在 T1 embedding；
**复用 DFlash2 的 selector 与 target verifier**（DMTP 引擎 = DFlash2 的增量，非从零实现）；
**保留采样 T1 的 support/probabilities 做 rejection sampling**（T1 从 MTP 分布采样而非 argmax，
验证端保无损——块式起草 + 首 token 方案的正确无损性设计）；MTP 私有 KV/pending/scratch 状态、
只 commit 接受的续写；anchor-relative attention + exact-batch **CUDA graphs**（含 T1
head/embedding/residual 合并图 + guarded fallback）；开关 = `SGLANG_DMTP_T1_RESIDUAL=1` +
DFLASH 算法 + 专用双锚 checkpoint；基于上游 main 75ca91a0（2026-11-13）。**红灯**：GPU 正确性
与 graph 命中验证未完成；**零吞吐/延迟数据**（benchmark 承诺 follow-up）；作者自注
"Prior source-implementation results do not validate this port"（fork 上的收益数字不能代表
这个 port）。HF 发布权重 license = Apache-2.0（11-23 评论确认）。

**对本 RFC 判定的影响**：

1. §4.2 结论不变（模型面 fail-fast + 引擎缺失两闸都在），但**上游成熟度比初版假设更低**：
   连 fork→上游的 port 都在半成品态（GPU 验证没做完、lint 没过、双双零人工 review）——
   合并 + GPU 验证 + 性能调优是月级事，**"等上游"不构成可排期的近期依赖**；
2. §5.3 A1 估算依据升级：+4856 行/31 文件 = 推理引擎的完整改动面蓝本（复用面 = DFlash2
   selector/verifier；新增面 = 双锚/residual/MTP 私有状态；性能面 = CUDA graphs——**在
   Ascend 须重做或绕开**）——量级判断（3-6 人月）不变、依据从"从 fork 全仓摸索"变"有标注
   蓝本"；
3. 可借鉴工程点（对任何块式方案通用）：rejection sampling 口径处理首 token（保无损）、
   MTP 私有状态 + 只 commit 接受续写（崩溃安全）、guarded fallback 的 graph 设计模式
   （性能优化不牺牲正确性）。

---

## 五、若要支持 DMTP：工作量评估

### 5.1 三路线总览

| 路线 | 内容 | 工作量 | 产出 |
|---|---|---|---|
| B. PoC（不动 serving） | 离线特征自产 + SpecForge 离线 DMTP 训练 + 离线接受率评测 | **4-8 人周** | DMTP vs native MTP 在我们负载的接受长度对比（投不投引擎的决策依据） |
| A. 生产（真上线 K̄） | B 全部 + vllm-ascend 实现 DMTP 推理引擎（或换 SGLang-Ascend 栈）+ 集成调优 | **6-12 人月**（引擎 3-6 人月） | 可 serving 的 DMTP 加速，理论上限 +16% 量级 |
| 对照：MTP-LoRA 主线 | §1.2 改动 | **2-4 人周** | 同一北极星上的 serving 级结果 |

### 5.2 B 路线分解（关键支点：DMTP 离线训练不加载 target/MTP 模型，MoE MTP fail-fast 只在 SGLang capture 插件上——绕开它自产特征）

| # | 工作项 | 依据/现状 | 估时 |
|---|---|---|---|
| B1 | target 多层隐状态 dump：h-dump 从 1 层扩到 DFlash 预设 ~5 层 | vllm-ascend extract_hidden_states 支持任意 layer ids（6+2 抽 6 层在用）；时长 ×~5 | 3-5 天 |
| B2 | mtp_hidden 自产：冻结 MTP 前向（128k no_grad）进 h-dump 管线 | V10 已有完整 MTP 实现；对齐 anchor_post_norm_v1 契约 | 1 周 |
| B3 | anchor 化特征工程：只按 anchor 窗口（num_anchors≈512、block 8）dump | 全量 5 层×128k×4096bf16 ≈ 5.4G/行不可行；anchor 化后几十 MB/行——数据工程主体 | 1-1.5 周 |
| B4 | 格式适配：按 prepare_dmtp_hidden_states.py 的 .ckpt 格式写文件 | chenhao 数据本就是 input_ids+loss_mask；格式有现成参照 | 3-5 天 |
| B5 | SpecForge 侧：GLM vocab 映射 + DFlash/DMTP draft 预设 YAML + NPU 注意点（fused loss 需 CUDA/Triton → eager；sdpa backend） | draft 预设全 YAML 组合、无 target 加载；Ascend 教程确认 DFlash 在 NPU 可训 | 1-2 周（含 schema 试错） |
| B6 | 训练 + 离线接受率评测 | 官方参考 4B draft 1.5h/1.18k 步；repo bench_acceptance/_depth_accept 可改造 | 1-2 周 |

B 的真实风险（估时弹性来源）：① glm5next 的 KDA/DSA 混合层语义在 DFlash `target_layer_ids`
契约里如何映射（Qwen 预设按 dense 层均匀采样，混合架构有效性未验证）；② w8a8 serve 抽的 h
与 BF16 特征有已知 ~<1% 分布差，DMTP fusion 敏感度未知；③ 128k 长度 × trainer 内存在 NPU
上未被官方例子覆盖（官方例子 512-1024）。每条可能 +1 周。

### 5.3 A 路线分解（B 之上）

| # | 工作项 | 估时 | 说明 |
|---|---|---|---|
| A1 | vllm-ascend 实现 DMTP 推理引擎（DFlash 块式并行 drafting + MTP 首 token + fusion adapter + 块验证） | 3-6 人月（能跑未调优） | vllm 有 MTP/EAGLE 无 DFlash/DMTP；**移植蓝本 = SGLang PR #50270（+4856 行/31 文件，§4.5）**：复用面 = DFlash2 selector/verifier、新增面 = 双锚/residual/MTP 私有状态、性能面 = CUDA graphs（Ascend 须重做或绕开）；参照系：h-dump 打通一个 extract 旁路 = 30 次发射 |
| A2 | 集成调优：挂进 w8a8 生产 serve 形态（draft 量化/集成）、TP16、性能调优 | +1-2 人月 | 替代方案（生产 serving 换 SGLang-Ascend）= glm5next 全模型移植 1-3 人月 + dmtp fork rebase + K̄ 协议重定义全部基线重测，组织成本更高，不建议 |
| A3 | 长期维护：两处 fork 随上游追 | 持续 0.25-0.5 人/年 | DMTP 自身"推理性能仍在优化"，上游协议还会动 |

### 5.4 建议与决策门

1. 目标 = 尽快拿 K̄ 收益：MTP-LoRA 主线（2-4 人周）vs DMTP 生产化（6-12 人月），差一个数量级，
   且收益上限（+16%、负载依赖）配不上投入；
2. 目标 = 搞清 DFlash 系路线值不值得：走 B（4-8 人周）出数字再决策；红利 = B1/B3 多层
   anchor 化 dump 基建对 6+2 线直接可复用；
3. 决策门：B 出数后，仅当"DMTP 在 382 负载离线接受长度显著超 native MTP（> +10%）"才立项
   A1 引擎投资，否则止损、资产沉淀给 6+2；
4. 无论哪条，**B2（mtp_hidden 契约对齐）值得先做**（1 周）——同时是 DMTP PoC 前置与 h-dump
   dec 契约交叉验证，一鱼两吃；
5. 时间风险（§4.5）：DMTP 上游双 PR 均 open/零人工 review/GPU 验证未完成——**"等上游成熟"
   不构成可排期的近期依赖**；若立项走 B，训练侧可参照 #1067 的插件式设计（它已验证
   "capture 靠插件、训练吃特征"这条路线）。

---

## 六、本会话结论

1. **MTP 层 LoRA（不动主模型）与 V10.4 缝合路径完全兼容**（MTP 张量 FLOAT → merge 可表达），
   落地 = `v10_lora` mtp 作用域 + trainer 新模式 + stitch 前 merge，2-4 人周出 serving 级结果；
2. **无框架直接支持该精确组合**（glm5next × MTP-only-LoRA × 昇腾），speculators/NeMo 支持
   MTP 全参微调、无 LoRA 面；MinT 的 GLM5 支持在 GlmMoeDsa 族 + NVIDIA；
3. **SpecForge DMTP 现在跑不起来**（模型面 fail-fast + 引擎缺失；硬件环 2026-11 已通为本轮
   修正），收益上限 +16% 量级且负载依赖；若要支持 = PoC 4-8 人周 / 生产 6-12 人月；
   上游化双 PR（SpecForge #1067 / SGLang #50270）均 open 未合并、GPU 验证未完成（§4.5）——
   **近期不构成可依赖的上游资产**；
4. 建议主线不变（MTP-LoRA），DMTP 按需走 B-PoC 决策门流程。

---

## 七、参考来源

**speculators / MTP 训练**
- https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/mtp/
- https://docs.vllm.ai/projects/speculators/en/latest/user_guide/loss_functions/
- https://docs.vllm.ai/projects/speculators/en/latest/cli/train/ （训练参数面无 LoRA 的核查依据）
- FastMTP：https://arxiv.org/abs/2509.18362
- G-MTP 论文：https://arxiv.org/abs/2611.25813
- G-MTP 域适配仓库：https://github.com/google-research/gemma4-mtp-drafter-domain-adaptation
- NeMo MTP 头微调配方：https://docs.nvidia.com/nemo/automodel/nightly/recipes-e2e-examples/mtp-speculative-decoding
- Nebius speculator 训练工程：https://nebius.com/blog/posts/training-speculative-decoders
- LK Losses：https://arxiv.org/abs/2602.23881

**框架支持现状**
- NVIDIA Model-Optimizer LoRA 协同训练（LoRA 挂 base）：https://github.com/NVIDIA/Model-Optimizer/pull/1060
- sglang LoRA+NEXTN（serving 端）：https://github.com/sgl-project/sglang/pull/28395
- MinT/Mind Lab GLM5 LoRA（GlmMoeDsa 族）报道：https://deepseek.csdn.net/6a32031510ee7a33f27e45b0.html
- 抽验 PR：https://github.com/vllm-project/vllm/pull/35077

**SpecForge / DMTP**
- SpecForge 主仓：https://github.com/sgl-project/specforge （论文 arXiv:2603.18567）
- Ascend NPU 教程（硬件环依据）：https://github.com/sgl-project/specforge/blob/main/docs/sections/basic_usage/Ascend/ascend_npu.md
- DMTP 训练文档（模型支持 fail-fast 依据）：https://github.com/sgl-project/SpecForge/blob/feat/dmtp-plugin/docs/sections/advanced_features/dmtp.md
- DMTP 概念文档：https://github.com/sgl-project/SpecForge/blob/main/docs/sections/concepts/DMTP.md
- DMTP 方法博客（收益数据）：https://sylvan820.github.io/D-MTP/
- DMTP 推理 fork：https://github.com/Sylvan820/sglang-dmtp
- SpecForge PR #1067（DMTP 训练侧，open 未合并——§4.5 双 PR 核查对象）：https://github.com/sgl-project/SpecForge/pull/1067
- SGLang PR #50270（DMTP 推理侧，open 未合并——§4.5 双 PR 核查对象）：https://github.com/sgl-project/sglang/pull/50270
- SGLang GLM-5.3-Flash（NVIDIA 侧）：PR #45072（NVFP4 KV）、#50276（GLM-5 DSA+MTP on Hopper）
- SpecForge 自定义扩展面：https://github.com/sgl-project/SpecForge/blob/main/docs/sections/advanced_features/customization.md

**本仓内部**
- `docs/V10.4_PLAN.md`、`docs/V10.4_OPTIMIZATION_SUMMARY.md`、`docs/V10.4_HDUMP_VLLM_DESIGN.md`
- `docs/V10_TRAIN.md` §11.6（窄域漂移机理）、`docs/V10_MTP_MECHANISM.md`
- `scripts/v10/v10_lora.py`（DEFAULT_TARGETS/mtp 排除/TP 模式）、`scripts/v10/v10_trainer.py:501-536`
- `patch/README.md`、`deps.json`
- `docs/RFC-20261113-001.md` §8.2/ADR-10（老线 MTP 参数参与矩阵 = 仓库内 MTP-LoRA 唯一先例）、
  `docs/OPS_MISTAKES_AND_RULES.md` §四（MTP-LoRA int8 地板实测 + 成熟度探针协议）、
  `docs/V5_TRAINING_PLAYBOOK.md`（V2 = MTP-LoRA 10×lr 实验）、
  `docs/V10_EXPORT_SERVING.md`（259 对 LoRA 合并表全为 decoder 层）
