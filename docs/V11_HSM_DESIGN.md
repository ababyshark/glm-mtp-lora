# V11-HSM 设计文档：Hidden State Mixing 改造（训练端状态暴露修复）

- 状态：**设计稿（不立项——待 cp500 落地 + K̄ 评测后用户裁决）**
- 日期：2026-12-01
- 依据：DIAG7（V10_TRAIN.md §10.5.7）+ arXiv 2611.34092（NVIDIA，2026-11-25，v1 未评审）
- 铁律：在跑的 attempt4 一根手指不动；本文档仅为 V11a 备案

## 0. 一句话

在 attempt4 的链几何上，把每跳 mtp 的状态输入从"恒为自产链态"改为"逐位置在 {自产链态, 教师对齐态} 间伯努利采样"，链传播与 serving 全部不动——用训练端状态多样性买深跳接受率。

## 1. 证据链（为什么是它）

| 证据 | 数值 | 指向 |
|---|---|---|
| DIAG7 E3 状态漂移 | cos(d_k, teacher_h_k) = 0.444→0.067 单调 | 病灶 = 状态通路 |
| V0 vendor 断崖 | α = 0.432/0.169/0.044/0.030/0.017 | 论文 DS-V4-Pro "首 token 后跳水"现象的独立复现 |
| attempt4 训练 ~100 步 | α₁ 0.572（+39%）/ α₂ 0.375（+127%）/ α₃ 0.194（+355%），深跳仍 ~2× 缺口于 oracle ~0.41 | TV 有效，深跳余量在状态通路 |
| 论文 §6.4 | frozen-backbone MTP boosting 最高 **+52.2%**（DS-V4-Pro） | 我们的场景（冻主干+只训 MTP）已有文献数 |
| 论文 HSM/HSGD 分工 | HSGD 补前位、HSM 补后位 | 我们弱点在后位（α₃₋₅ 最弱）→ HSM 优先 |

指标口径前提（2026-12-01 会话已逐行核实）：
- tv 计算与金标准**零关系**（v10_diag.py:296，输入只有教师 softmax / draft softmax / 行 mask）→ α = 1−tv 与论文 acceptance **恒等**（Σ min(p,q)）
- cacc 是金标准裁判 → 任务口径代理，趋势可用、数值非接受率
- 残余盲区：token 暴露（真 token 条件）全体方法保留——K̄ 评测是终裁

## 2. 方法

原则：**混在输入口，链传自产态。**

```
hop k 输入: (mix_k, e(x_{t+k-1}))
  mix_k[t] = d_{k-1}[t]          概率 p_own(k)   ← 自产链态（serving 条件）
           = teacher_h[t+k-1]    概率 1−p_own(k) ← 教师对齐态（hqueue dec，天然 detach）
链传播: h_prev = d_k 一字不动（499/599）
跳 1 不混（其输入本来就是教师态 dec[t]，446 行）
```

语义：draft 每跳见过"新鲜态/漂移态"两种输入分布，学到对状态质量的鲁棒性；链本身保持 serving 真实递归，训练指标仍如实反映部署几何。

教师对齐态来源：`dec[t+k-1]`——TV 块 586 行用的**同一张表**（hqueue 全序列教师态，窗口加载时已在内存），零新数据源、零新捕获管线。

## 3. 改动位置（精确到行；全部收敛在 v10_trainer.py 一个文件）

| # | 位置 | 改动 | 量 |
|---|---|---|---|
| 1 | ~407（`tv_w` 解析旁） | 增 `GLM53_V10_HSM` / `GLM53_V10_HSM_P_OWN` 旋钮解析 | +4 行 |
| 2 | 480-483（mtp 调用前） | 插入混块：`th` 切片垫尾 + 逐位置伯努利 + `where` → `h_in`；mtp 调用改传 `h_in` | +12 行 |
| 3 | 584-598（TV 块内） | `mref` 已算出，加教师 argmax 比较 → `_last_chain_agreedy` | +8 行 |
| 4 | 1436-1439（日志拼装） | `extra` 增 `" ag=..."` | +3 行 |

**明确不动（负空间，与改动同等重要）：**
- 446（链初始化 `h_prev=dec.detach()`）、499 & 599（链传播）——链几何一字不动
- 216-239（diag 链，dacc/深度诊断路径）、1005、1493（eval 路径）——**诊断与 eval 必须保持纯递归**：它们测量的是 serving 几何，混了就测不出 HSM 要关的缺口
- v10_diag.py **全部**（损失原语 chunked_masked_vocab_ce / chunked_vocab_tv 与重算包装 _HeadCeTvRecomputeFn 都在 mtp 下游，自动兼容）
- serving 栈 / 数据管线 / hqueue / 评测 harness：零改动（HSM 是纯训练期方法——对静态锚路线的根本优势）

## 4. 代码 sketch（改刀点 2 的实体）

```python
# ---- V11 HSM: mix own chain state with teacher-aligned state ----
# 只在训练链（_chain_ce_loss）生效；diag/eval 路径不进此分支
if _hsm_on and k >= 2:
    # 教师对齐态 dec[t+k-1]：尾部 k-1 位零垫（那些位置本就越界）
    th = torch.cat([dec[k - 1:], torch.zeros_like(dec[:k - 1])])
    _keep = torch.rand(S, 1, 1, device=dec.device) < _hsm_p_own(k)
    h_in = torch.where(_keep, h_prev, th)
else:
    h_in = h_prev
mtp_out = model.mtp(input_ids=ids_k, position_ids=pos_b,
                    hidden_states=h_in, ...)      # 原为 h_prev
...
h_prev = d_k                                      # 599 原样
```

`p_own(k)` 调度：论文有两种（uniform 层采样 / **ESR** 指数稀疏替换）。ESR 精确公式在论文 §4.4——**实现时必须拉全文落地到本节**，禁止凭 TOC 猜。默认先实现 uniform，调度留独立函数钩子。

## 5. 内存工程账

逐跳新增 [S,1,H] bf16（131072×5120×2）= **1.34G**：
- `th`（切片+垫尾，**非 roll**——roll 是全量拷贝，无必要）：瞬态，mtp 调用后释放
- `h_in`（where 输出）：顶替 `h_prev` 进 mcore 重算栈，尺寸相同 → **净零增量**
- 峰值增量 ≈ +1.34G/跳瞬态

预算：resv 55.2G / 红线 61.27G，余量 ~6G。风险点：重窗（27166/107932/142799 等 6,000+ 行）与 HSM 叠加。规则：
- V11a 首个重窗过点时盯 resv；>58G **先报告**（不自动降级）
- 退化方案（若顶线）：窗级硬币（标量开关，零额外张量，语义粗一档仍有效）

## 6. 旋钮与零点门禁

```
GLM53_V10_HSM=0/1         # 总开关，默认 0
GLM53_V10_HSM_P_OWN=1.0   # p_own 基准值，1.0 = 恒用自产态
```

双零点回归（房规三级，对齐 chunked 修复的验证纪律）：
1. HSM=0 → 不进分支 → 与 attempt4 逐位一致（结构保证）
2. HSM=1 且 P_OWN=1.0 → where 恒选 h_prev → **必须逐位复现同窗口 attempt4 数值**（对拍级）
3. HSM=1 且 P_OWN<1.0 烟测窗 → loss 有限、无 NaN、resv 预算内、grad 模式正常

## 7. 仪表盘增补（同刀顺带）

a_greedy（贪心 serving 裁判口径）进日志：

```python
# TV 块内，mref 已算出（586/591 行）：
ag_k = (draft_argmax == teacher_argmax) masked 均值
step_ag.append(...); model._last_chain_agreedy = step_ag
# 日志行 1436-1439 旁：extra += " ag=" + ...
```

从 V11a 起日志并排**三参照系**：cacc（金标准）/ tv→α（教师分布，采样接受率恒等）/ ag（教师 argmax，贪心口径——我们 K̄ 评测 temperature=0 的精确训练侧预测）。经验修正：DIAG7 vendor pos1 ag 0.540 vs α 0.432 ≈ 1.25×。

## 8. HSGD 对照臂（可选第二旋钮，一行）

```python
if _hsgd_on and torch.rand(1).item() < _hsgd_p:
    h_prev = h_prev.detach()   # 随机切状态通路梯度（论文：补前位）
```

我们 α₁ 已是最强项 → HSGD **不进 V11a 主臂**，只做可选对照。与 HSM 可组合（论文允许）。

## 9. A/B 实验协议（V11a）

- **前提时序**：cp500（12-02 ~23:00）→ K̄ 评测（用户独立裁决，绝不捆绑）→ V11a 立项
- **配方**：与 attempt4 全同（0.1CE + 0.9TV、β=0.6、LoRA rank-16、500 步、同窗口序列重 HIT hqueue——池是静态缓存，第二遍可行）
- **唯一变量**：`GLM53_V10_HSM=1`（P_OWN 取论文 ESR 或 uniform 默认）
- **裁决指标**：
  a. 10 步桶 α 曲线 vs attempt4 同步数逐桶（首要）
  b. 深跳 α₃₋₅ 改善幅度（HSM 的直接靶区；attempt4 现值 0.19/0.13/0.10）
  c. cp500 级 K̄ 评测 vs attempt4 K̄（终裁，V11a 到步后再评）
- **α₂ gate 继承**：attempt4 若 cp500 时 α₂ ≥ ~0.45 → HSM 增量预期收窄，V11a 降为低优先；若 α₂ 平台 < 0.40 → V11a 升为第一优先

## 10. 未决与风险

| 项 | 状态 | 处置 |
|---|---|---|
| ESR 公式 | 未拉论文 §4.4 全文 | 实现时拉全文，公式回填本档 §4 |
| LoRA rank-16 容量 | 未验证（论文 boosting 是全参 MTP 模块） | V11a 顺带观察；若 HSM 增量被 rank 封顶 → 全参 V11b 的立项证据 |
| 论文成色 | v1 六天、未评审；作者 = NVIDIA Megatron 班底（Shoeybi/Patwary/Rouhani），实现声称已进 Megatron-LM + Model Optimizer（可独立核验） | 可信度中高；等复现，不阻塞设计 |
| token 暴露残余 | 论文不修，我们不修 | cacc/tv 上界性质维持；K̄ 评测终裁 |
| 时序 | attempt4 在跑（step ~14x/500） | 铁律不动在跑进程；代码分支本地备好，cp500 落地后再推 .92 |

## 11. 不做的事（负空间）

- 不改 serving 栈任何一行（对静态锚路线的根本优势）
- 不做流式教师修复（账上另记：它是 hqueue 池扩容的前置，不是 V11a 的前置）
- 不动 chenhao 的任何东西
- 不在 attempt4 结束前向 .92 推送任何训练器改动
