# v104 性能优化补丁集（2026-11-27 归集）

本文件夹 = GLM-5.3-Flash MTP-LoRA 训练（v104 线）的性能优化补丁全集，
`git format-patch` 生成、`git am` 可重放。基线 tag =
`v104-baseline-gather57x`（9a78bfa）；0001 = tag 前的 DSA 大刀；
0002-0010 = tag 后战役序列（V11 grouped-mm + 观测/评测基建）。

## 优化总账（刀 → 效果 → 数值安全）

| # | 刀 | 补丁 | 实测效果 | 数值验证 |
|---|---|---|---|---|
| 1 | **DSA gather 57×**：稀疏 KV 收集 python 循环 → `index_select` 前向 + 逐位兼容 `index_put_` 反向 | 0001 | 算子级 **57×**；K 链反传里的最大单项 | NPU 逐位证明（bitwise） |
| 2 | **CE 切块**（chain-CE 行选在词表头**之前**）：131k 行 → ~625 个全词表 chunk 图（原 ~1024） | （v10_trainer 架构内，非独立提交） | 每步激活图 **81GB → 0.4GB（200×）**——128k 全长训练因此才可行 | 训练内金丝雀 |
| 3 | **MoE grouped-mm 5.4×（V11）**：288 专家顺序 python 循环 → `npu_grouped_matmul` 融合算子 + 自定义 autograd dx（转置视图反乘；dw 砍除——专家冻结） | 0002/0003 | 模块级 **139.1ms → 25.8ms = 5.40×**；发射风暴 **24k → ~600 次/步** | CPU 5/5 逐位 + NPU A/B（fwd rel 4.9e-3 / dx 3.3e-3，bf16 容差级） |
| 4 | 观测基建：`perf_sampler.sh` 30s 周期 16 卡 AICore/CPU/HBM 时间序列 + 原始存档 | 0008 | 用户审计"无定期采样"的修复；黑匣子穿越半失联事件 | — |
| 5 | 完整性工具：`verify_safetensors.py` 分片截断检测 | 0005 | model-00033 561M/4.5G 截断事故（rc=0 假通过）的免疫 | 134 分片扫描 bad=0 |
| 6 | 评测 harness：他们 specbench 的 Flash 骨干模板 + `deepseek_mtp K=5` 互换 + 全套防覆盖命名 | 0010 | 评测链路就绪（serve + agentbench 七段） | 架构护栏：w4a8c8=大 5.3（256×I8 专家）≠ 我们的 Flash（288×F32） |

## 总效果（.92 实测，2026-11-27）

```
步时        ~1.7h/步（未测量估计）→ 357s/步 稳态（500 步 = 2.07 天；估计值错 17×）
AICore      刀前 1-5%（NPU 挨饿）  → 96-97%（16 卡全舰队满转）
CPU         刀前 143%（host 饱和） → 113-138%
发射画像    launch-bound（32k 发射/步）→ 近纯计算态（fwdbwd 占 99%）
数值        金丝雀 cacc ±0.003 vs .96 同窗口锚点（逐位级吻合）；h0 门 CE=1.3024 健康带
```

## 重放

```bash
# 在 v104-baseline-gather57x 之上（0001 需 e2fce5e~1 基点）：
git am patch/v104_perf/0001-*.patch
git am patch/v104_perf/0002-*.patch  # …依次到 0010
```

各补丁的效果/验证细节：`docs/V10_TRAIN.md` 账本 #22/#25（grouped-mm）、
§10.5（基线档案与步时实测）、#26（瓶颈调查）；DSA 57× = e2fce5e 提交信息。
