# V10.5 臂 A（全冻结 + MTP-LoRA + chain-CE）归档与关账

> 关账时间：2026-11-28 13:30+8 · 判读依据：§10.5.3 · git: `952f70e`
> 【2026-11-30 更正标题】原标题"backbone-LoRA + 冻结 MTP"系 boot 行误读
> （V10_TRAIN §10.5.3 已于 2026-11-28 16:10 作废更正）：臂 A 实为
> **全冻结 + MTP-LoRA**（backbone 与 MTP 基座全冻结，唯一可训面
> mtp.*.lora_A/B）。本档 13:30 关账早于该更正；正文事实与数字不受影响。
> 状态：**已停训止损**（cp100 = 最后存档点），NPU 已让位，产物全量保留。

## 一、最终数字（gsm8k，50 prompts，seed 42，K=5，noise ±0.004）

| | vendor | cp30 | cp100 |
|---|---|---|---|
| **K̄** | 4.3096 | 4.2560 | **3.8660** |
| pos0 | 0.9002 | 0.9076 | 0.9058 |
| pos1 | 0.7868 | 0.7818 | 0.7434 |
| pos2 | 0.6591 | 0.6458 | 0.5520 |
| pos3 | 0.5330 | 0.5156 | 0.3933 |
| pos4 | 0.4305 | 0.4052 | 0.2714 |

15 行全量 K̄ 表（cp30 vs vendor，gsm8k + 7 段 agentbench）见 §10.5.1（commit 40df90d）。
均值 -0.10（-2.8%）@ cp30；cp100 深度下探后本臂关账。

**判词**：劣化加速（-0.0018/步 → -0.0056/步）；pos0 持平 + 深位单调劣化 =
链分歧指纹；训练 cacc 涨（0.533→0.635）与评测 K̄ 跌 = 过拟合/漂移签名。
chain-CE（teacher-forced）优化方向与贪心验证评测目标结构性拧着。
外推 step 500 K̄≈1.6，在 100 步止损。

## 二、产物地图（.92 = 10.100.1.92，路径前缀 /data/v104）

| 类别 | 路径 | 内容 |
|---|---|---|
| 训练日志 | `glm-mtp-lora/logs/v104_train_95.log` | 臂 A 原跑 steps 1-30（11/27 16:24-19:46）|
| | `glm-mtp-lora/logs/v104_train_95_resume30.log` | 臂 A 续跑 steps 31-102（11/28 05:00-13:04）|
| 检查点 | `saves_v104/cp{10,20,...,100}_rank{0..15}.pt` | 臂 A 全部 CP（每 ~5.25MB/rank）|
| 评测结果 | `eval_results/dspark_result_glm53-mtp-v105{cp30,cp100,vendor}_*.json` | 我们前缀，未碰同事 result 目录 |
| 服务日志 | `eval_logs/vllm_serve_v105.log` + `bench_v105cp100_gsm8k.log` | serve + bench 日志 |
| 缝合模型 | `serve_v105`（cp30 版）/ `serve_v105_cp100` | w8a8 + 合并 LoRA 的可服务快照 |
| 曲线数据 | 本 repo `deploy/v104_steps_merged.txt` | steps 1-102 逐步 loss/cacc |
| 曲线图 | 本 repo `deploy/v104_train_curves.png` + `scripts/v10/plot_v104_curves.py` | Pillow 绘图工具（可重跑刷新）|

h-queue（`/mnt/cephfs/v104_hqueue`，500 窗口库存）与本臂无关，臂 B 复用。

## 三、教训清单（已散录 §10.5.2/10.5.3，此处集中）

1. **resume 链每环要到首次全链贯通才算验证过**——fill 修复掩盖了 load_cp 漏
   `.pt`（第四次崩才暴露）
2. .92 时区 = UTC：ps etime/lstart 按 +8 读会平白错 8 小时
3. tar 恢复源端 mtime：本地 mtime 时间线在 tar 场景全是假证据
4. 跨网段源 IP 是 NAT 网关不是发送者：定位要看端口在跳板机 ss 表的匹配
5. 启动环境四件套（MTP_ONLY/MTP_LORA/MTP_LORA_LR/H_QUEUE）缺一 = 错臂启动
6. **训练代理指标（cacc）与评测指标（K̄）可能反向**——方向性结论必须以冻结
   策略评测为准，代理只能看连续性不能看方向

## 四、臂 B 交接（MTP_ONLY=1 全参 MTP 臂）

- 方向理由：训 MTP、冻结 backbone——draft 向固定主干预测对齐，链分歧问题
  构造性不存在
- 启动差异（相对臂 A）：`GLM53_V10_MTP_ONLY=1 GLM53_V10_MTP_LORA=0`
  `GLM53_V10_GROUPED=1 GLM53_V10_GROUPED_MM=0`（**后两项必须成对**：launch
  脚本 L126 默认 GROUPED_MM=1 = LoRA 臂的冻结专家融合内核，全参 MTP 会在
  首步前崩 `V10GroupedExpertsMM requires FROZEN routed experts`——14:44
  首发即栽此雷，14:44:50 补传后重发）+ `V10_OUTPUT_DIR=saves_v104_armB_mtp`
  （不覆写臂 A 的 CP）+ 新日志名 `v104_train_96_mtp.log` + 无 LOAD_CP/SKIP
  （从 vendor 起跑）
- LR：mtp 1e-5（launch 默认 GLM53_V10_MTP_LR）
- 复用：vendor_bf16（已与 .96 md5 对齐）、data_full128k、h-queue 500 窗
- 预算：500 步 × 357s ≈ 49.6h；建议 cp20-30 做首个评测窗（臂 A 的教训：
  早期窗口就要看方向，别等 100 步）

**终局补记（2026-11-30，详见 V10_TRAIN §10.5.4）**：臂 B 首跑 2026-11-28
21:53+8 死于 h0 质量门（CE=9.6469，坏侧）+ 146MiB OOM 双杀——未完成
step 1、无 CP、无 K̄；容器 glm53-train-v104 已停（exit 137），全线暂停。
上述启动差异与预算保留给重启时复用。
