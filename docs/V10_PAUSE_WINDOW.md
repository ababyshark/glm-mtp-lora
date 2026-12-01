# V10.5 暂停窗口操作手册（2026-11-28 晨，#27 验尸 + K̄ 首测）

**目的**：一次性完成 (a) 共享专家零梯度 #27 的 NPU 定罪，(b) 首个 K̄ 服务实测，
(c) 训练无损续跑。**全程 ~1.5-2h**。

## 0. 前提与时间点

- 训练 357s/步、CP 每 10 步（~1h/CP）。cp10=17:47 起算：
  **cp150 ≈ 06:47 / cp160 ≈ 07:47 / cp170 ≈ 08:47**（+8 时区，误差 ±10min）。
- 选一个 CP 刚落地后的窗口开始（`ls -la /data/v104/saves_v104/ | tail -3`
  看最新 cpN 落地时间）。**CP 落地 = 最小损失停跑点**（无半步损失）。
- 所有操作经 `pwsh → ssh devserver → ssh 10.100.1.92`，脚本用 stdin 管道法。

## 1. 停训（CP 落地后）

容器 = `sleep infinity` 通用壳（训练不会自动重启——已 docker inspect 核验），
所以 stop→start 后容器空转、docker exec 照常可用：

```bash
# 确认最新 CP 完整（16 个 rank 文件都在、时间戳一致）
ls /data/v104/saves_v104/ | grep -c "cp<N>_rank"   # 必须 = 16
docker stop glm53-train-v104 && docker start glm53-train-v104   # 杀训练，壳复活空转
# 确认 16 卡释放（AICore 归零，~60s 后；perf/samples.csv 应见倾角）
```

## 2. NPU 验尸探针（#27 定罪，~5min，趁服务还没占卡）

```bash
# 四臂顺序跑（每臂一进程；微模型 bf16 NPU + SP wrap 激活 + 可选 MM/checkpoint）
for RC in off full; do for MM in 0 1; do
  docker exec -e PYTHONPATH=/data/v104/mcore0182-src \
    -e GLM53_V10_PROBE_RECOMPUTE=$RC -e GLM53_V10_GROUPED_MM=$MM \
    glm53-train-v104 python3 /data/v104/glm-mtp-lora/scripts/v10/tests/probe_shared_lora_grad6.py
done; done 2>&1 | grep -aE "ARM|loss|grad=|SIGNATURE|ALIVE"
# 判读：哪一臂先出现 shared lora_B == 0.0 精确零（其他活）→ 凶手 = 该臂新增因素
#   A(off,0) 死 → NPU/bf16 算子本身；B(full,0) 死 → mcore RNG-checkpoint；
#   C(off,1) 死 → MM 专家类；D(full,1) 死 → 组合；全活 → TP16 语义（多进程复刻）
```

## 3. 缝合 + 服务 + 评测（K̄ 首测，~1h）

```bash
# 3a. 缝合最新 CP（容器空转壳上 exec；缝合只读 CP 文件）
#     先归档 cp10 的旧 manifest
cp /data/v104/serve_v105/mtp_stitch_manifest.json \
   /data/v104/serve_v105/mtp_stitch_manifest_cp10.json
docker exec -e PYTHONPATH=/data/v104/mcore0182-src glm53-train-v104 \
  python3 /data/v104/glm-mtp-lora/scripts/v10/v10_stitch_mtp.py \
  /data/v104/saves_v104 /data/v104/serve_v105 --step <N>
# 审计块看 dsa 目标 delta 非零、共享侧仍 0.0（预期内，#27 未修）

# 3b. 起服务（TP8，davinci0-7，deepseek_mtp K=5，独立容器）
bash /data/v104/glm-mtp-lora/deploy/serve_v105_eval.sh   # 容器 glm53-mtp-eval-v105
# 等 /health OK（日志在 /data/v104/eval_logs/）

# 3c. 跑评测（7 数据集，gsm8k_prompt + agentbench 0k→256k）
bash /data/v104/glm-mtp-lora/deploy/bench_v105_agentbench.sh
# 结果：dspark_result_glm53-mtp-{TAG}_{ds}_{TS}.json（我们的前缀，不覆盖任何人）
```

## 4. 续跑（K̄ 拿到后）

```bash
# 4a. 停服务，释放 0-7 卡
docker stop glm53-mtp-eval-v105
# 4b. 续跑（launch 脚本已加 V10_LOAD_CP / V10_LOG 门控；exec 到空转壳容器）
# 【臂环境缺一不可】launch 默认 MTP_ONLY=1（全参老臂）——我们的跑是 MTP-LoRA
# 臂，漏 env 会错臂起跑（2026-11-27 实锤：漏臂 env 的 resume 起 MTP_ONLY 模型，
# fill 结构不匹配直接崩）。原跑日志锚点：mode=native mtp-lora+chain-ce、
# lr=lora 0.0001、[hqueue] HIT。V10_SKIP=N（N=续跑点步数）必须传——trainer
# 的 skip 自动推导（L1146）在预跳过（L880）之后执行 = 死代码。
docker exec -d glm53-train-v104 bash -c "
  GLM53_V10_MTP_ONLY=0 GLM53_V10_MTP_LORA=1 GLM53_V10_MTP_LORA_LR=1e-4 \
  GLM53_V10_H_QUEUE=/mnt/cephfs/v104_hqueue \
  V10_LOAD_CP='/data/v104/saves_v104/cp<N>_rank{rank}.pt' \
  V10_SKIP=<N> \
  V10_LOG=/data/v104/glm-mtp-lora/logs/v104_train_95_resume<N>.log \
  bash /data/v104/glm-mtp-lora/deploy/launch_v104_train_95.sh"
# 4c. 验证：新日志出现 "loop resumes <N>+1/500"；step N+1 落地后 cce/cacc 看
#      带不看步（数据窗口已换，逐步对比无意义，§10.2）
```

## 5. 判读表

| 观察 | 结论 |
|---|---|
| K̄ 明显 > 3.521 | 4/6 目标臂有效，V10.5 有戏，继续跑到 500 |
| K̄ ≈ 3.521 | 适配器未迁移到服务（缝合/服务配置查），先查 3a manifest |
| K̄ < 3.521 | 负向迁移（V10.1/10.2 重演？），停跑重议配方 |
| 探针 shared==0 | 记录机制，V10.6 修复后再战 |
| 探针 shared≠0 | TP16 语义嫌疑，V10.6 前需多进程复刻 |

## 6. 风险与守则

- **绝不覆盖同事结果**：bench 结果文件 = 我们的 TAG 前缀；specbench 目录只读。
- **stitch 输出目录** `/data/v104/serve_v105`：cp10 的产物在，新一轮会重写
  （manifest 记录来源 CP——先归档旧 manifest：`cp mtp_stitch_manifest.json mtp_stitch_manifest_cp10.json`）。
- 训练日志：`v104_train_95.log` 续跑时换名（V10_LOG），绝不覆盖。
- 每个阶段的数字当场入账本 §10.5（规则：机器交接不带走口说数字）。
