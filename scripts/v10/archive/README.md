# scripts/v10/archive — 历史探针与一次性脚本（只读档案）

**规则**：这里只进不改不跑；新诊断 = 扩充 `scripts/v10/probe_shared_lora.py`（参数化，
不新开文件）；账本引用以文件名为准（git mv 保历史，`git log --follow` 可溯源）。

## probe_shared_lora_grad 链（账本 #27，2026-11-27）

| 文件 | 结论 | 淘汰原因 |
|---|---|---|
| `_grad.py` (v1) | ~~三臂复现共享零梯度~~ **已撤回** | 假阳性：`perform_initialization=False` 的 `torch.empty` 零页权重 → 上游梯度数学上正确归零（v2 开棺） |
| `_grad2.py` (v2) | CPU fp32 全活 | 被 v3 的全块复刻取代（v2 只到 MLP 层） |
| `_grad3.py` (v3) | 真 MTP 块（GPTModel labels 路径）全活，共享梯度比 eh 衰减 1e4× | 被 v5 的 wrap 激活取代（v3 的 S=16 走 SP-wrap 直通分支） |
| `_grad5.py` (v5) | +SP 分片包装激活（S=4096 分块路径）仍全活 | 被 v6 的 NPU 臂取代（v5 = CPU） |
| `_grad6.py` (v6) | NPU+bf16+MM 臂 C 全活；臂 D（labels+full+冻结）图断 = 路径组合工件 | 被 v7 的训练器路径取代（活跑从不用 labels 路径） |
| `_grad7.py` (v7) | **活跑全复刻**（recompute=full+R8 锚+训练器调用）全活 | ← 唯一存活者，重构入 `probe_shared_lora.py` |

**链终局**：九连活；唯一未复刻因素 = TP16（world=1 不可达）。

**链上教训**（新探针必读）：
1. 探针自身的初始化也是变量（v1 的零页权重）；
2. docker exec 不走 entrypoint → 必须 `npu_shim()` + `PYTHONPATH=mcore:$PYTHONPATH`（-e 覆盖会抹掉容器预置 CANN 路径）；
3. mcore full recompute 对无梯度输入直接弃图（R8 契约，trainer L384-386 的 requires_grad 锚）；
4. labels+full+冻结 = 图断组合；训练器路径（model.mtp 直调 + 锚）才是活跑路径。

## deploy/archive（旧版部署）

v102/v103 时代 launch（.34/.40 机器）+ run_serve_v103——被 launch_v104_train_95.sh
+ serve_v105_eval.sh 取代。保档案因为账本 §10.5 的历史跑分引用这些启动参数。
