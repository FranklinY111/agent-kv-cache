# 实验实现记录

| 步骤 | 内容 | 验收 | 状态 |
|---|---|---|---|
| F0 | 原有入口连接本地模型并写出评测轨迹 | `python -m trace_pilot.experiment run --split eval --case eval-05 --port 18118 --out implement-stage/f0-live` | 通过 |
| F1 | 技能之上接入角色和步骤提示 | `python -m trace_pilot.experiment validate` | 通过 |
| F2 | 在真实模型槽上测量带隔离的前缀复用 | `python -m trace_pilot.experiment agent-flow --case eval-05 --case eval-06 --case eval-19 --case eval-21 --case eval-22 --port 18118 --slots 2 --out implement-stage/f2` | 通过 |
| F3 | 闭环评测和同提示压力重放 | `python -m trace_pilot.experiment agent-flow --port 18118 --slots 2 --out trace_pilot/results/agent-flow-20261217-refined` | 通过 |

## 运行记录

- F0 在同一进程树内启动模型服务并运行原有入口，退出码为 0。`f0-live/eval.jsonl` 记录了空调状态查询和真实工具回执，得分 1/1。分开启动的首次尝试遇到本地回环连接超时。
- F1 完整离线校验通过。固定模型的两轮验证覆盖路由到电量与温控角色、协调角色候选、技能正文边界和真实模拟工具回执。
- F2 四种设置各通过 5/5 个会话。三个分层策略各 13 个请求，提示和模型决策逐条一致。验证了两个真实槽、跨会话静态前缀上界，以及确实触发的前缀截断。
- F3 首轮运行覆盖 `eval` 的 30 个会话、39 轮。三个分层策略通过 28 个会话，原入口通过 30 个。分层冷缓存和热缓存有相同的两条失败，用例显示额外角色改写与行为变化相关。保留首轮结果，精简角色提示后用 `eval` 和 `regression` 再测。
- 精简提示后，`eval` 的原流程和分层无缓存各通过 30/30，分层 LRU 和按步数淘汰各通过 29/30。关窗工具禁用的用例在同一提示下选出了不同技能。两个缓存策略各有 27/30 个会话的提示与无缓存完全一致。回归分组各有 18 个会话，原流程和分层无缓存各通过 6 个，两个缓存策略各通过 7 个。
- 两种换槽策略在 `eval` 都实际预填充 9,986 个 token，各约节省对应输入的 41%。受控重放覆盖 8 次导航 Agent 重访，每次实际预填充由 LRU 的 147 token 降到 103 token，含槽准备的重访首 token 延迟中位数由 39.6 ms 升到 61.7 ms。

## 审阅与后端范围

同系列独立上下文审阅指出两处口径。A-005 已标明闭环评测的提示可变，A-011 补充了串行与独占槽的条件。复核确认这两处已与执行条件一致。原始反馈见 `SILENT_ASSUMPTION_SWEEP.json`。

本次在 llama.cpp 的固定槽上做保留和淘汰。论文使用的 radix 节点淘汰和后台 CPU/GPU 预取需要对应的后端能力。

额外用同版本的官方 `llama-batched-bench` 检查统一 KV 池的共享原语。两条序列、256 token 前缀、各 16 token 后缀时，基准报告共享前缀且统一池需要 288 个 KV 位置，分流缓存的共享提示需要 544 个。结果见 `llama-prefix-primitive.json`。
