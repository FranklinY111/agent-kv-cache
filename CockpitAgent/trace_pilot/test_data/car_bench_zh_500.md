# 中文座舱工具调用测试集

[逐轮 JSON](car_bench_zh_500.json) 按会话顺序收录 500 条测试，来自 246 段单轮、112 段双轮和 10 段三轮对话。前 3 条是一段完整的充电站导航对话。第 7、8 条展示了如何在开窗前征求确认。

## 读取一条样本

| 字段 | 用途 |
| --- | --- |
| `id`、`dialogue_id`、`turn_index` | 唯一轮次编号、会话编号、从 1 开始的轮次 |
| `history` | 之前的用户原话和助手答复。需要挑选候选项时还提供之前的工具回执 |
| `input` | 本轮司机原话 |
| `expected_tool_calls` | 参考调用列表。每项包含函数名 `name` 与参数对象 `arguments` |
| `expected_outcome` | `answer` 表示正常作答，`ask` 表示调用后仍需确认，`unsupported` 表示查证后无法执行 |
| `unordered` | 为真时允许独立查询互换顺序，共 32 轮 |
| `fixture` | 供评测程序使用。将 `state_overrides` 按顶层键覆盖到 [默认车况](../world.py) 即可还原轮前状态。`tool_results` 与参考调用按下标对应 |

模型接收工具定义、`history` 和 `input`。评测程序保留参考答案和 `fixture`。有依赖的动作要分步执行，每步只把实际执行该调用得到的结果返回模型。例如第 1 轮先查江滨区的地点编号，再用查到的编号搜索充电站。直接把整条 JSON 输入模型会泄露答案。

## 来源和范围

本批采用 CAR-bench 的 `LLMUserSimulationEnv.reset/step` 和本地参考任务中的人物设定，用 Qwen3-1.7B 与 MiniCPM-V-4.7 生成中文候选。场景和参考答案按 CockpitAgent 的 18 个模拟工具编写。对 236 轮做了超出标点和空格调整的校订，包括补全缺失对象、纠正参数和改进口语。会话版的 `persona_task_id` 仅指人物设定来源。参见 [CAR-bench 许可](LICENSE-CAR-bench)。

本批覆盖导航 114 轮、温控 96 轮、续航和电量 76 轮、车窗 64 轮、跨功能 60 轮、媒体 46 轮、联系人 44 轮。每轮至少调用一次工具。35 轮要在查证后追问，6 轮查不到可拨打的号码。纯闲聊、无需调用的拒绝或取消留在本批范围之外。

## 会话评测

[会话版](car_bench_zh_500_cases.json) 与逐轮版对应同一批测试。工具使用项目内部短编号，映射在文件顶部的 `tools` 中。第一份 JSON 的 `history` 可用于独立测某一轮。连续评测使用模型实际产生的历史和回执，前一轮错误可能影响后续结果。

在 CockpitAgent 目录按[项目说明](../README.md)启动模型服务后，另开 PowerShell 运行下列命令。它只在本次 Python 进程中选择新数据，保留原测试文件。

```powershell
$py = Join-Path $HOME 'Desktop/car-bench-main/.venv/Scripts/python.exe'
$out = Join-Path 'trace_pilot/results' ('cbzh-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $py -X utf8 -B -c "from trace_pilot import experiment as e; e.SUITE = e.HERE / 'test_data/car_bench_zh_500_cases.json'; e.main()" run --split eval --policy dialog --out $out
```

[本机逐轮对照](../results/car_bench_zh_500_qwen3.json) 记录了 Qwen3-1.7B-Q4_K_M 的一次连续评测。工具名与参数匹配 361/500，另计结果类别、前置条件、状态变化等检查后整轮通过 342/500。其中有 5 次模拟温度写入与参考目标不符。分数仅适用于本批本地适配场景。
