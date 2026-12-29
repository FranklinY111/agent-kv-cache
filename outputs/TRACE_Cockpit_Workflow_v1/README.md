# TRACE 座舱对话数据生成与 Harness 轨迹评测工作流

该目录是可独立复制、解压并运行的工作流。需要 Python 3.11 或更高版本，内含离线北京座舱模拟器、实际工具接口、TRACE 最终版原始技能库、CAR-bench Base 任务来源以及数据生成代码。运行轨迹评测和工具回放仅使用 Python 标准库。

## 1. 数据和目录

| 路径 | 内容 |
|---|---|
| `dataset/dialogues_codex_5000.json` | 5000 条完整多轮工具对话，保留模拟器真实回执及参考状态。 |
| `dataset/supervision_1000.jsonl` | 1000 条独立监督轨迹，每条对应 5 个语言变体。 |
| `dataset/harness_cases.jsonl` | 5000 条供外部 Harness 推理的输入，包含初始化配置和逐轮用户消息。 |
| `tools.json` | 北京模拟器全部 70 个工具的 OpenAI 函数定义。 |
| `skills_index.json`、`provenance/trace_skills/upstream/` | TRACE 30 种原始技能的索引及完整说明。 |
| `harness_runner.py` | 执行其他 Harness 的自有规划，按真实工具回执逐步交互并记录新轨迹。 |
| `simulator_bridge.py` | 向非 Python Harness 提供本地 HTTP 模拟器接口。 |
| `adapters/` | 通用兼容 Chat API 的适配器、自定义 Harness 回调模板及参考回放示例。 |
| `trace_pilot/test_data/trace_dialogue5000/` | 监督生成、Codex 对话生成、可选 Qwen3 对话生成以及完整数据校验代码。 |
| `workflow_smoke_report.json` | 26 个不同任务类别的工具回放、独立 Harness、HTTP 工具接口和可复现构建的验收结果。 |

1000 条监督涉及 26 类工作流、94 个 CAR-bench 来源任务、TRACE 全部 30 种原始技能和 47 个实际工具。完整语言数据集共 11,450 个用户轮次、45,080 次工具调用。每个用户轮至少有两次工具调用，包含两轮、三轮与四轮会话。Qwen3 部分推理已在原项目中停止，保存的 3985 条完整对话另存于 `dialogues_qwen3_partial.json`。本包采用已经完整验证的 Codex 5000 条数据集。

## 2. 工作流

```text
CAR-bench 人物画像与任务需求
                │
                ▼
TRACE Skill Bank + 北京工具 Schema
                │
                ▼
1000 条监督轨迹（初始状态、Skills、动作、依赖、真实回执）
                │
                ▼
每条监督轨迹生成 5 个中文对话变体
                │
                ├── 完整数据集 dialogues_codex_5000.json
                └── Harness 输入 harness_cases.jsonl
                                      │
                                      ▼
                            任意 Harness 独立推理
                                      │
                   实际工具调用 ─────► 模拟器
                              ◄────── 真实工具回执
                                      │
                                      ▼
                    新工具轨迹、状态、Skills、时间指标
                                      │
                                      ▼
                     与 1000 条监督参考轨迹进行比对
```

## 3. 在 Python Harness 中运行

在本目录打开终端，执行以下命令进行一次接口自检。此自检使用预存参考动作，负责验证数据、模拟器与轨迹记录能否连通。

```powershell
python -X utf8 -B harness_runner.py --adapter adapters/reference_smoke.py:respond --limit 2 --output traces/smoke.jsonl
```

自定义 Harness 复制 `adapters/template.py`，实现 `respond(messages, tools, context)` 回调。然后指定适配器，生成该 Harness 的实际轨迹。

```powershell
python -X utf8 -B harness_runner.py --adapter my_harness.py:respond --output traces/my_harness.jsonl
```

`--limit 10` 可以先验证十个用例，`--case-id TRACE-DIALOGUE-0833-V1` 可以单独验证某个用例。使用 `--resume` 可继续已有 JSONL，已保存的 case ID 会被跳过。Harness 可以选择自己的 Skills 检索、规划、模型、提示组织与缓存策略。

### 回调约定

```python
def respond(messages, tools, context):
    result = my_harness.run(messages=messages, tools=tools, context=context)
    return {
        "content": result.get("content"),
        "tool_calls": result.get("tool_calls", []),
        "selected_skills": result.get("selected_skills", []),
        "metrics": result.get("metrics", {}),
    }
```

`tool_calls` 使用标准函数调用格式，也支持 JSON 对象形式的 `arguments`。

```json
{
  "content": null,
  "tool_calls": [
    {
      "id": "tool-1",
      "type": "function",
      "function": {"name": "get_climate_settings", "arguments": "{}"}
    }
  ],
  "selected_skills": ["climate-air-conditioning"]
}
```

工具回执追加到消息历史后，Runner 会再次调用 Harness。没有 `tool_calls` 且存在自然语言 `content` 时，本轮结束并进入下一轮用户消息。整个用例共用同一个模拟器世界，每个新用例独立初始化。

`context` 提供公开时间、地点、技能库路径和 CAR-bench 策略。参考技能、参考动作、工具返回答案与目标状态由评测端持有。`harness_cases.jsonl` 的 `context_init_config` 用于初始化模拟器，输入模型时通过 `public_context` 提供当前公开信息，剩余车况通过工具读取。

可选返回 `plan` 和每项调用的 `skill`、`dependent_on_action_index` 作为真实规划日志。`metrics` 可记录 Harness 自己的 TTFT、prefill token、cache 命中、总推理耗时等指标。Runner 额外记录每次 Harness 调用时延和真实工具执行时延。

### 兼容 OpenAI Chat API 的 Harness 或模型服务

```powershell
$env:HARNESS_BASE_URL = 'http://127.0.0.1:18088/v1'
$env:HARNESS_MODEL = 'your-model'
python -X utf8 -B harness_runner.py --adapter adapters/openai_compatible.py:respond --limit 5 --output traces/chat_api.jsonl
```

`HARNESS_API_KEY`、`HARNESS_TEMPERATURE`、`HARNESS_MAX_TOKENS`、`HARNESS_TIMEOUT` 可按实际服务设置。可用 `HARNESS_TRACE_SKILLS` 传入逗号分隔的指定技能名。复杂 Harness 可直接实现自己的动态检索和多步缓存机制。

## 4. 在其他语言或框架的 Harness 中运行

启动本地模拟器 HTTP 接口。

```powershell
python -X utf8 -B simulator_bridge.py --port 18769
```

| 请求 | 用途 |
|---|---|
| `GET /health` | 检查模拟器是否运行。 |
| `GET /v1/tools` | 取得标准工具函数定义。 |
| `GET /v1/skills` | 取得 TRACE 原始技能索引。 |
| `GET /v1/skills/{skill_name}` | 读取指定技能全文。 |
| `POST /v1/sessions` | 传入 `profile` 和用例的 `context_init_config`，创建独立世界，返回 `session_id` 及公开上下文。 |
| `POST /v1/sessions/{session_id}/tools` | 传入 `{ "name": "工具名", "arguments": {} }` 执行真实模拟工具，返回回执。 |
| `GET /v1/sessions/{session_id}/context` | 获取公开时间和地点。 |
| `GET /v1/sessions/{session_id}/state` | 供评测端取得真实状态和已执行工具轨迹。 |
| `DELETE /v1/sessions/{session_id}` | 当前用例结束后释放模拟会话。 |

外部 Harness 读取每个用例的 `user_turns`，在初始世界中逐轮进行多步工具调用，保存实际工具调用、工具回执、回复、Skills 与时延。每个用户轮可以产生多次调用。同一用例中的各轮始终使用同一个 session ID。

## 5. 轨迹结果和准确率检查

Runner 输出 JSONL，每行对应一个实际 Harness 的完整多轮轨迹。`messages` 保存真正交给 Harness 的会话历史，`tool_trace` 包含实际工具与参数、返回、调用次序和执行时延，`model_requests` 包含 Harness 报告的技能选择、规划及推理指标。若提供监督文件，则输出以下可复核检查。

| 检查 | 含义 |
|---|---|
| `complete` | Harness 是否完成全部用户轮。 |
| `final_state_match` | 与预期最终座舱和导航状态是否一致。 |
| `all_turn_goal_states_match` | 每个用户轮的语义目标状态是否匹配。 |
| `all_turn_reference_states_match` | 每个用户轮的完整参考状态投影是否匹配。 |
| `exact_tool_sequence` | 工具名称、参数和执行顺序是否完全匹配参考。 |
| `all_tools_succeeded` | 实际工具调用是否返回成功。 |

这些指标是本地轨迹一致性与环境状态检查。参考顺序存在一条确定的合法执行方式，独立工具调用顺序可以不同，因此状态指标与严格序列指标分别可见。自然语言答复正确性和完整的 CAR-bench 策略奖励仍需单独评估，Runner 保留完整答复及执行记录。

## 6. 从监督轨迹重新生成数据集

在独立输出目录重建，便于保留现有数据文件。

```powershell
$env:TRACE_WORKFLOW_DATA_DIR = "$(Get-Location)/dataset_rebuilt"
python -X utf8 -B trace_pilot/test_data/trace_dialogue5000/build_supervision.py
python -X utf8 -B trace_pilot/test_data/trace_dialogue5000/generate_codex_dialogues.py
python -X utf8 -B trace_pilot/test_data/trace_dialogue5000/verify_dialogues.py "$env:TRACE_WORKFLOW_DATA_DIR/dialogues_codex_5000.json"
```

如需另一次本地 Qwen3 文本生成，指定自己的模型和 llama.cpp 服务程序，生成脚本会保存每轮文本检查点并支持续跑。

```powershell
$env:TRACE_QWEN_MODEL = 'C:/path/to/Qwen3-1.7B-Q4_K_M.gguf'
$env:TRACE_LLAMA_SERVER = 'C:/path/to/llama-server.exe'
python -X utf8 -B trace_pilot/test_data/trace_dialogue5000/generate_dialogues.py --slots 16
```

将重新生成的完整 JSON 转为 Harness 输入。

```powershell
python -X utf8 -B prepare_harness_inputs.py --dataset "$env:TRACE_WORKFLOW_DATA_DIR/dialogues_codex_5000.json" --output "$env:TRACE_WORKFLOW_DATA_DIR/harness_cases.jsonl"
```

监督生成的种子为 20261219，原始 Skill Bank SHA-256 可由 `source.json` 逐项检查。Codex 文本生成使用按领域编写的语言改写规则，Qwen3 文本生成采用受监督的语义片段约束解码，以保护操作、数值、地点和确认关系。

数据来源及许可包括 [CAR-bench](https://github.com/CAR-bench/car-bench) 的 MIT 许可、[TRACE](https://github.com/Darwin-Agent/Car-bench-TRACE/tree/309714aa7dcc4c54ae1f7d2bff0fbc4908593285/skills_bank) 的 MIT 许可。北京路网由本地仿真平台提供的 OpenStreetMap 提取数据构建，© OpenStreetMap contributors，遵循 [ODbL](https://www.openstreetmap.org/copyright)。许可文本位于 `provenance/`。
