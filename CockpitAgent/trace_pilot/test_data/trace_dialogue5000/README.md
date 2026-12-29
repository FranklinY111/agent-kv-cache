# TRACE 北京座舱多轮对话数据集 v1

本数据集以 CAR-bench Base 任务的人物画像及需求为依据，采用 TRACE 最终版本原始 Skill Bank 和项目现有北京仿真平台接口。原始任务通过 `persona_source_task_id`、`source_persona` 和 `source_instruction` 保留来源，中文请求及参考动作根据本地环境重新构造。

[CAR-bench 原始任务](https://huggingface.co/datasets/johanneskirmayr/car-bench-dataset/tree/main/tasks) · [TRACE Skill Bank](https://github.com/Darwin-Agent/Car-bench-TRACE/tree/309714aa7dcc4c54ae1f7d2bff0fbc4908593285/skills_bank)

## 规模

| 指标 | 监督集 | 每套对话集 |
|---|---:|---:|
| 独立监督轨迹 | 1000 | 1000 |
| 多轮对话记录 | 1000 | 5000 |
| 用户轮次 | 2290 | 11450 |
| 工具调用 | 9016 | 45080 |
| 每用户轮最少工具数 | 2 | 2 |
| TRACE 原始技能 | 30 | 30 |
| 仿真工具 | 47 | 47 |
| CAR-bench 来源画像及任务 | 94 | 94 |

共有 26 类工作流。其中 743 条监督轨迹包含两轮用户交互，224 条包含三轮，33 条包含四轮。仿真已逐步复核 9016 次工具回执、3351 次写操作后的环境状态、2290 个逐轮状态和 1000 个最终状态。

## 文件

| 文件 | 内容 |
|---|---|
| `supervision_1000.jsonl` | 一行一个参考轨迹，包含初态、用户任务要求、Skills、完整工具调用与实际回执。 |
| `dialogues_qwen3_partial.json` | 本地 Qwen3-1.7B-Q4_K_M 已完成的 3985 条对话，覆盖 797 条监督轨迹。用户要求停止后保存并校验。 |
| `dialogues_codex_5000.json` | Codex 根据各类座舱任务独立编写语义保真的中文改写规则，按用户画像及轮次生成的五种表述。 |
| `supervision_stats.json` | 监督任务、技能和工具覆盖统计。 |
| `replay_verification.json` | 监督轨迹独立回放结果。 |
| `dialogues_qwen3_partial.verified.json` 与 `dialogues_codex_5000.verified.json` | 对话数据集逐行与监督轨迹比对的校验报告。 |

两套文本使用共用 `supervision_id`，每条完成的监督轨迹各有 `variant_id` 1 至 5。Qwen3 通过约束解码选择中文表达及连接词，监督语义片段、数值和地点受保护，然后渲染完整用户消息和助手答复。Codex 集使用独立编写的领域改写规则和轮次结构。两者的工具列表、参数、回执、关联 Skills 和环境状态对齐，797 个共有监督轨迹上的完整用户对话文本无精确重复。

## 记录格式

- `task_id`、`supervision_id`、`variant_id`、`text_model` 标明记录身份和文本来源。
- `persona`、`persona_source_task_id`、`persona_style`、`source_instruction` 保留模拟用户属性和原始需求。
- `context_init_config` 和 `initial_state` 用于初始化与评测。
- `skills` 和 `turns[].skills` 为 TRACE 原始技能参考。
- `actions` 保存 CAR-bench 风格的有序全局动作序列，使用 `index` 和 `dependent_on_action_index` 表达前置依赖。
- `turns[].input` 为实际用户对话文本，`reference_reply` 为实际助手参考回复，`supervised_user` 与 `supervised_reply` 保留生成前的监督内容。
- `turns[].calls` 包含各次工具名称、参数、技能及写操作后的状态，`expected_results` 为逐项对应的仿真原始返回值。
- `turns[].goal_state`、`expected_state`、`expected_final_state` 用于评测动作结果及副作用。
- `messages` 将上述内容展开为按顺序排列的 `user`、`assistant`（工具调用）、`tool`（真实回执）及 `assistant`（自然语言回复）消息，可以直接读取为多轮工具对话。

每个 JSON 记录包含完整监督，无需额外解引用监督文件。仿真回放标签与工具执行结果在两个数据集中共享，因此可以用同一监督 ID 比较文本表述变化对被测 Agent 的影响。
