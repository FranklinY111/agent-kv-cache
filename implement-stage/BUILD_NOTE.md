# 分域上下文迭代

| 编号 | 目标 | 验证 | 等级 |
|---|---|---|---|
| F0 | 真实仿真回执落盘 | python -B prefix_lab/context_run.py --smoke | MUST |
| F1 | 独立视图、预算、依赖、隔离 | python -B prefix_lab/test_context.py | MUST |
| F2 | 受限动作和实参闭环 | python -B prefix_lab/context_run.py --dev | MUST |
| F3 | 模型与规则的成对验证 | python -B prefix_lab/context_run.py | MUST |
| F4 | 对齐等质任务与实际请求 | python -B prefix_lab/context_audit.py | MUST |

## Run record
无 Git 仓库，按文件和运行产物记录。
F0 退出 0，results/context_smoke.json 保存实际 get_climate_settings 回执。F1 首次 3 项通过。
F2 首测 611/677 严格一致，修正多种风向、内循环、换路线偏好与空调开关后，在全部开发变体上从 3354/3385 到 3385/3385。最后一次 F0、F1、F2 均退出 0。该结果只检查实现。
F3 两个旧版开发试跑分别保存在 context_pilot、context_pilot2。根据最短与最快、温区的混淆按字段改写提示。正式 314159 退出 0，共 1500 条记录。原始提示与计分在 results/314159/context_v2。
F4 退出 0，737 对请求、467 段双通过。F0、F1（7 项）、原有 test_lab（7 项）、全部开发组 3385 轮复查通过。

## Deferred
原生全量函数生成和后端统一 KV 池仍按原计划独立验收。

## Blockers
无。F0–F4 均通过，无占位实现。重跑 F3 时使用 --out 指向新目录。

## Review
ARIS 默认独立上下文复核，实际为 GPT-6 同系列，结论为 provisional。首轮 4 项语义和 1 项接口遗漏、2 组表述需修订，已补记 A16–A20 并更正 A4、A8 和 A14。复核上述发现剩余 0 项。ASK never，20 项约定均列于 ASSUMPTIONS.md，15 项 default，5 项 sweep。详见 SILENT_ASSUMPTION_SWEEP.json。

另用 Node 运行对照页展示逻辑，737 对可读，11 对选择不同，55 对分域提示含显式依赖。
