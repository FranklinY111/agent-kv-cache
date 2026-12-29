# Build Note
| Rung | 内容 | 检查命令 | Tier | Status |
|---|---|---|---|---|
| F0 | 目录入口 | python prefix_lab/partition_run.py --smoke | MUST | ✅ |
| F1 | 结构及长度 | python -m unittest discover -s prefix_lab -p test_partition.py | MUST | ✅ |
| F2 | 求解与界 | python -m unittest discover -s prefix_lab -p test_partition.py | MUST | ✅ |
| F3 | 对照及迁移 | python prefix_lab/partition_run.py | MUST | ✅ |
| F4 | 本地前缀实测 | python prefix_lab/partition_probe.py | SHOULD | ✅ |
## Run record
无 git 仓库。命令使用 -X utf8；环境见复现文档。
F0 exit 0，inventory_smoke.json 存在，30 / 70 / 53，重试 0。
F1 exit 0，3 tests，F0 回归通过。额外探查车控 6400 枚举超过 800 万和 4000 万列限制，无求解结论。用户随后指定 τ-bench，改用 TAU_PROTOCOL.md，F0/F1 同步迁移。
F0/F1 迁移后 exit 0，3 tests，零售、航空分别 16 和 14 个工具，单体静态长度 3796 和 3357。
F2 exit 0，5 tests，包括 40 组随机价格穷举检验与复制样例；F0/1 回归通过，初步编译两域无测试标签。
F3 exit 0，2 域 × 4 预算；F0–F2 回归通过，累计 7 tests。F4 exit 0，188 次请求的冷暖前缀计数吻合，probe/report.json。新增串行实验作为 F3/F4 扩展，单列结果。
## Deferred
不包含在线路由模型训练、策略执行、任务奖励和多租户负载。早期车控全枚举受限，依据用户指示 τ-bench 为当前目标。
## Blockers
当前主实验无阻塞。无模拟数值或占位结果。

## 扩展验收

- 串行原型初次大预算扫描的整数主问题较慢，已终止该次进程，把组数的对偶价格纳入定价后全预算复测通过。独立检查还修正了副本分派路径、迭代上限和 cutoff 边界。
- partition_serial.py、partition_serial_probe.py、partition_checks.py exit 0。实机共 1,480 次请求。对照的 16 份 plans.json 完整重跑差异为 0。partition_compile.py 用单独 JSON 输入复现零售方案，目录完全一致。
- partition_history.py exit 0，四份外部已记录调用，1,980 段、14,285 次工具调用，未丢弃记录。增加词义对照后重跑 checks 与 history 通过。完整口径见 ASSUMPTIONS.md。
- 第一轮假设审阅发现通用入口要求显式 properties，已修复并新增无参数回归断言。
- 最终 unittest 10 项全部通过。partition_view.py exit 0，Node 语法检查及模拟 DOM 的 126 种领域、数据源、成本和布局组合通过。未作浏览器像素验收。交互页仅显示聚合结果，不输出对话正文。
- 第二轮新上下文审阅未发现未登记的语义或接口决策。同模型家族，结论为 provisional。两轮记录见 SILENT_ASSUMPTION_SWEEP.json，展示页 T23 在审阅后由执行方验证。
