# 构建记录
复用本地工具目录、分词器、集合划分求解器、τ-bench 数据处理和模型服务。实现遵循可运行的最小入口，再逐步扩展。
| 阶段 | 检查 |
|---|---|
| F0 | scoped_run.py --smoke 读取真实两域 |
| F1 | scoped_run.py --prepare 生成无当步泄漏的训练与测试预测 |
| F2 | scoped_run.py 编译并核对分区、token 及评测 |
| F3 | scoped_flow.py、scoped_nav.py 依赖分析与案例 |
| F4 | scoped_probe.py 实际模型选工具与对照 |

## 结果

工作区无 Git 仓库。本轮各阶段入口均已成功运行，无未接通的占位代码。可使用[复现命令](../../prefix_lab/SCOPED.md)。
- F0 与 F1 读取零售 16、航空 14 个工具，按用户分折。使用 CPU 重新训练。实际工具选择步骤 14,285 个。
- F2 逐步回放的训练目标与全部 60 个求解结果相符。推断入口重放全部调用与批量路径、token 计费相符。重新编译两域的 routes.json 哈希未变。通用入口四工具样例和 70 工具目录已运行。
- F3 保守提取调用关系，技能块排序及计划调度示例已运行。动态规划另核对过小规模穷举。单槽硬件的 24 次请求逐条核对通过。
- F4 Qwen 1,140 个自由生成样本及 342 个受限选择样本已做记录复核。45 个本地单元测试通过。Node 模拟 DOM 检查 594 个有序工具组对和反向选择，未用浏览器截图验收。

## 假设复核

ask = never。主表见 [ASSUMPTIONS.md](ASSUMPTIONS.md)，接口 A8 位置编号、A14 通用输入及交互页、A16 单步推断、A23 探针只读复核。其余行记录语义假设。A1 为用户目标，其余根据默认值或复核修订。附属协议见 [flow](../../prefix_lab/results/scoped/flow/README.md)、[nav](../../prefix_lab/results/scoped/nav/README.md)、[probe](../../prefix_lab/results/scoped/probe/protocol.md)、[constrained](../../prefix_lab/results/scoped/constrained/protocol.md)。

reviewer_route 两轮均为 codex / host-default / gpt-6-astra / xhigh / native。实际为 Codex 同系列会话 scoped_review，review_independence = same-family，acceptance_status = provisional。[第一轮](SILENT_ASSUMPTION_SWEEP_1.json) 记录五处未声明的语义选择及四处表述需修正，均已改到假设表。[第二轮](SILENT_ASSUMPTION_SWEEP.json) 确认上述修正，无新增语义项，另发现一处复核会覆写环境记录的接口问题。两轮额度已用完，执行者修订两个探针为纯复核时只读，并检查全部指标、模型与服务指纹、文件修改时间保持不变，未再作外部复审。

## 边界

这是工具目录与调度原型。在线选参、工具执行、真实任务成功率和并行墙钟不在本轮的验证范围内。
