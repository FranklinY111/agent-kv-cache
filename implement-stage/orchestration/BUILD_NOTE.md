# Build note
| Rung | Feature | Acceptance | Tier | Status |
|---|---|---|---|---|
| F0 | 读取日志 | python -B prefix_lab/orchestrate.py --smoke | MUST | ✅ |
| F1 | 因果前缀、切分 | python -B -m unittest discover -s prefix_lab -p test_orchestrate.py | MUST | ✅ |
| F2 | 训练、预测与决策损失 | python -B -m unittest discover -s prefix_lab -p test_orchestrate.py | MUST | ✅ |
| F3 | 联合分组和对照实验 | python -B prefix_lab/orchestrate.py | MUST | ✅ |
| F4 | 跨域及推断 | python -B prefix_lab/orchestrate_transfer.py | MUST | ✅ |
| F5 | 补充迁移划分与少样本校准 | python -B prefix_lab/orchestrate_topology.py 和 python -B prefix_lab/orchestrate_support.py | SHOULD | ✅ |
## Run record
项目无 Git 仓库。
F0 smoke exit 0，四份日志合计 1980 段，inventory_smoke.json 已核对。
F1 exit 0，2 项测试与 F0 回归。零售 19188 步，航空 7128 步。
F2 exit 0，4 项测试。单折工具头在 CUDA 端两次训练结束，有限值核验通过。
F3 exit 0，两个领域五折，全部 26316 步覆盖一次。训练与评分含内折预测用时见 summary.json。
F4 exit 0，双向迁移。orchestrate_infer.py --verify 重载权重并复现全部 26316 步的派发与静态计费。orchestrate_condition.py 和 --trigger 已运行，条件与普通输入分别读各自阈值。单物理槽探针 32 对路径、372 请求，逐请求误差为零。参见 [运行结果与边界](../../prefix_lab/ORCHESTRATION.md)。

F5 exit 0，先保存源域学得的分组，再读目标域路径评分。少量目标示范共 180 次布局求解。orchestrate_ablate.py exit 0，复现强基准全部派发并核对只改变分组的结果。

最终在 prefix_lab 下运行 unittest discover，38 项通过，其中本轮新增 9 项。测试进程末位附加已有本地 tokenizers 所在 site-packages。orchestrate_view.py exit 0。Node 模拟 DOM 的两域、五折、四种分组共 40 视图切换通过，未在浏览器做截图验收。报告本地链接、结果 JSON 的解析检查通过。

## Assumption review

ask 模式为 never。主表的语义假设与接口决定全文在 [ASSUMPTIONS.md](ASSUMPTIONS.md)。接口为 A6 输出路径、A12 环境与复现、A16 分折推断与阈值、A18 离线交互页。A1 源自用户，其余选择除 A16 复核修正外为研究默认值。迁移实验另列 [X01–X07](TRANSFER.md)，包含 X05、X07 的接口和五项语义选择。

执行与复核均为 Codex GPT-6 系列。reviewer_route 返回 host-default / codex / gpt-6-astra / xhigh / native。实际临时复核者 orch_sweep 自报 Codex GPT-6，review_independence = same_family，acceptance_status = provisional。首轮 [原文](SILENT_ASSUMPTION_SWEEP_1.json) 0 项未声明。增量 [原文](SILENT_ASSUMPTION_SWEEP.json) 0 项未声明、1 项过时接口，即 A16 需区分两种阈值文件。已对照生成脚本和推断读出路径更正。两轮额度用完，修正及新增 A17–A20 由执行者本地复核，未获独立复审。

## Deferred

本轮范围内无未接通的占位实现。真实主模型触发、低置信复核的闭环与任务奖励在后续在线实验中另测，当前 review 只返回标记。

## Blockers

无。
