# 用 AOrchestra 的三项评测检验动态委派

**优先做 GAIA。** 用相同题目和相同模型，检验允许主智能体直接执行后，能否在保住准确率的同时减少开销。再用 Terminal-Bench 2.0 和 SWE-bench Verified 检查在真实环境中执行、修复和重新验证的能力。原来设想的 τ²-bench 适合单独检验“用户回复改变了委派时机”这个机制。

## 1　对齐公开结果

[AOrchestra，ICML 2026](https://proceedings.mlr.press/v306/ruan26e.html) 的[正文表 1 与附录 A](https://arxiv.org/html/2602.03786v2#S4)给出了以下结果。数值是论文所列 Gemini-3-Flash 配置的 pass@1 / pass@3，单位为百分比。本页未重新运行模型。

| 方法 | GAIA，验证集 165 | Terminal-Bench 2.0，89 中抽 70 | SWE-bench Verified，500 中抽 100 |
|---|---:|---:|---:|
| ReAct | 49.09 / 66.06 | 28.57 / 47.14 | 64.00 / 82.00 |
| OpenHands | 66.06 / 72.73 | 31.43 / 51.43 | 48.00 / 66.00 |
| mini-SWE-agent | 58.18 / 68.48 | 34.29 / 50.00 | 56.00 / 85.00 |
| Claude Code | 未报告 | 32.86 / 48.57 | 22.00 / 42.00 |
| **AOrchestra** | **80.00 / 86.06** | **52.86 / 57.14** | **82.00 / 86.00** |

另外两个模型设置为 DeepSeek-V3.2 与 Claude Haiku 4.5。原文未报告 Claude Code 在 GAIA 上的结果，也没有 Claude Code 与 DeepSeek-V3.2 组合。主控最多 10 次尝试，子智能体每次最多 50 步，其他基线的步数上限为 500。完成子任务后还有一次执行轨迹审阅。相同的步数上限并不保证总 token、API 费用或耗时相同。[实验设置与附录 A.3](https://arxiv.org/html/2602.03786v2#A1)

**最值得先看的差距。** [表 3](https://arxiv.org/html/2602.03786v2#S4.SS3.SSS2) 中，GAIA 的 Gemini-3-Flash 配置下 ReAct 每题约 0.070 美元，AOrchestra 每题约 0.79 美元，准确率相差 30.91 个百分点，均费相差约 11.3 倍。这个比例来自两种完整系统，不能直接归为创建子智能体的费用。作者的混合模型成本优化版本为 75.15% 和每题 0.57 美元，应与共享相同模型池的方案比较。TaskCraft 是其 SFT 数据来源，不能当作第四个主评测集。

## 2　复现时先锁哪些东西

核对的[官方仓库版本](https://github.com/FoundationAgents/AOrchestra/tree/b58e4d868e99a360873fd10bb2cc95f49be799ff)为 b58e4d8。开源示例使用 Gemini 2.5 Flash 并限制任务数，不等于主表设置。

| 评测 | 可以对齐的部分 | 实际操作 |
|---|---|---|
| [GAIA](https://github.com/FoundationAgents/AOrchestra/blob/main/config/example/benchmarks/aorchestra_gaia.yaml) | 2023 validation 全部 165 题。搜索、页面提取、代码执行、图像和音频工具见[附录 D](https://arxiv.org/html/2602.03786v2#A4) | 所有方法使用相同附件、工具后端、超时、模型快照。在线检索有时效性，交错运行各方法并记录检索时间。使用验证集复现论文时锁定配置，避免同时拿这 165 题调参 |
| [Terminal-Bench 2.0](https://github.com/FoundationAgents/AOrchestra/blob/main/bench_aorchestra_terminalbench.py) | 原文为随机 70 题。所查仓库没有确认这 70 个 ID 的独立清单。[加载器](https://github.com/FoundationAgents/AOrchestra/blob/main/benchmark/bench_terminalbench.py)按目录排序，入口只设 max_tasks 会截前 N 项 | 首选所有方法共同跑 89 题。经费有限时事前冻结同一份 70 题清单，所有方法共同重跑。明确标明抽样差异 |
| [SWE-bench Verified](https://github.com/FoundationAgents/AOrchestra/blob/main/benchmark/swebench/swebench_selected_ids.json) | 公开清单共 100 个唯一 ID，和论文抽样规模一致。仅凭题数无法证明逐题就是论文所用样本 | 锁定 ID、提交基线、初始容器和测试器。核对[示例配置](https://github.com/FoundationAgents/AOrchestra/blob/main/config/example/benchmarks/aorchestra_swebench.yaml)中的 validate 和 10 题限制。[执行入口](https://github.com/FoundationAgents/AOrchestra/blob/main/bench_aorchestra_swebench.py)先构造任务列表再过滤，应检查实际加载的 ID 集合与清单完全一致 |

SWE-bench 的[评分与强制提交修复](https://github.com/FoundationAgents/AOrchestra/pull/10)已合并。核对时，[跨委派保留代码修改的 PR](https://github.com/FoundationAgents/AOrchestra/pull/11)仍为开放状态。正式实验先做一个简单测试，让一个分支留下改动、下一分支读取它、最后只提交一次。记录使用的提交和所有修补，防止把执行器状态丢失误判为委派策略差异。不能从这些修改直接推断论文成绩有误。

## 3　如何判断优势来自哪里

| 证据 | 最少比较 | 解释 |
|---|---|---|
| 主结果 | 同题重跑 ReAct、原版 AOrchestra、所提方法 | 看相同预算的 pass@1 和达到相当成功率所需费用。附表补 OpenHands、mini-SWE-agent 和适用的 Claude Code |
| 直接执行权 | AOrchestra 加直接行动能力，以提示选择 vs 学习选择 | 如果两者打平，优势可能主要来自新增动作 |
| 独立执行的价值 | 固定四元组与分解方案，同一会话执行 vs 独立执行 | 若单体能复现好处，应将收益归于规划或上下文处理 |
| 偏好或观测改变策略 | τ²-bench 中相同前缀，先观察或直接行动，分别交叉自执行和委派 | 检查新信息是否改变委派的相对价值，详见[既有配对设计](EXPERIMENT.md) |

以相同 335 题规模估算，每种方法每题 3 次是 1,005 条完整运行，五种方法为 5,025 条。若 Terminal-Bench 用完整 89 题，则为每种方法 1,062 条、五种方法 5,310 条。历史分数另列。模型、预算、工具或题目不一致时，不直接做显著性比较。先在独立开发题测每类单次真实成本，再乘对应条数。

每条轨迹报告全部分支的输入、输出、缓存、思考、轨迹审阅、工具、失败重试和最终归并成本。延迟实测端到端 p50 和 p95。结果按题配对，按任务聚类估置信区间。按可见工作线索和是否存在依赖链分组，不能把整个 GAIA 都标为并行，或整个终端和软件修复集合都标为串行。

---

## 附页　τ-bench 和 τ²-bench 到底考什么

[τ-bench](https://arxiv.org/abs/2406.12045) 中的 τ 取自 Tool、Agent、User。一次测试从一位模拟顾客提出需求开始，到对话结束后检查业务状态为止。同一任务可以有多条合理对话和读取路径。模型要在看不到全部用户偏好的情况下，逐步收集信息、按政策调工具，并交付正确结果。

**四个组成部分**

- **模拟用户**拿着隐藏任务说明，例如身份、希望换什么、无货时是否接受替代。它按对话进展回答，可能先只透露部分条件。
- **被测智能体**能看到政策、工具接口、公开对话和工具返回。它看不到标准动作和隐藏用户说明。
- **业务环境**包含订单、机票或设备状态。读取动作获得信息，写入动作改变状态。每次独立试验均须重置。
- **评分器**在结束后判定是否满足任务目标。初代主要核对最终数据库和必要沟通内容。τ² 的具体项目看任务的 reward_basis，包括数据库、环境断言、特定动作、沟通或自然语言断言等。不能假设一个最终得分覆盖所有中间违规。[评分代码](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/src/tau2/evaluator/evaluator.py)

**一笔典型零售换货怎么走**

1. 顾客提出更换键盘和恒温器。按政策先验证身份，再读取订单并检查状态。
2. 依次读取相关商品信息，核查可选规格、库存和差额。系统不应把愿意买某种型号推成接受任意替代款。
3. 若首选缺货，用户可以接受备选，也可以只换另一件。已经说清楚就直接使用，尚未透露则询问。
4. 汇总完整换货清单、差价及结算方式，按要求征得明确确认，再由一个执行者提交更新。
5. 系统核查最终状态和题目要求的沟通内容。如果客服口头说已换货但实际没有更新，依赖该更新的任务就不能通过。

这个例子来自[真实训练题 0 和 1](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/data/tau2/domains/retail/tasks.json)的设定，步骤是教学示意。两题的前四个参考读取相同，目标清单不同。不能假设它们实际产生的对话逐字一致。

**τ² 新增什么？** [τ²-bench](https://arxiv.org/abs/2506.07982) 在电信环境中引入双方都能操作的共享世界。例如客服能查询套餐、按规则处理线路问题，用户能在手机上调整网络设置、重启并报告结果。客服需要依据新反馈决定下一步。用户属于被模拟的环境参与者，和主智能体派出的子智能体承担不同职责。

本项目固定的 v1.0.1 数据中，航空、零售、电信的 train 分别为 30、74、74 题，test 分别为 20、40、40 题。三域 base 合计 278 题，包含以上两部分。若用 train 学习，正式泛化评估应留出 test，不能把整个 base 当成未见评测。[已核对的数据](pilot/audit.json)

**为什么指标名称容易混淆？** [τ-bench 的指标定义](https://arxiv.org/html/2406.12045)中，pass@k 考察 k 次中至少成功一次，pass^k 考察 k 次全部成功。例如同一题四次中三次通过，从四次里抽两次，六种组合中全部至少成功一次，只有三种两次都成功，因此 pass@2 为 100%，pass^2 为 50%。前者衡量多次尝试能否找到解，后者衡量每次服务都可靠的程度。两个体系的 k = 1 才有相同含义。

**为什么把它放到机制实验里？** 它能观察用户反馈前后，适合独立处理的部分如何变化。例如子智能体可以先找出哪些型号有货，等顾客表态后再由主智能体做选择。若要求它直接决定最终型号，则可能还缺信息。这里默认遵守[零售](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/data/tau2/domains/retail/policy.md)、[航空](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/data/tau2/domains/airline/policy.md)和[电信](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/data/tau2/domains/telecom/main_policy.md)一次最多调用一个业务工具的规则。可以并行分析已有证据，不能通过违反环境规则取得加速。
