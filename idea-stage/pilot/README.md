# 数据核对与复现

[研究主张](../IDEA_REPORT.md) · [交互实验设计](../EXPERIMENT.md) · [文献核查](../NOVELTY_CHECK.md)

这里有两个不同层次的记录。训练集统计来自公开参考动作。模型小测使用零售商品库构造独立读表和判断题。两者都不能给出完整 τ²-bench 通过率。目录中没有调用收费服务或运行正式训练的脚本。

## 原始数据

使用 [sierra-research/tau2-bench v1.0.1](https://github.com/sierra-research/tau2-bench/tree/v1.0.1/data/tau2/domains)，提交 fc0055dc4e0a316c3f83133267fbd6faaa770992。[输入文件指纹](input_hashes.json)校验任务、划分、政策和零售数据库。本地缓存位于本目录的 .data 下。只统计 train，test 只核对 ID 数量、互斥性和与 base 的对应关系。不能用这些训练信息调整正式测试任务。

在项目根目录用 Python 3.11 或更新版本执行。全部统计只用标准库。

~~~powershell
python -B idea-stage/pilot/audit.py
python -B idea-stage/pilot/check_answers.py
python -B idea-stage/pilot/analyze.py
python -B idea-stage/test_paired_effects.py -v
~~~

如果本地缺少公开数据，先运行 `python -B idea-stage/pilot/audit.py --fetch`。仅下载缺失文件，内容与预期不符时停止。分析脚本直接用两份已完成的原始日志，无需模型即可复算。

### 如何读结构统计

[审计代码](audit.py)和[结果](audit.json)保留筛选定义、题号与顾客分组。零售参考动作按 get_order_details 的不同 order_id、get_product_details 的不同 product_id 计数，任一类型有两个及以上即纳入，两个类型之间不累加。严格口径只保留在初始库能按原字符串匹配的键。题 2、3、4 中一个商品编号未命中，但这些题另有足够多的订单。题 46、47 中部分订单编号不匹配，严格口径剔除了这两题。不会自行修复编号或断言原题无解。

对纳入的题，按 cancel、modify、return、exchange 开头的业务动作计数。一个写入可能修改多件商品。参考序列有省略、可能有替代解，也不能说明前缀里什么时候已知对应 ID。电信的参与方直接读取参考动作 requestor 字段。均只用于描述样本和拟定分层，不构造可并行标签。行为约束见[零售](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/data/tau2/domains/retail/policy.md)、[航空](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/data/tau2/domains/airline/policy.md)、[电信](https://github.com/sierra-research/tau2-bench/blob/v1.0.1/data/tau2/domains/telecom/main_policy.md)。

## 两个只读诊断

- [第一次设计](DESIGN.md)、[代码](probe.py)、[原始输出](measurements/rows.jsonl)、[运行元数据](measurements/run.json)。24 组不重叠商品，每组 3 种请求。
- [补充设计说明](FOLLOWUP.md)、[代码](probe_choices.py)、[原始输出](choices/rows.jsonl)、[运行元数据](choices/run.json)。后 12 组商品，每组 4 种状态。简化了查表并更换输出格式，属于看到首批异常后安排的探索性检查。
- [配对分析](analyze.py)与[统计结果](summary.json)。按商品对聚类做 10,000 次有放回重采样。小样本的区间用于提示波动，所有组同分导致的退化区间不能证明相同表现。测量 prompt 输入和生成 token，没有真实价格换算。贪心生成，种子 20261226，缓存关闭，inline 与 fresh 的第一次输入和输出完全相同，该请求实际只跑一次、两组均完整计费。

四种方式依次为一次读两件并回答、同会话先后判断、新会话分别判断但均看到完整材料、新会话每次只给对应商品材料。后两项只能模拟上下文变化。商品分组和结果拼接由程序处理，没有模拟用户、自动分工器、真实写操作和多步委派。模型服务只在运行时绑定本机环回，进程退出即关闭。当前服务使用 CPU，0 GPU 小时。

### 可选的模型复跑

使用本地已有的 Qwen3-1.7B-Q4_K_M.gguf 和 llama.cpp b11719。模型与运行文件指纹见 run.json。默认路径按此工作区设置，用 --exe 和 --model 可替换文件路径。新结果放入其他目录，不覆盖已完成的运行。

~~~powershell
python -B idea-stage/pilot/probe.py --smoke --out idea-stage/pilot/replay-format
python -B idea-stage/pilot/probe.py --out idea-stage/pilot/replay-full
python -B idea-stage/pilot/probe_choices.py --out idea-stage/pilot/replay-choices
~~~

运行其他模型时需改指纹校验并记录为新实验。诊断目标是测试对照能否读出机制，不能从单个小模型推断更强模型的效果。完整轨迹的成本还包括计划、交接、工具、复核、重新查询、失败和缓存复用。

[独立规则核对](check_answers.py)只读渲染出的输入，逐项匹配首选库存、备选与偏好，从中恢复了第一批 72/72 和第二批 48/48 个标准答案。两批都能用确定性查表解决，因此不构成需要自主委派的证据。随机指定的干预商品在第一批有 8 对位于第一项、16 对位于第二项，第二批为 3 对和 9 对。顺序偏差、提示措辞和非思考模式都是限制。

## 为正式研究准备的分析器

[paired_effects.py](../paired_effects.py) 只有分析功能，未连接模拟器。它与上述简化小测使用不同的数据格式。完整交互实验结束后才能喂入真实续跑记录。

~~~powershell
python -B idea-stage/paired_effects.py --example
python -B idea-stage/paired_effects.py path/to/rollouts.jsonl --cost-weight 0 --latency-weight 0
~~~

每行表示一条从对应前缀到终局的真实路径。所有字符串摘要只用作离线一致性检查，严禁提供给决策模型。

| 字段 | 内容 |
|---|---|
| cluster、prefix、replicate | 顾客或任务族、前缀和重复编号，均为非空字符串 |
| start、model、budget | 起始快照摘要、统一模型、统一预算条件。不同预算分别分析 |
| kind、arm | 每组必含 direct 的 D 一条，proposal 的 I0、F0、I1、F1 各一条。机制子集还包含 evidence 的四条 |
| spec | 具体子任务规格的摘要。同种交付物同一时点，I 和 F 必须一致。D 使用空字符串 |
| observation | 先观察再执行的四条路径共享同一观测摘要。其他路径为空字符串 |
| passed、cost、latency_s | 整数 0 或 1，实际总费用和秒数。失败与超时也要计入 |

权重单位是每一费用单位或每秒折算的奖励损失。若使用实验方案的归一化效用，先把相应权重除以开发集固定的费用或时长尺度。默认只按成败计算效用，另报费用与时长的配对差分。g0 和 g1 分别是观察前后的委派减自执行，gamma 是 g1 减 g0。脚本先对每个起点聚合重复，再按前缀等权估计，按任务族重抽样。不会用已看到的赢家伪造可部署策略。最终效果仍需留出任务上的完整策略运行。

[单元测试](../test_paired_effects.py)用人工数字检验计算。覆盖共同改善的抵消、重复不均、432 条设计计数、错误配对与缺失记录拒收。测试数字没有混入任何实测结果。
