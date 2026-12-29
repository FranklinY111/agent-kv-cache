# 从工具集合到可复用的子智能体前缀

[交互实验页](latent.html) · [本机推断](latent_infer.py) · [一个模型、两个 KV 上下文](latent_shared.py) · [与 AOrchestra 的机制对照](AORCHESTRA.md)

**现阶段最有证据的设计是让隐状态判断调用时机，融合结构特征选工具，再对必须可见的集合做物理排序。** 在同一批 114 个原版 τ-bench 历史调用步上，完整规则加全工具时，Qwen3-1.7B 有 37 步的函数名与全部参数和示范相同。用逐步隐状态构造候选并低熵聚焦后有 49 步，加上原来的词法与历史结构信号后有 51 步。融合相对纯隐状态只多 2 步，区间包含零。跨域、缓存和调用时机还各有一个限制。

- **跨域**　冻结双塔直接换目录能产生分数，但在新域选名远弱于根据 schema 与对话字段关系学习的排序器。新域优先保留字段证据，获取独立用户轨迹后再校准。
- **缓存**　已有目录足够稳定时，小菜单会增加重写。先选择安全可见范围，再优化连续命中，分别统计总长和新增量。
- **时机**　即使把航空全部 14 个工具交给执行者，计入模式误判后，真实调用中仍有 28.43% 没有被触发。工具集合的边际覆盖没有覆盖这部分错误。

所有数字是离线历史重放、同机模型调用或受控测量。没有在真实业务系统写入，没有重跑官方交互任务，未得到 Pass¹ 或 Pass⁴。

## 1　具体分工与学习目标

同一冻结 Qwen3-1.7B-Q4_K_M 支持两个独立上下文。**路由槽**只按时间追加已观测对话。**执行槽**把稳定的角色、规则原文和工具定义放在动态状态与微指令前。这样可以共享权重并分别保留 KV。不能把已经看过当前用户的状态直接移到重排过的规则前缀后面。

1. [因果向量](latent_embed.py)通过 [llama.cpp b11719 接口](https://raw.githubusercontent.com/ggml-org/llama.cpp/b11719/include/llama.h)取 assistant 开始标记末位的 2,048 维向量。每条用户消息最多 96 个正文 token，每条普通回复 64 个，已经返回的每次工具只放名称与最多 48 个首尾 token。路由不读当前示范动作、未来回执或奖励，也不生成 token。工具与条款的正文在离线嵌入时上限为 1,000 token，读取尾随 Purpose 标记的最后一位。执行原文不受此截断。
2. [双塔探针](latent_train.py)有 393,506 个可训练参数，宽 96。对话由训练折均值及尺度标准化，工具和条款各自在公开目录内中心化，共享一个键映射。令 $q$ 为单位查询，$P,T$ 为单位条款键和工具键。计算 $a=\mathrm{softmax}(10qP^\top)$，$q'=\mathrm{normalize}(q+0.25aP)$，$z=12q'T^\top$。调用模式由未归一化的查询另接二分类头，主任务是回复或调用，未训练独立的停止类别。
3. 工具与条款关联使用字段、描述、标题、原文的 TF-IDF 和显式函数名命中作弱标签 $W$。无区分度的行不给辅助梯度。对已见工具，将训练折上对应调用的 $a$ 求均值作为关联行，未见工具使用工具键对条款键的配对分布。拟合 10 轮，AdamW，学习率 0.002，批量 512，随机种子基数 42。

$$
L=L_{\mathrm{mode}}+L_{\mathrm{tool}\mid\mathrm{call}}
 +0.25\,\mathrm{CE}(W_y,a)\,\mathbf 1_{\mathrm{call}}
 +0.15\,\mathrm{CE}(W,\mathrm{softmax}(10TP^\top)).
$$

4. [训练后融合](latent_diagnostics.py)只在各外折的三个训练折内拟合两个非负权重，最小化 $-\log\mathrm{softmax}(w_hz+w_x\log p_{\rm SCOPED})_y$。两路基础预测都通过内层留一折取得。融合权重和熵门槛使用同一批训练用户，最终保形校准使用独立用户。融合是看到纯隐状态表现后的探索性对照，保留了旧的 8,192 维特征，包括字段、上轮动作与历史词法，不能宣称完全消除了特征工程。
5. [校准和执行](latent_sets.py)先在训练折内拟合温度，按归一化熵判断是否提示首选。候选生成、硬件价格及可见性约束独立于下游模型的自回归填参。高熵时展开所有必需候选。低熵时在尾部提示首选，允许改选和 REVIEW。本文的硬件代价用于训练门槛与排序，尚未对冻结基座做端到端延迟反传。

## 2　按用户隔离的检验

使用既有 [τ-bench 数据与轨迹说明](ORCHESTRATION.md)。零售 1,380 条轨迹、53 名用户、19,188 个决策、10,360 个调用，航空 600 条轨迹、34 名用户、7,128 个决策、3,925 个调用。包含成功与失败轨迹，同一用户的所有任务、示范模型和重复试次不跨外折。测试折 $f$，校准折 $(f+1)\bmod5$，其余三折训练。测试历史按真实动作继续，模型错误不会改变下一步输入。

### 真实增量输入

先用因果批量前向训练，再对全部 26,316 个决策逐条追加，重新在校准用户上确定阈值。即使两种向量的余弦中位数都约 0.997，调用步首选一致率也只有零售 89.87%、航空 88.38%。量化前向的分批方式需要纳入验证。下表使用逐步追加结果。模式准确率按全部决策统计，工具命中按已知调用统计。

| 数据与路由 | 时机准确率 | 工具首选 | 工具前三 | 时机与具体动作同时正确¹ |
|---|---:|---:|---:|---:|
| 零售 · 原词袋与结构特征 | 75.17% | 79.32% | 93.44% | — |
| 零售 · 纯隐状态 | 80.53% | 74.45% | 90.96% | 71.56% |
| 零售 · 融合 | 80.53% | **80.88%** | **94.38%** | 74.33% |
| 航空 · 原词袋与结构特征 | 63.90% | 63.64% | 83.46% | — |
| 航空 · 纯隐状态 | 70.89% | 58.32% | 80.66% | 55.51% |
| 航空 · 融合 | 70.89% | **65.32%** | **85.27%** | 58.66% |

¹ 所有回复只评价模式，调用需触发且首选工具名正确，未计参数。原系统的选组准确率与此不同。融合相对旧头的首选差值分别为 +1.55、+1.68 个百分点，固定预测下按用户簇重抽的 95% 区间分别为 [0.97, 2.20] 和 [0.05, 3.39] 个百分点。该区间没有包含重训、模型选择或跨域不确定性。

[零售纯隐状态](results/latent/stream/retail_decisions.json) · [航空纯隐状态](results/latent/stream/airline_decisions.json) · [零售融合](results/latent/stream_fusion/retail_decisions.json) · [航空融合](results/latent/stream_fusion/airline_decisions.json) · [原分类器](results/orchestration/summary.json) · [批量训练记录](results/latent/train.json)

### 保形条件、排序与调用时机

每个校准用户均匀抽一次真实调用，按 $s=-\log p_y$ 取第 $\lceil(m+1)(1-\alpha)\rceil$ 小，并在超出 $m$ 时取正无穷。新用户与校准用户可交换、评分模型固定、用户内抽法相同时，秩论证给出**新用户随机一次真实调用**的边际下界。分折按用户任务量均衡，这个前提不能凭样本划分自动成立。保留首选和驻留超集仅扩大原始集合。该下界不适用于低熵子组、整段对话、模型主动判断的调用或任务成功率。参见[保形预测原理](https://arxiv.org/abs/2107.07511)及[本地证明与重抽样分析](results/latent/sets/README.md)。

| 流式融合 | 名义档 | 已知调用的覆盖 | 平均工具数 | 正确触发且覆盖² | 按名排序新增 | LCP 排序新增 | 再保留驻留菜单 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 零售 | 90% | 93.43% | 2.88 | 76.65% | 457.4 | 418.1 | 396.2 |
| 零售 | 80% | 89.76% | 1.59 | 74.40% | 318.6 | 308.2 | 299.9 |
| 航空 | 90% | 100% | 14.00 | 71.57% | 496.9 | 496.9 | 496.9 |
| 航空 | 80% | 81.50% | 3.94 | 59.67% | 508.7 | 456.5 | 429.9 |

² 按真实调用数作分母。此列让模型预测是否调用，误触发也更新驻留槽。末三列按历史调用时机，单位为每次调用新增静态 token，跨对话清空。前两列成本保持必需集合相同，最后允许低熵时保留覆盖全部必需工具的旧目录。航空 90% 每折只有 6–8 名独立校准用户，秩越界，必须回退全量。零售 90% 融合时按每用户一次的测试抽样为 52/53。详见[零售](results/latent/stream_fusion/retail.json)与[航空](results/latent/stream_fusion/airline.json)。

**为什么不能只优化候选数量。** 批量纯隐状态对照中，航空改用两个训练折和两个独立校准折后，校准用户增到 12–15 人。90% 档宽度从 14 降到 8.69，覆盖 94.83%，但新增量从 496.9 升到 746.6，首选也从 58.29% 降到 55.24%。这组同时改变了训练量。零售主种子估算 45.34 ms，重抽校准调用 100 次的第 5、50、95 百分位为 42.71、53.06、65.14 ms。全目录约 50.95 ms。不能据单个种子声称稳定提速。[航空补充实验](results/latent/airline_cal2/airline.json) · [零售重抽](results/latent/sets/retail_sensitivity.json)

## 3　给定必需集合，如何自动编译子 Agent

**在线目录。** 把同一请求下必须可见的工具视为当前子 Agent 的能力范围，每个有效排列对应前缀树的一条路径。工具可以属于多条路径。已驻留序列为 $B$，当前必需集合为 $C$，候选序列为 $A$。把额外工具限制在已命中的完整工具前段。对实际分词序列求

$$
\min_A |A|-\operatorname{LCP}(B,A)
\quad\text{s.t.}\quad C\subseteq \mathrm{tools}(A),\quad
|A|\le 4096,\quad
\sum_{i\in\mathrm{tools}(A)\setminus C}\ell_i\le\epsilon .
$$

额外驻留工具必须连续，因此只需枚举旧目录中可选工具的前 $j$ 个，至多 $m+1$ 种选择。固定集合时总长不变，优先保留每个仍能匹配的完整块，第一处分叉再比较下一个块或结束符的 token 重合长度。前提是工具块边界在实际 tokenizer 下可拼接，且不同块不互为完整前缀，代码在初始化逐对核对。它最小化当前重写，不保证未来轨迹、多槽竞争或任意条款重排的全局最优。

[有限 ε 算法](latent_epsilon.py)通过两域合计 9,750 个小菜单枚举对照。批量隐状态头、零售 90% 档下，ε 从 0 增至 512 时，每次新写从 406.01 降到 397.39，平均多展示 0.245 个工具。旧菜单只含 `calculate`、下一步要 `cancel_pending_order` 时，直接换需 219 个新 token，保留旧工具再追加反而需 228 个。原因是旧结束符和新 schema 开头的部分重合更少。[断点证明与完整表](results/latent/epsilon/README.md)

**原文树。** 规则原文按连续片段建立可逆索引，零售 41 块、航空 34 块、座舱 489 块。τ 两域第二个二级标题前为共享根，其余以业务章节为单位。学习到的条款概率与按候选工具概率加权的训练关联相加，取累计 80% 概率质量生成规划提案。这个 80% 是启发式阈值，没有条款语义覆盖保证。验证引用同一词法弱标签，有偏向词法的局限。执行和写入前仍需要完整原文复核与外部授权，材料范围未知时保守回退，超预算拒绝。可逐字还原不代表所有适用条款都选中了。

τ 的规则较短，零售主实验完整规则物理对齐后平均新增 408.2 个 token，动态投影并复用旧块仍需 514.4。航空 80% 档分别为 484.5 和 719.5。因此填参统一给完整规则。这里的编译器额外标明规则章节，模板与第 2 节的 JSON 行目录不同，绝对 token 数不可混用。

座舱按技能声明建立叶，贪心合并公共 schema 的 token 总量最大的两个子树，共同块上移。开始导航、增加途经点、替换途经点共享角色以及偏好、当前导航状态、地点解析、候选路线四份 schema，共 934 token。开始导航切到添加途经点时，新增静态量从 4,421 降到 3,510。给定参考技能序列，6,323 次调用平均从 2,131.5 降到 1,996.9。若以工具被声明的频次排序为强基线，额外收益只有 0.62%。这棵树由声明与分词长度决定，没有用示范技能拟合，也没有全局最优证明。

30 份技能纯规则共 95,694 token，加上工具和本轮包装共 105,013。即使已知正确技能与该轮实际工具，所有原文放进单个 4,096 token 槽只在 8.18% 的轮次可行，按正确技能归属拆槽后为 51.70%。采用 8,192 token 分槽时样本内均可放入。这个容量上界不代表可并行执行或自动选择正确技能。

[原文树](results/latent/policy/car_tree.json) · [导航三分支原文](results/latent/policy/navigation_example.json) · [规则投影、声明覆盖、容量和控制组](results/latent/policy/README.md)

## 4　执行、时延与真实物理驻留

### 配对填参

从 114 个任务各选一个已知调用步，零售 64、航空 50，共 74 个域内用户簇。每组同一段历史、完整政策及 Qwen3-1.7B，温度 0，最多生成 256 token。语法只允许可见函数名或 REVIEW，字段、数值和数组由模型生成。名参一致要求函数名及规范化 JSON 全等。只测 90% 档，80% 仅评估路由。每个唯一请求从空执行槽开始，相同请求核对后复用。该设计不能评价目录外工具幻觉或授权安全。

| 方案 | 目录含示范工具 | 最终名称一致 | 名称及参数一致 |
|---|---:|---:|---:|
| 全目录 | 114 | 56 | 37 |
| 批量隐状态 · 只缩目录 | 108 | 73 | 46 |
| 批量隐状态 · 低熵聚焦 | 108 | 80 | 51 |
| 批量隐状态 · 低熵只给首选 | 105 | 80 | 52 |
| 批量隐状态 · 始终只给首选 | 80 | 80 | 47 |
| 逐步追加 · 隐状态聚焦 | 108 | 75 | 49 |
| 逐步追加 · 融合聚焦 | 110 | 84 | 51 |

- 流式融合相对全目录在名参上新增 16 个匹配、损失 2 个，净增 12.28 个百分点，按域分层并重抽用户 5,000 次的配对 95% 区间为 [5.13, 19.51] 个百分点。相对逐步纯隐状态的差值为 +1.75 个百分点，区间 [−2.65, 6.67]。零售从全目录的 25/64 升到 35/64，航空从 12/50 升到 16/50。
- 批量低熵聚焦相对始终只给首选的名参差值为 +3.51 个百分点，区间 [−2.11, 9.09]。流式融合直接取首选能匹配 87 个名字，交给执行者后匹配 84 个。重新选择仍可能改错。
- 流式融合仍有 15 个提案出现可见摘录中未找到的 ID，可能来自截断或生成错误。按规则只在窄目录遇到无效提案或不可见 ID 时切换到同一步全目录记录，触发 7 次，51 个匹配降到 50 个。纯隐状态触发 9 次，49 个匹配不变。该反事实回放未实际发起第二轮会话请求，证据缺失时应回查原回执或请求澄清。

[批量配对验证](results/latent/exec/README.md) · [首选对照](results/latent/exec/top1/report.json) · [增量配对统计](results/latent/exec/stream/report.json) · [单次扩域](results/latent/exec/stream/fallback.json)

### 哪一段可以少于 1 ms

| RTX 5080 Laptop，本机单条输入 | 零售 P50 / P95 毫秒 | 航空 P50 / P95 毫秒 |
|---|---:|---:|
| 已有向量，CPU 纯隐状态头 | 0.159 / 0.206 | 0.158 / 0.186 |
| 已有向量，CPU 头加候选规划 | 0.268 / 0.336 | 0.265 / 0.352 |
| 路由槽真实追加，含取向量及决策 | 13.69 / 32.16 | 13.20 / 18.33 |

前两行每域 500 次，最后一行每域 14 段轨迹去掉首步，分别 164 和 124 步，中位新增 60 token。不包含启动、分词、执行模板拼接、下游解码和工具。融合需另算旧头特征，表中没有把纯头耗时套到融合上。[流式计时](results/latent/latency.json)

硬件价格由 144 次独立单槽标定得到，近似 $18.236 + 0.060883(N_{\rm fresh}+32)+1.468\,\mathbf1_{\rm switch}$ 毫秒，样本内平均绝对误差 2.53 毫秒。每个熵阈值 $t$ 的训练成本为 $c_t$，约束为 $r_t=\mathrm{mean}\{F_t([\hat y\ne y]-\alpha)\}\le0$，$F_t$ 为低熵事件。有限阈值网格上求随机策略线性规划的对偶价格，部署取可行且最便宜的确定性阈值。这是训练期近似代价与经验条件错率，未保证测试聚焦风险，也未消除所有人为超参。[硬件微基准](results/latent/bench/README.md)

在批量 114 步执行对照中，全目录与低熵聚焦的冷槽下游平均墙钟为 475.62 和 360.64 毫秒，排除了路由。增量对照复用了部分相同请求，不作墙钟对比。无法从这几组数字相加得出端到端加速倍数。

**实际共用一份权重。** [同模双槽程序](latent_shared.py)只加载一次 llama_model，创建两个独立的 8,192 token 上下文，使用上述流式融合头和原文规则。每次执行后删除动态尾部和生成 KV，逐次核实执行槽的最后位置及路由槽的末位。下次执行只保留两段静态 token 的 LCP。两域各取第一个和居中的轨迹，各取前四个已知调用。16 步静态总长 37,530，实留 27,746，新写 9,784，含四次冷启动。路由向量与单独增量记录最小余弦 0.99999988。16 步中最终工具名匹配 7 次、名参都匹配 4 次，全部来自零售，航空 8 次均未选对名称。这个小样本验证了指针回退和共享，不用来推断整体准确率。每步仍喂回历史回执。[物理位置记录](results/latent/shared.json)

## 5　泛化与论文定位

先用一个 τ 域训练，再把另一域公开的工具与条款目录送入同一双塔，平均源域五个外折的 logits。无目标域对话拟合和校准。以下是已知调用下的首选准确率。新名称排除两域共有的四个名字，但预测时仍保留完整目标目录。

| 训练 → 测试 | 双塔 | 上轮按 schema 字段关系学习 | 双塔仅统计新名称 | 字段模型仅统计新名称 |
|---|---:|---:|---:|---:|
| 航空 → 零售 | 15.75% | 59.10% | 15.19% | 69.92% |
| 零售 → 航空 | 32.82% | 55.87% | 36.56% | 63.14% |

[迁移明细](results/latent/diagnostics.json)与[上轮的跨域特征模型](orchestrate_transfer.py)显示，**能接收未见文档和能选对新工具是两个不同命题**。同域融合头有对应目录的分类权重，不能直接移植。给定座舱真实工具且限制在相容技能声明内，十个 τ 模型的边概率平均后，参考技能前三命中 86.68%，词法对照 74.41%。首选却只有 40.01%，词法为 57.88%，相容范围内均匀随机的期望为 40.29%。整轮工具覆盖也不等于找齐了所有业务约束。[座舱条件实验](results/latent/policy/car_report.json)

[AOrchestra 的 ICML 论文](https://proceedings.mlr.press/v306/ruan26e.html)已经提出动态组合指令、上下文、工具与模型。[附录中的委派接口](https://arxiv.org/pdf/2602.03786#page=23)允许省略工具和上下文字段。[公开的 ReAct 模板](https://github.com/FoundationAgents/AOrchestra/blob/main/aorchestra/subagents/react_agent.py#L13-L31)把变化字段置于部分静态工具之前，提供检验布局的动机。无法据此推断所有实现都会丢失全部缓存或规则。

在相同 114 个历史位置，[本地工具名委派简化对照](results/ao_compare/delegate/names/report.json)用 Qwen3 自回归生成三个名字，覆盖 74 步，规划墙钟中位数 178.09 毫秒。固定前三时，原词袋覆盖 105 步、批量纯隐状态 103 步、逐步纯隐状态 102 步、逐步融合 104 步。融合的可变目录覆盖 110 步、均宽 7.32，不能与固定三个名字按同成本比较。判别头有示范监督，输入历史处理和规划模板也有差异，未运行 AOrchestra 论文全套系统。

[TRACE](https://arxiv.org/abs/2611.34954)已研究用工具相关性预测和保形风险控制决定保留哪些 schema。可以进一步检验的命题是，**固定风险集合后，能否在有限额外曝光预算下最小化连续 KV 重写，同时保留原文复核路径**。本轮支持单步受限最优性、缓存退化反例及小样本填参改善。跨域自动选对、轨迹级最优、无违规和端到端时延优势都没有得到验证。

## 6　复现与入口

沿用已有 `results/partition_inputs`、`results/scoped`、`results/orchestration` 与 `results/ao_compare`。在项目根目录使用本机 Python 3.12、PyTorch 2.9.1+cu130、NumPy、SciPy、scikit-learn、jsonschema 和现有 Qwen tokenizer。模型及 Windows x64 b11719 库由 [data.py](data.py) 定位。FFI 仅支持已核对版本。重跑实验会覆盖本轮同名产物，GPU 数值和计时可能波动。

~~~powershell
Set-Location prefix_lab
$env:PYTHONUTF8 = "1"
python -B latent_infer.py --domain retail --variant stream_fusion --text "I need help with an order."
python -B latent_infer.py --domain retail --variant stream_fusion --known-call --epsilon 256
python -B latent_infer.py --domain airline --variant stream --level 80 --text "Can I change my ticket?"
~~~

默认由模型决定是否调用，`--known-call` 仅作已知调用诊断。`--history` 可传当前用户或工具消息结尾的 JSON 消息数组。`Router.plan` 接受已驻留的有序工具 ID 元组，调用方仅在成功放置后更新它。`Router.compile` 提供原文提案和完整复核路径。只返回建议，无业务执行权限。CLI 单次启动会重新加载模型并重建历史。常驻增量示例见 `latent_shared.py`。

完整生成顺序如下。已有结果可跳至核验。基座数据准备和历史对照沿用 [SCOPED](SCOPED.md) 与 [AORCHESTRA](AORCHESTRA.md)。

~~~powershell
python -B latent_policy.py --prepare
python -B latent_embed.py doc-retail doc-airline airline retail doc-car
python -B latent_train.py
python -B latent_bench.py
python -B latent_sets.py
python -B latent_diagnostics.py
python -B latent_policy.py --replay
python -B latent_epsilon.py
python -B latent_sets.py --sensitivity
python -B latent_sets.py --weighted
python -B latent_airline_cal2.py
python -B latent_airline_cal2.py --sensitivity
python -B latent_airline_cal2.py --weighted
python -B latent_infer.py --bench
python -B latent_stream.py
python -B latent_validate.py
python -B latent_exec.py
python -B latent_top1.py
python -B latent_exec_stream.py
python -B latent_review.py
python -B latent_shared.py
python -B latent_view.py
~~~

核验读取已保存的结果与本地模型元数据。原项目其他测试直接导入 tokenizers，本机需要把相应的 site-packages 追加到 Python 搜索路径。

~~~powershell
python -B latent_bench.py --verify
python -B latent_policy.py --verify
python -B latent_exec.py --verify
python -B latent_top1.py --verify
python -B latent_exec_stream.py --verify
python -B -m unittest test_latent test_latent_sets
~~~

[假设与参数记录](../implement-stage/latent/ASSUMPTIONS.md) · [验证日志](../implement-stage/latent/BUILD_NOTE.md) · [训练脚本](latent_train.py) · [校准器](latent_sets.py) · [逐步后端](latent_stream.py) · [测试脚本](test_latent.py)
