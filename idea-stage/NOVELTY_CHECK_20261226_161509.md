# 何时值得开一个新上下文

**研究定位与查新记录**　2026 年 12 月 26 日。按共享策略、动态构造、成本学习、交互式工具执行和相同工作流对照检索。主对比是 AOrchestra。以下结论来自能核对的论文及公开实现，查新结论为暂定。

## 先说结论

**建议做一项有明确反例的实验。** 冻结一份子任务规格，比较当前会话执行和委派执行，再观察一次有用的业务查询或用户回复怎样改变二者的效用差。若能从当时可见的信息预测这种变化，并在未见任务上胜过同样能查询、追问和压缩上下文的强单智能体，才有学习委派时机的证据。

新颖性估计 **6/10，值得做先导验证**。这是选题判断。多个组成部分已有直接先例，最有把握的贡献是对连续交互中“获得新证据后，是否还值得委派同一项工作”的可检验发现。现有资料不足以支持“首次动态创建”“首次按成本委派”“首次用反事实训练”或“首次单体复刻多体流程”。

## 四条最容易被质疑的主张

| 拟研究的能力 | 已有工作能做到什么 | 还应证明什么 |
|---|---|---|
| 从单体执行切到临时子智能体 | [AOrchestra，ICML 2026](https://proceedings.mlr.press/v306/ruan26e.html) 动态生成四元组。其[第 3 节](https://arxiv.org/html/2602.03786#S3)的通用定义容许环境动作与成本，实际主控仅委派或结束。第 4 节还比较了 ReAct 单体 | 让自执行保有读取、追问和继续调工具的权利，测试同一条轨迹中何时从零个子智能体切到一个或多个，再收回执行 |
| 学习委派的增量价值 | [MARGENT §3](https://arxiv.org/html/2612.33775#S3) 对同一候选状态做提交或委派，实验中有三个固定专家。提交即结束。[CoBRA](https://arxiv.org/abs/2609.00967) 已从成对执行估计工具边界 | 把“继续自己做”和“再观察一步”当作仍能完成任务的对照，比较等任务规格的完整后续结果 |
| 控制分解收益 | [OneFlow](https://arxiv.org/abs/2601.12307) 与 [What Do Additional Agents Buy? §4](https://arxiv.org/html/2612.28759v1#S4) 已将同一工作流放回单上下文。[Partial Routing](https://arxiv.org/abs/2611.33402) 也比较只给主模型计划的版本 | 同一子任务在不同观测时点的委派收益是否变号，模型能否事前识别。若单体带计划就追平，把收益归为规划 |
| 同模型学习怎么派人 | [RAO](https://arxiv.org/html/2605.06639) 已训练共享策略递归委派。[SELFCEST](https://arxiv.org/abs/2602.13262) 比较了同预算同权重的并行分支。[Mosaic](https://arxiv.org/abs/2610.22174) 研究多会话强化学习 | 在同一状态、同一委派次数下，改变目标、证据、工具和返回条件。需要证明配置更好能改善整单结果，并排除单体也能同等受益的情形 |

## 与主基线的公平关系

AOrchestra 的 [§3.1–3.3 和表 3](https://arxiv.org/html/2602.03786) 同时覆盖通用决策问题、论文具体实现和成本学习。这三个层次要分开。作者提出的通用动作空间包括环境动作。具体主控工具集只保留 Delegate 和 Finish，执行工具属于受派者。其混合模型版本在 GAIA 上用上下文学习将平均费用由 0.70 美元降至 0.57 美元，准确率从 72.12% 升至 75.15%。这些结果不能移作 τ²-bench 的预期提升。

保留 [官方实现采用的四元组记号](https://github.com/FoundationAgents/AOrchestra) Φ = (I, C, T, M)。第一阶段将主控和执行者锁为同一模型，与原文同构模型条件对应。第二阶段再匹配双方可选的模型池。若只让新方法拥有廉价模型，就无法分辨节省来自调度还是价格差。

## 其他近邻及用途

| 研究线 | 可核对的先例 | 本方案的处理 |
|---|---|---|
| 任务结构和并行度 | [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296)、[MAS-Orchestra](https://arxiv.org/abs/2601.14652)、[SquidAgent](https://arxiv.org/abs/2610.08647) | 并行潜力作为待检验因素。用相同模型、允许同样推理预算和信息获取的单体对照。MAS-Orchestra 与 AOrchestra 是不同论文 |
| 基于请求或步骤的路由 | [Why Not Both?](https://arxiv.org/abs/2505.18286)、[ACE-Router，ACL 2026](https://aclanthology.org/2026.acl-long.281/)、[ParaManager](https://arxiv.org/abs/2604.17009) | 加入整题只选一次的路由和逐步选择已有工具的基线。学会构造一个能自主接收观测、选择下一次读取的执行者，仍需单独验证 |
| 在 τ² 上优化成本 | [ToolOrchestra](https://arxiv.org/html/2511.21689) 已用结果、效率及偏好信号学习调用工具和更强模型。[DecisionBench](https://arxiv.org/abs/2605.19099) 的任务含早期 τ-bench | 不能把“在 τ² 上做成本感知调度”单列为新意。额外比较一次问答专家与有独立读工具循环的分支 |
| 学习时机和归因 | [Learning What to Skip](https://arxiv.org/abs/2609.30734)、[COLLATOR](https://arxiv.org/abs/2605.14483)、[LEAD-RL](https://arxiv.org/abs/2611.17041)、[SearchSwarm](https://arxiv.org/abs/2606.09730) | 已有跳步、字段修改、贡献归因及监督训练。这里重点观测同一配置在信息变化前后的相对收益，评估终局和完整资源消耗 |
| 追问与搜索价值 | [CLEAT](https://arxiv.org/abs/2610.12655)、[CIGAsk](https://arxiv.org/abs/2609.24290)、[SearchHorizonBench](https://arxiv.org/abs/2610.34714) | 比较“追问后自己做”和“追问后委派”，独立重采样评估。防止把有用的追问归功于子智能体 |
| 上下文、权限及合并 | [Subagents vs Agent Skills](https://arxiv.org/abs/2609.09233)、[From Procedures to Permissions](https://arxiv.org/abs/2611.08905)、[What Survives Preregistered Testing in Multi-Agent Handoffs?](https://arxiv.org/abs/2612.04274) | 同时给 SAS 结构化输入、上下文压缩与复核的机会。比较挑选证据和继承完整历史。固定读权限，独立记录必要信息的遗漏 |
| 交互风险与延迟 | [The Delegation Danger Band](https://arxiv.org/abs/2610.00041)、[Async-RBench](https://arxiv.org/abs/2610.32429)、[LAMaS](https://arxiv.org/abs/2601.10560) | 电信中用户自己能改状态。记录结果过期率和重新查询。只有实测并发才主张加速。顺序重放的时间不能替代部署延迟 |
| 补充环境 | [MS-Eval](https://arxiv.org/abs/2610.22869)、[SwarmBench](https://arxiv.org/abs/2608.30661)、[ClawArena-Team](https://arxiv.org/abs/2606.31174) | 若研究并行调度带来的真实时间收益，另加原生支持并行的环境，并验证协议。主文保留 τ² 的原始约束 |

## 最值得写入摘要的可证伪主张

同样的任务宽度和子任务定义下，一次只读观测或用户澄清可能让独立执行相对当前会话执行的净收益跨过零。学到这种变化的策略，能否在相同预算下超过始终自执行、始终委派、只按任务宽度分工和拥有相同动作集的提示策略？

如果所有好处均来自过滤材料、提前规划或追问，结论应收敛到“强单体可以复现这些收益”。若只有廉价模型池下才赢，结论应归为模型路由。若只有放宽协议后才加速，结论只适用于扩展环境。
