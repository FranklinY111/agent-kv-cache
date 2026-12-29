# 分域上下文与座舱闭环
原始要求 “继续迭代吧，可以给每个agent单独设置context吗，其实很多任务的上下文没有必然关系，然后我记得之前跑过一次基于我之前的agent架构做的，正确率还不错，可以看看那个agent架构。”

沿用 prefix_lab 和工作流 v1 的 70 工具模拟器。参考旧 agent.py、actions.py、context_builder.py、agent_flow.py，验证分域记忆、显式依赖、受限选择及工具回执。输入是当前说法、公开时间地点和已发生的可见事件。输出为 prefix_lab/results/314159/context_v2 下的逐会话轨迹、配置与计分。入口 python -B prefix_lab/context_run.py。无 Git 仓库，无基线提交。原始实验只读。不改车辆、模型权重或上游技能，不评自然语言质量。
