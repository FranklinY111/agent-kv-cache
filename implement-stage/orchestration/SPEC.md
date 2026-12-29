# 可学习的 τ-bench 编排器
Base commit: none (not a git repo).
核心问题是预测下一步是否调用工具与工具组，并用预测误差改进上一轮分组。输入为官方历史对话、已有工具目录和固定的串行六组方案。输出为 prefix_lab/results/orchestration 下的分折指标、布局、权重与可推断接口。成功命令为 python -B prefix_lab/orchestrate.py 和 python -B -m unittest discover -s prefix_lab -p test_orchestrate.py。不训练基座，不写入任何外部系统，不推断端到端任务奖励。
