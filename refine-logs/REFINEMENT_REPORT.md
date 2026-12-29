# 方案修订与证据边界

[数学方案](FINAL_PROPOSAL.md) · [验证计划](EXPERIMENT_PLAN.md) · [实验进度](EXPERIMENT_TRACKER.md) · [实验分表](EXPERIMENT_RESULTS.md)

保留原始模型以精确前缀、能力覆盖、质量和有限缓存为约束的思路。依照本次要求改用本地 llama.cpp 和 Qwen3，固定每轮 500 条。以六个逻辑责任域组织 TRACE 原技能和北京仿真工具。

从单一稳定性排序推进到幸存路径条件下的下一次可重排收益。精确结果只覆盖限定的一步前瞻。树容量启发式、原生单槽和真实工具闭环各有不同证据强度。累计未命中下降不能抵消规划错误。

[初稿](round-0-initial-proposal.md) · [修订](round-1-refinement.md) · [方法审阅](REVIEW_SUMMARY.md)。现有 5000 条语言样本源于同一批底层工作流，正式工作仍需验证未见任务与参数化执行。
