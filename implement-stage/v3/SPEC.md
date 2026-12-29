# 单模型座舱实验 V3
目标为单个 Qwen3 权重服务固定 Router、独立技能和工具、聊天和可撤销的分域记忆，实测并发和真实 prefill。
输入为本地北京 TRACE、V2 的 314159 样本和补充多轮脚本。输出为 prefix_lab/results/v3 下统计 JSON、请求和工具轨迹。运行见 prefix_lab/V3.md。验收命令（prefix_lab 目录，项目 venv）为 python -m unittest test_v3 及 python v3_run.py --out results/v3。
Base commit 为 none (not a git repo)。不接实车，不实现跨前缀近似 KV 搬运。
