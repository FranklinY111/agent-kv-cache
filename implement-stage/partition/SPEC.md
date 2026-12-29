# 自动子智能体划分
目标为创新点 1，按用户更新改用 τ-bench 原版零售与航空。输入为固定版本的策略文档、工具定义、可用开发轨迹与 Qwen 分词器。编译主流程 partition_run.py，串行扩展 partition_serial.py，通用入口 partition_compile.py。输出为 prefix_lab/results/partition/ 下分域 plans.json、求解记录与 report.json。成功命令为 python -X utf8 prefix_lab/partition_run.py、python -X utf8 prefix_lab/partition_serial.py 和 python -X utf8 -m unittest discover -s prefix_lab -p test_partition.py。Python 需能导入 tokenizers、NumPy、SciPy。
Base commit: none (not a git repo).
范围不含替换在线安全控制、训练门控、端到端成功率或声称全领域最优。
