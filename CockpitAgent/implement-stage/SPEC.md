# 座舱 Agent 前缀复用原型

在 `trace_pilot` 的选卡和动作签发入口接入路由 Agent 与领域 Agent，复用现有技能卡、工具沙箱和评分器。将公共规则、角色规则和选中的技能正文放在动态输入之前。复用本机 Qwen3 和 llama.cpp，按可见的后续 Agent 步数选择淘汰槽。

输入为现有座舱用例与已启动的多槽服务。新命令 `python -m trace_pilot.experiment agent-flow --slots 2 --out <目录>` 输出运行轨迹 JSONL 和 `summary.json`，含任务分数、提示 token、前缀命中、首 token 延迟、槽淘汰和受控重放结果。基础版本为本地工作目录，无 Git 提交。
