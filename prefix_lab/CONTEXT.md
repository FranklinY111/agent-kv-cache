# 六个座舱 Agent 的上下文

[打开逐请求对照页](context_compare.html) 可筛选领域、模型选择不同的样本或含显式依赖的样本。

[每个角色的配置](agent_context.json) · [上下文与依赖](agent_context.py) · [动作执行](cockpit_actions.py) · [复核模型](context_model.py) · [本轮实测](../refine-logs/CONTEXT_RESULTS.md)

每次进入一段对话都建立新的 Context。协调器只路由当前一句话，不把以前的完整对话传给各角色。工具改变同一辆模拟车的状态，后续 agent 需要车况时通过工具读取。每个角色的模型输入彼此分开，切换角色时无需复制整段对话。

## 怎样单独设置

复制 agent_context.json，例如将其中的温控条目修改为下面的配置，并保留另外五个条目。所有值为非负整数，prompt_tokens 限 1 至 8100。运行时把 --config 指向新文件。

```text
"温控": {"history_turns": 0, "history_tokens": 48, "prompt_tokens": 768}
```

- history_turns 是最多回看几轮。0 仍允许看本轮已完成的相关工具。
- history_tokens 是可选工具摘要的 token 预算。设为 0 可以连本轮摘要也不提供。只选择相同领域、本次再次激活的技能，按新近顺序选整条。
- prompt_tokens 限制完整模型输入，包括系统提示、问题、当前指令、依赖、历史和模板。放不下先移除旧记录。必要字段仍超限则中止本轮并记录原因。
- 必需事实由 EDGES 指定生产者、接收者和有效期。即使照明的历史预算为零，仍可以取上轮未完成的雾灯确认。导航启动事件只在本轮有效，拿不到成功事件就不能拨号。跨轮待办最长存到下一轮。
- 实验的 shared 对照使用同一套动作与技能路由，模型额外看到本轮完整原话、当前及前两轮的工具摘要，摘要上限 768 token。每个角色的总上限也适用于对照。

## 运行

在工作区根目录使用已有 Python、tokenizers、Qwen3 GGUF 和 llama.cpp，详见 [基础环境](README.md)。新输出目录不能已存在。运行服务只监听本机，结束后退出。

```powershell
$py = "$HOME/Desktop/car-bench-main/.venv/Scripts/python.exe"
& $py -X utf8 -B prefix_lab/test_context.py
& $py -X utf8 -B prefix_lab/context_run.py --smoke
& $py -X utf8 -B prefix_lab/context_run.py --dev
$dest = "prefix_lab/results/314159/context-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -X utf8 -B prefix_lab/context_run.py --seed 314159 --config prefix_lab/agent_context.json --out $dest
& $py -X utf8 -B prefix_lab/context_audit.py $dest
```

--dev 使用内置预算检查所有开发变体的确定性执行，不发模型请求。--pilot 配合独立的 --out 可在开发组前 20 段试运行三种设置。完整运行输出 config.json、traces.jsonl.gz、checks.jsonl、scores.json 和 server.log。归档的每行是一种设置的一段会话，含实际模型提示、选择、slot、计时、分句、显式交接、工具参数、真实模拟回执及轮末状态。可用 context_score.py 加输出目录重新评分。

## 适用范围

六个逻辑角色共用一个本地模型，按角色复用两个独占的 llama.cpp 槽，LRU 换出，换入前清空。每段每组重置。JSON 里的预算控制提示，不能直接改服务器分配的每槽 8192 token。域内同一技能的无关新任务仍可能读到上一次的同技能摘要，要求完全独立时把可选历史预算设为 0。协调器可读当前原话，复合句靠标点和关键词切分，未拆开的复合条件可能仍包含其他领域的词。这里实现的是应用层视图过滤，不能作为进程级的权限边界。

本次是限定任务族的研究用仿真入口。技能词典、地点词典和动作规则针对北京工作流。工具必须在被选技能的原始兼容清单内，校验模拟器参数后执行。Qwen 在有菜单的步骤复核候选参数，冲突即中止本轮，保留此前已完成的操作。其他步骤由代码完成。统一调度器可以调用其他已选领域技能。能源和导航联合的 ev-trip-plan 把整句交给能源角色。未生成面向驾驶员的完整回复，不连接任何实车、电话或邮件服务。
