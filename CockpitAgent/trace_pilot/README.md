# 座舱实验室

[启动网页与环境配置](../README.md) · [聊天](http://127.0.0.1:18766/) · [导航地图](http://127.0.0.1:18766/?view=navigation)

## 一轮对话如何执行

1. [服务端](cockpit_ui/server.py) 从请求中读取用户输入、会话和车况，调用 [agent.py](agent.py) 的 `run_case()`。
2. 模型结合指令与已获得的回执，从 [26 张技能卡](skills.json) 中选卡。[actions.py](actions.py) 根据工具权限、原话和回执生成可选动作。[context_builder.py](context_builder.py) 组织本轮提示。
3. [context_engine.py](context_engine.py) 管理历史消息和 KV 复用。[engine.py](engine.py) 负责分词、向本地 llama.cpp 发出请求并采集耗时。
4. [world.py](world.py) 执行模拟工具，返回回执并更新会话状态。18 个工具覆盖温控、电量与续航、地点与导航、媒体、车窗、联系人和偏好。[open_map.py](cockpit_ui/open_map.py) 提供离线路网查询和算路。
5. [grading.py](grading.py) 检查工具参数、回执、车况变化和答复。测试用例按预设文本运行时，界面显示逐轮判分。可用 `eval-08` 验证开窗前的追问与确认，用 `dev-09` 查看并行读取。

在推理监视面板查看每轮的首 Token 延迟、总耗时和 KV 命中比例。执行轨迹会列出每次模型请求、签发动作和回执。默认启用技能正文和限定菜单，采用原始上下文布局及会话内 KV 复用。

## 校验与评测

在项目根目录的 PowerShell 中运行。以下校验不需要启动模型。

```powershell
$pilot = './trace_pilot'
python -X utf8 -B "$pilot/experiment.py" validate
```

[测试集](cockpit_cases.json) 含 60 个会话、86 轮，分为 12 个开发会话、30 个评估会话、18 个回归会话。校验会检查工具、技能路由、测试数据和评分逻辑。实际通过率需要用模型运行评测。

修改 [用例定义](build_suite.py) 或 [回归样例](test_data/regression.json) 后，运行 `python -X utf8 -B "$pilot/build_suite.py"` 重新生成测试集，再执行校验。

### 在命令行运行模型

在第一个终端运行以下命令，启动独立的模型服务，默认端口为 18088。

```powershell
& ./trace_pilot/serve.ps1
```

在第二个终端运行以下命令。使用其他 Python 环境时，把 `$py` 改为安装了 [运行依赖](../requirements.txt) 的解释器路径。每次评测使用新目录，保留已有结果。

```powershell
$pilot = './trace_pilot'
$py = Join-Path $env:USERPROFILE 'Desktop/car-bench-main/.venv/Scripts/python.exe'
& $py -X utf8 -B "$pilot/try_planner.py" --say '查一下电量' --say '主驾调到22度'
$out = Join-Path "$pilot/results" (Get-Date -Format 'yyyyMMdd-HHmmss')
& $py -X utf8 -B "$pilot/experiment.py" run --split eval --policy dialog --out $out
```

`--split` 可选 `dev`、`eval` 或 `regression`。命令行对话与评测共用四种 `--policy` 策略。使用 `none` 全量计算，`dialog` 复用同一会话，`shared` 恢复公共前缀，`both` 结合后两种策略。用完后在第一个终端按 Ctrl+C 停止服务。

### 分层 Agent 的 KV 前缀实验

路由 Agent 沿用短索引选卡。温控、续航、导航等领域 Agent 持有选中的技能卡，由原来的执行链签发工具。条件任务和跨领域请求进入协调 Agent。领域职责和技能正文位于系统提示中，后面依次放对话、工具回执和动作菜单。

在第一个终端用 `& ./trace_pilot/serve.ps1 -Slots 2` 启动两个各有 1,024 token 的模型槽。在第二个终端用上文的 `$py` 执行下面的命令。

```powershell
$out = Join-Path './trace_pilot/results' "agent-flow-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -X utf8 -B -m trace_pilot.experiment agent-flow --slots 2 --out $out
```

`summary.json` 汇总原有 `dialog` 入口、分层且关闭缓存、分层加 LRU、分层加按步数淘汰四种设置。按步数策略优先保留即将调用的 Agent，步数相同用 LRU。在线步数来自当前可见的候选和阶段。闭环评测中各策略独立推进，另外用 `replay.jsonl` 的固定提示检查缓存紧张时的重访。跨会话只允许命中静态提示，统计的 `prefill_tokens_including_trim` 和 `effective_ttft_median_ms` 包含为此产生的槽准备开销。

此原型使用 llama.cpp 的整槽驻留。KVFlow 论文还在 radix 树节点上管理淘汰，并重叠 CPU 到 GPU 的预取。 [TRACE](https://arxiv.org/html/2608.22793v2) · [KVFlow](https://arxiv.org/html/2507.07400v1)

## 数据与来源

- 技能组织参考 [TRACE](https://github.com/Darwin-Agent/Car-bench-TRACE)。中文用例包含项目自建任务和根据 [CAR-bench](https://huggingface.co/datasets/johanneskirmayr/car-bench-dataset) 改写的任务。校验使用[原始任务 ID 索引](test_data/car_bench_task_ids.json)，其中记录了数据版本。参见 [CAR-bench 许可](test_data/LICENSE-CAR-bench)。
- [离线地图](cockpit_ui/data/beijing-olympic.osm.json.gz) 来自 2026-12-05 的 [BBBike 北京数据](https://download.bbbike.org/osm/bbbike/Beijing/)，含 2,541 条道路记录和 245 个地点。© OpenStreetMap contributors，数据及摘录沿用 [ODbL 1.0](https://www.openstreetmap.org/copyright)。里程和耗时由本地路网估算。
- 车身、山湖背景和助手图标均为项目生成的本地图片。
