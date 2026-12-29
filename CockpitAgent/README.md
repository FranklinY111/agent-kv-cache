# 中文座舱 Agent

## 座舱规划仿真与前缀复用

双击 [启动仿真平台.cmd](启动仿真平台.cmd) 打开[仿真工作台](http://127.0.0.1:18767/)。北京环境提供 70 项工具、离线城市路网、工具调试、测试集回放和前缀复用实验。[使用说明与接口](trace_pilot/simulator/README.md) · [测试集](http://127.0.0.1:18767/#testing) · [JSONL 示例](trace_pilot/simulator/examples/beijing.jsonl)

[媒体曲库](http://127.0.0.1:18767/#media) 提供 36 首模拟曲目和 11 项媒体工具。在工作台选择「路上听歌」可单步验证同名点歌、收藏、排歌和行驶联动。使用原版地点和车况时可选 `car_bench_media` 扩展环境。[媒体专项用例](trace_pilot/simulator/examples/media.jsonl)

```powershell
& ./trace_pilot/simulator/start.ps1
```

启动脚本会检查服务是否就绪，并复用已有后台进程。如果 18767 仍在运行旧版，脚本保留旧会话并使用 [18768 的新版](http://127.0.0.1:18768/#media)。使用 `-Stop` 关闭当前版本，可加 `-Port` 指定端口。要在前缀实验中使用本机 Qwen3，先停止离线进程，再加 `-WithModel` 启动。仿真平台和下方旧对话入口分别运行。

## 原有 Qwen3 对话入口

[座舱实验室](trace_pilot/README.md) 使用本机 Qwen3-1.7B，根据用户指令和工具回执选择技能、规划动作并回复。车况、媒体、联系人和导航均为模拟数据。离线地图使用北京奥林匹克公园周边的真实道路。

### 启动

在项目根目录打开 PowerShell，运行以下命令。

```powershell
& ./trace_pilot/cockpit_ui/start.ps1 -Port 18766 -OpenMap
```

等待终端显示地址后，打开[座舱实验室](http://127.0.0.1:18766/)或[导航地图](http://127.0.0.1:18766/?view=navigation)。先试一句「查一下电量」。在地图中选择「载入实图演示」，可依次搜索停车场、查看路线、启动模拟导航。按 Ctrl+C 关闭网页服务和模型。省略所有启动参数时使用 18765 端口和模拟地图。

### 运行环境

- 项目已包含 [Qwen3 GGUF 权重和分词器](trace_pilot/models)。模型上下文为 1,024 token，使用单槽推理。
- 启动脚本优先使用 `~/Desktop/car-bench-main/.venv/Scripts/python.exe`，找不到时使用 `python`。本机验证环境为 Python 3.12。新环境中先运行 `python -m pip install -r requirements.txt`。
- llama.cpp 独立安装。本机默认路径为 `~/Desktop/car-bench-main/external/minicpm-v4.7/b11719/llama-server.exe`。可用 `-PythonExe` 和 `-LlamaServer` 指定其他路径。使用 `-Model` 替换权重时要匹配当前 Qwen3 分词器。
- 会话仅保留在服务内存中。如需保存对话、工具回执和推理记录，请在关闭前导出 JSON。

[代码导读、测试集与命令行用法](trace_pilot/README.md)
