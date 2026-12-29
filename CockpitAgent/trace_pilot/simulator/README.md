# 座舱仿真平台

双击 [启动仿真平台.cmd](../../启动仿真平台.cmd)。脚本等待本机服务就绪后打开[工作台](http://127.0.0.1:18767/)。若默认端口仍在运行缺少媒体扩展的旧服务，脚本保留旧会话，改用 [18768](http://127.0.0.1:18768/#media)。同版本进程可直接复用，其他程序占用时双击入口会另选空闲端口。下文链接与示例使用默认端口，请以实际打开的地址为准。服务只监听本机回环地址，不注册系统自启动。

[导航地图](http://127.0.0.1:18767/#navigation) · [媒体曲库](http://127.0.0.1:18767/#media) · [工具调试](http://127.0.0.1:18767/#tools) · [测试集](http://127.0.0.1:18767/#testing) · [前缀实验](http://127.0.0.1:18767/#experiment) · [本机验收记录](implement-stage/BUILD_NOTE.md)

## 启动与排查

在 `CockpitAgent` 目录运行。以下命令按需选择。

```powershell
& ./trace_pilot/simulator/start.ps1 -Open
& ./trace_pilot/simulator/start.ps1 -Stop
& ./trace_pilot/simulator/start.ps1 -Port 18768 -Open
& ./trace_pilot/simulator/start.ps1 -Foreground
& ./trace_pilot/simulator/start.ps1 -WithModel -Open
```

- 默认后台运行。加 `-Foreground` 时使用终端常驻，Ctrl+C 退出。切换模型模式前请先停止原进程，或者指定不同端口。其他参数有 `-PythonExe`、`-LlamaServer`、`-GpuLayers`。
- [健康检查](http://127.0.0.1:18767/api/health) 返回 `status=ready`、服务标识和进程号。启动失败查看 [运行目录](../runtime/simulator-dashboard) 的 `server-端口.err.log`。默认优先使用本机 `Desktop/car-bench-main/.venv/Scripts/python.exe`。北京和中文环境可用标准 Python 启动，已验证 Python 3.12。
- 刷新同一标签页会尝试恢复会话。短暂断线会重连，写操作不会自动重发。最近使用的 64 个交互会话保存在内存中，重启服务后只会恢复预设场景的初态。保留完整的场景调用与最近 64 次手动调用，按需导出。批量测试不占交互会话名额。

## 四种执行环境

| profile | 工具与数据 | 用途 |
| --- | --- | --- |
| `beijing` | 默认 70 项。使用北京路网、模拟车况、日历、通讯录与 36 首曲库 | 自建跨域与导航测试集、工作台 |
| `zh` | 项目原有 18 项，保留 3 首曲库、M1/M2 参数与原始匹配规则 | 已有 500 轮中文逐轮或会话数据 |
| `car_bench` | 主仓库 57 项，使用原版任务的地点、路线、初态和日历 ID | 回放原版工具动作，保留原始 observation |
| `car_bench_media` | 68 项。原版 57 项加 11 项本地媒体工具 | 用原版地点、车况和日历测试扩展任务，需要显式指定 profile |

北京环境包含 [CAR-bench 主仓库注册表](https://github.com/CAR-bench/car-bench/blob/main/car_bench/envs/car_voice_assistant/tools/__init__.py) 的全部 57 项、该仓库另行定义的 `get_fuel_information`，以及本地的 11 项媒体工具和 `sim_advance_navigation`。工具定义沿用 [MIT 许可](../test_data/LICENSE-CAR-bench)。电话和邮件只更新模拟状态。工具调试页会显示参数、示例与回执。选择「独立试跑」将自动准备依赖的路段、车况或途经点。

原版环境按需载入，依赖安装了 `car_bench` 的 Python 与 [CAR-bench mock_data](https://huggingface.co/datasets/johanneskirmayr/car-bench-dataset)。默认识别本机 Hugging Face 缓存，也可以用环境变量 `CAR_BENCH_MOCK_DATA` 指向含 `navigation` 和 `productivity_and_communication` 的目录。缺失时明确报错，避免误用其他地图。首次原版导航需要构建大型路线索引。每条任务使用独立的 ContextVar 上下文。数学表达式采用本地受限算术解析器，原版模式的单次充电模拟时长限制为一周。

## 媒体曲库

在工作台选「路上听歌」，单步执行同名歌曲消歧、收藏、排歌和行驶联动。打开「媒体曲库」可手动操作，点击「导出曲库」保存 36 首模拟曲目的 JSON。曲目来自 [本地曲库](media_library.py)，涵盖 12 位歌手或组合、6 种曲风和 6 种心情。系统只记录播放状态，不输出音频或改变系统音量。收藏和队列随会话隔离，重置场景会清空本次操作。

| 工具 | 用法 |
| --- | --- |
| `search_media` | 给出 `query`、`artist`、`genre`、`mood` 中至少一项。关键词支持歌名、歌手、专辑、曲风、心情和空格分词。多条件取交集。传 `detailed_information=true` 获取时长等信息 |
| `get_media_status` | 查看当前曲目、进度、音量、静音、播放模式、收藏状态和歌单 |
| `control_media` | `action` 支持 `play`、`pause`、`resume`、`previous`、`next`、`stop`。只有 `play` 需要 `media_id`。点播队列外的歌曲会切回全部曲目 |
| `set_media_volume` | `volume` 指定 0–100 的音量，或用 `delta` 增减。可单独或同时设 `muted`，静音保留音量。越界时整个调用不生效 |
| `seek_media` | `position_s` 定位或 `offset_s` 相对跳转。须落在 0 至时长减 1 的整数秒内，暂停状态下可调整进度 |
| `set_playback_mode` | `mode` 可选 `repeat_all`、`repeat_one`、`shuffle`。随机顺序使用固定种子，切回顺序播放后保留编辑。单曲循环时仍可手动切歌 |
| `get_media_playlists` | 无参查看歌单，传 `playlist_id` 查看曲目。可选 `all` 全部、`commute` 早高峰提神、`relax` 下班慢听、`focus` 专注纯音乐、`night` 城市夜行、`favorites` 我的收藏 |
| `play_media_playlist` | 指定 `playlist_id`，可加歌单内的 `media_id`。播放时复制歌单到队列，之后修改收藏不改变已排好的顺序 |
| `get_media_queue` | 返回实际切歌顺序和从 0 开始的 `current_index` |
| `update_media_queue` | 指定 `media_id`，用 `action` 选择 `play_next`、`append` 或 `remove`。同一首歌只保留一次，当前曲目不能移动或移除 |
| `set_media_favorite` | `favorite` 传布尔值，省略 `media_id` 时操作当前曲目 |

两种扩展环境的 `initial` 均可设置 `media`（`playing`、`paused`、`stopped`）、`media_id`、`media_position_s`、`media_volume`、`media_muted`、`media_mode` 和 `media_favorites`。北京环境播放中执行 `sim_advance_navigation` 会按行驶耗时累积进度，到达曲尾自动切换或循环。等待和刷新不消耗模拟时间。`car_bench_media` 使用原版导航，进度由显式媒体调用改变。

[媒体专项用例](examples/media.jsonl) 包含 12 条用例、17 轮对话，覆盖全部 11 项媒体工具。向 `/api/replay` 提交 `{"dataset":"media","profile":"car_bench_media"}` 可在原版环境上回放同一组扩展用例。报告应按 profile 分开统计，保持原版评测可比。

## 测试集回放

1. 打开「测试集」。选择全工具自检、媒体专项测试、中文逐轮测试、多轮会话测试，或导入 JSON / JSONL。可下载示例和完整地点表。项目附带 [北京跨区导航、温控与互锁示例](examples/beijing.jsonl)。
2. 每条用例建立独立初态。一个用例的 `turns` 共用同一世界，按顺序运行。单轮可以直接给出 `calls`。支持函数名加参数、OpenAI function 格式，以及原版 `actions` 中的 `name` 和 `kwargs`。
3. `expected_results` 与返回的 result 按次逐项精确比对，`expected_state` 检查所列字段，允许嵌套。负例可以在调用中写 `expected_error`。测试只给出调用时，通过表示调用成功。未提供的断言不计分。回放执行参考工具，**不评测语言模型对指令的理解和工具选择**。
4. 网页每批最多 50 条，可在批间停止。超过 1,000 条时默认只保留成功用例的调用摘要，失败保留回执、期望和差异。按编号、工具或指令搜索，点击行查看详情，导出 JSON 保存报告。
5. 测试集根对象支持 `{"profile":"beijing","cases":[...]}`，也接受数组或 JSONL。可逐条覆盖 profile。含 `fixture` 或旧版 `turns[].expect` 默认按中文环境识别，含 `actions` 或 `context_init_config` 默认按原版识别。原版日历使用 `calendar_id`，可传原版 JSON 字符串字段。北京初态可填 `location`、`soc`、`traffic`、`clock`、`weather`、`driver_c`、`passenger_c`、`ac_on`、`fan_level`、`windows`、灯光或天窗等。

```powershell
python -X utf8 -B -m trace_pilot.simulator --replay tools
python -X utf8 -B -m trace_pilot.simulator --replay media
python -X utf8 -B -m trace_pilot.simulator --replay zh500
python -X utf8 -B -m trace_pilot.simulator --replay dialogues
python -X utf8 -B -m trace_pilot.simulator --replay trace_pilot/simulator/examples/beijing.jsonl --out trace_pilot/runtime/report.json
```

## 对接 Agent

GET [北京函数定义](http://127.0.0.1:18767/api/tools?profile=beijing)、[原版函数定义](http://127.0.0.1:18767/api/tools?profile=car_bench)、[原版加媒体扩展](http://127.0.0.1:18767/api/tools?profile=car_bench_media) 或 [中文函数定义](http://127.0.0.1:18767/api/tools?profile=zh)，可直接作为函数列表。GET [地点索引](http://127.0.0.1:18767/api/places?limit=20) 支持 `category`、`offset` 和 `limit`，每页最多 5,000 个地点。以下路径接受 JSON POST。

| 接口 | 输入与返回 |
| --- | --- |
| `/api/session` | 传 profile、initial，可选 scenario。返回 id 和初态。原版可传 context_init_config 与 calendar_id |
| `/api/tool` | 传 session、name、arguments。返回 receipt 和更新后的 session。加 compact=true 只返回 receipt 和 session_id |
| `/api/state` | 传 session 获取当前状态。未知或过期会话返回 HTTP 410 |
| `/api/origin` | 传 session 和 location_id，在北京场景开始前更换起点 |
| `/api/step`、`/api/run` | 传 session，单步或运行完当前预设场景 |
| `/api/replay` | 传自定义用例或 dataset 为 tools、media、zh500、dialogues。单次请求体上限 16 MiB，同时只运行一个批次，繁忙时返回 409 |

真实模型评测应按轮提供指令、工具定义和已发生的回执。模型产生工具名与参数后调用 `/api/tool`，再把实际结果传回模型。保留参考答案、断言和未观测状态供评测程序核对。即便 HTTP 返回 200，也应检查 `receipt.ok`。下面的例子用实际查到的 ID 连续调用。

```python
import json
from urllib.request import build_opener, ProxyHandler, Request

client = build_opener(ProxyHandler({}))
def post(path, **data):
    req = Request("http://127.0.0.1:18767/api/" + path, json.dumps(data).encode(),
                  {"Content-Type": "application/json"})
    with client.open(req, timeout=120) as response:
        return json.load(response)

sid = post("session", profile="beijing", initial={"soc": 75})["id"]
def call(name, **arguments):
    receipt = post("tool", session=sid, name=name, arguments=arguments, compact=True)["receipt"]
    if not receipt["ok"]:
        raise RuntimeError(receipt["message"])
    return receipt["result"]

target = call("get_location_id_by_location_name", location="首都机场")["id"]
routes = call("get_routes_from_start_to_destination", start_id="HERE", destination_id=target)["routes"]
call("set_new_navigation", route_ids=[routes[0]["route_id"]])
print(call("get_current_navigation_state", detailed_information=False))
```

## 地图与导航

内置 [北京路网](data/beijing.zip) 来自 [BBBike 的北京 OpenStreetMap 提取数据](https://download.bbbike.org/osm/bbbike/Beijing/Beijing.osm.pbf)，版本日期 2026-12-12。© OpenStreetMap contributors，数据按 [ODbL](https://www.openstreetmap.org/copyright) 提供。范围为东经 116.08–116.77、北纬 39.68–40.18，覆盖北京城区和首都机场。包含 90,636 条绘图道路、29,228 个压缩后的算路节点、38,550 个可检索地点。浏览器按视野加载三个层级的 644 个本地地图分块。重建时需安装 osmium，运行 `python -m trace_pilot.simulator.build_map Beijing.osm.pbf`。日常启动无需 osmium 和外部地图服务。

- 6 项导航查询覆盖地点 ID、周边搜索、沿途搜索、候选路线、导航状态和时间距离换算。7 项操作覆盖启动、结束、添加途经点、替换途经点、替换终点、删除途经点和删除终点。
- 城区主要使用骨干道路，奥体片区包含更细的支路。算路采用有向双向 Dijkstra，考虑单行、限速、收费和模拟路况。地点通过近似接驳段接入强连通路网。营业时间、电话、充电枪、绕行耗时、路况和天气均为仿真值。地图用于工具评测，不适合作为真实驾驶导航。
- 北京环境周边按 2.5 km 半径取至多 12 项。沿途按距路线 650 m、里程点前后 1.2 km 筛选，取预计绕行最短的 3 项。支持充电枪和营业状态过滤。沿途充电查询允许省略里程点。原版环境沿用原工具约束。
- 交互行程最多 12 段。`HERE` 按最近已到达的站点计算，车辆位置随 `sim_advance_navigation` 推进。只允许改写尚未开始的路段。结束导航会返回最近已到达的站点。

## 回归验证

```powershell
python -X utf8 -B -m unittest discover -s trace_pilot/simulator/tests
python -X utf8 -B -m trace_pilot.simulator --smoke
python -X utf8 -B -m trace_pilot.simulator.bench_navigation --count 10000 --seed 42
& "$HOME/Desktop/car-bench-main/.venv/Scripts/python.exe" -X utf8 -B -m trace_pilot.simulator.verify_native
```

最后一项使用本机原版包和原版 mock_data，按实际工具调用检查 57 个接口。无原版环境时常规单测自动跳过该环境的集成用例。

## 前缀实验口径

工作负载是带工具回执的确定性场景脚本。每个规划请求在最多四个同类选项中做受限选择。历史使用脚本已确认的选择，模型输出用来检查两套缓存策略的选择是否一致。浏览器当前手动调过的车况保留在交互会话中，实验从预设初态运行。

离线模式以实际 Qwen3 token ID 计算连续前缀。缺少 `tokenizers` 时用独立的 UTF-8 字节输入布局演示前缀记账。实时模式取 llama.cpp 的实际命中量与预填充数。命中率以输入长度加权，首 Token 延迟对所有请求取中位数，含构建输入、槽擦除和恢复。公共快照准备单独记录。以上计时覆盖单槽模型请求路径，完整行程耗时另由导航和补能工具估算。

```powershell
python -X utf8 -B -m trace_pilot.simulator --compare meeting --policy both --out trace_pilot/runtime/meeting-comparison.json
```

[实验假设](implement-stage/ASSUMPTIONS.md) · [导航压力测试摘要](implement-stage/nav-10000.json)
