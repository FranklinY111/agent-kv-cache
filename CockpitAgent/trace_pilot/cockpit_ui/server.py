# 座舱实验室的网页入口，维护内存会话并启动本机模型子进程。
"""Serve the local TRACE cockpit debugger and its single-slot Qwen3 engine."""

# 解析服务端启动参数。
import argparse
# 为每个会话复制默认车况。
from copy import deepcopy
# 查询模型健康状态，并统一处理连接错误。
import http.client
# 使用 Python 标准库提供本机多线程 HTTP 服务。
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
# 读取测试集、请求和前端响应的数据。
import json
# 验证可编辑温度是否为有限数值。
import math
# 通过脚本路径定位项目资源。
from pathlib import Path
# 让系统为模型实例分配本机端口。
import socket
# 启动并管理 llama-server 子进程。
import subprocess
# 设置模块导入路径，以及将运行错误打印到 stderr。
import sys
# 保护会话更新与单槽模型操作。
from threading import Lock
# 为模型启动等待和健康检查计时。
import time
# 从包含查询参数的 URL 中提取实际资源路径。
from urllib.parse import urlsplit
# 为新会话分配随机 ID。
from uuid import uuid4

# 首页和图片等静态资源位于脚本同目录。
HERE = Path(__file__).resolve().parent
# 测试集与运行目录位于上一级的 trace_pilot 下。
PILOT = HERE.parent
# 支持 start.ps1 直接调用本文件。
sys.path.insert(0, str(PILOT.parent))

# 复用 Agent 主循环、技能名与固定公共提示。
from trace_pilot.agent import LABELS, PUBLIC_PROMPT, run_case
# 可选地将离线地图与实图演示用例装入服务。
from trace_pilot.cockpit_ui.open_map import DEMO_ID, OpenMap
# 生成规划配置，并为前端提供工具中文名。
from trace_pilot.context_builder import PlannerOptions, TOOL_LABELS
# 连接本机模型，支持多种 KV 策略。
from trace_pilot.context_engine import ContextEngine, POLICIES
# 使用与本地分词器配套的默认权重。
from trace_pilot.engine import DEFAULT_MODEL
# 脚本用例逐轮提交时，复用离线评分逻辑。
from trace_pilot.grading import grade
# 引入默认地点、车窗与工具注册表，供初始化和编辑校验。
from trace_pilot.world import PLACE_NAMES, TOOLS, WINDOWS, WRITES, CockpitWorld


# 网页和模型进程只在本机 IPv4 回环地址监听。
HOST = "127.0.0.1"
# 这是界面展示的默认模型名称。
MODEL = "Qwen3-1.7B Q4_K_M"
# 单次上下文预算为 1,024 token。
CONTEXT_TOKENS = 1024
# 优先使用本机原有的 llama-server，可用参数覆盖。
DEFAULT_LLAMA = Path.home() / "Desktop/car-bench-main/external/minicpm-v4.7/b11719/llama-server.exe"
# 默认设置启用技能指导、原始布局和会话内缓存。
SETTINGS = {"profile": "guided", "layout": "original", "policy": "dialog"}
# 每个档位保存是否扩展菜单以及是否附带技能正文。
PROFILES = {"guided": (False, True), "scoped": (False, False), "wide": (True, False)}
# 只公开登记过的静态资源及其 MIME 类型。
ASSETS = {
    # 根路径指向座舱应用首页。
    "/": ("index.html", "text/html; charset=utf-8"),
    # 加载页面布局和视觉样式。
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    # 加载对话、地图、测试集和执行轨迹的前端交互。
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    # 提供车身俯视图。
    "/vehicle.png": ("vehicle.png", "image/png"),
    # 提供座舱界面背景图。
    "/blue-hour.png": ("blue-hour.png", "image/png"),
    # 提供助手图标。
    "/pearl.png": ("pearl.png", "image/png"),
}


# 用带 HTTP 状态码的异常统一返回请求错误。
class RequestError(Exception):
    # 普通参数错误默认对应 HTTP 400。
    def __init__(self, message, status=400):
        # 由基类保存错误说明。
        super().__init__(message)
        # 保存供请求处理器使用的响应状态码。
        self.status = status


# 从客户端请求取出会话采用的推理配置。
def parse_settings(request):
    # 只读取已定义的设置字段，缺少时使用默认配置。
    settings = {key: request.get(key, default) for key, default in SETTINGS.items()}
    # 各字段分别受菜单档位、提示布局和 KV 策略约束。
    allowed = {"profile": PROFILES, "layout": ("original", "spine", "catalog"), "policy": POLICIES}
    # 逐项校验前端提交的配置。
    for key, value in settings.items():
        # 先要求字符串，再检查是否为允许的值。
        if not isinstance(value, str) or value not in allowed[key]:
            # 报出有问题的配置字段。
            raise RequestError(f"无效推理配置 {key}")
    # 返回完整的有效配置。
    return settings


# 校验自由会话可以编辑的车况字段。
def parse_world(values, defaults, locations=PLACE_NAMES):
    # JSON 车况必须表示一个对象。
    if not isinstance(values, dict):
        # 字符串、数字、列表等不能当成车辆状态。
        raise RequestError("车况必须是 JSON 对象。")
    # 此表定义用户可以在界面覆盖的字段。
    editors = {"driver_c", "passenger_c", "soc", "windows", "ac_on", "media",
               # 导航目的地和当前位置也可在允许范围内编辑。
               "navigation_destination", "current_location"}
    # 检查请求是否试图写入编辑器未开放的字段。
    if extra := values.keys() - editors:
        # 错误里列出不受支持的字段。
        raise RequestError(f"不可编辑的车况字段 {', '.join(sorted(extra))}")
    # 复制默认状态，再叠加客户端的有效覆盖值。
    state = {**deepcopy(defaults), **values}
    # 分别校验主驾和副驾温度。
    for zone in ("driver_c", "passenger_c"):
        # 取当前对应温区的值。
        value = state[zone]
        # 仅接受 16 到 28°C 的有限数值，乘二后应为整数。
        if type(value) not in (int, float) or not 16 <= value <= 28 or not math.isfinite(value) or value * 2 % 1:
            # 提示用户按 0.5°C 的步长提供温度。
            raise RequestError("温区设定需在 16 到 28°C 之间，以 0.5°C 为步长。")
    # SOC 必须为 0 到 100 的整数。
    if type(state["soc"]) is not int or not 0 <= state["soc"] <= 100:
        # 电量不合法时拒绝建立会话。
        raise RequestError("电量需为 0 到 100 的整数。")
    # 空调应为布尔值，当前自由会话可选播放或暂停。
    if type(state["ac_on"]) is not bool or state["media"] not in ("playing", "paused"):
        # 任何一个枚举无效都返回车况错误。
        raise RequestError("空调或媒体状态无效。")
    # 取待校验的车窗开度映射。
    windows = state["windows"]
    # 只允许登记过的窗位 ID。
    if (not isinstance(windows, dict) or windows.keys() - WINDOWS.keys()
            # 每扇窗开度必须是 0 到 100 的整数。
            or any(type(v) is not int or not 0 <= v <= 100 for v in windows.values())):
        # 为无效车窗输入给出范围说明。
        raise RequestError("四个车窗的开度需为 0 到 100 的整数。")
    # 未提到的窗位继续使用默认值。
    state["windows"] = {**defaults["windows"], **windows}
    # 取用于导航查询的当前位置标识。
    location = state["current_location"]
    # 位置必须在当前地图对应的地点索引中存在。
    if not isinstance(location, str) or location not in locations:
        # 拒绝无效位置，避免传给路线工具。
        raise RequestError("模拟位置无效。")
    # 导航目的地文本用于表示是否已有活动导航。
    destination = state["navigation_destination"]
    # 允许空值，非空时要求是长度不超过 80 的非空字符串。
    if destination is not None and (not isinstance(destination, str) or not destination.strip() or len(destination) > 80):
        # 给前端提供有效的目的地输入范围。
        raise RequestError("请输入 1 到 80 字的目的地，或留空以关闭导航。")
    # 返回完成合并及校验的车况。
    return state


# 集中管理单个模型实例、测试用例和所有网页会话。
class CockpitLab:
    # 网页服务启动后创建一个共享的实验室对象。
    def __init__(self, engine, suite, model_path, open_map=None):
        # 保存通往唯一模型槽的客户端。
        self.engine = engine
        # 保留原始测试集和初态，供测试题逐轮评分。
        self.suite = suite
        # 保存当前模型路径，让前端显示实际权重文件名。
        self.model_path = model_path
        # 用用例 ID 建立索引，快速开启指定测试会话。
        self.cases = {case["id"]: case for case in suite["cases"]}
        # 实图模式共有一份只读路网。
        self.open_map = open_map
        # 开启时，另外注册实图演示。
        if open_map:
            # 演示包含停车场搜索、查路线与启动模拟导航。
            self.cases[DEMO_ID] = open_map.demo()
        # 用模拟车况的默认值补齐测试集初始字段。
        self.defaults = CockpitWorld(suite["defaults"]).state
        # 按会话 ID 存放各自的车况、指令和执行轨迹。
        self.sessions = {}
        # 一次只允许一个写请求占用单槽模型或改动会话。
        self.lock = Lock()

    # 提供页面初始化需要的模型、地图、工具和用例索引。
    def bootstrap(self):
        # 组装前端启动数据。
        return {
            # 告知模型显示名、权重文件名和 token 预算。
            "model": MODEL, "weights": self.model_path.name, "context": CONTEXT_TOKENS,
            # 返回设置缺省值，以及技能、车窗和虚构地点的中文名。
            "settings": SETTINGS, "labels": LABELS, "windows": WINDOWS, "places": PLACE_NAMES,
            # 是否加载离线地图决定自由会话的默认地图。
            "default_map": "osm" if self.open_map else "sim",
            # 离线演示启用时，前端用 ID 载入演示。
            "open_map": {"demo_id": DEMO_ID, "title": self.open_map.view["title"]} if self.open_map else None,
            # 每个工具带全名、中文短名和是否写车况。
            "tools": {tool: {"name": name, "label": TOOL_LABELS[tool], "write": tool in WRITES}
                      # 工具元数据来自统一注册表。
                      for tool, name in TOOLS.items()},
            # 用例列表只需 ID、分组和领域供检索。
            "cases": [{"id": case["id"], "split": case["split"], "domain": case["domain"],
                       # 同时显示任务类型、轮数和首句预览。
                       "kind": case["kind"], "length": len(case["turns"]), "text": case["turns"][0]["text"]}
                      # 列出当前服务注册的全部用例与可选演示。
                      for case in self.cases.values()],
        }

    # 根据自由车况或预定义用例建立一个独立会话。
    def new_session(self, request):
        # 保存此次会话的推理设置。
        settings = parse_settings(request)
        # 可选 case_id 用来开启指定演示或评测用例。
        case_id = request.get("case_id")
        # 没指定用例时按自由会话处理。
        fixture = None
        # 提交用例 ID 时先核对是否存在。
        if case_id is not None:
            # ID 必须是注册过的字符串。
            if not isinstance(case_id, str) or case_id not in self.cases:
                # 让客户端区分未知用例与其他参数错误。
                raise RequestError("找不到该用例。", 404)
            # 预定义用例的初态和禁用工具由测试集控制。
            if "state" in request or "disabled_tools" in request:
                # 不允许测试题使用人工覆盖后继续按原答案判分。
                raise RequestError("用例的初态和工具限制由测试集给出。")
            # 取得该用例的初始状态和脚本轮次。
            fixture = self.cases[case_id]
        # 用例使用自己配置的地图，通常是虚构地图。
        map_source = (fixture.get("map", "sim") if fixture else
                      # 自由会话使用请求的地图或服务当前默认地图。
                      request.get("map", "osm" if self.open_map else "sim"))
        # 允许虚构和离线实图两种来源，实图需要事先加载。
        if map_source not in ("sim", "osm") or map_source == "osm" and not self.open_map:
            # 回报客户端指定的数据源不可用。
            raise RequestError("该地图数据源尚不可用。")
        # 读取自由会话要从菜单移除的工具。
        disabled = request.get("disabled_tools", [])
        # 校验每个 ID 都属于工具注册表。
        if not isinstance(disabled, list) or any(not isinstance(tool, str) or tool not in TOOLS for tool in disabled):
            # 无效的禁用配置不能进入 Agent。
            raise RequestError("无效的工具 ID。")

        # 从实验室的完整车况默认值出发。
        defaults = self.defaults
        # 虚构地图有自己的合法地点编号。
        locations = PLACE_NAMES
        # 使用离线真实路网时要为用户切换初始定位。
        if map_source == "osm":
            # 实图会话从地图默认位置开始，并先清除活动导航。
            defaults = {**defaults, "current_location": self.open_map.origin, "navigation_destination": None}
            # 将位置校验表也切换为实图的地点集。
            locations = self.open_map.names
        # 测试题使用本身的初态覆盖对应默认值。
        initial = (CockpitWorld({**defaults, **fixture["initial"]}).state
                   # 自由会话通过编辑器校验后得到完整初态。
                   if fixture else parse_world(request.get("state", {}), defaults, locations))
        # 为新会话生成随机 ID。
        session_id = uuid4().hex
        # 按固定结构初始化服务端会话。
        session = {
            # 同时保存初始车况与当前车况，供后续续接和查看。
            "id": session_id, "settings": settings, "initial": initial, "state": initial,
            # 保存去重后的禁用工具与用例，用户输入列表先为空。
            "disabled_tools": sorted(set(disabled)), "fixture": fixture, "inputs": [],
            # 版本号、已匹配的脚本轮数和评分从零或空值开始。
            "map": map_source, "revision": 0, "matched_turns": 0, "grade": None,
            # 轨迹分开保存用户轮与每次模型查询。
            "trace": {"id": session_id, "turns": [], "queries": []},
        }
        # 新会话写入服务内存，用于下次按 ID 找回。
        self.sessions[session_id] = session
        # 给页面返回初态和会话标识。
        return session

    # 用客户端提供的会话标识取当前记录。
    def get_session(self, session_id):
        # 只允许访问已注册的会话 ID。
        if not isinstance(session_id, str) or session_id not in self.sessions:
            # 无效 ID 提示重新建立会话，对应 HTTP 404。
            raise RequestError("找不到该会话，请新建会话。", 404)
        # 返回该会话的当前记录。
        return self.sessions[session_id]

    # 在指定会话中运行一条新指令，成功后更新状态。
    def run_turn(self, request):
        # 先查找目标会话。
        session = self.get_session(request.get("id"))
        # 取出服务端已经处理到的版本号。
        revision = session["revision"]
        # 比较客户端提交的版本，避免对同一状态重复执行。
        if type(request.get("revision")) is not int or request["revision"] != revision:
            # 版本不符时返回冲突，前端应重新读取最新状态。
            raise RequestError("会话已更新，已阻止重复发送。", 409)
        # 从请求取得用户原话。
        text = request.get("text")
        # 只允许有内容且长度不超过 2,000 的文本。
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            # 无效输入在调用模型之前返回错误。
            raise RequestError("请输入 1 到 2000 字的指令。")
        # 去掉用户原话首尾空白。
        text = text.strip()
        # 自由会话的 fixture 为空，用例会话持有脚本内容。
        fixture = session["fixture"]
        # 记录已经按顺序匹配的脚本轮数。
        matched = session["matched_turns"]
        # 只有前序轮连续匹配且仍有脚本轮待执行，才可能按题目评分。
        scripted = bool(fixture and matched == revision < len(fixture["turns"])
                        # 当前话语必须与这一轮预设输入完全相同。
                        and fixture["turns"][revision]["text"] == text)
        # 脚本轮沿用该题的工具限制，其他轮使用会话配置。
        disabled = fixture["turns"][revision].get("disabled_tools", []) if scripted else session["disabled_tools"]
        # 将合规文本与禁用范围传给 Agent。
        user = {"text": text, "disabled_tools": disabled}
        # 同一会话各轮使用已选定的推理配置。
        settings = session["settings"]
        # 将档位转换成是否扩展候选菜单、是否注入技能正文。
        wide, guides = PROFILES[settings["profile"]]
        # 固化这次规划使用的菜单、技能正文和布局。
        options = PlannerOptions(extra_tool_options=wide, skill_guides=guides, layout=settings["layout"])
        # 网页每个请求只处理一个新用户轮。
        case = {"id": session["id"], "initial": session["initial"], "turns": [user]}
        # 选择虚构车况或覆盖导航工具的离线地图世界。
        world_factory = self.open_map.world if session["map"] == "osm" else CockpitWorld
        # 统一处理模型服务或槽管理的运行错误。
        try:
            # 允许使用公共 KV 的策略需要预先登记公共提示。
            if settings["policy"] in ("shared", "both"):
                # 用与 Agent 相同的配置生成公共文本并建立快照。
                self.engine.prepare(options.public_prompt(PUBLIC_PROMPT, LABELS))
            # 调用主循环运行当前轮，带上本会话的策略和选项。
            trace = run_case(case, self.engine, policy=settings["policy"], planner_options=options,
                             # 续接已有轨迹，用选定地图的世界类恢复车况。
                             previous_trace=session["trace"], world_factory=world_factory)
        # 将系统、网络或推理运行异常统一交给网页错误处理。
        except (OSError, RuntimeError, http.client.HTTPException) as error:
            # 清除槽驻留标识，避免后续请求错误地沿用缓存。
            self.engine.resident = None
            # 将诊断详情及时写到服务端标准错误。
            print(f"Qwen3 推理错误 {error}", file=sys.stderr, flush=True)
            # 页面收到可重试的 502，原始异常保留供诊断。
            raise RequestError("本地推理请求失败，可重试。详细信息见服务日志。", 502) from error

        # 先保留上次已有的评分。
        report = session["grade"]
        # 仅在新一轮与预设文本匹配且有答案时重新判分。
        if scripted and "expect" in fixture["turns"][revision]:
            # 仅评估已经按脚本完成的用例前缀。
            completed = {**fixture, "turns": fixture["turns"][:revision + 1]}
            # 使用同一套评分器，根据轨迹实际回执校验。
            report = grade(completed, trace, self.suite["defaults"])
        # 从旧记录生成一个新的会话版本。
        updated = {
            # 增加处理版本号，并按是否匹配脚本更新评测进度。
            **session, "revision": revision + 1, "matched_turns": matched + int(scripted), "trace": trace, "grade": report,
            # 保存最后一轮车况并追加用户提交的输入。
            "state": trace["turns"][-1]["after"], "inputs": [*session["inputs"], user],
        }
        # 所有计算结束后一次性替换内存中的会话记录。
        self.sessions[session["id"]] = updated
        # 返回这次请求执行后的状态和轨迹。
        return updated


# 用标准库线程化 HTTP 服务承载静态资源及本地 API。
class Server(ThreadingHTTPServer):
    # 关闭 HTTPServer 的地址复用选项。
    allow_reuse_address = False
    # 服务关闭时无需等待请求线程维持进程。
    daemon_threads = True


# 将 HTTP 协议处理与 CockpitLab 的业务状态分离。
class Handler(BaseHTTPRequestHandler):
    # 统一输出已经编码好的响应正文与头部。
    def reply(self, status, content, media):
        # 写入请求的 HTTP 状态码。
        self.send_response(status)
        # 声明当前资源或 JSON 正文的类型。
        self.send_header("Content-Type", media)
        # 长度按照传输字节数计算。
        self.send_header("Content-Length", str(len(content)))
        # 指示客户端不要缓存车况与会话响应。
        self.send_header("Cache-Control", "no-store")
        # 要求客户端按声明的资源类型处理响应。
        self.send_header("X-Content-Type-Options", "nosniff")
        # 页面仅加载同源子资源，并阻止对象嵌入和被其他页面框入。
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        # 结束响应头，准备发送正文。
        self.end_headers()
        # 客户端可能在读取响应前关闭了连接。
        try:
            # 将实际字节写入响应流。
            self.wfile.write(content)
        # 断开连接时不重复尝试发送同一个响应。
        except (BrokenPipeError, ConnectionResetError):
            # 请求可能已经完成业务处理，忽略写出阶段的断连。
            pass

    # 将 Python 对象适配为 UTF-8 JSON 响应。
    def json_reply(self, status, value):
        # 中文字段保持可读，并复用统一头部逻辑。
        self.reply(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    # 检查请求是否指向本机支持的调试地址。
    def local_request(self):
        # 取服务器实际绑定的端口。
        port = self.server.server_port
        # 仅接受该端口上的 localhost 和 127.0.0.1。
        valid_hosts = {f"localhost:{port}", f"{HOST}:{port}"}
        # 读取浏览器有时会提供的 Origin。
        origin = self.headers.get("Origin")
        # Host 必须是上述本机地址之一。
        return self.headers.get("Host") in valid_hosts and (
            # 如果提供 Origin，它也必须属于同一个本机服务。
            origin is None or origin in {f"http://{host}" for host in valid_hosts})

    # 处理首页、静态资源、用例索引和会话查询。
    def do_GET(self):
        # 在解析路径和读取数据前先验证本机请求头。
        if not self.local_request():
            # 来源或目标地址不符时返回 HTTP 403。
            self.json_reply(403, {"error": "请通过本机调试地址访问。"})
            # 直接返回，不调用后续读接口。
            return
        # 只按 URL 的路径部分分发接口。
        path = urlsplit(self.path).path
        # 用统一的 RequestError 分支响应资源错误。
        try:
            # 已登记的路径可读取对应静态资源。
            if path in ASSETS:
                # 由登记表给出固定文件名和 MIME 类型。
                filename, media = ASSETS[path]
                # 资源路径以服务端模块的目录为根。
                asset = HERE / filename
                # 素材文件应已存在。
                if not asset.is_file():
                    # 文件不存在时返回 404。
                    raise RequestError("资源尚未生成。", 404)
                # 从磁盘读取完整内容并返回网页资源。
                self.reply(200, asset.read_bytes(), media)
            # 页面初始化请求走 bootstrap 接口。
            elif path == "/api/bootstrap":
                # 返回模型、配置、工具和用例索引。
                self.json_reply(200, self.server.lab.bootstrap())
            # 实图可用时开放地图数据显示接口。
            elif path == "/api/open-map" and self.server.lab.open_map:
                # 返回预先生成的前端地图视图。
                self.json_reply(200, self.server.lab.open_map.view)
            # 单会话查询路径带会话标识后缀。
            elif path.startswith("/api/session/"):
                # 提取 ID 并返回会话当前状态。
                self.json_reply(200, self.server.lab.get_session(path.removeprefix("/api/session/")))
            # 剩余路径一律按未知资源处理。
            else:
                # 拒绝未注册的页面和接口路径。
                raise RequestError("页面不存在。", 404)
        # 所有业务请求错误统一映射到 JSON。
        except RequestError as error:
            # 前端从 error 字段取得提示文本。
            self.json_reply(error.status, {"error": str(error)})

    # 读取并验证 POST 请求的 JSON 正文。
    def read_json(self):
        # 接口接受 application/json。
        if self.headers.get_content_type() != "application/json":
            # 其他媒体类型返回 HTTP 415。
            raise RequestError("请求格式应为 JSON。", 415)
        # 长度解析和 JSON 解码都可能失败。
        try:
            # 从头部取得正文的字节数。
            size = int(self.headers.get("Content-Length", "0"))
            # 请求正文必须大于零且最多 16 KiB。
            if not 0 < size <= 16384:
                # 拒绝空正文和超出容量的请求。
                raise RequestError("请求内容为空或过长。", 413)
            # 按长度读取字节，再按 UTF-8 解码并解析 JSON。
            request = json.loads(self.rfile.read(size).decode("utf-8"))
        # 合并处理文本解码与 JSON 格式错误。
        except (UnicodeError, ValueError) as error:
            # 返回可展示的请求解析错误。
            raise RequestError("无法读取请求 JSON。") from error
        # 顶层 JSON 必须是对象，才能按字段取值。
        if not isinstance(request, dict):
            # 数组、数字等格式不能调用该 API。
            raise RequestError("请求必须是 JSON 对象。")
        # 将已验证的请求对象交给业务函数。
        return request

    # 负责创建会话与运行单条指令的 HTTP 入口。
    def do_POST(self):
        # POST 和读取接口共用相同的本机请求检查。
        if not self.local_request():
            # 非本机来源返回 403。
            self.json_reply(403, {"error": "请通过本机调试地址访问。"})
            # 提前退出，保留服务当前状态。
            return
        # 取得当前 HTTP 服务管理的 CockpitLab。
        lab = self.server.lab
        # 将允许写入的路径绑定到实际业务方法。
        operations = {"/api/session": lab.new_session, "/api/turn": lab.run_turn}
        # 用统一异常处理包装整个写入请求。
        try:
            # 根据实际 URL 路径识别动作。
            path = urlsplit(self.path).path
            # 未登记的 POST 路径拒绝处理。
            if path not in operations:
                # 给不存在的接口返回 HTTP 404。
                raise RequestError("接口不存在。", 404)
            # 获取合法 JSON 后再尝试占用模型和会话锁。
            request = self.read_json()
            # 非阻塞尝试获得锁，避免多个写请求同时占用模型。
            if not lab.lock.acquire(blocking=False):
                # 繁忙时立即返回 HTTP 409，由客户端稍后重试。
                raise RequestError("模型正在处理另一个请求，请稍后重试。", 409)
            # 获得锁后，业务调用异常也要归还它。
            try:
                # 调用会话创建或新指令处理方法。
                value = operations[path](request)
            # 业务执行完成或异常时进入释放路径。
            finally:
                # 释放共享锁，让后续请求可以使用模型。
                lab.lock.release()
            # 成功时返回更新后的会话 JSON。
            self.json_reply(200, value)
        # 对输入错误、冲突或推理错误统一响应。
        except RequestError as error:
            # 使用异常携带的状态码与说明。
            self.json_reply(error.status, {"error": str(error)})


# 请求操作系统分配一个当前可用的本机端口。
def available_port():
    # 建立短生命周期的本机套接字。
    with socket.socket() as candidate:
        # 端口零要求系统选择临时端口号。
        candidate.bind((HOST, 0))
        # 读取分配结果，离开作用域后关闭探测套接字。
        return candidate.getsockname()[1]


# 等待 llama-server 可接受正式推理请求。
def wait_for_model(process, port, model_log):
    # 记录健康检查开始时的单调时间。
    started = time.monotonic()
    # 最多等待 90 秒。
    while time.monotonic() - started < 90:
        # 子进程已退出时无需继续请求健康接口。
        if process.poll() is not None:
            # 提前走未启动成功的错误路径。
            break
        # 每次健康请求使用较短的连接超时。
        connection = http.client.HTTPConnection(HOST, port, timeout=0.5)
        # 就绪之前，服务可能还未监听。
        try:
            # 读取 llama-server 的健康状态。
            connection.request("GET", "/health")
            # 等待服务器响应。
            response = connection.getresponse()
            # 当健康接口返回 200 时认为可以接受推理。
            ready = response.status == 200
            # 消费本次响应正文。
            response.read()
            # 服务就绪时不再轮询。
            if ready:
                # 结束等待并交还网页初始化流程。
                return
        # 启动过程中的临时网络异常可由下一次轮询恢复。
        except (OSError, http.client.HTTPException):
            # 忽略当前这一次连接失败。
            pass
        # 所有轮询请求结束都要关闭连接。
        finally:
            # 回收健康探测用的 HTTP 连接。
            connection.close()
        # 两次轮询之间等待 0.2 秒。
        time.sleep(0.2)
    # 超时或子进程退出时指出用于排查的模型日志。
    raise RuntimeError(f"Qwen3 模型未能启动。日志 {model_log}")


# 启动网页监听及对应的本机 Qwen3 子进程。
def serve(args):
    # 读取当前项目包含的固定中文用例集。
    suite = json.loads((PILOT / "cockpit_cases.json").read_text(encoding="utf-8"))
    # 只有 --open-map 模式才加载离线路网。
    open_map = OpenMap.load() if args.open_map else None
    # 绑定本机网页端口，并在退出时释放服务资源。
    with Server((HOST, args.port), Handler) as server:
        # 另选一个应用内部使用的模型端口。
        model_port = available_port()
        # 创建指向该模型端口的推理客户端。
        engine = ContextEngine(port=model_port)
        # 按不同网页端口区分运行日志和模型快照。
        runtime = PILOT / "runtime" / f"cockpit-ui-{server.server_port}"
        # 为 llama-server 单独准备槽快照目录。
        slots = runtime / "slots"
        # 首次启动时补齐目录，允许重复使用已有目录。
        slots.mkdir(parents=True, exist_ok=True)
        # 将模型进程的输出留在这个日志文件。
        model_log = runtime / "model.log"
        # 拼接 llama-server 的启动参数。
        command = [
            # 指定模型权重和要卸载到 GPU 的层数。
            str(args.llama_server), "-m", str(args.model), "-ngl", str(args.gpu_layers),
            # 使用 1,024 token、一个推理槽、固定批大小，并关闭额外 RAM 缓存。
            "-c", str(CONTEXT_TOKENS), "-np", "1", "-b", "128", "-ub", "128", "--cache-ram", "0",
            # 固定上下文窗口，启用槽管理并设置快照目录。
            "--no-context-shift", "--no-ui", "--slots", "--slot-save-path", str(slots),
            # 模型接口在独立的回环端口，只供本机客户端访问。
            "--host", HOST, "--port", str(model_port), "-lv", "3",
        ]
        # 将本次模型日志追加到已有记录。
        with model_log.open("ab") as log:
            # 在模型程序目录启动子进程，使其能找到自身依赖。
            process = subprocess.Popen(command, cwd=args.llama_server.parent, stdout=log, stderr=subprocess.STDOUT,
                                       # Windows 下隐藏模型的独立控制台窗口。
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        # 模型进程启动后由网页服务负责回收。
        try:
            # 模型健康通过以后，再处理前端的推理请求。
            wait_for_model(process, model_port, model_log)
            # 装好会话管理对象供 HTTP 请求处理器调用。
            server.lab = CockpitLab(engine, suite, args.model, open_map)
            # 在终端打印可打开的座舱网页和内部模型端口。
            print(f"Qwen3 模拟座舱 http://{HOST}:{server.server_port}/ (模型端口 {model_port})", flush=True)
            # 持续处理本机服务请求，直到退出。
            server.serve_forever()
        # 无论网页正常退出还是发生异常，都进入子进程回收。
        finally:
            # 仅在模型进程还在运行时发出结束请求。
            if process.poll() is None:
                # 先请求子进程正常终止。
                process.terminate()
                # 等待进程退出并释放模型所占的资源。
                try:
                    # 给终止最多五秒钟的等待时间。
                    process.wait(timeout=5)
                # 进程超过等待上限时改为强制退出。
                except subprocess.TimeoutExpired:
                    # 执行强制回收，防止遗留模型进程。
                    process.kill()
                    # 等当前子进程真正退出后返回。
                    process.wait()


# 处理 start.ps1 传来的配置并启动服务。
def main():
    # 使用模块简介作为命令帮助页的说明。
    parser = argparse.ArgumentParser(description=__doc__)
    # 网页端口默认是 18765。
    parser.add_argument("--port", type=int, default=18765)
    # 允许替换默认的 llama-server.exe。
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA)
    # 可指定其他兼容当前分词器的 Qwen3 权重路径。
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    # 默认使用 GPU 层数参数 99。
    parser.add_argument("--gpu-layers", type=int, default=99)
    # 开关存在时载入北京离线路网。
    parser.add_argument("--open-map", action="store_true", help="Load the offline Beijing OpenStreetMap extract")
    # 将命令行选项解析成服务参数对象。
    args = parser.parse_args()
    # 启动前先检查模型程序和权重文件。
    for name in ("llama_server", "model"):
        # 以绝对路径定位传给子进程的文件。
        path = getattr(args, name).resolve()
        # 两处目标都必须是实际文件。
        if not path.is_file():
            # 路径无效时让 argparse 给出明确错误。
            parser.error(f"找不到 {name} {path}")
        # 保存校验后的路径供后面的启动逻辑使用。
        setattr(args, name, path)
    # 允许用户通过 Ctrl+C 正常退出。
    try:
        # 调用网页与模型的生命周期管理。
        serve(args)
    # 终端中断会在 serve 内完成资源回收。
    except KeyboardInterrupt:
        # 结束主入口，无需额外打印堆栈。
        return


# 仅在作为脚本直接运行时启动服务。
if __name__ == "__main__":
    # 调用已定义的启动入口。
    main()
