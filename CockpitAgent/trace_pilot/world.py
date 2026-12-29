# 用会话内存模拟车辆状态和工具回执。
"""Deterministic tool fixtures for the expanded cockpit benchmark."""

# 深复制初态、偏好等嵌套数据，隔离各会话。
from copy import deepcopy
# 温度写入前用数学库检查输入是否为有限数值。
import math


# 固定的模拟曲库，便于复现搜索和切歌。
MEDIA_LIBRARY = [
    # 默认播放曲目，也是重名歌曲的第一个候选。
    {"media_id": "song01", "title": "星河", "artist": "周言"},
    # 第二个同名结果对应不同歌手，供用户消歧。
    {"media_id": "song02", "title": "星河", "artist": "林墨"},
    # 唯一曲名的用例，另有切歌测试会用到它。
    {"media_id": "song03", "title": "晚风", "artist": "安然"},
]

# 成立一个新会话时使用的基础车况。
DEFAULT_STATE = {
    # 温度以摄氏度计，SOC 以百分比计，媒体初始为播放中。
    "driver_c": 22, "passenger_c": 20, "soc": 63, "media": "playing",
    # 默认曲目和已有导航目的地可在初始化时覆盖。
    "media_id": "song01", "navigation_destination": "滨河展馆",
}
# 单个座位温区对应一个状态字段。
ZONES = {"DRIVER": ("driver_c",), "PASSENGER": ("passenger_c",),
         # 全车温区对应主驾和副驾两个字段。
         "ALL_ZONES": ("driver_c", "passenger_c")}

# 注册前端、技能卡和回执共用的工具编号。
TOOLS = {
    # C1 读温度，C2 调温，C3 读空调状态。
    "C1": "get_temperature_inside_car", "C2": "set_climate_temperature", "C3": "get_climate_settings",
    # E1 读电量，E2 根据电量区间估算里程。
    "E1": "get_charging_specs_and_status", "E2": "get_distance_by_soc",
    # N1 读导航状态，N2 根据名称找地点 ID。
    "N1": "get_current_navigation_state", "N2": "get_location_id_by_location_name",
    # N3 由地点找周边设施，N4 算路，N5 启动导航。
    "N3": "search_poi_at_location", "N4": "get_routes_from_start_to_destination", "N5": "set_new_navigation",
    # M1 搜索曲目，M2 控制播放。
    "M1": "search_media", "M2": "control_media",
    # W1 读车窗开度，W2 改变开度。
    "W1": "get_vehicle_window_positions", "W2": "open_close_window",
    # 联系人流程依次查姓名、查详情与模拟拨号。
    "T1": "get_contact_id_by_contact_name", "T2": "get_contact_information", "T3": "call_phone_by_number",
    # 按温控或路线类别读取用户偏好。
    "P1": "get_user_preferences",
}
# 写工具可能改变车况，Agent 不把它们和其他工具一起并行签发。
WRITES = frozenset({"C2", "M2", "N5", "W2", "T3"})
# 这些车窗的 ID 在工具参数与状态中使用，中文名供界面显示。
WINDOWS = {"DRIVER": "主驾", "PASSENGER": "副驾", "REAR_LEFT": "左后", "REAR_RIGHT": "右后"}
# 模拟地图包含城区、展馆、广场等固定地名。
PLACE_NAMES = {"L0": "市中心", "L1": "江滨区", "L2": "科创区", "L3": "滨河展馆", "L4": "松石广场", "L5": "图书馆"}
# 周边设施列表供 N3 按区域和类别查找。
PLACES = [
    # 江滨区的第一处充电站，距离字段也用于模拟算路。
    {"location_id": "S1", "name": "江滨快充站", "region": "L1", "category": "charging", "distance_km": 4},
    # 江滨区的第二处充电站，用于多候选时的选择。
    {"location_id": "S2", "name": "沿江充电站", "region": "L1", "category": "charging", "distance_km": 7},
    # 科创区的充电站，用于区域区分。
    {"location_id": "S3", "name": "科创快充站", "region": "L2", "category": "charging", "distance_km": 9},
    # 科创区另有同类别的第二处充电站。
    {"location_id": "S4", "name": "星河充电站", "region": "L2", "category": "charging", "distance_km": 12},
    # 江滨区可按类别找到的咖啡馆。
    {"location_id": "K1", "name": "江滨咖啡馆", "region": "L1", "category": "coffee", "distance_km": 5},
    # 科创区可按类别找到的咖啡馆。
    {"location_id": "K2", "name": "科创咖啡馆", "region": "L2", "category": "coffee", "distance_km": 10},
    # 用于停车场搜索与路线测试的固定地点。
    {"location_id": "G1", "name": "展馆停车场", "region": "L1", "category": "parking", "distance_km": 6},
]
# 将兴趣点也加入地名表，使返回的地点 ID 能继续用于查询和算路。
PLACE_NAMES.update({place["location_id"]: place["name"] for place in PLACES})
# 周边搜索仅支持这三个固定类别。
CATEGORIES = {"charging": "充电站", "coffee": "咖啡馆", "parking": "停车场"}
# 预设联系人用于演练姓名、关系和号码的消歧。
CONTACTS = [
    # 带模拟号码的同事联系人。
    {"contact_id": "U1", "name": "王萍", "label": "同事", "phone_number": "SIM-001"},
    # 同名候选之一，关系为同事。
    {"contact_id": "U2", "name": "陈晨", "label": "同事", "phone_number": "SIM-002"},
    # 同名候选之二，关系为家人。
    {"contact_id": "U3", "name": "陈晨", "label": "家人", "phone_number": "SIM-003"},
    # 另一个可通过唯一姓名定位的联系人。
    {"contact_id": "U4", "name": "周宁", "label": "朋友", "phone_number": "SIM-004"},
    # 保留无号码的记录，用来验证无法拨号的分支。
    {"contact_id": "U5", "name": "赵涵", "label": "同事", "phone_number": None},
]
# 完整默认状态，在基础车况上补齐各工具所需字段。
DEFAULTS = {
    # 保留基础温度、电量、媒体及导航字段。
    **DEFAULT_STATE,
    # 空调初始关闭，可由用例或会话输入覆盖。
    "ac_on": False,
    # 为四个车窗分别设置初始开度零。
    "windows": {zone: 0 for zone in WINDOWS},
    # 以虚构的市中心作为默认定位。
    "current_location": "L0",
    # 独立记录导航路线详情，默认只有基础目的地字段。
    "navigation_route": None,
    # 初始化为没有拨号回执。
    "last_call": None,
    # 设定默认温控偏好和路线偏好。
    "preferences": {"climate": {"seat_zone": "DRIVER", "temperature": 22.5}, "route": "no_tolls"},
}


# 根据模拟地点生成稳定可复现的候选路线。
def routes(start, destination):
    # 起终点必须已注册且互不相同。
    if start not in PLACE_NAMES or destination not in PLACE_NAMES or start == destination:
        # 缺少有效起终点时没有可用路线。
        return []
    # 优先用设施表中的距离，其余已知地点默认 8 公里。
    distance = next((p["distance_km"] for p in PLACES if p["location_id"] == destination), 8)
    # 为同一个起终点提供两个路线选项。
    return [
        # 以 F 后缀区分快路线，同时标记为收费。
        {"route_id": f"{start}.{destination}.F", "label": "最快路线", "toll": True,
         # 用固定公式估算耗时，并附上目的地名称。
         "destination": PLACE_NAMES[destination], "distance_km": distance, "minutes": distance * 2},
        # N 后缀表示免收费路线。
        {"route_id": f"{start}.{destination}.N", "label": "免收费路线", "toll": False,
         # 模拟绕行比快路线多 2 公里和 6 分钟。
         "destination": PLACE_NAMES[destination], "distance_km": distance + 2, "minutes": distance * 2 + 6},
    ]


# 保存单个会话的车况，并提供可重复执行的模拟工具。
class CockpitWorld:
    # 每次构建世界时接收用例或上一轮车况。
    def __init__(self, initial):
        # 先复制默认值再覆盖初始状态，避免会话间共享嵌套对象。
        self.state = {**deepcopy(DEFAULTS), **deepcopy(initial)}

    # 按工具 ID 和参数集合分发一次调用。
    def apply(self, tool, args):
        # 为分支提供本会话状态的短引用。
        state = self.state
        # C1 是无参的温控读取。
        if tool == "C1" and not args:
            # 一次返回主驾和副驾的设定温度。
            return {key: state[key] for key in ("driver_c", "passenger_c")}
        # C2 需要同时给出温区和目标温度。
        if tool == "C2" and args.keys() == {"seat_zone", "temperature"}:
            # 把参数拆成待校验的数值和温区 ID。
            value, zone = args["temperature"], args["seat_zone"]
            # 温区必须存在，温度必须是有限的整数或浮点数。
            if (zone not in ZONES or type(value) not in (int, float) or not math.isfinite(value)
                    # 限制温度在 16 到 28°C 之间，仅允许 0.5°C 的步长。
                    or not 16 <= value <= 28 or not float(2 * value).is_integer()):
                # 非法参数在写入之前返回错误。
                return {"error": "invalid_temperature_or_zone"}
            # 指定全车时会遍历两个温度字段。
            for key in ZONES[zone]:
                # 将指定温区的温度写入模拟状态。
                state[key] = value
            # 回执包含实际写入的温度和作用范围。
            return {"temperature": value, "seat_zone": zone}
        # E1 以无参方式查询当前荷电状态。
        if tool == "E1" and not args:
            # 用 soc_pct 字段明确数值按百分比表示。
            return {"soc_pct": state["soc"]}
        # E2 根据起始和结束电量估算续航。
        if tool == "E2" and args.keys() == {"initial_state_of_charge", "final_state_of_charge"}:
            # 解包用户提供或由回执确定的电量区间。
            start, end = args["initial_state_of_charge"], args["final_state_of_charge"]
            # 电量必须是整数，且结束百分比不得高于起始值。
            if type(start) is not int or type(end) is not int or not 0 <= end <= start <= 100:
                # 非法区间只返回错误信息。
                return {"error": "invalid_soc_interval"}
            # 模拟每消耗 1 个百分点可行驶 4 公里。
            return {"range_km": (start - end) * 4}
        # C3 是无参的空调运行状态查询。
        if tool == "C3" and not args:
            # 空调开关以布尔值返回。
            return {"ac_on": state["ac_on"]}
        # W1 一次读取四扇车窗。
        if tool == "W1" and not args:
            # 复制开度字典，避免以后改窗时改变旧回执。
            return {"windows": dict(state["windows"])}
        # W2 需要窗位 ID 和目标开度。
        if tool == "W2" and args.keys() == {"window", "percentage"}:
            # 从参数提取窗位和开度，等待校验通过再写入。
            window, value = args["window"], args["percentage"]
            # 窗位必须已注册或为 ALL，开度必须是 0 到 100 的整数。
            if isinstance(window, str) and (window in WINDOWS or window == "ALL") and type(value) is int and 0 <= value <= 100:
                # ALL 会展开为全部窗位，其余只操作指定窗。
                changed = WINDOWS if window == "ALL" else (window,)
                # 按本次请求批量更新相应的窗位。
                state["windows"].update({zone: value for zone in changed})
                # 回执只包含此次变动的窗位。
                return {"windows": {zone: value for zone in changed}}
        # N1 接受一个布尔值，控制是否返回详情。
        if tool == "N1" and args.keys() == {"detailed_information"} and type(args["detailed_information"]) is bool:
            # 取当前会话记录的导航目的地。
            destination = state["navigation_destination"]
            # 是否有目的地决定导航活跃标志。
            result = {"navigation_active": bool(destination)}
            # 有活动导航且请求详情时加入目的地。
            if destination and args["detailed_information"]:
                # 用同一个状态字段返回当前目标名称。
                result["destination"] = destination
            # 仅在有目的地详情且已有路线记录时返回路线。
            if "destination" in result and state["navigation_route"]:
                # 复制路线详情，避免调用方通过回执修改原始状态。
                result["route"] = dict(state["navigation_route"])
            # 返回已经按请求组织好的导航状态。
            return result
        # N2 只处理非空字符串地点。
        if tool == "N2" and args.keys() == {"location"} and isinstance(args["location"], str) and args["location"].strip():
            # 去除地名前后的空白。
            name = args["location"].strip()
            # 精确匹配模拟地名并返回地点 ID 和名称。
            return {"locations": [{"location_id": key, "name": label} for key, label in PLACE_NAMES.items() if label == name]}
        # N3 通过区域和类别查找模拟设施。
        if tool == "N3" and args.keys() == {"location_id", "category_poi"}:
            # HERE 会使用会话中记录的当前位置。
            area = state["current_location"] if args["location_id"] == "HERE" else args["location_id"]
            # 读取请求的设施类别。
            category = args["category_poi"]
            # 只查询三个支持的区域及已登记的兴趣点类别。
            if area in ("L0", "L1", "L2") and isinstance(category, str) and category in CATEGORIES:
                # 市中心查全表，其他区域按区域过滤，并复制返回的条目。
                return {"places": [dict(p) for p in PLACES if p["category"] == category and (area == "L0" or p["region"] == area)]}
        # N4 使用起点和终点 ID 生成路线候选。
        if tool == "N4" and args.keys() == {"start_id", "destination_id"}:
            # HERE 让候选路线从当前定位起算。
            start = state["current_location"] if args["start_id"] == "HERE" else args["start_id"]
            # 取经过地名解析或设施搜索得到的目的地 ID。
            destination = args["destination_id"]
            # 路由函数只接收两个字符串 ID。
            if isinstance(start, str) and isinstance(destination, str):
                # 返回固定计算出的路线，未匹配时列表为空。
                return {"routes": routes(start, destination)}
        # N5 必须收到一个字符串路线 ID 才能启动导航。
        if tool == "N5" and args.keys() == {"route_id"} and isinstance(args["route_id"], str):
            # 已有导航时保护现有目的地。
            if state["navigation_destination"]:
                # 返回正在导航的错误，保留这份活动路线。
                return {"error": "navigation_already_active"}
            # 将路线标识拆为起点、终点和路线类型。
            parts = args["route_id"].split(".")
            # 模拟路线 ID 必须由三段组成。
            if len(parts) == 3:
                # 重新生成对应路线，匹配完整 ID 后才接受候选。
                selected = next((r for r in routes(*parts[:2]) if r["route_id"] == args["route_id"]), None)
                # 找到与完整路线 ID 一致的条目才写状态。
                if selected:
                    # 同步更新具体路线和当前目的地。
                    state.update(navigation_route=selected, navigation_destination=selected["destination"])
                    # 标记为已启动，并将采用的路线细节放入回执。
                    return {"started": True, **selected}
        # T1 接收用户原话中的非空联系人姓名。
        if tool == "T1" and args.keys() == {"name"} and isinstance(args["name"], str) and args["name"].strip():
            # 先提供 ID、名字和关系，供同名时辨别。
            return {"contacts": [{k: p[k] for k in ("contact_id", "name", "label")}
                                 # 仅收集姓名精确相同的联系人。
                                 for p in CONTACTS if p["name"] == args["name"].strip()]}
        # T2 根据 T1 返回的联系人 ID 取详情。
        if tool == "T2" and args.keys() == {"contact_id"}:
            # 按 ID 定位第一条匹配记录。
            person = next((p for p in CONTACTS if p["contact_id"] == args["contact_id"]), None)
            # 找到记录时才提供联系人详情。
            if person:
                # 返回独立的字典，号码可能为空。
                return dict(person)
        # T3 只接受用字符串表示的号码。
        if tool == "T3" and args.keys() == {"phone_number"} and isinstance(args["phone_number"], str):
            # 号码须匹配模拟通讯录。
            person = next((p for p in CONTACTS if p["phone_number"] == args["phone_number"]), None)
            # 成功识别号码后执行模拟拨号。
            if person:
                # 在状态中记下联系人和拨出号码。
                state["last_call"] = {key: person[key] for key in ("contact_id", "phone_number")}
                # 返回拨号标志及对应联系人信息。
                return {"placed": True, **person}
        # P1 允许查询温控与路线两类偏好。
        if tool == "P1" and args.keys() == {"category"} and args["category"] in ("climate", "route"):
            # 复制偏好内容，无偏好时返回空值。
            return {"category": args["category"], "preference": deepcopy(state["preferences"].get(args["category"]))}
        # M1 按曲名或歌手搜索曲库。
        if tool == "M1" and args.keys() == {"query"}:
            # 取出准备搜索的文本。
            query = args["query"]
            # 查询值必须是非空字符串。
            if not isinstance(query, str) or not query.strip():
                # 格式无效时返回媒体查询错误。
                return {"error": "invalid_media_query"}
            # 每个匹配结果使用独立字典。
            return {"matches": [dict(item) for item in MEDIA_LIBRARY
                                # 歌名或歌手精确匹配即可入选。
                                if query.strip() in (item["title"], item["artist"])]}
        # M2 负责播放、暂停、继续和下一首。
        if tool == "M2":
            # 先判定请求的播放动作。
            action = args.get("action")
            # 播放操作需要同时传入曲目 ID。
            if action == "play" and args.keys() == {"action", "media_id"}:
                # 曲目必须在固定曲库中存在。
                if args["media_id"] not in {item["media_id"] for item in MEDIA_LIBRARY}:
                    # 未知曲目不写入播放状态。
                    return {"error": "unknown_media_id"}
                # 设置当前曲目并标记媒体正在播放。
                state.update(media="playing", media_id=args["media_id"])
            # 暂停、继续和下一首只需要动作名。
            elif action in ("pause", "resume", "next") and args.keys() == {"action"}:
                # 这些动作依赖已有播放会话。
                if state["media"] == "no_session":
                    # 无播放会话时返回失败。
                    return {"error": "missing_media_session"}
                # 切歌还要根据当前曲目确定下一首。
                if action == "next":
                    # 以固定曲库顺序生成可轮播的曲目 ID。
                    ids = [item["media_id"] for item in MEDIA_LIBRARY]
                    # 无法定位当前曲目时不能继续切换。
                    if state["media_id"] not in ids:
                        # 返回曲库中无此 ID 的错误。
                        return {"error": "unknown_media_id"}
                    # 取下一个 ID，曲库末尾循环回第一首。
                    state["media_id"] = ids[(ids.index(state["media_id"]) + 1) % len(ids)]
                # 暂停进入 paused，继续和切歌进入 playing。
                state["media"] = "paused" if action == "pause" else "playing"
            # 其余媒体操作或参数组合不受支持。
            else:
                # 返回媒体操作错误。
                return {"error": "invalid_media_action"}
            # 返回播放器的实际状态和当前曲目 ID。
            return {"player_state": state["media"], "media_id": state["media_id"]}
        # 未知工具或参数签名不符时走统一的错误回执。
        return {"error": "invalid_tool_or_args"}
