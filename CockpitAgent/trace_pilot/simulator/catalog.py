"""CAR-bench input contract and simulator validation."""

from copy import deepcopy
import json
import math
from pathlib import Path

from .media_library import PLAYLISTS, TRACKS


class ToolError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


TOOL_LABELS = {
    "get_ambient_light_status_and_color": "读取氛围灯", "get_car_color": "读取车辆颜色",
    "get_climate_settings": "读取空调设置", "get_exterior_lights_status": "读取车外灯光",
    "get_reading_lights_status": "读取阅读灯", "get_seat_heating_level": "读取座椅加热",
    "get_seats_occupancy": "读取座椅占用", "get_steering_wheel_heating_level": "读取方向盘加热",
    "get_sunroof_and_sunshade_position": "读取天窗与遮阳帘", "get_temperature_inside_car": "读取座舱温度",
    "get_trunk_door_position": "读取后备厢状态", "get_vehicle_window_positions": "读取车窗开度",
    "get_fuel_information": "读取燃油状态", "open_close_sunroof": "调节天窗",
    "open_close_sunshade": "调节遮阳帘", "open_close_trunk_door": "控制后备厢",
    "open_close_window": "调节车窗", "set_air_circulation": "切换空气循环",
    "set_air_conditioning": "切换空调", "set_ambient_lights": "调节氛围灯",
    "set_climate_temperature": "设置座舱温度", "set_fan_airflow_direction": "调整出风方向",
    "set_fan_speed": "设置风量", "set_fog_lights": "切换雾灯",
    "set_head_lights_high_beams": "切换远光灯", "set_head_lights_low_beams": "切换近光灯",
    "set_reading_light": "切换阅读灯", "set_seat_heating": "设置座椅加热",
    "set_steering_wheel_heating": "设置方向盘加热", "set_window_defrost": "切换车窗除霜",
    "search_poi_at_location": "搜索周边设施", "search_poi_along_the_route": "搜索沿途设施",
    "get_routes_from_start_to_destination": "计算候选路线", "get_location_id_by_location_name": "解析目的地",
    "get_current_navigation_state": "读取导航状态", "convert_route_distance_and_time": "换算沿途时间与距离",
    "set_new_navigation": "启动模拟导航", "navigation_add_one_waypoint": "添加途经点",
    "navigation_replace_one_waypoint": "替换途经点", "navigation_replace_final_destination": "更改目的地",
    "navigation_delete_waypoint": "删除途经点", "navigation_delete_destination": "删除目的地",
    "delete_current_navigation": "结束导航", "get_charging_specs_and_status": "读取电量与充电状态",
    "get_distance_by_soc": "估算可用续航", "calculate_charging_time_by_soc": "估算补能时长",
    "calculate_charging_soc_by_time": "估算补能电量", "get_contact_id_by_contact_name": "查找联系人",
    "get_entries_from_calendar": "读取行程日历", "get_contact_information": "读取联系信息",
    "call_phone_by_number": "模拟拨打电话", "send_email": "模拟发送邮件", "get_weather": "查询模拟天气",
    "get_user_preferences": "读取使用偏好", "calculate_math": "计算表达式", "calculate_datetime": "计算到达时间",
    "think": "记录规划思考", "planning_tool": "管理任务计划", "sim_advance_navigation": "推进模拟行程",
    "search_media": "搜索曲库", "control_media": "控制媒体播放",
    "get_media_status": "读取播放状态", "set_media_volume": "调节音量与静音",
    "seek_media": "调整播放进度", "set_playback_mode": "切换播放模式",
    "get_media_playlists": "查询歌单", "play_media_playlist": "播放歌单",
    "get_media_queue": "查看播放队列", "update_media_queue": "编辑播放队列",
    "set_media_favorite": "收藏或取消收藏",
}

SOURCE_CATALOG = json.loads(Path(__file__).with_name("car_bench_tools.json").read_text(encoding="utf-8"))
BENCHMARK_TOOLS = frozenset(SOURCE_CATALOG)
REGISTERED_TOOLS = BENCHMARK_TOOLS - {"get_fuel_information"}
TOOL_CATALOG = deepcopy(SOURCE_CATALOG)
POI_EXTRAS = ["coffee", "landmark", "hospital", "pharmacy", "hotel", "metro", "park", "library",
              "education", "mall", "fuel", "bank", "station", "cinema"]
for tool in ("search_poi_at_location", "search_poi_along_the_route"):
    TOOL_CATALOG[tool]["parameters"]["properties"]["category_poi"]["enum"] += POI_EXTRAS

TOOL_CATALOG["sim_advance_navigation"] = {
    "category": "navigation", "kind": "write", "description": "按米推进模拟行程并更新电量与播放进度。",
    "parameters": {"type": "object", "required": ["meters"], "properties": {
        "meters": {"type": "integer", "minimum": 1, "maximum": 50_000}}, "additionalProperties": False},
}


def media_tool(kind, description, properties=None, required=()):
    return {"category": "media", "kind": kind, "description": description,
            "parameters": {"type": "object", "properties": properties or {},
                           "required": list(required), "additionalProperties": False}}


MEDIA_ID = {"type": "string", "description": "从曲库、歌单或队列获得的曲目 ID。"}
PLAYLIST_ID = {"type": "string", "enum": list(PLAYLISTS)}
MEDIA_TOOLS = {
    "search_media": media_tool("read", "按曲名、歌手、专辑、曲风或心情搜索。至少提供一个条件，多个条件同时满足。重名时先确认版本。", {
        "query": {"type": "string", "description": "关键词，多个词用空格分隔。"},
        "artist": {"type": "string", "description": "歌手全名。"},
        "genre": {"type": "string", "enum": sorted({t["genre"] for t in TRACKS.values()})},
        "mood": {"type": "string", "enum": sorted({t["mood"] for t in TRACKS.values()})},
        "detailed_information": {"type": "boolean", "description": "同时返回专辑、曲风、心情和时长。"},
    }),
    "get_media_status": media_tool("read", "读取当前曲目、播放进度、音量、静音、循环模式和收藏状态。"),
    "control_media": media_tool("write", "仅 play 需要 media_id。选择队列外的歌曲会切回全部曲目。暂停保留进度，停止归零，上一首和下一首按当前队列切歌。", {
        "action": {"type": "string", "enum": ["play", "pause", "resume", "next", "previous", "stop"]},
        "media_id": MEDIA_ID,
    }, ["action"]),
    "set_media_volume": media_tool("write", "指定音量 volume 或增减量 delta，二者互斥。可单独设置静音 muted，保留音量。", {
        "volume": {"type": "integer", "minimum": 0, "maximum": 100},
        "delta": {"type": "integer", "minimum": -100, "maximum": 100},
        "muted": {"type": "boolean"},
    }),
    "seek_media": media_tool("write", "定位到指定秒数或相对快进、快退，二选一。目标须在当前曲目时长内。", {
        "position_s": {"type": "integer", "minimum": 0}, "offset_s": {"type": "integer"},
    }),
    "set_playback_mode": media_tool("write", "选择列表循环、单曲循环或随机播放。手动切歌仍会切换曲目。", {
        "mode": {"type": "string", "enum": ["repeat_all", "repeat_one", "shuffle"]},
    }, ["mode"]),
    "get_media_playlists": media_tool("read", "列出歌单和曲目数。给定 playlist_id 时查看其中的曲目，favorites 为本次会话收藏。", {
        "playlist_id": PLAYLIST_ID,
    }),
    "play_media_playlist": media_tool("write", "用歌单替换播放队列并播放，可指定歌单内的起始曲目。", {
        "playlist_id": PLAYLIST_ID, "media_id": MEDIA_ID,
    }, ["playlist_id"]),
    "get_media_queue": media_tool("read", "按实际播放顺序查看队列和当前曲目位置，序号从 0 开始。"),
    "update_media_queue": media_tool("write", "将指定曲目设为下一首、追加到队尾或从队列移除。已在队列的曲目会移动，当前曲目不能编辑。", {
        "action": {"type": "string", "enum": ["play_next", "append", "remove"]}, "media_id": MEDIA_ID,
    }, ["action", "media_id"]),
    "set_media_favorite": media_tool("write", "收藏或取消收藏一首歌，省略 media_id 时操作当前曲目。", {
        "favorite": {"type": "boolean"}, "media_id": MEDIA_ID,
    }, ["favorite"]),
}
TOOL_CATALOG.update(MEDIA_TOOLS)


def public_catalog(examples=None):
    return [{"name": name, "label": TOOL_LABELS[name], "benchmark": name in BENCHMARK_TOOLS,
             "registered": name in REGISTERED_TOOLS, "example": (examples or {}).get(name), **spec}
            for name, spec in TOOL_CATALOG.items()]


def validate_value(value, schema, field):
    kind = schema.get("type")
    if value is None and schema.get("default", ...) is None:
        return
    scalar_types = {"string": str, "boolean": bool, "integer": int, "object": dict, "array": list}
    if kind in scalar_types and type(value) is not scalar_types[kind]:
        raise ToolError("invalid_arguments", f"参数 {field} 需要 {kind} 类型。")
    if kind in ("number", "integer"):
        if (type(value) not in (int, float) or abs(value) > 10**12 or not math.isfinite(value)
                or not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)
                or ("multipleOf" in schema and not float(value / schema["multipleOf"]).is_integer())):
            raise ToolError("invalid_arguments", f"参数 {field} 超出数值范围或步长。")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolError("invalid_arguments", f"参数 {field} 需要使用目录中的选项。")
    if kind == "array":
        if len(value) > 128:
            raise ToolError("invalid_arguments", f"参数 {field} 的条目超过 128 项。")
        for index, item in enumerate(value):
            validate_value(item, schema.get("items", {}), f"{field}[{index}]")
    if kind == "object":
        properties = schema.get("properties", {})
        missing = schema.get("required", [])
        extra = value.keys() - properties.keys()
        if not value.keys() >= set(missing) or (extra and schema.get("additionalProperties") is False):
            raise ToolError("invalid_arguments", f"请核对 {field} 的必填字段和参数名。")
        for name, item in value.items():
            if name in properties:
                validate_value(item, properties[name], f"{field}.{name}")


def tool_arguments(name, arguments, catalog=TOOL_CATALOG):
    if not isinstance(name, str) or name not in catalog:
        raise ToolError("unknown_tool", "工具未在仿真目录中注册。")
    schema = catalog[name]["parameters"]
    validate_value(arguments, {**schema, "type": "object", "additionalProperties": False}, "arguments")
    return deepcopy(arguments)
