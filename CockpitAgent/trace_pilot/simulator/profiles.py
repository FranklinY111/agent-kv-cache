"""One simulator interface, with separate state and schemas for each dataset."""

from copy import deepcopy
from datetime import datetime
import json

from trace_pilot.world import CockpitWorld, DEFAULTS, TOOLS, WINDOWS
from .catalog import MEDIA_TOOLS, REGISTERED_TOOLS, SOURCE_CATALOG, TOOL_CATALOG, ToolError, tool_arguments
from .city import TRAFFIC_PROFILES
from .media import INITIAL_FIELDS as MEDIA_INITIAL_FIELDS
from .world import Simulation, WEATHER_NAMES

PROFILES = ("beijing", "zh", "car_bench", "car_bench_media")
SHORT_CODES = {name: code for code, name in TOOLS.items()}


def zh_catalog():
    catalog = {name: deepcopy(TOOL_CATALOG[name]) for name in TOOLS.values()}
    for name, key, options in [
        ("search_media", "query", None),
        ("get_contact_id_by_contact_name", "name", None),
        ("get_contact_information", "contact_id", None),
        ("set_new_navigation", "route_id", None),
        ("get_user_preferences", "category", ["climate", "route"]),
    ]:
        field = {"type": "string"}
        if options:
            field["enum"] = options
        catalog[name]["parameters"] = {"type": "object", "properties": {key: field},
                                       "required": [key], "additionalProperties": False}
    params = catalog["search_poi_at_location"]["parameters"]["properties"]
    params.pop("filters")
    params["category_poi"]["enum"] = ["charging", "coffee", "parking"]
    catalog["open_close_window"]["parameters"]["properties"]["window"]["enum"] = ["ALL", *WINDOWS]
    catalog["get_current_navigation_state"]["parameters"]["required"] = ["detailed_information"]
    catalog["get_distance_by_soc"]["parameters"]["required"] = ["initial_state_of_charge", "final_state_of_charge"]
    # The original M1/M2 fixtures and the three-track catalog stay frozen for zh500.
    catalog["control_media"]["parameters"] = {"type": "object", "required": ["action"], "properties": {
        "action": {"type": "string", "enum": ["play", "pause", "resume", "next"]},
        "media_id": {"type": "string"}}, "additionalProperties": False}
    return catalog


ZH_CATALOG = zh_catalog()
NATIVE_CATALOG = {key: spec for key, spec in SOURCE_CATALOG.items() if key in REGISTERED_TOOLS}


def functions(profile):
    from .catalog import TOOL_LABELS
    if profile not in PROFILES:
        raise ToolError("unknown_profile", "请选择 " + "、".join(PROFILES) + "。")
    catalog = {"beijing": TOOL_CATALOG, "zh": ZH_CATALOG, "car_bench": NATIVE_CATALOG,
               "car_bench_media": {**NATIVE_CATALOG, **MEDIA_TOOLS}}[profile]
    return [{"type": "function", "function": {"name": name, "parameters": spec["parameters"],
            "description": TOOL_LABELS[name] if profile == "zh" else spec["description"]}}
            for name, spec in catalog.items()]


def parse_call(item, profile):
    if not isinstance(item, dict):
        raise ToolError("invalid_call", "每次调用必须是对象。")
    if "function" in item:
        item = item["function"]
        if not isinstance(item, dict):
            raise ToolError("invalid_call", "function 需要包含 name 和 arguments。")
    name = item.get("name", item.get("tool"))
    if not isinstance(name, str):
        raise ToolError("invalid_call", "请提供工具名 name。")
    if profile == "zh":
        name = TOOLS.get(name, name)
    args = item.get("arguments", item.get("kwargs", item.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError as exc:
            raise ToolError("invalid_arguments", "arguments 需要有效的 JSON 对象。") from exc
    return name, args


def invoke(world, profile, item):
    name, args = parse_call(item, profile)
    return {**world.call(name, args), "arguments": args}


class ChineseWorld:
    def __init__(self, initial):
        if initial.keys() - DEFAULTS.keys():
            raise ToolError("invalid_initial", "中文测试集初态包含未知字段。")
        for key in ("preferences", "windows"):
            if key in initial and not isinstance(initial[key], dict):
                raise ToolError("invalid_initial", f"{key} 必须是对象。")
        self.engine = CockpitWorld(initial)

    def call(self, name, arguments):
        try:
            args = tool_arguments(name, arguments, ZH_CATALOG)
            if name == "get_distance_by_soc":
                args.setdefault("final_state_of_charge", 0)
            if name == "open_close_window":
                args["percentage"] = int(args["percentage"])
            result = self.engine.apply(SHORT_CODES[name], args)
            if "error" in result:
                raise ToolError(result["error"], "中文测试环境无法执行该调用，请核对参数和初态。")
            return {"ok": True, "tool": name, "result": deepcopy(result)}
        except ToolError as exc:
            return {"ok": False, "tool": name, "error": exc.code, "message": str(exc)}

    def snapshot(self):
        return deepcopy(self.engine.state)


def split_media(initial):
    config = dict(initial)
    media_initial = {key: config.pop(key) for key in MEDIA_INITIAL_FIELDS if key in config}
    return config, media_initial


def beijing_world(city, initial):
    config, media_initial = split_media(initial)
    settings = {key: config.pop(key) for key in ("location", "soc", "weather", "clock", "traffic") if key in config}
    soc = settings.get("soc", 28)
    if (type(soc) not in (float, int) or not 0 <= soc <= 100
            or settings.get("weather", "clear") not in tuple(WEATHER_NAMES)
            or settings.get("location", "sim-origin") not in tuple(city.places)
            or settings.get("traffic", "peak") not in tuple(TRAFFIC_PROFILES)):
        raise ToolError("invalid_initial", "初始电量、天气、位置或交通设置无效。")
    if "clock" in settings:
        try:
            settings["clock"] = datetime.fromisoformat(settings["clock"])
            if not 2 <= settings["clock"].year <= 9998:
                raise ValueError
        except (ValueError, TypeError) as exc:
            raise ToolError("invalid_initial", "clock 需要有效的 ISO 日期时间。") from exc
    world = Simulation(city=city, media_initial=media_initial, **settings)
    setters = {"driver_c": ("set_climate_temperature", "temperature", {"seat_zone": "DRIVER"}),
               "passenger_c": ("set_climate_temperature", "temperature", {"seat_zone": "PASSENGER"}),
               "ac_on": ("set_air_conditioning", "on", {}), "fan_level": ("set_fan_speed", "level", {}),
               "low_beam": ("set_head_lights_low_beams", "on", {}), "high_beam": ("set_head_lights_high_beams", "on", {}),
               "fog_lights": ("set_fog_lights", "on", {}), "sunshade": ("open_close_sunshade", "percentage", {}),
               "sunroof": ("open_close_sunroof", "percentage", {})}
    windows = config.pop("windows", {})
    if config.keys() - setters.keys() or not isinstance(windows, dict) or windows.keys() - WINDOWS.keys():
        raise ToolError("invalid_initial", "北京仿真初态包含未知字段或无效窗位。请用 calls 设置其他状态。")
    for key, (name, param, fields) in setters.items():
        if key in config:
            receipt = world.call(name, {param: config[key], **fields})
            if not receipt["ok"]:
                raise ToolError("invalid_initial", receipt["message"])
    for zone, value in windows.items():
        if type(value) is not int or not 0 <= value <= 100:
            raise ToolError("invalid_initial", "车窗开度应为 0 至 100 的整数。")
        world.state["windows"][zone] = value
    return world


def create_world(city, profile, initial, calendar_id=None):
    if not isinstance(initial, dict):
        raise ToolError("invalid_initial", "初态需要 JSON 对象。")
    if profile == "beijing":
        return beijing_world(city, initial)
    if profile == "zh":
        return ChineseWorld(initial)
    if profile in ("car_bench", "car_bench_media"):
        from .native import NativeWorld
        if profile == "car_bench_media":
            config, media_initial = split_media(initial)
            return NativeWorld(config, calendar_id, media_initial=media_initial)
        return NativeWorld(initial, calendar_id)
    raise ToolError("unknown_profile", "请选择 " + "、".join(PROFILES) + "。")
