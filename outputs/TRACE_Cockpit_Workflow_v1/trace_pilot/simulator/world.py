"""Stateful offline cockpit tools and Chinese scenario fixtures."""

from copy import deepcopy
from datetime import date, datetime
from math import ceil

from trace_pilot.world import CockpitWorld, WINDOWS

from .catalog import TOOL_CATALOG, ToolError, tool_arguments
from .media import MediaPlayer
from .media_library import TRACKS
from .planning import PlanBook, calculate_datetime, calculate_math


SIM_DATE = datetime(2026, 12, 17, 17, 20)
WEATHER_NAMES = {"clear": "晴", "cloudy": "多云", "rain": "小雨", "fog": "有雾", "snow": "小雪"}
SEATS = {"DRIVER": True, "PASSENGER": True, "REAR_LEFT": False, "REAR_RIGHT": False}
REAR_ALIASES = {"DRIVER_REAR": "REAR_LEFT", "LEFT_REAR": "REAR_LEFT",
                "PASSENGER_REAR": "REAR_RIGHT", "RIGHT_REAR": "REAR_RIGHT"}
PLUGS = {
    "sim-charge-west": {"dc1": (120, "DC", True), "ac1": (11, "AC", True)},
    "sim-charge-north": {"dc1": (180, "DC", True), "dc2": (120, "DC", False)},
    "sim-charge-east": {"dc1": (90, "DC", True), "ac1": (11, "AC", False)},
}
CONTACTS = {
    "sim-contact-chen-work": {"last": "陈", "first": "晨", "label": "同事", "phone": "SIM-001", "email": "chen.work@example.invalid"},
    "sim-contact-chen-family": {"last": "陈", "first": "晨", "label": "家人", "phone": "SIM-002", "email": None},
    "sim-contact-wang": {"last": "王", "first": "萍", "label": "同事", "phone": "SIM-003", "email": "wang@example.invalid"},
}
CALENDAR = {
    (12, 17): [{"event_id": "sim-meeting", "title": "座舱技术交流会", "start": "18:00", "duration_minutes": 45,
                "location_id": "sim-conference", "attendees": ["sim-contact-chen-work", "sim-contact-wang"]}],
    (12, 18): [{"event_id": "sim-lunch", "title": "项目组午餐", "start": "12:15", "duration_minutes": 60,
                "location_id": "sim-restaurant", "attendees": ["sim-contact-wang"]}],
}
PREFERENCES = {
    "vehicle_settings": {"climate_control": {"driver_c": 22, "passenger_c": 21, "fan_level": 2},
                         "vehicle_settings": {"ambient_color": "CYAN"}},
    "navigation_and_routing": {"route_selection": "shortest"},
    "points_of_interest": {"charging_stations": "可用直流快充", "parking": "靠近入口"},
    "productivity_and_communication": {"email": "仅预设模拟联系人", "calendar": "会议前 10 分钟抵达"},
    "weather": {"weather": "显示目的地天气"},
}
READ_FIELDS = {
    "get_ambient_light_status_and_color": ("ambient",), "get_car_color": ("color",),
    "get_climate_settings": ("driver_c", "passenger_c", "ac_on", "fan_level", "airflow", "circulation", "defrost"),
    "get_exterior_lights_status": ("low_beam", "high_beam", "fog_lights"),
    "get_reading_lights_status": ("reading_lights",), "get_seat_heating_level": ("seat_heat",),
    "get_seats_occupancy": ("seats",), "get_steering_wheel_heating_level": ("wheel_heat",),
    "get_sunroof_and_sunshade_position": ("sunroof", "sunshade"), "get_trunk_door_position": ("trunk_open",),
}
SIMPLE_WRITES = {
    "set_air_conditioning": ("ac_on", "on"), "set_fan_speed": ("fan_level", "level"),
    "set_fan_airflow_direction": ("airflow", "direction"), "set_air_circulation": ("circulation", "mode"),
    "set_steering_wheel_heating": ("wheel_heat", "level"), "set_head_lights_low_beams": ("low_beam", "on"),
    "set_head_lights_high_beams": ("high_beam", "on"), "set_fog_lights": ("fog_lights", "on"),
}
LEGACY_TOOLS = {"set_climate_temperature": "C2", "get_temperature_inside_car": "C1",
                "get_vehicle_window_positions": "W1"}
EV_KWH = 72


def station_plugs(station, city=None):
    if station in PLUGS:
        return PLUGS[station]
    if city and city.places.get(station, {}).get("category") == "charging_stations":
        return {"dc1": (120, "DC", True), "ac1": (11, "AC", True)}
    return {}


def plug_details(station, city=None):
    return [{"plug_id": plug, "power_kw": power, "type": mode, "available": available}
            for plug, (power, mode, available) in station_plugs(station, city).items()]


class Simulation:
    def __init__(self, *, location="sim-origin", soc=28, weather="clear", clock=SIM_DATE, city=None, traffic="peak",
                 media_initial=None):
        self.legacy = CockpitWorld({"driver_c": 22, "passenger_c": 21, "soc": soc, "ac_on": True,
                                    "current_location": location, "navigation_destination": None})
        self.state = self.legacy.state
        self.state.update(location=location, weather=weather, color="月岩银", fan_level=2, airflow="HEAD_FEET",
                          circulation="AUTO", defrost={"FRONT": False, "REAR": False},
                          ambient={"on": True, "color": "CYAN"}, reading_lights=dict.fromkeys(WINDOWS, False),
                          seat_heat={"DRIVER": 0, "PASSENGER": 0}, wheel_heat=0, sunroof=0, sunshade=0,
                          trunk_open=False, low_beam=True, high_beam=False, fog_lights=False, seats=dict(SEATS),
                          outbox=[], odometer_km=0, speed_kmh=0, traffic=traffic)
        self.clock = clock
        self.player = MediaPlayer(self.state, media_initial)
        self.plan_book = PlanBook()
        self.city = city
        self.navigation = None
        if city is not None:
            from .navigation import Navigation
            self.navigation = Navigation(city, self.state, clock)

    def snapshot(self):
        state = deepcopy(self.state)
        state["weather_label"] = WEATHER_NAMES[state["weather"]]
        state["clock"] = self.clock.isoformat(timespec="minutes")
        state["track"] = dict(TRACKS[state["media_id"]])
        if self.navigation:
            state["navigation"] = self.navigation.view(detailed_information=True)
            state["location_name"] = self.city.names[state["location"]]
        else:
            state["navigation"] = {"navigation_active": False}
        return state

    def call(self, tool, arguments):
        try:
            args = tool_arguments(tool, arguments)
            category = TOOL_CATALOG[tool]["category"]
            if category == "navigation":
                if self.navigation is None:
                    raise ToolError("map_unavailable", "此会话尚未加载离线路网。")
                result = self.navigation.call(tool, args)
                self.player.advance((self.navigation.clock - self.clock).total_seconds())
                self.clock = self.navigation.clock
            else:
                handler = {"vehicle": self.vehicle, "media": self.player.call,
                           "charging": self.charging, "weather": self.weather,
                           "communication": self.communicate, "planning": self.planning}[category]
                result = handler(tool, args)
            return {"ok": True, "tool": tool, "result": deepcopy(result)}
        except ToolError as error:
            return {"ok": False, "tool": tool, "error": error.code, "message": str(error)}

    def legacy_tool(self, code, args):
        result = self.legacy.apply(code, args)
        if "error" in result:
            raise ToolError(result["error"], "该操作的参数或当前车况不满足执行条件。")
        return result

    def vehicle(self, tool, args):
        state = self.state
        if tool in READ_FIELDS:
            return {field: state[field] for field in READ_FIELDS[tool]}
        if tool in SIMPLE_WRITES:
            field, parameter = SIMPLE_WRITES[tool]
            value = args[parameter]
            if field == "fog_lights" and value and state["weather"] not in ("rain", "snow", "fog"):
                raise ToolError("weather_interlock", "当前模拟天气无需开启雾灯。")
            state[field] = int(value) if parameter == "level" else value
            if field == "high_beam" and value:
                state["low_beam"] = True
            if field == "low_beam" and not value:
                state["high_beam"] = False
            return {field: state[field]}
        if tool in LEGACY_TOOLS:
            return self.legacy_tool(LEGACY_TOOLS[tool], args)
        if tool == "get_fuel_information":
            return {"powertrain": "BEV", "fuel_type": None, "fuel_remaining_liters": None,
                    "battery_kwh": EV_KWH, "soc_pct": state["soc"]}
        if tool == "open_close_window":
            return self.legacy_tool("W2", {"window": REAR_ALIASES.get(args["window"], args["window"]),
                                           "percentage": int(args["percentage"])})
        if tool in ("open_close_sunroof", "open_close_sunshade"):
            field = "sunroof" if tool.endswith("sunroof") else "sunshade"
            requested = int(args["percentage"])
            if field == "sunroof" and requested > state["sunroof"]:
                if state["sunshade"] < 100:
                    raise ToolError("sunshade_interlock", "请先完全打开遮阳帘。")
                if state["weather"] not in ("clear", "cloudy"):
                    raise ToolError("weather_interlock", "当前模拟天气限制打开天窗。")
            if field == "sunshade" and state["sunroof"] > 0 and requested < 100:
                raise ToolError("sunroof_interlock", "请先关闭天窗。")
            state[field] = requested
            return {field: requested}
        if tool == "open_close_trunk_door":
            if state["speed_kmh"] > 0:
                raise ToolError("vehicle_moving", "请在模拟车辆停止后操作后备厢。")
            state["trunk_open"] = args["action"] == "OPEN"
            return {"trunk_open": state["trunk_open"]}
        if tool == "set_ambient_lights":
            if args["on"] and args["lightcolor"] == "NONE":
                raise ToolError("missing_color", "开灯时请选择颜色。")
            state["ambient"] = {"on": args["on"], "color": args["lightcolor"] if args["on"] else "NONE"}
            return state["ambient"]
        if tool == "set_reading_light":
            position = REAR_ALIASES.get(args["position"], args["position"])
            return self.set_group("reading_lights", position, args["on"], "ALL")
        if tool == "set_seat_heating":
            return self.set_group("seat_heat", args["seat_zone"], int(args["level"]), "ALL_ZONES")
        return self.set_group("defrost", args["defrost_window"], args["on"], "ALL")

    def set_group(self, field, position, value, all_positions):
        group = self.state[field]
        group.update(dict.fromkeys(group if position == all_positions else [position], value))
        return {field: group}

    def charging(self, tool, args):
        if tool == "get_charging_specs_and_status":
            return {"soc_pct": self.state["soc"], "battery_kwh": EV_KWH,
                    "range_km": round(self.state["soc"] * 4, 1), "max_dc_kw": 150, "max_ac_kw": 11,
                    "charging": False, "connected_plug_id": None}
        if tool == "get_distance_by_soc":
            if args["initial_state_of_charge"] < args.get("final_state_of_charge", 0):
                raise ToolError("invalid_soc_interval", "起始电量需大于或等于结束电量。")
            return self.legacy_tool("E2", {"final_state_of_charge": 0, **args})
        station, plug = args["charging_station_id"], args["charging_station_plug_id"]
        info = station_plugs(station, self.city).get(plug)
        if info is None:
            raise ToolError("unknown_plug", "该模拟站点没有这个充电枪。")
        power, mode, available = info
        if not available:
            raise ToolError("plug_unavailable", "该模拟充电枪当前被占用。")
        power = min(power, 150 if mode == "DC" else 11)
        start = args["start_state_of_charge"]
        minutes_per_percent = 60 * EV_KWH / (100 * power)
        minutes_to_80 = max(0, 80 - start) * minutes_per_percent
        slow_factor = 2 if mode == "DC" else 1
        if tool == "calculate_charging_soc_by_time":
            minutes = args["charging_time"]
            quick = min(minutes, minutes_to_80) / minutes_per_percent
            slow = max(0, minutes - minutes_to_80) / (slow_factor * minutes_per_percent)
            return {"state_of_charge": round(min(100, start + quick + slow), 1), "power_kw": power}
        target = args.get("target_state_of_charge")
        if target is not None and target < start:
            raise ToolError("invalid_soc_interval", "目标电量需大于或等于起始电量。")

        def duration(end):
            quick = max(0, min(end, 80) - start)
            slow = max(0, end - max(80, start))
            return ceil((quick + slow_factor * slow) * minutes_per_percent)

        if target is not None:
            return {"charging_minutes": duration(target), "target_soc_pct": target, "power_kw": power}
        return {"minutes_to_80": duration(80), "minutes_to_100": duration(100), "power_kw": power}

    def weather(self, _tool, args):
        location = args["location_or_poi_id"]
        if location == "HERE":
            location = self.state["location"]
        if self.city and location not in self.city.places:
            raise ToolError("unknown_location", "天气查询地点不在模拟地图范围内。")
        try:
            dt = date(self.clock.year, int(args["month"]), int(args["day"]))
        except ValueError as error:
            raise ToolError("invalid_date", "请选择有效的日期。") from error
        condition = self.state["weather"]
        temperature = [0, 3, 9, 16, 22, 26, 29, 27, 22, 15, 8, 2][dt.month - 1]
        hour = int(args["time_hour_24hformat"])
        return {"location_id": location, "date": dt.isoformat(), "hour": hour, "minute": int(args.get("time_minutes", 0)),
                "condition": condition, "description": WEATHER_NAMES[condition],
                "temperature_c": temperature + 3 - abs(14 - hour) // 2, "simulated": True}

    def communicate(self, tool, args):
        if tool == "get_entries_from_calendar":
            try:
                date(self.clock.year, args["month"], args["day"])
            except (ValueError, OverflowError) as error:
                raise ToolError("invalid_date", "请选择有效的日历日期。") from error
            return {"entries": CALENDAR.get((args["month"], args["day"]), [])}
        if tool == "get_contact_id_by_contact_name":
            first, last = (args.get(key, "").strip() for key in ("contact_first_name", "contact_last_name"))
            if not (first or last):
                raise ToolError("missing_name", "请提供姓名或其中一部分。")
            return {"contacts": [{"contact_id": key, "name": entry["last"] + entry["first"], "label": entry["label"]}
                                 for key, entry in CONTACTS.items()
                                 if (not first or first in (entry["first"], entry["last"] + entry["first"]))
                                 and (not last or last == entry["last"])]}
        if tool == "get_contact_information":
            if any(key not in CONTACTS for key in args["contact_ids"]):
                raise ToolError("unknown_contact", "通讯录中找不到指定 ID。")
            return {"contacts": [{"contact_id": key, **CONTACTS[key]} for key in args["contact_ids"]]}
        if tool == "call_phone_by_number":
            entry = next((entry for entry in CONTACTS.values() if entry["phone"] == args["phone_number"]), None)
            if self.city and args["phone_number"].startswith("SIM-POI-"):
                place_id = args["phone_number"].removeprefix("SIM-POI-")
                if place_id in self.city.names:
                    entry = {"phone": args["phone_number"], "last": "", "first": self.city.names[place_id]}
            if entry is None:
                raise ToolError("unknown_phone", "请选择模拟通讯录号码。")
            self.state["last_call"] = {"phone_number": entry["phone"], "name": entry["last"] + entry["first"]}
            return {"placed": True, "simulated": True, **self.state["last_call"]}
        addresses = args["email_addresses"]
        known = {entry["email"] for entry in CONTACTS.values() if entry["email"]}
        if not addresses or not set(addresses) <= known or not args["content_message"].strip():
            raise ToolError("invalid_email", "模拟邮件需要已登记的地址和正文。")
        entry = {"message_id": f"sim-mail-{len(self.state['outbox']) + 1}", **args}
        self.state["outbox"].append(entry)
        return {"sent": True, "simulated": True, **entry}

    def planning(self, tool, args):
        if tool == "get_user_preferences":
            categories = args["preference_categories"]
            return {"preferences": {group: {key: value for key, value in options.items() if categories[group].get(key)}
                                    for group, options in PREFERENCES.items() if group in categories}}
        if tool == "think":
            return {"recorded": True}
        handler = {"calculate_math": calculate_math, "calculate_datetime": calculate_datetime,
                   "planning_tool": self.plan_book.run}[tool]
        return handler(**args)
