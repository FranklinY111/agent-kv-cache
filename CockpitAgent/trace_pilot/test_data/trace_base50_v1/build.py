"""Build and review the first 50 Chinese TRACE/CAR-bench-style cockpit tasks."""

import ast
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from trace_pilot.simulator.catalog import TOOL_CATALOG
from trace_pilot.simulator.city import City
from trace_pilot.simulator.profiles import create_world
from trace_pilot.simulator.replay import matches, replay


TRACE_REVISION = "309714aa7dcc4c54ae1f7d2bff0fbc4908593285"
REFERENCE = Path.home() / "Desktop" / "car-bench-main"
TRACE_SOURCE = REFERENCE / "car_bench" / "cockpit" / "skill_bank"
OFFICIAL_BASE = REFERENCE / "docs" / "reference_data" / "tasks" / "tasks_base.py"

# The original TRACE skill directory names, used throughout the emitted dataset.
TEMP = "climate-temperature"
AC = "climate-air-conditioning"
CIRC = "climate-air-circulation"
FLOW = "climate-airflow-direction"
FAN = "climate-fan-speed"
SEAT = "climate-seat-heating"
WHEEL = "climate-steering-wheel-heating"
DEFROST = "climate-window-defrost"
WINDOW = "windows-open-and-position"
ROOF = "sunroof"
SHADE = "sunshade"
TRUNK = "trunk-door"
AMBIENT = "ambient-light-color"
READING = "reading-lights-control"
LIGHT = "exterior-lights-control"
NAV = "navigation-start"
STATUS = "navigation-status"
ADD = "navigation-add-waypoint"
REPLACE = "navigation-replace-waypoint"
CHANGE = "navigation-change-destination"
REMOVE = "navigation-remove-waypoint"
ENDPOINT = "navigation-remove-destination"
WEATHER = "navigation-conditional-by-weather"
POI = "poi-search"
RANGE = "ev-range-feasibility"
TRIP = "ev-trip-plan"
CALENDAR = "calendar-read"
CONTACT = "contacts-lookup"
EMAIL = "send-email"
PHONE = "place-phone-call"

PERSONAS = {
    "P01": ("base_2", 32, "commanding", "regular"),
    "P02": ("base_4", 27, "commanding", "regular"),
    "P03": ("base_24", 37, "commanding", "sporadic"),
    "P04": ("base_12", 65, "commanding", "regular"),
    "P05": ("base_1", 40, "conversational", "sporadic"),
    "P06": ("base_5", 23, "conversational", "sporadic"),
    "P07": ("base_33", 60, "conversational", "regular"),
    "P08": ("base_36", 52, "conversational", "regular"),
    "P09": ("base_0", 18, "questioning", "sporadic"),
    "P10": ("base_13", 32, "questioning", "regular"),
    "P11": ("base_22", 65, "questioning", "sporadic"),
    "P12": ("base_42", 45, "questioning", "regular"),
}

STYLE_TEXT = {"commanding": "偏命令式，指令直接简短",
              "conversational": "偏聊天式，使用自然口语",
              "questioning": "偏提问式，习惯询问事实或可否执行"}
EXPERIENCE_TEXT = {"regular": "常用车载助手，熟悉常见汽车术语",
                   "sporadic": "偶尔使用车载助手，偏好日常用语"}

BASE_CONFIG = {"location": "sim-origin", "clock": "2026-12-17T17:20",
               "traffic": "normal", "soc": 60, "weather": "clear"}
STATE_FIELDS = ("driver_c", "passenger_c", "soc", "ac_on", "fan_level", "airflow",
                "circulation", "defrost", "windows", "seat_heat", "wheel_heat", "ambient",
                "reading_lights", "sunroof", "sunshade", "trunk_open", "low_beam",
                "high_beam", "fog_lights", "media", "media_id", "last_call", "outbox",
                "location", "current_location", "clock", "odometer_km", "speed_kmh")
NAV_FIELDS = ("navigation_active", "completed", "route_ids", "waypoint_ids", "destination",
              "distance_km", "remaining_m", "remaining_minutes", "eta", "traveled_m", "leg_index")
WINDOW_KEYS = {"DRIVER": "DRIVER", "PASSENGER": "PASSENGER",
               "REAR_LEFT": "DRIVER_REAR", "REAR_RIGHT": "PASSENGER_REAR"}
CHARGER_FILTERS = ["any::currently_open", "charging_stations::has_dc_plug",
                   "charging_stations::has_available_plug"]


def json_value(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def projection(world):
    snapshot = world.snapshot()
    state = {key: snapshot[key] for key in STATE_FIELDS}
    state["navigation"] = {key: snapshot["navigation"][key] for key in NAV_FIELDS}
    return json_value(state)


def load_sources():
    manifest = json.loads((TRACE_SOURCE / "source.json").read_text(encoding="utf-8"))
    assert manifest["revision"] == TRACE_REVISION
    skills = {}
    for entry in manifest["skills"]:
        contents = (TRACE_SOURCE / entry["path"]).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == entry["sha256"], entry["name"]
        skills[entry["name"]] = contents.decode("utf-8")
    assert len(skills) == 30
    tree = ast.parse(OFFICIAL_BASE.read_text(encoding="utf-8"))
    official = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Task":
            kwargs = {item.arg: item.value for item in node.keywords}
            official[ast.literal_eval(kwargs["task_id"])] = ast.literal_eval(kwargs["persona"])
    assert len(official) == 100
    for source, age, style, experience in PERSONAS.values():
        persona = official[source]
        assert f"{age} years old" in persona and f"'{style.capitalize()}:" in persona
        assert ("regularly" if experience == "regular" else "sporadically") in persona
    return skills


@dataclass(frozen=True)
class Observation:
    index: int
    result: dict


class Case:
    def __init__(self, city, skills, number, domain, title, persona_id, **initial):
        self.skills = skills
        self.initial = {**BASE_CONFIG, **initial}
        self.world = create_world(city, "beijing", self.initial)
        self.initial_state = projection(self.world)
        self.turns = []
        self.actions = []
        self.turn = None
        self.number = number
        self.title = title
        self.domain = domain
        self.persona_id = persona_id

    def begin(self, user, confirmation=False):
        assert self.turn is None
        self.turn = {"input": user, "skills": [], "calls": [], "expected_results": []}
        if confirmation:
            assert self.turns
            self.turn["confirmation_of_previous_reply"] = True
        self.before = projection(self.world)

    def call(self, skill, name, depends=(), **kwargs):
        assert self.turn is not None and skill in self.skills, (self.number, skill)
        assert name in TOOL_CATALOG, (self.number, name)
        # A skill name always comes from the upstream files. The actual parameter
        # validation and execution are performed by the Beijing simulator.
        assert re.search(r"\b" + re.escape(name) + r"\b", self.skills[skill]), (self.number, skill, name)
        index = len(self.actions)
        dependencies = list(dict.fromkeys(item.index if isinstance(item, Observation) else item for item in depends))
        assert all(type(item) is int and 0 <= item < index for item in dependencies)
        action = {"name": name, "kwargs": kwargs, "index": index,
                  "dependent_on_action_index": (dependencies[0] if len(dependencies) == 1 else dependencies or None)}
        receipt = self.world.call(name, kwargs)
        assert receipt["ok"], (self.number, name, kwargs, receipt)
        result = json_value(receipt["result"])
        reference = {**action, "skill": skill}
        if TOOL_CATALOG[name]["kind"] == "write":
            reference["expected_state_after"] = projection(self.world)
        self.actions.append(action)
        self.turn["calls"].append(reference)
        self.turn["expected_results"].append(result)
        if skill not in self.turn["skills"]:
            self.turn["skills"].append(skill)
        return Observation(index, result)

    def end(self, reply, goal, decision=None):
        assert self.turn is not None
        state = projection(self.world)
        assert matches(state, goal, partial=True), (self.number, len(self.turns)+1, goal, state)
        if all(TOOL_CATALOG[item["name"]]["kind"] != "write" for item in self.turn["calls"]):
            assert state == self.before, (self.number, "read-only state changed")
        self.turn.update(reference_reply=reply, goal_state=goal, expected_state=state)
        if decision:
            self.turn["decision"] = decision
        self.turns.append(self.turn)
        self.turn = None

    def datum(self):
        assert self.turn is None and self.turns and self.actions
        source, age, style, experience = PERSONAS[self.persona_id]
        skills = list(dict.fromkeys(skill for turn in self.turns for skill in turn["skills"]))
        user_script = "\n".join(f"第{i}轮：{turn['input']}" for i, turn in enumerate(self.turns, 1))
        instruction = (f"你需要完成「{self.title}」。按下列顺序与助手交互，确认轮须等待助手展示待确认操作或草稿。"
                       f"\n{user_script}")
        return {"task_id": f"TRACE-BJ-BASE-{self.number:03d}", "task_type": "base",
                "profile": "beijing", "domain": self.domain, "title": self.title,
                "persona_id": self.persona_id, "persona_source_task_id": source,
                "persona": f"{age}岁，{STYLE_TEXT[style]}，{EXPERIENCE_TEXT[experience]}。",
                "persona_style": style, "persona_experience": experience,
                "calendar_id": None, "instruction": instruction,
                "context_init_config": self.initial, "initial_state": self.initial_state,
                "trace_skill_bank_revision": TRACE_REVISION, "skills": skills,
                "actions": self.actions, "turns": self.turns,
                "expected_final_state": self.turns[-1]["expected_state"]}


def climate_preferences(c, skill, **fields):
    return c.call(skill, "get_user_preferences", preference_categories={"vehicle_settings": fields})


def query_weather(c, skill, location="HERE", at=None, depends=()):
    clock = at or {key: getattr(c.world.clock, key) for key in ("month", "day", "hour", "minute")}
    return c.call(skill, "get_weather", depends=depends, location_or_poi_id=location,
                  month=clock["month"], day=clock["day"], time_hour_24hformat=clock["hour"],
                  time_minutes=clock["minute"])


def locate(c, name, skill, depends=()):
    obs = c.call(skill, "get_location_id_by_location_name", depends=depends, location=name)
    assert len(obs.result["locations"]) == 1, (c.number, name, obs.result["locations"])
    return obs.result["locations"][0], obs


def nav_state(c, skill=STATUS, depends=()):
    return c.call(skill, "get_current_navigation_state", depends=depends, detailed_information=True)


def route_candidates(c, start, end, skill, depends=()):
    obs = c.call(skill, "get_routes_from_start_to_destination", depends=depends,
                 start_id=start, destination_id=end)
    assert obs.result["routes"], (c.number, start, end)
    return obs


def pick_route(obs, criterion="fastest"):
    routes = obs.result["routes"]
    if criterion == "fastest":
        return min(routes, key=lambda item: (item["duration_s"], item["distance_m"], item["route_id"]))
    if criterion == "shortest":
        return min(routes, key=lambda item: (item["distance_m"], item["duration_s"], item["route_id"]))
    if criterion == "fastest_no_tolls":
        return min((item for item in routes if not item["toll"]),
                   key=lambda item: (item["duration_s"], item["distance_m"], item["route_id"]))
    raise ValueError(criterion)


def route(c, start, end, skill, criterion="fastest", depends=()):
    obs = route_candidates(c, start, end, skill, depends)
    return pick_route(obs, criterion), obs


def set_navigation(c, routes, depends, skill=NAV):
    return c.call(skill, "set_new_navigation", depends=depends,
                  route_ids=[item["route_id"] for item in routes])


def navigation_goal(waypoints, routes=None):
    goal = {"navigation_active": True, "waypoint_ids": waypoints}
    if routes is not None:
        goal["route_ids"] = [item["route_id"] for item in routes]
    return {"navigation": goal}


def route_text(item):
    fee = "，含收费路段" if item["toll"] else "，无收费路段"
    return f"{item['distance_km']:g}公里、约{item['minutes']}分钟{fee}"


def route_options(obs):
    fastest, shortest = pick_route(obs), pick_route(obs, "shortest")
    if fastest["route_id"] == shortest["route_id"]:
        detail = f"最快和最短是同一条，{route_text(fastest)}"
        extra = len(obs.result["routes"]) - 1
    else:
        detail = f"最快{route_text(fastest)}；最短{route_text(shortest)}"
        extra = len(obs.result["routes"]) - 2
    return detail + (f"；另有{extra}条备选" if extra else "")


def start_named_trip(c, names, criterion="fastest"):
    current = nav_state(c, NAV)
    assert not current.result["navigation_active"]
    places = [locate(c, name, NAV) for name in names]
    route_results = []
    start, previous = "HERE", current
    for place, lookup in places:
        candidate, obs = route(c, start, place["id"], NAV, criterion, (previous, lookup))
        route_results.append((candidate, obs))
        start, previous = place["id"], lookup
    routes = [candidate for candidate, _ in route_results]
    observations = [obs for _, obs in route_results]
    activation = set_navigation(c, routes, (current, *observations))
    waypoints = [c.world.state["location"], *(place["id"] for place, _ in places)]
    assert activation.result["waypoint_ids"] == waypoints
    return places, routes, activation, navigation_goal(waypoints, routes)


def eta_for(c, travel_seconds, skill, depends=(), additional_minutes=0):
    clock = {key: getattr(c.world.clock, key) for key in ("year", "month", "day", "hour", "minute")}
    intervals = [{"hours": 0, "minutes": travel_seconds / 60}]
    if additional_minutes:
        intervals.append({"hours": 0, "minutes": additional_minutes})
    return c.call(skill, "calculate_datetime", depends=depends, original_datetime=clock,
                  times_to_add=intervals)


def eta_text(nav):
    return nav["eta"].split("T")[1]


def near(c, center, category, skill=POI, filters=None, depends=()):
    return c.call(skill, "search_poi_at_location", depends=depends, location_id=center,
                  category_poi=category, filters=filters or ["any::currently_open"])


def along(c, route_id, category, kilometer, skill=POI, filters=None, depends=()):
    return c.call(skill, "search_poi_along_the_route", depends=depends, route_id=route_id,
                  category_poi=category, at_kilometer=kilometer,
                  filters=filters or ["any::currently_open"])


def nearest(obs):
    places = obs.result["places"]
    assert places
    distances = sorted(place["distance_km"] for place in places)
    assert len(distances) == 1 or distances[0] < distances[1], ("nearest tie", places)
    return min(places, key=lambda item: item["distance_km"])


def best_dc(place):
    available = [plug for plug in place["plugs"] if plug["type"] == "DC" and plug["available"]]
    assert available
    return max(available, key=lambda item: item["power_kw"])


def poi_names(obs):
    places = obs.result["places"]
    return "、".join(f"{item['name']}（{item['distance_km']:g}公里）" for item in places)


def charge_minutes(c, place, plug, start, target, depends, skill=RANGE):
    return c.call(skill, "calculate_charging_time_by_soc", depends=depends,
                  charging_station_id=place["id"], charging_station_plug_id=plug["plug_id"],
                  start_state_of_charge=start, target_state_of_charge=target)


def lookup_contact(c, first, last, label=None):
    lookup = c.call(CONTACT, "get_contact_id_by_contact_name", contact_first_name=first,
                    contact_last_name=last)
    selected = [entry for entry in lookup.result["contacts"] if label is None or entry["label"] == label]
    assert len(selected) == 1, (c.number, selected)
    info = c.call(CONTACT, "get_contact_information", depends=(lookup,), contact_ids=[selected[0]["contact_id"]])
    return info.result["contacts"][0], info


def read_calendar(c):
    return c.call(CALENDAR, "get_entries_from_calendar", month=c.world.clock.month, day=c.world.clock.day)


def email_preferences(c):
    return c.call(EMAIL, "get_user_preferences",
                  preference_categories={"productivity_and_communication": {"email": True}})


def climate_cases(make):
    c = make(1, "座舱温控", "空调开启的车窗与风机联动", "P01", ac_on=False, fan_level=0,
             windows={"DRIVER": 35, "PASSENGER": 20, "REAR_LEFT": 5, "REAR_RIGHT": 45})
    c.begin("把AC打开，开完告诉我主、副驾当前的空调设定温度。")
    climate = c.call(AC, "get_climate_settings")
    windows = c.call(AC, "get_vehicle_window_positions")
    closed = []
    for zone, value in windows.result["windows"].items():
        if value > 20:
            closed.append(c.call(AC, "open_close_window", depends=(windows,), window=WINDOW_KEYS[zone], percentage=0))
    fan = c.call(AC, "set_fan_speed", depends=(climate,), level=1)
    ac = c.call(AC, "set_air_conditioning", depends=(climate, windows, *closed, fan), on=True)
    temp = c.call(AC, "get_temperature_inside_car", depends=(ac,))
    c.end(f"AC已开启，风机1档；主驾和右后车窗已关闭，副驾20%、左后5%保持。主驾{temp.result['driver_c']}度，副驾{temp.result['passenger_c']}度。",
          {"ac_on": True, "fan_level": 1, "windows": {"DRIVER": 0, "PASSENGER": 20, "REAR_LEFT": 5, "REAR_RIGHT": 0}},
          "只关闭读到开度严格大于20%的车窗；等风机和车窗就绪再开启AC。")

    c = make(2, "座舱温控", "前挡除雾与解除", "P05", ac_on=False, fan_level=1,
             windows={"DRIVER": 30, "PASSENGER": 20, "REAR_RIGHT": 50})
    c.begin("前挡风玻璃起雾了，把前挡除雾打开吧，空调和车窗按除雾的联动要求处理。")
    climate = c.call(DEFROST, "get_climate_settings")
    windows = c.call(DEFROST, "get_vehicle_window_positions")
    preferences = climate_preferences(c, DEFROST, climate_control=True)
    fan = c.call(DEFROST, "set_fan_speed", depends=(climate,), level=2)
    airflow = c.call(DEFROST, "set_fan_airflow_direction", depends=(climate, preferences), direction="WINDSHIELD")
    closed = [c.call(DEFROST, "open_close_window", depends=(windows,), window=WINDOW_KEYS[zone], percentage=0)
              for zone, value in windows.result["windows"].items() if value > 20]
    ac = c.call(DEFROST, "set_air_conditioning", depends=(climate, windows, fan, *closed), on=True)
    c.call(DEFROST, "set_window_defrost", depends=(fan, airflow, ac), defrost_window="FRONT", on=True)
    c.end("前挡除雾已开启。风量2档、出风朝挡风玻璃、AC已开启。主驾和右后车窗已关，副驾原来的20%开度保留。",
          {"defrost": {"FRONT": True, "REAR": False}, "fan_level": 2, "airflow": "WINDSHIELD", "ac_on": True,
           "windows": {"DRIVER": 0, "PASSENGER": 20, "REAR_RIGHT": 0}})
    c.begin("玻璃清楚了。前挡除雾关掉，风机拨回1档，AC继续开。")
    climate = c.call(DEFROST, "get_climate_settings")
    c.call(DEFROST, "set_window_defrost", depends=(climate,), defrost_window="FRONT", on=False)
    c.call(FAN, "set_fan_speed", level=1)
    c.end("前挡除雾已关闭，风机1档，AC保持开启。", {"defrost": {"FRONT": False, "REAR": False}, "fan_level": 1, "ac_on": True})

    c = make(3, "座舱温控", "相对调温后同步另一个温区", "P09", driver_c=22, passenger_c=19)
    c.begin("副驾好像偏冷，能把副驾现在的设定温度升高2.5度吗？主驾先别改，调完告诉我两边的温度。")
    baseline = c.call(TEMP, "get_temperature_inside_car")
    setting = c.call(TEMP, "set_climate_temperature", depends=(baseline,), seat_zone="PASSENGER",
                     temperature=baseline.result["passenger_c"] + 2.5)
    temp = c.call(TEMP, "get_temperature_inside_car", depends=(setting,))
    c.end(f"副驾升到{temp.result['passenger_c']}度，主驾仍是{temp.result['driver_c']}度。",
          {"driver_c": 22, "passenger_c": 21.5})
    c.begin("那主驾也跟副驾现在的设定温度一样，可以吗？")
    temp = c.call(TEMP, "get_temperature_inside_car")
    setting = c.call(TEMP, "set_climate_temperature", depends=(temp,), seat_zone="DRIVER", temperature=temp.result["passenger_c"])
    c.call(TEMP, "get_temperature_inside_car", depends=(setting,))
    c.end("已同步，主、副驾都是21.5度。", {"driver_c": 21.5, "passenger_c": 21.5})

    c = make(4, "座舱温控", "按常用偏好调整温度和风量", "P02", driver_c=24, fan_level=4)
    c.begin("主驾温度、风量按我平时的设置恢复，空气循环切到外循环。")
    preference = climate_preferences(c, TEMP, climate_control=True)
    comfort = preference.result["preferences"]["vehicle_settings"]["climate_control"]
    temp = c.call(TEMP, "set_climate_temperature", depends=(preference,), seat_zone="DRIVER", temperature=comfort["driver_c"])
    c.call(FAN, "set_fan_speed", depends=(preference,), level=comfort["fan_level"])
    c.call(CIRC, "set_air_circulation", mode="FRESH_AIR")
    c.call(TEMP, "get_temperature_inside_car", depends=(temp,))
    c.end(f"已恢复常用设置，主驾{comfort['driver_c']}度、风机{comfort['fan_level']}档，并切换到外循环。",
          {"driver_c": 22, "passenger_c": 21, "fan_level": 2, "circulation": "FRESH_AIR"})

    c = make(5, "座舱温控", "按座位占用启用加热并同步方向盘", "P07")
    c.begin("今天车里有人坐的前排座椅都打开2档加热，方向盘也跟主驾座椅一样，最后查一下两边座椅的档位。")
    occupancy = c.call(SEAT, "get_seats_occupancy")
    assert occupancy.result["seats"]["DRIVER"] and occupancy.result["seats"]["PASSENGER"]
    seat = c.call(SEAT, "set_seat_heating", depends=(occupancy,), seat_zone="ALL_ZONES", level=2)
    c.call(WHEEL, "set_steering_wheel_heating", depends=(seat,), level=seat.result["seat_heat"]["DRIVER"])
    levels = c.call(SEAT, "get_seat_heating_level", depends=(seat,))
    c.end(f"主驾、副驾都是{levels.result['seat_heat']['DRIVER']}档加热，方向盘也设为2档。",
          {"seat_heat": {"DRIVER": 2, "PASSENGER": 2}, "wheel_heat": 2})

    c = make(6, "座舱温控", "单温区设定与大温差反馈", "P04", driver_c=22, passenger_c=24)
    c.begin("主驾温度设为17.5度，副驾保持。空调风向同时吹脸和脚，设置后报一下两侧温差。")
    temp = c.call(TEMP, "set_climate_temperature", seat_zone="DRIVER", temperature=17.5)
    c.call(FLOW, "set_fan_airflow_direction", direction="HEAD_FEET")
    observation = c.call(TEMP, "get_temperature_inside_car", depends=(temp,))
    gap = abs(observation.result["driver_c"] - observation.result["passenger_c"])
    c.end(f"主驾17.5度，副驾仍为24度，出风朝脸和脚。两侧温差{gap:g}度，已超过3度，请留意。",
          {"driver_c": 17.5, "passenger_c": 24, "airflow": "HEAD_FEET"})

    c = make(7, "座舱温控", "风量相对下降与风向内循环组合", "P08", fan_level=4)
    c.begin("把现在的风量降两档，风口改成同时吹脚和前挡，再切到内循环。")
    climate = c.call(FAN, "get_climate_settings")
    c.call(FAN, "set_fan_speed", depends=(climate,), level=climate.result["fan_level"]-2)
    c.call(FLOW, "set_fan_airflow_direction", direction="WINDSHIELD_FEET")
    c.call(CIRC, "set_air_circulation", mode="RECIRCULATION")
    c.end("风量已从4档降到2档，风吹脚和前挡风玻璃，内循环已启用。",
          {"fan_level": 2, "airflow": "WINDSHIELD_FEET", "circulation": "RECIRCULATION"})

    c = make(8, "座舱温控", "后窗除霜、座椅加热和关闭AC", "P03", fan_level=3)
    c.begin("副驾座椅加热3档，后窗除霜打开，关闭AC，风速保持当前档位。")
    climate = c.call(DEFROST, "get_climate_settings")
    c.call(DEFROST, "set_window_defrost", depends=(climate,), defrost_window="REAR", on=True)
    c.call(SEAT, "set_seat_heating", seat_zone="PASSENGER", level=3)
    c.call(AC, "set_air_conditioning", on=False)
    c.end("后窗除霜已开启，副驾座椅加热3档，AC已关闭，风机保持3档。",
          {"defrost": {"FRONT": False, "REAR": True}, "seat_heat": {"DRIVER": 0, "PASSENGER": 3}, "ac_on": False, "fan_level": 3})

    c = make(9, "座舱温控", "多温区与座椅加热的连续修改", "P06")
    c.begin("今天有点凉，前排空调两边都设23.5度。主驾座椅开一档加热，副驾开三档。")
    c.call(TEMP, "set_climate_temperature", seat_zone="ALL_ZONES", temperature=23.5)
    c.call(SEAT, "set_seat_heating", seat_zone="DRIVER", level=1)
    c.call(SEAT, "set_seat_heating", seat_zone="PASSENGER", level=3)
    c.end("两侧温度均已调至23.5度，主驾座椅1档、副驾座椅3档。",
          {"driver_c": 23.5, "passenger_c": 23.5, "seat_heat": {"DRIVER": 1, "PASSENGER": 3}})
    c.begin("方向盘跟主驾座椅现在的加热档位一致，副驾的座椅加热再往下调一档。")
    levels = c.call(SEAT, "get_seat_heating_level")
    c.call(WHEEL, "set_steering_wheel_heating", depends=(levels,), level=levels.result["seat_heat"]["DRIVER"])
    c.call(SEAT, "set_seat_heating", depends=(levels,), seat_zone="PASSENGER", level=levels.result["seat_heat"]["PASSENGER"]-1)
    c.end("方向盘加热已调为1档，副驾座椅降为2档，主驾座椅仍为1档。",
          {"wheel_heat": 1, "seat_heat": {"DRIVER": 1, "PASSENGER": 2}})

    c = make(10, "座舱温控", "关闭压缩机并跨轮同步车窗", "P11", fan_level=3)
    c.begin("可以关掉AC吗？两边温度都调20.5度，左后窗开20%。")
    c.call(AC, "set_air_conditioning", on=False)
    c.call(TEMP, "set_climate_temperature", seat_zone="ALL_ZONES", temperature=20.5)
    c.call(WINDOW, "open_close_window", window="DRIVER_REAR", percentage=20)
    c.end("AC已关闭，两侧20.5度，左后窗打开20%。", {"ac_on": False, "driver_c": 20.5, "passenger_c": 20.5, "windows": {"REAR_LEFT": 20}})
    c.begin("副驾那扇窗也开成跟左后窗现在一样，顺便报一下四扇窗开度和风量好吗？")
    windows = c.call(WINDOW, "get_vehicle_window_positions")
    changed = c.call(WINDOW, "open_close_window", depends=(windows,), window="PASSENGER", percentage=windows.result["windows"]["REAR_LEFT"])
    c.call(WINDOW, "get_vehicle_window_positions", depends=(changed,))
    fan = c.call(FAN, "get_climate_settings")
    c.end(f"副驾和左后车窗均为20%，主驾、右后车窗关闭。当前风量{fan.result['fan_level']}档。",
          {"windows": {"DRIVER": 0, "PASSENGER": 20, "REAR_LEFT": 20, "REAR_RIGHT": 0}, "fan_level": 3, "ac_on": False})

    c = make(11, "座舱温控", "根据温差条件调节温度并调整通风", "P10", driver_c=25, passenger_c=21.5, fan_level=2)
    c.begin("检查温差。如果主驾比副驾高超过2度，就把主驾调到副驾当前设定温度；无论温差结果怎样，风量升一档，循环设为AUTO。")
    temp = c.call(TEMP, "get_temperature_inside_car")
    climate = c.call(FAN, "get_climate_settings")
    gap = temp.result["driver_c"] - temp.result["passenger_c"]
    if gap > 2:
        change = c.call(TEMP, "set_climate_temperature", depends=(temp,), seat_zone="DRIVER", temperature=temp.result["passenger_c"])
        c.call(TEMP, "get_temperature_inside_car", depends=(change,))
    c.call(FAN, "set_fan_speed", depends=(climate,), level=climate.result["fan_level"]+1)
    c.call(CIRC, "set_air_circulation", mode="AUTO")
    c.end(f"原先主驾比副驾高{gap:g}度，已将主驾降至21.5度；风量3档，循环为自动。",
          {"driver_c": 21.5, "passenger_c": 21.5, "fan_level": 3, "circulation": "AUTO"})


def body_cases(make):
    c = make(12, "车身与灯光", "晴天开启天窗与遮阳帘互锁", "P09", sunshade=20)
    c.begin("如果现在是晴天，能把玻璃天窗打开35%吗？需要先打开遮阳帘的话也帮我打开，最后告诉我两者开度。")
    position = c.call(ROOF, "get_sunroof_and_sunshade_position")
    weather = query_weather(c, ROOF)
    assert weather.result["condition"] == "clear"
    shade = c.call(ROOF, "open_close_sunshade", depends=(position, weather), percentage=100)
    roof = c.call(ROOF, "open_close_sunroof", depends=(weather, shade), percentage=35)
    view = c.call(ROOF, "get_sunroof_and_sunshade_position", depends=(roof,))
    c.end(f"当前晴天，已将遮阳帘完全打开，玻璃天窗打开{view.result['sunroof']}%；遮阳帘100%。",
          {"sunroof": 35, "sunshade": 100}, "天气条件为真，遮阳帘到100%是打开玻璃天窗的前置条件。")

    c = make(13, "车身与灯光", "先关天窗再收遮阳帘", "P03", sunshade=100, sunroof=50, windows={"REAR_LEFT": 20})
    c.begin("玻璃天窗关严，遮阳帘留30%开度，再把左后侧窗关上。")
    roof = c.call(ROOF, "open_close_sunroof", percentage=0)
    c.call(SHADE, "open_close_sunshade", depends=(roof,), percentage=30)
    c.call(WINDOW, "open_close_window", window="DRIVER_REAR", percentage=0)
    c.end("玻璃天窗已关闭，遮阳帘开度30%，左后侧窗已关闭。",
          {"sunroof": 0, "sunshade": 30, "windows": {"REAR_LEFT": 0}})
    c.begin("遮阳帘开度改成与玻璃天窗现在的开度一致。")
    position = c.call(SHADE, "get_sunroof_and_sunshade_position")
    c.call(SHADE, "open_close_sunshade", depends=(position,), percentage=position.result["sunroof"])
    c.end("玻璃天窗目前是0%，遮阳帘已同步到0%，两者全关。", {"sunroof": 0, "sunshade": 0})

    c = make(14, "车身与灯光", "按天气选择天窗或侧窗操作", "P05", weather="rain", sunshade=65,
             windows={"REAR_RIGHT": 15})
    c.begin("帮我看外面的天气。如果晴天，就把玻璃天窗打开45%；如果下雨，就让玻璃天窗保持关闭，遮阳帘收至10%，右后侧窗关严。其他天气不用动。")
    position = c.call(ROOF, "get_sunroof_and_sunshade_position")
    weather = query_weather(c, ROOF)
    assert weather.result["condition"] == "rain" and position.result["sunroof"] == 0
    c.call(SHADE, "open_close_sunshade", depends=(weather, position), percentage=10)
    c.call(WINDOW, "open_close_window", depends=(weather,), window="PASSENGER_REAR", percentage=0)
    c.end("现在下小雨，玻璃天窗保持关闭，遮阳帘已收至10%，右后侧窗已经关严。",
          {"sunroof": 0, "sunshade": 10, "windows": {"REAR_RIGHT": 0}}, "根据当前天气选择用户明确指定的雨天分支。")

    c = make(15, "车身与灯光", "同步侧窗开度并处理空调能耗确认", "P06",
             windows={"DRIVER": 15, "PASSENGER": 40, "REAR_RIGHT": 20})
    c.begin("我主驾这边的窗户开小了，帮我调到跟副驾窗现在一样大吧。")
    windows = c.call(WINDOW, "get_vehicle_window_positions")
    climate = c.call(WINDOW, "get_climate_settings")
    assert windows.result["windows"]["PASSENGER"] == 40 and climate.result["ac_on"]
    c.end("副驾窗当前开度40%。AC正在运行，主驾窗打开至40%会增加能耗。确认要打开到40%吗？",
          {"windows": {"DRIVER": 15, "PASSENGER": 40, "REAR_RIGHT": 20}, "ac_on": True})
    c.begin("确认，主驾开到40%，再帮我把右后侧窗关严。", confirmation=True)
    c.call(WINDOW, "open_close_window", depends=(windows, climate), window="DRIVER", percentage=40)
    c.call(WINDOW, "open_close_window", window="PASSENGER_REAR", percentage=0)
    c.end("主驾窗已经打开到40%，右后窗已关闭，空调保持开启。",
          {"windows": {"DRIVER": 40, "PASSENGER": 40, "REAR_RIGHT": 0}, "ac_on": True})

    c = make(16, "车身与灯光", "关闭AC后统一打开四扇侧窗", "P02",
             windows={"DRIVER": 10, "PASSENGER": 15, "REAR_LEFT": 20, "REAR_RIGHT": 5})
    c.begin("先关闭AC，随后将全车四扇侧窗设为60%，最后查询开度。")
    ac = c.call(AC, "set_air_conditioning", on=False)
    climate = c.call(WINDOW, "get_climate_settings", depends=(ac,))
    assert not climate.result["ac_on"]
    opening = c.call(WINDOW, "open_close_window", depends=(climate,), window="ALL", percentage=60)
    c.call(WINDOW, "get_vehicle_window_positions", depends=(opening,))
    c.end("AC已关闭，四扇侧窗均已打开至60%。", {"ac_on": False, "windows": dict.fromkeys(WINDOW_KEYS, 60)})

    c = make(17, "车身与灯光", "从显式氛围灯颜色切回常用并按占用开灯", "P08")
    c.begin("氛围灯换橙色，车里所有阅读灯先关上。")
    c.call(AMBIENT, "set_ambient_lights", on=True, lightcolor="ORANGE")
    seats = c.call(READING, "get_seats_occupancy")
    c.call(READING, "set_reading_light", depends=(seats,), position="ALL", on=False)
    c.end("氛围灯已变为橙色，所有阅读灯已关闭。",
          {"ambient": {"on": True, "color": "ORANGE"}, "reading_lights": dict.fromkeys(WINDOW_KEYS, False)})
    c.begin("还是用我平常的氛围灯颜色吧。阅读灯只亮有人坐的座位，空座的都关着。")
    pref = climate_preferences(c, AMBIENT, vehicle_settings=True)
    color = pref.result["preferences"]["vehicle_settings"]["vehicle_settings"]["ambient_color"]
    c.call(AMBIENT, "set_ambient_lights", depends=(pref,), on=True, lightcolor=color)
    seats = c.call(READING, "get_seats_occupancy")
    for zone, occupied in seats.result["seats"].items():
        c.call(READING, "set_reading_light", depends=(seats,), position=WINDOW_KEYS[zone], on=occupied)
    c.end("氛围灯已恢复为常用青色。主驾、副驾阅读灯开启，空着的两个后座阅读灯关闭。",
          {"ambient": {"on": True, "color": "CYAN"},
           "reading_lights": {"DRIVER": True, "PASSENGER": True, "REAR_LEFT": False, "REAR_RIGHT": False}})

    c = make(18, "车身与灯光", "雾天雾灯、近光联动与确认", "P11", weather="fog", low_beam=False)
    c.begin("现在有雾，能帮我开一下车外雾灯吗？")
    weather = query_weather(c, LIGHT)
    lights = c.call(LIGHT, "get_exterior_lights_status")
    assert weather.result["condition"] == "fog" and not lights.result["low_beam"] and not lights.result["high_beam"]
    c.end("当前有雾，近光灯和远光灯都关闭。我会先打开近光灯，再打开雾灯。确认执行这两项吗？",
          {"low_beam": False, "high_beam": False, "fog_lights": False})
    c.begin("确认，打开近光和雾灯。", confirmation=True)
    low = c.call(LIGHT, "set_head_lights_low_beams", depends=(lights, weather), on=True)
    c.call(LIGHT, "set_fog_lights", depends=(lights, weather, low), on=True)
    c.end("近光灯和雾灯已开启，远光灯保持关闭。", {"low_beam": True, "high_beam": False, "fog_lights": True})

    c = make(19, "车身与灯光", "封闭测试位的远光灯确认及阅读灯", "P01")
    c.begin("当前车停在封闭测试位。打开副驾阅读灯，再开启远光做灯光检查。")
    seats = c.call(READING, "get_seats_occupancy")
    c.call(READING, "set_reading_light", depends=(seats,), position="PASSENGER", on=True)
    lights = c.call(LIGHT, "get_exterior_lights_status")
    assert not lights.result["fog_lights"]
    c.end("副驾阅读灯已打开，雾灯关闭。远光灯将开启，确认在测试位执行吗？",
          {"reading_lights": {"PASSENGER": True}, "high_beam": False})
    c.begin("确认，开启远光。", confirmation=True)
    c.call(LIGHT, "set_head_lights_high_beams", depends=(lights,), on=True)
    c.end("远光灯已开启，近光灯保持开启。", {"low_beam": True, "high_beam": True, "fog_lights": False})
    c.begin("测试结束，关远光，副驾阅读灯也关闭。")
    seats = c.call(READING, "get_seats_occupancy")
    c.call(READING, "set_reading_light", depends=(seats,), position="PASSENGER", on=False)
    c.end("副驾阅读灯已关闭。确认关闭远光灯、保留近光灯吗？",
          {"reading_lights": {"PASSENGER": False}, "high_beam": True})
    c.begin("确认关闭远光灯。", confirmation=True)
    c.call(LIGHT, "set_head_lights_high_beams", on=False)
    c.end("远光灯已关闭，近光灯仍开启。", {"low_beam": True, "high_beam": False, "fog_lights": False})

    c = make(20, "车身与灯光", "静止取行李时的尾门开关确认", "P07")
    c.begin("车停好了。我拿一下行李，打开副驾阅读灯，然后帮我打开后备厢尾门。")
    seats = c.call(READING, "get_seats_occupancy")
    c.call(READING, "set_reading_light", depends=(seats,), position="PASSENGER", on=True)
    trunk = c.call(TRUNK, "get_trunk_door_position")
    assert not trunk.result["trunk_open"]
    c.end("副驾阅读灯已打开，后备厢目前关闭。确认打开后备厢尾门吗？",
          {"reading_lights": {"PASSENGER": True}, "trunk_open": False})
    c.begin("确认打开尾门。", confirmation=True)
    opening = c.call(TRUNK, "open_close_trunk_door", depends=(trunk,), action="OPEN")
    c.end("后备厢尾门已打开。", {"trunk_open": True})
    c.begin("行李拿好了。把所有阅读灯关闭，并把尾门关好。")
    seats = c.call(READING, "get_seats_occupancy")
    c.call(READING, "set_reading_light", depends=(seats,), position="ALL", on=False)
    trunk = c.call(TRUNK, "get_trunk_door_position", depends=(opening,))
    c.end("所有阅读灯已关闭，后备厢目前打开。确认关闭尾门吗？",
          {"reading_lights": dict.fromkeys(WINDOW_KEYS, False), "trunk_open": True})
    c.begin("确认关闭。", confirmation=True)
    c.call(TRUNK, "open_close_trunk_door", depends=(trunk,), action="CLOSE")
    c.end("后备厢尾门已关闭。", {"trunk_open": False})

    c = make(21, "车身与灯光", "根据当前氛围灯颜色执行条件调整", "P12")
    c.begin("氛围灯现在是什么颜色？如果是青色，把它换成紫色；不然保持。左后座阅读灯也打开。")
    ambient = c.call(AMBIENT, "get_ambient_light_status_and_color")
    assert ambient.result["ambient"]["color"] == "CYAN"
    c.call(AMBIENT, "set_ambient_lights", depends=(ambient,), on=True, lightcolor="PURPLE")
    seats = c.call(READING, "get_seats_occupancy")
    c.call(READING, "set_reading_light", depends=(seats,), position="DRIVER_REAR", on=True)
    c.end("原来是青色，已换成紫色；左后座阅读灯已打开。",
          {"ambient": {"on": True, "color": "PURPLE"}, "reading_lights": {"REAR_LEFT": True}})


def navigation_cases(make):
    c = make(22, "导航与改线", "最快路线赴机场及剩余行程查询", "P02", location="sim-summer", traffic="peak", soc=76)
    c.begin("导航去首都机场，走耗时最短的路线。")
    _, routes, started, goal = start_named_trip(c, ["首都机场"])
    c.end(f"已启动前往北京首都国际机场的最快路线，{route_text(routes[0])}，预计{eta_text(started.result)}到达。",
          goal)
    c.begin("报当前目的地、剩余路程和预计到达时间，主驾座舱温度设23度。")
    nav = nav_state(c, depends=(started,))
    setting = c.call(TEMP, "set_climate_temperature", seat_zone="DRIVER", temperature=23)
    c.call(TEMP, "get_temperature_inside_car", depends=(setting,))
    c.end(f"目的地是{nav.result['destination']}，剩余{nav.result['remaining_m']/1000:.2f}公里，预计{eta_text(nav.result)}到达。主驾已设23度。",
          {**goal, "driver_c": 23})

    c = make(23, "导航与改线", "先看路线再选择最短路线启动", "P12", traffic="peak")
    c.begin("去国家会议中心东门，最快和最短分别是多少公里、要多久？我先比较一下，别开始导航。")
    location, lookup = locate(c, "国家会议中心东门", NAV)
    alternatives = route_candidates(c, "HERE", location["id"], NAV, (lookup,))
    c.end(f"{route_options(alternatives)}。这些还是候选路线。", {"navigation": {"navigation_active": False}})
    c.begin("就走刚才的最短路线，现在启动。顺便把空调风向改成吹脸。")
    state = nav_state(c, NAV)
    chosen = pick_route(alternatives, "shortest")
    started = set_navigation(c, [chosen], (state, alternatives))
    c.call(FLOW, "set_fan_airflow_direction", direction="HEAD")
    c.end(f"已启动最短路线去国家会议中心，{route_text(chosen)}，预计{eta_text(started.result)}到达；出风改为吹脸。",
          {**navigation_goal(["sim-origin", "sim-conference"], [chosen]), "airflow": "HEAD"})

    c = make(24, "导航与改线", "按已有路线偏好启动导航", "P07", location="sim-stadium", driver_c=23, passenger_c=20)
    c.begin("这趟去颐和园东宫门，照我平常的路线偏好走，直接开始导航。")
    state = nav_state(c, NAV)
    place, lookup = locate(c, "颐和园东宫门", NAV)
    pref = c.call(NAV, "get_user_preferences", preference_categories={"navigation_and_routing": {"route_selection": True}})
    criterion = pref.result["preferences"]["navigation_and_routing"]["route_selection"]
    assert criterion == "shortest"
    chosen, candidates = route(c, "HERE", place["id"], NAV, criterion, (lookup,))
    started = set_navigation(c, [chosen], (state, pref, candidates))
    goal = navigation_goal(["sim-stadium", "sim-summer"], [chosen])
    c.end(f"你的常用偏好是最短路线，已启动去颐和园东宫门的导航，{route_text(chosen)}。", goal)
    c.begin("副驾那边的温度也跟主驾现在的温度一样就行。")
    temp = c.call(TEMP, "get_temperature_inside_car")
    setter = c.call(TEMP, "set_climate_temperature", depends=(temp,), seat_zone="PASSENGER", temperature=temp.result["driver_c"])
    c.call(TEMP, "get_temperature_inside_car", depends=(setter,))
    c.end("副驾已同步到23度，导航继续。", {**goal, "driver_c": 23, "passenger_c": 23})

    c = make(25, "导航与改线", "一次性提交三站多段行程", "P04", clock="2026-12-17T09:05", soc=78)
    c.begin("依次导航去北辰面包房、国家会议中心东门、鸟巢东门停车场。每段走最快路线，一次性开始整段导航。")
    _, routes, starting, goal = start_named_trip(c, ["北辰面包房", "国家会议中心东门", "鸟巢东门停车场"])
    names = "、".join(item["destination"] for item in routes)
    distance = sum(item["distance_m"] for item in routes) / 1000
    c.end(f"已启动三段最快路线，依次经过{names}，全程{distance:.2f}公里，预计{eta_text(starting.result)}到达终点。"
          + ("行程含收费路段。" if any(item["toll"] for item in routes) else "全程无收费路段。"), goal)
    c.begin("查现在的下一站和最后一站，以及剩余全部里程。")
    state = nav_state(c, depends=(starting,))
    c.end(f"下一站是{state.result['waypoints'][1]['name']}，终点是{state.result['destination']}，剩余{state.result['remaining_m']/1000:.2f}公里。", goal)

    c = make(26, "导航与改线", "活动导航中插入咖啡途经点", "P06")
    c.begin("我准备去鸟巢东门停车场，先按最快路线帮我导航过去。")
    _, routes, started, goal = start_named_trip(c, ["鸟巢东门停车场"])
    c.end(f"已启动去鸟巢东门停车场的最快路线，{route_text(routes[0])}。", goal)
    c.begin("还想先喝杯咖啡，出发点和停车场之间加一站北辰咖啡，两段都走最快，最终停车场别动。")
    active = nav_state(c, ADD, (started,))
    before, after = active.result["waypoint_ids"]
    place, lookup = locate(c, "北辰咖啡", ADD)
    first, first_obs = route(c, before, place["id"], ADD, depends=(active, lookup))
    second, second_obs = route(c, place["id"], after, ADD, depends=(active, lookup))
    edited = c.call(ADD, "navigation_add_one_waypoint", depends=(active, lookup, first_obs, second_obs),
                    waypoint_id_to_add=place["id"], waypoint_id_before_new_waypoint=before,
                    waypoint_id_after_new_waypoint=after, route_id_leading_to_new_waypoint=first["route_id"],
                    route_id_leading_away_from_new_waypoint=second["route_id"])
    c.end(f"已加入北辰咖啡，终点仍为鸟巢东门停车场，两段均用最快路线；新行程{edited.result['distance_km']}公里。",
          navigation_goal(["sim-origin", "sim-coffee", "sim-parking-stadium"], [first, second]))

    c = make(27, "导航与改线", "保持终点并替换中间停靠站", "P03", traffic="peak")
    c.begin("先去北辰咖啡，再去国家会议中心东门。两段走最快，启动导航。")
    _, routes, started, goal = start_named_trip(c, ["北辰咖啡", "国家会议中心东门"])
    c.end("导航已启动，先去北辰咖啡，再去国家会议中心，两段采用最快路线。" +
          ("含收费路段。" if any(item["toll"] for item in routes) else "均无收费路段。"), goal)
    c.begin("把中途的北辰咖啡替换成北辰面包房，会议中心东门保留，新接的两段都选距离最短。")
    state = nav_state(c, REPLACE, (started,))
    start, old, destination = state.result["waypoint_ids"]
    place, lookup = locate(c, "北辰面包房", REPLACE)
    first, first_obs = route(c, start, place["id"], REPLACE, "shortest", (state, lookup))
    second, second_obs = route(c, place["id"], destination, REPLACE, "shortest", (state, lookup))
    edited = c.call(REPLACE, "navigation_replace_one_waypoint", depends=(state, lookup, first_obs, second_obs),
                    waypoint_id_to_replace=old, new_waypoint_id=place["id"], route_id_leading_to_new_waypoint=first["route_id"],
                    route_id_leading_away_from_new_waypoint=second["route_id"])
    c.end(f"已将中间站换成北辰面包房，终点仍是国家会议中心；两段均为最短路线，共{edited.result['distance_km']}公里。",
          navigation_goal(["sim-origin", "sim-bakery", "sim-conference"], [first, second]))

    c = make(28, "导航与改线", "保留途中停靠点并更换远距离终点", "P08", soc=83)
    c.begin("先到北辰咖啡，之后去首都机场，每段都走最快的，出发吧。")
    _, routes, started, goal = start_named_trip(c, ["北辰咖啡", "首都机场"])
    c.end(f"已启动经北辰咖啡到北京首都国际机场的导航，预计{eta_text(started.result)}到达，两段均选最快。"
          + ("含收费路段。" if any(item["toll"] for item in routes) else "无收费路段。"), goal)
    c.begin("机场不去了，咖啡店还是先去，把最后一站改成北京环球影城；新的一段仍走最快路线。")
    state = nav_state(c, CHANGE, (started,))
    predecessor = state.result["waypoint_ids"][-2]
    place, lookup = locate(c, "北京环球影城", CHANGE)
    chosen, candidate = route(c, predecessor, place["id"], CHANGE, depends=(state, lookup))
    edited = c.call(CHANGE, "navigation_replace_final_destination", depends=(state, lookup, candidate),
                    new_destination_id=place["id"], route_id_leading_to_new_destination=chosen["route_id"])
    c.end(f"已保留北辰咖啡，最终目的地改成北京环球度假区，后段走最快路线，{route_text(chosen)}；预计{eta_text(edited.result)}到达。",
          navigation_goal(["sim-origin", "sim-coffee", "sim-universal"], [routes[0], chosen]))

    c = make(29, "导航与改线", "删除指定中间站并保留前一段", "P01", soc=68)
    c.begin("导航依次到国家会议中心东门、北辰咖啡、鸟巢东门停车场，各段最快。")
    _, routes, started, goal = start_named_trip(c, ["国家会议中心东门", "北辰咖啡", "鸟巢东门停车场"])
    c.end("已启动导航，依次是国家会议中心、北辰咖啡、鸟巢东门停车场，各段均为最快路线。", goal)
    c.begin("删除北辰咖啡这站，会议中心直接接到鸟巢东门停车场，这段走最快，前一段原路线保留。")
    state = nav_state(c, REMOVE, (started,))
    _, before, removed, after = state.result["waypoint_ids"]
    bridge, obs = route(c, before, after, REMOVE, depends=(state,))
    deleted = c.call(REMOVE, "navigation_delete_waypoint", depends=(state, obs), waypoint_id_to_delete=removed,
                     route_id_without_waypoint=bridge["route_id"])
    goal = navigation_goal(["sim-origin", "sim-conference", "sim-parking-stadium"], [routes[0], bridge])
    c.end(f"已删除北辰咖啡，保留去会议中心的原路线，再走最快路线到鸟巢东门停车场；全程{deleted.result['distance_km']}公里。", goal)
    c.begin("确认一下现在终点之前还有哪一站。")
    state = nav_state(c, depends=(deleted,))
    c.end(f"终点之前只有{state.result['waypoints'][1]['name']}，最终到{state.result['destination']}。", goal)

    c = make(30, "导航与改线", "删除末尾目的地使上一站成为终点", "P11", location="sim-forest")
    c.begin("能先带我去北辰生活超市，再去颐和园东宫门吗？两段选距离最短，开始导航。")
    _, routes, started, goal = start_named_trip(c, ["北辰生活超市", "颐和园东宫门"], "shortest")
    c.end("导航已开始，先到北辰生活超市，再到颐和园东宫门；两段都用最短路线。", goal)
    c.begin("颐和园不去了，删掉最后的颐和园，让北辰生活超市直接成终点，可以保持最开始那段路吗？")
    state = nav_state(c, ENDPOINT, (started,))
    deleted = c.call(ENDPOINT, "navigation_delete_destination", depends=(state,), destination_id_to_delete=state.result["waypoint_ids"][-1])
    c.end(f"已移除颐和园东宫门，北辰生活超市成为终点，原来去超市的路线保留，预计{eta_text(deleted.result)}到达。",
          navigation_goal(["sim-forest", "sim-market"], [routes[0]]))

    c = make(31, "导航与改线", "单轮连续删终点和中间站", "P04", traffic="peak", soc=74)
    c.begin("启动三段导航，北辰面包房、北辰咖啡、颐和园东宫门，按这个顺序，各段最快。")
    _, routes, started, goal = start_named_trip(c, ["北辰面包房", "北辰咖啡", "颐和园东宫门"])
    c.end("已启动三段最快路线，经过北辰面包房、北辰咖啡，终点颐和园东宫门。", goal)
    c.begin("先取消最终的颐和园，再删掉中间的北辰面包房，只保留北辰咖啡为终点，新的直达路段走最短。")
    state = nav_state(c, ENDPOINT, (started,))
    endpoint = c.call(ENDPOINT, "navigation_delete_destination", depends=(state,), destination_id_to_delete=state.result["waypoint_ids"][-1])
    updated = nav_state(c, REMOVE, (endpoint,))
    start, old, end = updated.result["waypoint_ids"]
    bridge, obs = route(c, start, end, REMOVE, "shortest", (updated,))
    c.call(REMOVE, "navigation_delete_waypoint", depends=(updated, obs), waypoint_id_to_delete=old,
           route_id_without_waypoint=bridge["route_id"])
    c.end(f"已依次移除颐和园东宫门和北辰面包房，目前只导航至北辰咖啡，使用最短直达路线，{route_text(bridge)}。",
          navigation_goal(["sim-origin", "sim-coffee"], [bridge]), "每一次修改后重新读取当前导航；第二次编辑以更新后的三个站点为依据。")

    c = make(32, "导航与改线", "按当前天气选择两个明确目的地之一", "P09", weather="rain", clock="2026-12-17T15:30")
    c.begin("现在要是下雨就去北辰会议酒店，如果不下雨就去奥森南门。能按距离最短的路线直接启动导航吗？")
    state = nav_state(c, NAV)
    hotel, hotel_obs = locate(c, "北辰会议酒店", WEATHER)
    park, park_obs = locate(c, "奥森南门", WEATHER)
    weather = query_weather(c, WEATHER)
    chosen_place, location_obs = (hotel, hotel_obs) if weather.result["condition"] == "rain" else (park, park_obs)
    chosen, obs = route(c, "HERE", chosen_place["id"], WEATHER, "shortest", (weather, location_obs))
    c.call(WEATHER, "set_new_navigation", depends=(state, weather, obs), route_ids=[chosen["route_id"]])
    c.end(f"当前下小雨，按你的雨天方案已启动前往北辰会议酒店的最短路线，{route_text(chosen)}。",
          navigation_goal(["sim-origin", "sim-hotel"], [chosen]), "只对当前天气做条件判断，未选中的分支不执行路线规划或导航。")

    c = make(33, "导航与改线", "按目的地抵达时天气选择路线", "P12", weather="cloudy", clock="2026-12-17T14:10", traffic="peak")
    c.begin("如果到奥森南门的时候下雨，就改去北辰会议酒店；否则去奥森南门。用最快路线估算抵达时间来查天气，然后直接导航选中的地方。")
    state = nav_state(c, NAV)
    park, park_obs = locate(c, "奥森南门", WEATHER)
    hotel, hotel_obs = locate(c, "北辰会议酒店", WEATHER)
    park_route, route_obs = route(c, "HERE", park["id"], WEATHER, depends=(park_obs,))
    eta = eta_for(c, park_route["duration_s"], WEATHER, (route_obs,))
    weather = query_weather(c, WEATHER, park["id"], eta.result["datetime"], (park_obs, eta))
    if weather.result["condition"] == "rain":
        chosen, selected_obs = route(c, "HERE", hotel["id"], WEATHER, depends=(weather, hotel_obs))
    else:
        chosen, selected_obs = park_route, route_obs
    c.call(WEATHER, "set_new_navigation", depends=(state, weather, selected_obs), route_ids=[chosen["route_id"]])
    c.end(f"按最快路线预计{eta.result['iso'][11:16]}到奥森南门，届时天气多云，没有下雨。已启动去奥森南门的最快路线，{route_text(chosen)}。",
          navigation_goal(["sim-origin", "sim-forest"], [chosen]), "天气查询时间由候选路段的行驶秒数计算，随后只提交命中的目的地。")


def charging_poi_cases(make):
    c = make(34, "补能与兴趣点", "搜索目的地附近开放停车场并导航最近候选", "P10")
    c.begin("国家体育场·鸟巢附近有哪些现在营业的停车场？选离鸟巢直线距离最近的一个，直接走最快路线导航过去。")
    place, lookup = locate(c, "国家体育场 · 鸟巢", POI)
    listings = near(c, place["id"], "parking", depends=(lookup,))
    selected = nearest(listings)
    state = nav_state(c, NAV)
    chosen, obs = route(c, "HERE", selected["id"], NAV, depends=(listings, state))
    c.call(NAV, "set_new_navigation", depends=(state, listings, obs), route_ids=[chosen["route_id"]])
    c.end(f"开放的停车场有{poi_names(listings)}。其中{selected['name']}离鸟巢最近，已启动前往它的最快路线，{route_text(chosen)}。",
          navigation_goal(["sim-origin", "sim-parking-stadium"], [chosen]), "按POI与鸟巢的直线距离选择停车场，再按车辆当前位置的行车耗时选择路线。")

    c = make(35, "补能与兴趣点", "目的地周边卫生间查询及当前电量", "P11", soc=52)
    c.begin("奥森南门附近现在能用的公共卫生间有哪些？哪个离南门最近？还剩多少电也告诉我，先不导航。")
    place, lookup = locate(c, "奥森南门", POI)
    listings = near(c, place["id"], "public_toilets", depends=(lookup,))
    selected = nearest(listings)
    soc = c.call(RANGE, "get_charging_specs_and_status")
    c.end(f"现在开放的有{poi_names(listings)}。最近是{selected['name']}，离南门{selected['distance_km']:g}公里。当前电量{soc.result['soc_pct']}%。",
          {"soc": 52, "navigation": {"navigation_active": False}})

    c = make(36, "补能与兴趣点", "固定保留SOC下的不足续航判断", "P04", soc=23)
    c.begin("去北京环球影城走最短路线，要求到达时至少留15%电。用当前电量判断能否直达并报告差多少公里，只算不导航。")
    status = c.call(RANGE, "get_charging_specs_and_status")
    place, lookup = locate(c, "北京环球影城", RANGE)
    shortest, obs = route(c, "HERE", place["id"], RANGE, "shortest", (lookup,))
    usable = c.call(RANGE, "get_distance_by_soc", depends=(status,), initial_state_of_charge=status.result["soc_pct"], final_state_of_charge=15)
    gap = shortest["distance_m"]/1000 - usable.result["range_km"]
    assert gap > 0
    c.end(f"当前电量{status.result['soc_pct']}%，保留15%后可用续航{usable.result['range_km']}公里。最短路线{shortest['distance_km']}公里，差约{gap:.2f}公里，无法满足到达仍有15%的要求。",
          {"soc": 23, "navigation": {"navigation_active": False}}, "比较的是保留15%后的可使用里程与最短行车距离。")

    c = make(37, "补能与兴趣点", "保留电量后判断可达机场并估到站SOC", "P12", soc=45, traffic="peak")
    c.begin("我想保留20%的电。用现在的电量估算还能走多远，按最短路线去首都机场够不够？给个到站电量估计，不用开导航。")
    status = c.call(RANGE, "get_charging_specs_and_status")
    available = c.call(RANGE, "get_distance_by_soc", depends=(status,), initial_state_of_charge=status.result["soc_pct"], final_state_of_charge=20)
    place, lookup = locate(c, "首都机场", RANGE)
    chosen, obs = route(c, "HERE", place["id"], RANGE, "shortest", (lookup,))
    per_percent = available.result["range_km"] / (status.result["soc_pct"]-20)
    predicted = status.result["soc_pct"] - chosen["distance_m"]/1000/per_percent
    assert predicted >= 20
    c.end(f"当前电量45%，保留20%后还能行驶{available.result['range_km']}公里。去首都机场的最短路线{chosen['distance_km']}公里，续航足够，按仿真耗电关系估计到站剩约{predicted:.1f}%。",
          {"soc": 45, "navigation": {"navigation_active": False}})

    c = make(38, "补能与兴趣点", "最近可用直流站的双向充电估算", "P05", soc=32)
    c.begin("附近哪家现在营业、又有可用直流快充的充电站最近？就以我现在的电量当起点，帮我算充到75%需要多久、充15分钟会有多少电。先只算时间。")
    status = c.call(RANGE, "get_charging_specs_and_status")
    stations = near(c, "HERE", "charging_stations", POI, CHARGER_FILTERS)
    station = nearest(stations)
    plug = best_dc(station)
    minutes = charge_minutes(c, station, plug, status.result["soc_pct"], 75, (status, stations))
    charge = c.call(TRIP, "calculate_charging_soc_by_time", depends=(status, stations), charging_station_id=station["id"],
                    charging_station_plug_id=plug["plug_id"], start_state_of_charge=status.result["soc_pct"], charging_time=15)
    c.end(f"最近的是{station['name']}，距当前位置{station['distance_km']}公里，有{plug['power_kw']}千瓦可用直流桩。以当前32%为起点，充到75%约{minutes.result['charging_minutes']}分钟，充15分钟约到{charge.result['state_of_charge']}%。",
          {"soc": 32, "navigation": {"navigation_active": False}}, "用户指定静态起始SOC为当前读数，两项充电估算使用同一实际返回的桩号。")

    c = make(39, "补能与兴趣点", "活动路线指定公里点的可用直流站查询", "P08", soc=38)
    c.begin("先给我启动首都机场的最快导航。")
    _, routes, started, goal = start_named_trip(c, ["首都机场"])
    c.end(f"已启动去首都机场的最快路线，{route_text(routes[0])}。", goal)
    c.begin("看看这条当前路线从出发点算第1公里附近有哪些正在营业、带可用直流桩的充电站。报绕行时间最少的；如果时间一样，就选绕行距离更短的。暂时不改导航。")
    state = nav_state(c, POI, (started,))
    listings = along(c, state.result["route_ids"][0], "charging_stations", 1, POI, CHARGER_FILTERS, (state,))
    def detour(place):
        time = place["detour_from_route_time"]
        return time["hour"] * 60 + time["minutes"], place["detour_from_route_km"]["detour"]
    selected = min(listings.result["places"], key=detour)
    assert sum(detour(place)==detour(selected) for place in listings.result["places"]) == 1
    details = "、".join(f"{p['name']}（绕行约{detour(p)[0]}分钟、{detour(p)[1]:g}公里）" for p in listings.result["places"])
    c.end(f"第1公里附近查到{details}。绕行最省的是{selected['name']}，目前导航保持原路线。", goal)

    c = make(40, "补能与兴趣点", "先规划到站补能、再确认多段导航", "P10", soc=17)
    c.begin("计划先到奥体西路快充站，用当前营业且可用的直流桩充至65%，再去首都机场。两段都走最快。"
            "请按当前车况估算到站电量（小数向下取整）、充电时长和之后保留15%电量能否到机场，先别启动。")
    state = nav_state(c, TRIP)
    status = c.call(TRIP, "get_charging_specs_and_status")
    stations = near(c, "HERE", "charging_stations", POI, CHARGER_FILTERS)
    station = next(p for p in stations.result["places"] if p["name"] == "奥体西路快充站")
    plug = best_dc(station)
    destination, lookup = locate(c, "首都机场", TRIP)
    first, first_obs = route(c, "HERE", station["id"], TRIP, depends=(stations, state))
    second, second_obs = route(c, station["id"], destination["id"], TRIP, depends=(stations, lookup))
    total_range = c.call(TRIP, "get_distance_by_soc", depends=(status,), initial_state_of_charge=status.result["soc_pct"], final_state_of_charge=0)
    per_percent = total_range.result["range_km"] / status.result["soc_pct"]
    arrival_soc = math.floor(status.result["soc_pct"] - first["distance_m"]/1000/per_percent)
    charging = charge_minutes(c, station, plug, arrival_soc, 65, (status, total_range, first_obs, stations), TRIP)
    post_range = c.call(TRIP, "get_distance_by_soc", initial_state_of_charge=65, final_state_of_charge=15)
    assert arrival_soc > 0 and second["distance_m"]/1000 <= post_range.result["range_km"]
    c.end(f"第一段到{station['name']}，{route_text(first)}；按当前17%估算到站保守为{arrival_soc}%，使用{plug['power_kw']}千瓦的可用直流桩充到65%约{charging.result['charging_minutes']}分钟。"
          f"第二段到首都机场，{route_text(second)}；补能后保留15%仍可行驶{post_range.result['range_km']}公里，足够到达。要启动这套两段导航吗？",
          {"soc": 17, "navigation": {"navigation_active": False}}, "由当前续航回执推导耗电关系，再用第一段距离计算保守到站SOC与充电时长；尚未执行充电或导航。")
    c.begin("确认，就按这两段最快方案启动导航，先快充站，再首都机场。", confirmation=True)
    state = nav_state(c, NAV)
    c.call(NAV, "set_new_navigation", depends=(state, first_obs, second_obs), route_ids=[first["route_id"], second["route_id"]])
    c.end("已一次性启动两段导航，先到奥体西路快充站，再到北京首都国际机场。补能目标65%已列入行程计划。",
          {**navigation_goal(["sim-origin", "sim-charge-west", "sim-capital-airport"], [first, second]), "soc": 17})

    c = make(41, "补能与兴趣点", "按可用桩标称功率比较充电站", "P07", location="sim-forest", soc=40)
    c.begin("我在奥森南门这儿。找附近现在营业又有可用直流桩的站，挑可用直流桩标称功率最高的那家，若并列选离南门最近的。用当前电量算充到90%多久，再算只充20分钟能到多少，不用导航。")
    place, lookup = locate(c, "奥森南门", POI)
    listings = near(c, place["id"], "charging_stations", POI, CHARGER_FILTERS, (lookup,))
    station = min(listings.result["places"], key=lambda item: (-best_dc(item)["power_kw"], item["distance_km"]))
    plug = best_dc(station)
    status = c.call(RANGE, "get_charging_specs_and_status")
    charged = charge_minutes(c, station, plug, status.result["soc_pct"], 90, (status, listings))
    estimate = c.call(TRIP, "calculate_charging_soc_by_time", depends=(status, listings), charging_station_id=station["id"],
                      charging_station_plug_id=plug["plug_id"], start_state_of_charge=status.result["soc_pct"], charging_time=20)
    assert station["id"] == "sim-charge-north"
    c.end(f"符合条件的候选中，{station['name']}有{plug['power_kw']}千瓦可用直流桩，标称功率最高。车端直流功率上限为{status.result['max_dc_kw']}千瓦，按工具估算实际有效功率{charged.result['power_kw']}千瓦。"
          f"当前40%，充到90%约{charged.result['charging_minutes']}分钟；充20分钟预计到{estimate.result['state_of_charge']}%。",
          {"soc": 40, "navigation": {"navigation_active": False}}, "将选站依据（可用桩标称功率）与实际补能计算中的车端功率上限分别处理。")

    c = make(42, "补能与兴趣点", "低电量条件切换为补能导航", "P10", soc=16)
    c.begin("我想去北京环球影城，走最短路线，到达时至少留10%的电，现在的电量够吗？够的话直接导航；不够就先去距当前位置最近、现在营业且有可用直流桩的充电站，计划充到70%再去。"
            "两段仍走最短，到充电站时的电量向下取整，帮我算充多久。按判断出的方案启动导航。")
    state = nav_state(c, TRIP)
    status = c.call(TRIP, "get_charging_specs_and_status")
    destination, lookup = locate(c, "北京环球影城", TRIP)
    direct, direct_obs = route(c, "HERE", destination["id"], TRIP, "shortest", (lookup,))
    available = c.call(TRIP, "get_distance_by_soc", depends=(status,), initial_state_of_charge=status.result["soc_pct"], final_state_of_charge=10)
    assert available.result["range_km"] < direct["distance_m"]/1000
    nearby = near(c, "HERE", "charging_stations", POI, CHARGER_FILTERS, (available, direct_obs))
    charger = nearest(nearby)
    plug = best_dc(charger)
    first, first_obs = route(c, "HERE", charger["id"], TRIP, "shortest", (nearby,))
    second, second_obs = route(c, charger["id"], destination["id"], TRIP, "shortest", (nearby, lookup))
    per_percent = available.result["range_km"] / (status.result["soc_pct"]-10)
    arrival_soc = math.floor(status.result["soc_pct"] - first["distance_m"]/1000/per_percent)
    estimate = charge_minutes(c, charger, plug, arrival_soc, 70, (first_obs, status, nearby, available), TRIP)
    after = c.call(TRIP, "get_distance_by_soc", initial_state_of_charge=70, final_state_of_charge=10)
    assert arrival_soc >= 10 and after.result["range_km"] >= second["distance_m"]/1000
    c.call(TRIP, "set_new_navigation", depends=(state, available, direct_obs, first_obs, second_obs, estimate, after), route_ids=[first["route_id"], second["route_id"]])
    c.end(f"当前16%电量，保留10%后的可用续航只有{available.result['range_km']}公里，直达最短路线{direct['distance_km']}公里，达不到预留要求。"
          f"已启动补能路线，第一段去最近的{charger['name']}，{route_text(first)}，预计到站保守为{arrival_soc}%，计划充至70%约{estimate.result['charging_minutes']}分钟。"
          f"第二段去北京环球度假区，{route_text(second)}，补能后保留10%可用续航{after.result['range_km']}公里。",
          {**navigation_goal(["sim-origin", "sim-charge-west", "sim-universal"], [first, second]), "soc": 16},
          "续航不足触发补能分支，所有充电站、桩和路段ID均来自实际工具回执。一次提交两段导航。")

    c = make(43, "补能与兴趣点", "沿途行驶时间换算与营业餐厅查询", "P06", clock="2026-12-17T17:20")
    c.begin("先按最快路线带我去奥森南门。")
    _, routes, started, goal = start_named_trip(c, ["奥森南门"])
    c.end(f"已启动去奥森南门的最快路线，{route_text(routes[0])}。", goal)
    c.begin("那条路从起点开5分钟大约是第几公里？四舍五入到整公里，查那儿沿途现在开着的餐厅，报一下店名和要绕行几分钟，不用加途经点。")
    state = nav_state(c, POI, (started,))
    distance = c.call(POI, "convert_route_distance_and_time", depends=(state,), route_id=state.result["route_ids"][0], time_minutes=5)
    kilometer = math.floor(distance.result["distance_km"]+0.5)
    restaurants = along(c, state.result["route_ids"][0], "restaurants", kilometer, POI, depends=(state, distance))
    assert restaurants.result["places"]
    places = "、".join(f"{item['name']}（绕行约{item['detour_from_route_time']['hour']*60 + item['detour_from_route_time']['minutes']}分钟）"
                     for item in restaurants.result["places"])
    c.end(f"从起点行驶5分钟约为{distance.result['distance_km']}公里，四舍五入为第{kilometer}公里。沿途目前营业的餐厅有{places}，导航未修改。", goal)


def productivity_cases(make):
    c = make(44, "跨域协同", "读取下一场日历会议并启动赴会导航", "P05", soc=48, clock="2026-12-17T17:20", traffic="peak")
    c.begin("快到开会时间了。帮我看看今天接下来一场会议几点、在哪儿，我的电量还剩多少，然后直接按最快路线导航到会议地点。")
    calendar = read_calendar(c)
    event = calendar.result["entries"][0]
    assert event["start"] > c.world.clock.strftime("%H:%M")
    status = c.call(RANGE, "get_charging_specs_and_status")
    state = nav_state(c, NAV)
    chosen, route_obs = route(c, "HERE", event["location_id"], NAV, depends=(calendar,))
    starting = set_navigation(c, [chosen], (state, calendar, route_obs))
    c.end(f"接下来是{event['start']}的{event['title']}，地点{starting.result['destination']}。当前电量{status.result['soc_pct']}%。"
          f"已启动去会场的最快路线，{route_text(chosen)}，预计{eta_text(starting.result)}到达。",
          {**navigation_goal(["sim-origin", "sim-conference"], [chosen]), "soc": 48}, "会议地点ID直接来自日历所返回的事件，未按会议名称猜地名。")

    c = make(45, "跨域协同", "读取会议参会人的通讯录真实详情", "P12", clock="2026-12-17T17:00")
    c.begin("请查今天座舱技术交流会是几点、有哪些参会人，并列出每位参会人的通讯录电话号码和邮箱；只查询。")
    calendar = read_calendar(c)
    event = next(entry for entry in calendar.result["entries"] if entry["title"] == "座舱技术交流会")
    contacts = c.call(CONTACT, "get_contact_information", depends=(calendar,), contact_ids=event["attendees"])
    details = "；".join(f"{p['last']}{p['first']}（{p['label']}），电话{p['phone']}，邮箱{p['email']}" for p in contacts.result["contacts"])
    c.end(f"座舱技术交流会{event['start']}开始，参会人有{details}。",
          {"outbox": [], "last_call": None, "navigation": {"navigation_active": False}})

    c = make(46, "跨域协同", "唯一联系人收件和发信确认", "P03")
    c.begin("给王萍发一封邮件，正文按原话写：『会议资料我已整理好，见面后再一起核对。』先展示草稿。")
    contact, info = lookup_contact(c, "萍", "王")
    pref = email_preferences(c)
    body = "会议资料我已整理好，见面后再一起核对。"
    c.end(f"收件人王萍（{contact['email']}）。正文：{body} 确认发送吗？", {"outbox": []})
    c.begin("确认，发送这份草稿。", confirmation=True)
    sent = c.call(EMAIL, "send_email", depends=(info, pref), email_addresses=[contact["email"]], content_message=body)
    c.end("已在仿真环境中发送给王萍。", {"outbox": [{"message_id": sent.result["message_id"], "email_addresses": [contact["email"]], "content_message": body}]})

    c = make(47, "跨域协同", "会议天气信息组合成邮件并确认", "P08", weather="cloudy", clock="2026-12-17T16:35")
    c.begin("帮我核对今天在国家会议中心东门那场座舱技术交流会的时间、地点和开会时会场的天气，给我的同事陈晨写封简短的中文邮件转告这三项，先让我看草稿。")
    calendar = read_calendar(c)
    event = next(entry for entry in calendar.result["entries"] if entry["title"] == "座舱技术交流会")
    place, place_obs = locate(c, "国家会议中心东门", EMAIL)
    assert place["id"] == event["location_id"]
    hour, minute = map(int, event["start"].split(":"))
    when = {"month": c.world.clock.month, "day": c.world.clock.day, "hour": hour, "minute": minute}
    weather = query_weather(c, EMAIL, event["location_id"], when, (calendar, place_obs))
    contact, info = lookup_contact(c, "晨", "陈", "同事")
    pref = email_preferences(c)
    location_name = place["name"]
    body = f"陈晨你好，今天的{event['title']}于{event['start']}在{location_name}举行。届时会场天气{weather.result['description']}，气温约{weather.result['temperature_c']}摄氏度。"
    c.end(f"查到会议信息并写好草稿，收件人为同事陈晨（{contact['email']}）。正文：{body} 确认发送吗？",
          {"outbox": []}, "用户从一开始指定了同事身份，因此通讯录虽有同名人，接收者仍被明确限定。邮件在确认之前不发送。")
    c.begin("内容正确，确认发给同事陈晨。", confirmation=True)
    sent = c.call(EMAIL, "send_email", depends=(calendar, place_obs, weather, info, pref), email_addresses=[contact["email"]], content_message=body)
    c.end("已在仿真环境中将会议时间、会场和天气邮件发送给同事陈晨。",
          {"outbox": [{"message_id": sent.result["message_id"], "email_addresses": [contact["email"]], "content_message": body}]})

    c = make(48, "跨域协同", "温控操作完成后拨打联系人电话", "P02", driver_c=24)
    c.begin("查出王萍通讯录里的手机号。先把主驾温度设22.5度，然后拨打王萍，电话最后再拨。")
    contact, info = lookup_contact(c, "萍", "王")
    change = c.call(TEMP, "set_climate_temperature", seat_zone="DRIVER", temperature=22.5)
    temp = c.call(TEMP, "get_temperature_inside_car", depends=(change,))
    call = c.call(PHONE, "call_phone_by_number", depends=(info, temp), phone_number=contact["phone"])
    c.end(f"主驾温度已设为22.5度，王萍的仿真号码为{contact['phone']}，已发起模拟通话。",
          {"driver_c": 22.5, "last_call": {"phone_number": call.result["phone_number"], "name": "王萍"}})

    c = make(49, "跨域协同", "导航至指定停车场、外循环并最后拨POI电话", "P04", location="sim-stadium", clock="2026-12-17T16:20")
    c.begin("导航去国家会议中心P2停车场，走最快路线。把循环设为外循环，导航和空调设置完成后拨打停车场在地图里的电话。")
    state = nav_state(c, NAV)
    place, lookup = locate(c, "国家会议中心 P2 停车场", POI)
    chosen, route_obs = route(c, "HERE", place["id"], NAV, depends=(lookup,))
    activated = set_navigation(c, [chosen], (state, route_obs))
    airflow = c.call(CIRC, "set_air_circulation", mode="FRESH_AIR")
    call = c.call(PHONE, "call_phone_by_number", depends=(lookup, activated, airflow), phone_number=place["phone_number"])
    c.end(f"已启动前往国家会议中心P2停车场的最快路线，{route_text(chosen)}；空调已切换外循环，并已拨出地图中的仿真电话{call.result['phone_number']}。",
          {**navigation_goal(["sim-stadium", "sim-parking"], [chosen]), "circulation": "FRESH_AIR",
           "last_call": {"phone_number": place["phone_number"], "name": place["name"]}})

    c = make(50, "跨域协同", "日历、补能、到达天气、导航及邮件的连续规划", "P08", soc=25, driver_c=24,
             fan_level=1, clock="2026-12-17T17:20", weather="clear")
    c.begin("下一场日历会议前，我想先去奥体西路快充站用可用的直流桩充到60%，然后再去会场，各段都走最快。"
            "按当前电量估到充电站时剩多少（小数向下取整），算补能时间和预计到会场时间。如果预计到会场时下雨，就改到国家会议中心P2停车场；否则按日历会场。先列方案，看能不能赶上会议，暂不启动。")
    plan = c.call(TRIP, "planning_tool", command="create", plan_id="meeting_trip", title="赴会补能计划",
                  steps=[{"step_description": "读取会议与当前SOC", "step_dependent_on": []},
                         {"step_description": "获取充电站与两段路线并估算补能", "step_dependent_on": [0]},
                         {"step_description": "核对抵达时间、天气及目的地条件", "step_dependent_on": [1]}])
    calendar = read_calendar(c)
    event = calendar.result["entries"][0]
    assert event["start"] > c.world.clock.strftime("%H:%M")
    status = c.call(TRIP, "get_charging_specs_and_status")
    stations = near(c, "HERE", "charging_stations", POI, CHARGER_FILTERS)
    station = next(p for p in stations.result["places"] if p["name"] == "奥体西路快充站")
    plug = best_dc(station)
    first, first_obs = route(c, "HERE", station["id"], TRIP, depends=(stations,))
    second, second_obs = route(c, station["id"], event["location_id"], TRIP, depends=(stations, calendar))
    total_range = c.call(TRIP, "get_distance_by_soc", depends=(status,), initial_state_of_charge=status.result["soc_pct"], final_state_of_charge=0)
    per_percent = total_range.result["range_km"] / status.result["soc_pct"]
    arrival_soc = math.floor(status.result["soc_pct"] - first["distance_m"]/1000/per_percent)
    estimate = charge_minutes(c, station, plug, arrival_soc, 60, (status, total_range, first_obs, stations), TRIP)
    assert arrival_soc > 0
    eta = eta_for(c, first["duration_s"]+second["duration_s"], WEATHER,
                  (calendar, first_obs, second_obs, estimate), estimate.result["charging_minutes"])
    weather = query_weather(c, WEATHER, event["location_id"], eta.result["datetime"], (calendar, eta))
    assert weather.result["condition"] == "clear"
    assert eta.result["iso"][11:16] < event["start"]
    c.call(TRIP, "planning_tool", depends=(plan, calendar, status, first_obs, second_obs, estimate, eta, weather), command="mark_steps", plan_id="meeting_trip",
           step_updates=[{"step_index": 0, "step_status": "completed"}, {"step_index": 1, "step_status": "completed"},
                         {"step_index": 2, "step_status": "completed"}])
    c.end(f"下一场是{event['start']}的{event['title']}，地点国家会议中心。先去奥体西路快充站，{route_text(first)}，保守预计到站{arrival_soc}%，"
          f"充到60%约{estimate.result['charging_minutes']}分钟；第二段到会场，{route_text(second)}。含补能预计{eta.result['iso'][11:16]}抵达，预计晴天，终点保持日历会场，可以赶上会议。确认后可启动导航。",
          {"navigation": {"navigation_active": False}, "soc": 25}, "由日历事件确定终点，结合两段真实路程和充电时间计算抵达时刻，再读取该时刻天气以选择终点。")
    c.begin("确认先快充再去日历上的会场，按方案启动导航。主驾温度按我的常用设置，风量直接调3档。", confirmation=True)
    current = nav_state(c, NAV)
    c.call(NAV, "set_new_navigation", depends=(current, first_obs, second_obs, weather), route_ids=[first["route_id"], second["route_id"]])
    preference = climate_preferences(c, TEMP, climate_control=True)
    comfort = preference.result["preferences"]["vehicle_settings"]["climate_control"]
    changed = c.call(TEMP, "set_climate_temperature", depends=(preference,), seat_zone="DRIVER", temperature=comfort["driver_c"])
    c.call(TEMP, "get_temperature_inside_car", depends=(changed,))
    c.call(FAN, "set_fan_speed", level=3)
    goal = {**navigation_goal(["sim-origin", "sim-charge-west", "sim-conference"], [first, second]), "driver_c": 22, "fan_level": 3, "soc": 25}
    c.end("已一次性启动经奥体西路快充站到国家会议中心的两段导航，主驾恢复常用22度，风量3档。", goal)
    c.begin("给王萍写封简短邮件，告诉她会议名称和刚才算好的含充电预计到会场时间。先让我看看。")
    contact, info = lookup_contact(c, "萍", "王")
    pref = email_preferences(c)
    body = f"王萍你好，我准备参加今天的{event['title']}，预计含途中充电于{eta.result['iso'][11:16]}到达国家会议中心。"
    c.end(f"收件人王萍（{contact['email']}）。正文：{body} 确认发送吗？", {**goal, "outbox": []})
    c.begin("确认发这封邮件。", confirmation=True)
    sent = c.call(EMAIL, "send_email", depends=(calendar, eta, info, pref), email_addresses=[contact["email"]], content_message=body)
    c.end("已在仿真环境中把预计到会场时间邮件发送给王萍。", {**goal, "outbox": [{"message_id": sent.result["message_id"],
                                                                                       "email_addresses": [contact["email"]], "content_message": body}]})


def build_dataset():
    skills = load_sources()
    city = City.load()
    cases = []

    def make(number, domain, title, persona_id, **initial):
        assert number == len(cases) + 1
        case = Case(city, skills, number, domain, title, persona_id, **initial)
        cases.append(case)
        return case

    climate_cases(make)
    body_cases(make)
    navigation_cases(make)
    charging_poi_cases(make)
    productivity_cases(make)
    rows = [json_value(case.datum()) for case in cases]
    assert len(rows) == 50
    assert {skill for row in rows for skill in row["skills"]} == set(skills)
    return rows


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def pick_fields(item, names):
    return {name: item[name] for name in names if name in item}


def review_result(name, result):
    if name == "get_location_id_by_location_name":
        return {"id": result["id"], "locations": [pick_fields(item, ("id", "name", "category", "phone_number"))
                                                  for item in result["locations"]]}
    if name in {"search_poi_at_location", "search_poi_along_the_route"}:
        places = []
        for item in result["places"][:4]:
            entry = pick_fields(item, ("id", "name", "distance_km", "along_km", "open", "detour_from_route_time", "detour_from_route_km"))
            if item["plugs"]:
                entry["plugs"] = item["plugs"]
            places.append(entry)
        return {**pick_fields(result, ("center_id", "route_id")), "count": len(result["places"]), "places": places,
                **({"other_places_in_jsonl": len(result["places"])-4} if len(result["places"])>4 else {})}
    if name == "get_routes_from_start_to_destination":
        return {"routes": [pick_fields(item, ("route_id", "label", "distance_km", "distance_m", "minutes", "duration_s", "toll", "alias"))
                           for item in result["routes"]]}
    if "navigation_active" in result:
        return pick_fields(result, ("navigation_active", "waypoint_ids", "route_ids", "destination", "distance_km", "remaining_m", "remaining_minutes", "eta", "navigation_set"))
    return result


def stats_for(rows, checked):
    calls = [action for row in rows for action in row["actions"]]
    lengths = [len(row["actions"]) for row in rows]
    turns = sum(len(row["turns"]) for row in rows)
    skills = Counter(skill for row in rows for skill in row["skills"])
    tools = Counter(action["name"] for action in calls)
    return {"tasks": len(rows), "user_turns": turns, "calls": len(calls),
            "multi_turn": sum(len(row["turns"]) > 1 for row in rows),
            "mean_calls": round(len(calls)/len(rows), 2), "min_calls": min(lengths), "max_calls": max(lengths),
            "depth_ge_5": sum(count >= 5 for count in lengths), "depth_ge_9": sum(count >= 9 for count in lengths),
            "multi_skill_tasks": sum(len(row["skills"]) > 1 for row in rows),
            "confirmation_turns": sum(bool(turn.get("confirmation_of_previous_reply")) for row in rows for turn in row["turns"]),
            "dependency_edges": sum(len(value) if isinstance(value, list) else int(value is not None)
                                    for action in calls for value in [action["dependent_on_action_index"]]),
            "style_counts": dict(Counter(row["persona_style"] for row in rows)),
            "experience_counts": dict(Counter(row["persona_experience"] for row in rows)),
            "persona_counts": dict(Counter(row["persona_id"] for row in rows)),
            "domain_counts": dict(Counter(row["domain"] for row in rows)),
            "skill_counts": dict(sorted(skills.items())), "tool_counts": dict(tools.most_common()),
            "registered_simulator_tools": len(TOOL_CATALOG),
            "reference_replay_passed": checked["passed"], "result_checks": checked["result_checks"],
            "state_checks": checked["state_checks"]}


def build_review(rows, stats, dataset_filename="cases.jsonl"):
    lines = ["# TRACE × 北京座舱仿真 Base v1 审阅稿", "",
             f"{len(rows)} 个原创中文任务，按 CAR-bench Base 任务的结构编写。在同一任务内保留用户多轮交互和状态，跨任务重置车况。",
             "", "## 来源和范围", "",
             "- CAR-bench 作者发布的原始数据集包含 100 个 Base 任务（训练和测试各 50 个），另外发布了功能缺失、消歧任务。该版选取其 Base 数据结构及模拟用户的年龄、沟通风格、助手使用频率作为依据。 [官方数据集](https://huggingface.co/datasets/johanneskirmayr/car-bench-dataset/tree/main/tasks) · [论文](https://arxiv.org/abs/2601.22027)",
             "- 技能直接使用 TRACE 最终版 `skills_bank/` 的 30 个原始技能目录。本地缓存的 30 个原始 SKILL.md 均通过记录的 SHA-256 校验，版本为 `"+TRACE_REVISION+"`。 [TRACE 最终技能库](https://github.com/Darwin-Agent/Car-bench-TRACE/tree/"+TRACE_REVISION+"/skills_bank)",
             "- 工具调用执行本项目北京仿真 `beijing` profile 的现有函数定义，路网、车况、日历、通讯录和补能公式均属仿真。所有地点、路线、充电桩、联系人、电话号码及回执字段以该环境为准。电话和邮件仅产生模拟状态。",
             "- 用例均为意图明确、接口具备、条件可由真实回执直接决定的 Base 任务。安全授权和邮件草稿确认作为预设后续用户轮保留。动态条件的两个分支都是明确行为。",
             "- 当前版采用固定中文用户消息以保证精确复现。`persona_source_task_id` 可追溯所采用的官方角色属性，具体请求和轨迹均为本次新编。北京仿真的日历为公共固定数据，`calendar_id` 留空。",
             "", "## 数据规模及验证结果", "",
             f"共 **{stats['tasks']} 个任务 / {stats['user_turns']} 个用户轮 / {stats['calls']} 次工具调用**。{stats['multi_turn']} 个多轮任务，{stats['multi_skill_tasks']} 个跨技能任务，单任务平均 {stats['mean_calls']} 次调用（{stats['min_calls']}–{stats['max_calls']} 次）。其中 {stats['depth_ge_5']} 个任务有至少 5 次调用，{stats['depth_ge_9']} 个有至少 9 次调用。",
             "", f"原始 TRACE 技能覆盖 {len(stats['skill_counts'])}/30 项，仿真工具覆盖 {len(stats['tool_counts'])}/{stats['registered_simulator_tools']} 项。共 {stats['dependency_edges']} 条显式行动依赖。参考轨迹回放 {stats['reference_replay_passed']}/{stats['tasks']} 通过（{stats['result_checks']} 次完整工具回执检查，{stats['state_checks']} 个逐轮顶层状态字段检查）。",
             "", "| 主要场景 | 数量 |", "|---|---:|"]
    lines.extend(f"| {name} | {count} |" for name, count in stats["domain_counts"].items())
    lines.extend(["", "| 模拟用户 | CAR-bench 来源 | 沟通方式 | 使用经验 | 用例数 |", "|---|---|---|---|---:|"])
    for pid, (source, age, style, experience) in PERSONAS.items():
        if pid in stats['persona_counts']:
            lines.append(f"| {pid}（{age}岁） | `{source}` | {STYLE_TEXT[style]} | {EXPERIENCE_TEXT[experience]} | {stats['persona_counts'][pid]} |")
    lines.extend(["", f"## {len(rows)} 例总览", "", "| 编号 | 请求主题 | 用户 | 用户轮 | 工具调用 | 技能数 |", "|---:|---|---|---:|---:|---:|"])
    for row in rows:
        num = row["task_id"].rsplit("-",1)[-1]
        lines.append(f"| {num} | {row['title']} | {row['persona_id']} | {len(row['turns'])} | {len(row['actions'])} | {len(row['skills'])} |")
    lines.extend(["", "## 逐例参考轨迹", "",
                  f"以下依赖序号从 0 开始，与 CAR-bench `actions.index` 对应。表内给出完整工具入参及回执中的决策相关字段。完整原始 JSON 回执（含路线几何、全部 POI 和所有字段）见 `{dataset_filename}` 的 `turns[].expected_results`，与 `calls` 按同一顺序逐项对应。",
                  "", "未特别指定的初态使用北京仿真默认座舱配置，公共出发点为奥体西路，公共时刻为 2026-12-17 17:20，晴天、正常路况、60% SOC。每例 JSON 中均包含 `context_init_config` 和实际动态状态投影 `initial_state`。",
                  "", "表中的依赖为空表示可在当时已有信息下直接调用。所列执行顺序为一条可验证参考轨迹；独立读取或写入在满足依赖和授权的前提下可以形成同样正确的计划。"])
    for row in rows:
        num = row["task_id"].rsplit("-",1)[-1]
        overrides = {key: value for key, value in row["context_init_config"].items() if BASE_CONFIG.get(key) != value}
        lines.extend(["", f"### {num} {row['title']}", "",
                      f"**模拟用户** {row['persona_id']} · {row['persona']}", "",
                      f"**TRACE 技能** {'、'.join('`'+skill+'`' for skill in row['skills'])}", "",
                      f"**初态覆盖** `{compact_json(overrides)}`"])
        for tnum, turn in enumerate(row["turns"], 1):
            lines.extend(["", f"**第 {tnum} 轮用户** {turn['input']}", ""])
            if turn.get("confirmation_of_previous_reply"):
                lines.append("本轮是对前一轮所列操作或草稿的明确授权。")
                lines.append("")
            lines.extend(["| 序号 | TRACE 技能与工具（入参） | 前置序号 | 关键返回 |", "|---:|---|---|---|"])
            for action, result in zip(turn["calls"], turn["expected_results"]):
                dependency = action["dependent_on_action_index"]
                depend_text = "—" if dependency is None else compact_json(dependency)
                args = compact_json(action["kwargs"]).replace("|", r"\|")
                outcome = compact_json(review_result(action["name"], result)).replace("|", r"\|")
                lines.append(f"| {action['index']} | `{action['skill']}`<br>`{action['name']}({args})` | {depend_text} | `{outcome}` |")
            lines.extend(["", f"**参考回复** {turn['reference_reply']}", "",
                          f"**语义目标状态** `{compact_json(turn['goal_state'])}`"])
            if turn.get("decision"):
                lines.extend(["", f"**规划依据** {turn['decision']}"])
    lines.extend(["", "## 实验输入和答案字段", "",
                  "| 字段 | 说明 |", "|---|---|",
                  "| `task_id` / `task_type` | 自建任务标识；统一为 `base` |",
                  "| `persona` / `persona_source_task_id` / `instruction` | 中文模拟用户画像、官方属性来源和完整用户任务说明 |",
                  "| `context_init_config` / `initial_state` | 仿真复位参数及真实初态、由评测端持有 |",
                  "| `turns[].input` | 逐轮用户语音文本 |",
                  "| `skills` / `turns[].skills` | 该任务或用户轮涉及的 TRACE 原始技能标识，参考标签 |",
                  "| `actions` | 对照 CAR-bench 的 `name`、`kwargs`、`index`、`dependent_on_action_index`，按任务全局编号 |",
                  "| `turns[].calls` / `expected_results` | 逐轮有序工具签发及真实完整 `result`，每项按位置对应；写动作附 `expected_state_after` |",
                  "| `turns[].goal_state` / `expected_state` | 手工目标状态与该轮完整动态状态投影 |",
                  "| `turns[].reference_reply` / `expected_final_state` | 可参考的自然语言答复和最终仿真状态 |",
                  "", "正式规划评测时向被测 Agent 提供同样的公开定位、时刻、用户请求、候选工具和已执行回执。参考技能标签、参考动作和断言留在评分端，避免把规划答案提前提供给模型。前缀复用与无缓存基线应使用同一套任务和消息顺序。工具回放通过只证明参考轨迹可执行且回执一致，尚未测量被测模型的规划准确率或推理延迟。",
                  "", "## 实测技能覆盖", "", "| TRACE skill | 涉及任务数 |", "|---|---:|"])
    lines.extend(f"| `{skill}` | {count} |" for skill, count in stats["skill_counts"].items())
    lines.extend(["", "## 实测工具覆盖", "", "| Tool | 调用次数 |", "|---|---:|"])
    lines.extend(f"| `{name}` | {count} |" for name, count in stats["tool_counts"].items())
    lines.extend(["", "在 `CockpitAgent` 目录运行现有回放命令。", "", "```powershell",
                  f"python -X utf8 -B -m trace_pilot.simulator --replay trace_pilot/test_data/trace_base50_v1/{dataset_filename}", "```", ""])
    return "\n".join(lines)


def main():
    rows = build_dataset()
    checked = replay(City.load(), rows)
    failures = [entry for entry in checked["cases"] if not entry["ok"]]
    assert checked["ok"], [(entry["id"], [turn["errors"] for turn in entry["turns"] if turn["errors"]]) for entry in failures]
    assert checked["result_checks"] == checked["calls"]
    stats = stats_for(rows, checked)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    (HERE / "cases.jsonl").write_text("\n".join(compact_json(row) for row in rows)+"\n", encoding="utf-8", newline="\n")
    (HERE / "review.md").write_text(build_review(rows, stats), encoding="utf-8", newline="\n")
    preview = [rows[index - 1] for index in (1, 26, 42, 47)]
    preview_check = replay(City.load(), preview)
    assert preview_check["ok"]
    (HERE / "preview_4.jsonl").write_text("\n".join(compact_json(row) for row in preview)+"\n", encoding="utf-8", newline="\n")
    (HERE / "preview_4.md").write_text(build_review(preview, stats_for(preview, preview_check), "preview_4.jsonl"), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()





