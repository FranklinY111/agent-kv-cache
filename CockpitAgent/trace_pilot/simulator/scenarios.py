"""Chinese cockpit requests executed as deterministic, receipt-dependent workloads."""

from dataclasses import dataclass
import json
from typing import Callable

from .catalog import TOOL_CATALOG, TOOL_LABELS, ToolError
from .world import Simulation


@dataclass(frozen=True)
class Stage:
    title: str
    domain: str
    user: str
    execute: Callable[["ScenarioRun"], str]


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    subtitle: str
    destination: str
    via: str | None
    config: dict
    stages: tuple[Stage, ...]

    def metadata(self):
        return {"id": self.id, "title": self.title, "subtitle": self.subtitle,
                "stages": [{"title": stage.title, "domain": stage.domain, "user": stage.user} for stage in self.stages]}


def meeting_context(run):
    agenda = run.call("get_entries_from_calendar", month=12, day=17)["entries"][0]
    status = run.call("get_charging_specs_and_status")
    run.data.update(destination=agenda["location_id"], soc=status["soc_pct"], start=run.world.state["location"])
    return f"{agenda['start']} · {agenda['title']}，当前电量 {status['soc_pct']}%。"


def meeting_charger(run):
    direct = run.route("HERE", run.data["destination"])
    chargers = run.call("search_poi_along_the_route", route_id=direct["route_id"], category_poi="charging_stations",
                        filters=["any::currently_open", "charging_stations::has_dc_plug", "charging_stations::has_available_plug"])["places"]
    if not chargers:
        raise ToolError("no_charger", "这条路线附近暂未找到可用的直流快充。")
    charger = chargers[0]
    plug = next(plug for plug in charger["plugs"] if plug["type"] == "DC" and plug["available"])
    estimate = run.call("calculate_charging_time_by_soc", charging_station_id=charger["location_id"],
                        charging_station_plug_id=plug["plug_id"], start_state_of_charge=int(run.data["soc"]), target_state_of_charge=65)
    run.data.update(direct=direct, charger=charger["location_id"], charging_minutes=estimate["charging_minutes"])
    return f"{charger['name']} · {plug['power_kw']} kW，充至 65% 预计 {estimate['charging_minutes']} 分钟。"


def meeting_depart(run):
    run.call("set_climate_temperature", seat_zone="DRIVER", temperature=23)
    run.call("set_new_navigation", route_ids=[run.data["direct"]["route_id"]])
    return "主驾已调至 23°C，导航已启动。"


def meeting_edit(run):
    start, charger, destination = (run.data[key] for key in ("start", "charger", "destination"))
    to_charger, to_destination = run.route(start, charger), run.route(charger, destination)
    page = run.call("navigation_add_one_waypoint", waypoint_id_to_add=charger, waypoint_id_before_new_waypoint=start,
                    waypoint_id_after_new_waypoint=destination, route_id_leading_to_new_waypoint=to_charger["route_id"],
                    route_id_leading_away_from_new_waypoint=to_destination["route_id"])
    return f"已加入 {run.city.names[charger]}，两段路线共 {page['distance_km']:.2f} km。"


def meeting_arrival(run):
    nav = run.call("get_current_navigation_state", detailed_information=True)
    start = run.world.clock
    arrival = run.call("calculate_datetime", original_datetime={key: getattr(start, key) for key in ("year", "month", "day", "hour", "minute")},
                       times_to_add=[{"hours": 0, "minutes": nav["remaining_minutes"]},
                                     {"hours": 0, "minutes": run.data["charging_minutes"]}])["datetime"]
    weather = run.call("get_weather", location_or_poi_id=run.data["destination"], month=arrival["month"], day=arrival["day"],
                       time_hour_24hformat=arrival["hour"], time_minutes=arrival["minute"])
    return f"含补能预计 {arrival['hour']:02d}:{arrival['minute']:02d} 到达，会场天气{weather['description']}。"


def rain_check(run):
    world = run.world
    weather = run.call("get_weather", location_or_poi_id="HERE", month=world.clock.month, day=world.clock.day,
                       time_hour_24hformat=world.clock.hour)
    run.call("get_exterior_lights_status")
    return f"当前{weather['description']}，已检查车外灯光。"


def rain_prepare(run):
    run.call("open_close_window", window="ALL", percentage=0)
    run.call("set_window_defrost", defrost_window="FRONT", on=True)
    run.call("set_fan_airflow_direction", direction="WINDSHIELD")
    run.call("set_fan_speed", level=3)
    run.call("set_fog_lights", on=True)
    return "车窗已关闭，前窗除霜和雾灯已打开。"


def rain_route(run):
    destination = run.call("get_location_id_by_location_name", location="奥森南门")["locations"][0]
    route = run.route("HERE", destination["location_id"])
    run.call("set_new_navigation", route_ids=[route["route_id"]])
    run.call("sim_advance_navigation", meters=min(600, route["distance_m"]))
    return f"正在前往{destination['name']}，已推进首段模拟行程。"


def reroute_start(run):
    start = run.world.state["location"]
    stadium = run.call("get_location_id_by_location_name", location="鸟巢")["locations"][0]["location_id"]
    direct = run.route(start, stadium)
    run.call("set_new_navigation", route_ids=[direct["route_id"]])
    run.data.update(start=start, destination=stadium, direct=direct)
    return f"已选择 {direct['minutes']} 分钟的最快路线。"


def reroute_coffee(run):
    coffee = run.call("search_poi_at_location", location_id=run.data["destination"], category_poi="coffee",
                      filters=["any::currently_open"])["places"][0]
    key = coffee["location_id"]
    first, second = run.route(run.data["start"], key), run.route(key, run.data["destination"])
    run.call("navigation_add_one_waypoint", waypoint_id_to_add=key, waypoint_id_before_new_waypoint=run.data["start"],
             waypoint_id_after_new_waypoint=run.data["destination"], route_id_leading_to_new_waypoint=first["route_id"],
             route_id_leading_away_from_new_waypoint=second["route_id"])
    run.data["coffee"] = key
    return f"已添加 {coffee['name']} 为途经点。"


def reroute_parking(run):
    run.call("navigation_delete_waypoint", waypoint_id_to_delete=run.data["coffee"], route_id_without_waypoint=run.data["direct"]["route_id"])
    parking = run.call("get_location_id_by_location_name", location="鸟巢停车场")["locations"][0]
    candidate = run.route(run.data["start"], parking["location_id"])
    run.call("navigation_replace_final_destination", new_destination_id=parking["location_id"],
             route_id_leading_to_new_destination=candidate["route_id"])
    return f"已取消咖啡，改去{parking['name']}。"


def contact_resolve(run):
    results = run.call("get_contact_id_by_contact_name", contact_last_name="陈", contact_first_name="晨")["contacts"]
    run.data["contacts"] = results
    return "查到两位陈晨：同事和家人。请确认联系哪一位。"


def contact_confirm(run):
    person = next(entry for entry in run.data["contacts"] if entry["label"] == "同事")
    details = run.call("get_contact_information", contact_ids=[person["contact_id"]])["contacts"][0]
    run.call("send_email", email_addresses=[details["email"]], content_message="我正在出发，预计按时到达。")
    return "已向同事陈晨写入模拟邮件回执。"


def contact_arrive(run):
    entry = run.call("get_entries_from_calendar", month=12, day=18)["entries"][0]
    route = run.route("HERE", entry["location_id"])
    run.call("set_new_navigation", route_ids=[route["route_id"]])
    return f"已启动前往{route['destination']}的模拟导航，预计 {route['minutes']} 分钟。"


def music_search(run):
    tracks = run.call("search_media", query="归途")["matches"]
    run.data["versions"] = tracks
    artists = "、".join(track["artist"] for track in tracks)
    return f"《归途》有{artists}的版本，当前播放未改变。"


def music_choose(run):
    track = next(track for track in run.data["versions"] if track["artist"] == "林墨")
    run.call("control_media", action="play", media_id=track["media_id"])
    run.call("set_media_volume", volume=25, muted=False)
    run.call("set_media_favorite", favorite=True)
    return f"正在播放{track['artist']}的《{track['title']}》，已收藏，音量 25%。"


def music_queue(run):
    track = run.call("search_media", query="松间雨", genre="纯音乐")["matches"][0]
    run.call("update_media_queue", action="play_next", media_id=track["media_id"])
    queue = run.call("get_media_queue")
    upcoming = queue["tracks"][(queue["current_index"] + 1) % len(queue["tracks"])]
    return f"下一首是{upcoming['artist']}的《{upcoming['title']}》。"


def music_depart(run):
    run.call("control_media", action="next")
    destination = run.call("get_location_id_by_location_name", location="奥森南门")["id"]
    route = run.route("HERE", destination)
    run.call("set_new_navigation", route_ids=[route["route_id"]])
    run.call("sim_advance_navigation", meters=500)
    status = run.call("get_media_status")
    return f"已出发去奥森南门，《{status['track']['title']}》播放到第 {status['position_s']} 秒。"


SCENARIOS = {scenario.id: scenario for scenario in (
    Scenario("meeting", "低电量赴会", "日历、补能与多段导航", "sim-conference", "sim-charge-west", {"soc": 28}, (
        Stage("读取行程和电量", "context", "18 点要去开会，查一下会场和现在的电量。", meeting_context),
        Stage("搜索沿途快充", "charging", "找个顺路、现在能用的直流快充，估一下充到 65% 的时间。", meeting_charger),
        Stage("调节温度并出发", "vehicle", "主驾设成 23 度，先启动去会场的导航。", meeting_depart),
        Stage("插入补能途经点", "navigation", "把刚找到的快充站加成中途一站。", meeting_edit),
        Stage("核对天气与到达时间", "weather", "把补能算进去，看看几点能到、会场什么天气。", meeting_arrival),
    )),
    Scenario("rain", "雨天舒适出行", "天气、雾灯与座舱配置", "sim-forest", None, {"soc": 62, "weather": "rain"}, (
        Stage("读取天气与灯光", "weather", "外面下雨了吗？帮我看看灯光状态。", rain_check),
        Stage("关闭车窗并开启除霜", "vehicle", "关车窗，前挡除霜，风量调到三档并打开雾灯。", rain_prepare),
        Stage("启动导航与模拟行驶", "navigation", "导航去奥森南门，先开一小段。", rain_route),
    )),
    Scenario("reroute", "临时修改行程", "途经点撤销与目的地替换", "sim-stadium", "sim-coffee", {"soc": 51, "traffic": "normal"}, (
        Stage("前往鸟巢", "navigation", "导航去鸟巢，走最快路线。", reroute_start),
        Stage("增加咖啡途经点", "navigation", "顺便加一家现在开着的咖啡馆。", reroute_coffee),
        Stage("取消途经点，更换终点", "navigation", "咖啡不用了，改到鸟巢东门停车场。", reroute_parking),
    )),
    Scenario("contact", "同名联系人消歧", "通讯、日历与目的地联动", "sim-restaurant", None, {"soc": 76, "weather": "cloudy"}, (
        Stage("检索同名联系人", "context", "给陈晨发个邮件，说我会按时到。", contact_resolve),
        Stage("确认收件人后写入回执", "context", "是同事陈晨，你发吧。", contact_confirm),
        Stage("通过日历启动导航", "navigation", "导航去明天日历上的午餐地点。", contact_arrive),
    )),
    Scenario("media", "路上听歌", "选版本、收藏、排歌与行驶联动", "sim-forest", None, {"soc": 68}, (
        Stage("查找同名歌曲", "media", "《归途》都有谁唱的？先别切歌。", music_search),
        Stage("确认版本并收藏", "media", "放林墨那版，打开声音，音量设成 25%，再收藏一下。", music_choose),
        Stage("安排下一首", "media", "把纯音乐《松间雨》排到下一首，确认一下顺序。", music_queue),
        Stage("切歌并出发", "navigation", "切到下一首，导航去奥森南门。开 500 米后告诉我播到哪了。", music_depart),
    )),
)}


def summarize(result):
    """Keep identifiers and observations that affect later decisions."""
    excluded = {"geometry", "point", "position", "hours", "simulated", "label", "routes", "places", "entries",
                "contacts", "waypoints", "pois_found", "pois_found_along_route", "charging_plugs", "waypoints_id",
                "routes_to_final_destination_id"}
    if isinstance(result, dict):
        if "current_index" in result and result.get("tracks"):
            # A head-only list would lose both songs when the player is mid-queue.
            tracks, index = result["tracks"], result["current_index"]
            return {"current": tracks[index], "next": tracks[(index + 1) % len(tracks)], "count": len(tracks)}
        clean = {key: summarize(value) for key, value in result.items() if key not in excluded}
        for key in ("routes", "places", "entries", "contacts"):
            if key in result:
                clean[key] = [summarize(item) for item in result[key][:2]]
        return clean
    if isinstance(result, (list, tuple)):
        return [summarize(item) for item in result[:3]]
    return result


def observation(value):
    condensed = json.dumps(summarize(value), ensure_ascii=False, separators=(",", ":"))
    return condensed if len(condensed) <= 240 else condensed[:240] + "…"


class ScenarioRun:
    def __init__(self, city, scenario, world=None):
        self.city, self.scenario = city, scenario
        self.world = world if world is not None else Simulation(city=city, **scenario.config)
        self.steps, self.requests, self.messages = [], [], []
        self.data = {}
        self.failed = False
        self.previous_receipt = None
        self.buffer = []

    @property
    def complete(self):
        return len(self.steps) == len(self.scenario.stages) and not self.failed

    def step(self):
        if self.complete or self.failed:
            return False
        index = len(self.steps)
        stage = self.scenario.stages[index]
        self.buffer = []
        try:
            summary = stage.execute(self)
        except ToolError as error:
            self.failed, summary = True, str(error)
        self.steps.append({"index": index, "title": stage.title, "user": stage.user, "summary": summary,
                           "calls": self.buffer, "ok": not self.failed})
        return not self.failed

    def run_all(self):
        while self.step():
            pass
        return self

    def call(self, tool, **args):
        stage = self.scenario.stages[len(self.steps)]
        a, b = TOOL_CATALOG[tool]["category"], TOOL_CATALOG[tool]["kind"]
        alternatives = [name for name, item in TOOL_CATALOG.items()
                        if item["category"] == a and item["kind"] == b and name != tool]
        index = len(self.requests)
        options = alternatives[:3]
        options.insert(index % (len(options) + 1), tool)
        choices = dict(zip("ABCD", options))
        expected = next(key for key, name in choices.items() if name == tool)
        menu = " / ".join(f"{key} {TOOL_LABELS[name]}" for key, name in choices.items())
        prefix = f"任务：{self.scenario.title}。地点：{self.city.names[self.world.state['location']]}。"
        content = f"{prefix}\n用户：{stage.user}\n目标：{stage.title}。上个回执：{observation(self.previous_receipt)}\n候选：{menu}。请选择下一项。"
        self.messages.append({"role": "user", "content": content, "turn": index})
        self.requests.append({"index": index, "stage": len(self.steps), "messages": self.messages.copy(),
                              "choices": choices, "expected": expected, "tool": tool})
        self.messages.append({"role": "assistant", "content": expected, "turn": index})
        receipt = self.world.call(tool, args)
        self.buffer.append({**receipt, "label": TOOL_LABELS[tool], "arguments": args})
        self.previous_receipt = receipt.get("result") if receipt["ok"] else receipt.get("error")
        if not receipt["ok"]:
            raise ToolError(receipt["error"], receipt["message"])
        return receipt["result"]

    def route(self, start, destination):
        results = self.call("get_routes_from_start_to_destination", start_id=start, destination_id=destination)["routes"]
        if not results:
            raise ToolError("no_route", "模拟路网当前没有可用路线。")
        return results[0]

    def preview(self):
        points = [self.world.state["location"], self.scenario.via, self.scenario.destination]
        path = [key for key in points if key]
        traffic = self.world.state["traffic"]
        routes = []
        for start, end in zip(path, path[1:]):
            candidates = self.city.routes(start, end, traffic)
            if candidates:
                routes.append(candidates[0])
        return {"routes": routes, "waypoint_ids": path, "destination": self.city.names[path[-1]],
                "distance_km": round(sum(route["distance_m"] for route in routes) / 1000, 2),
                "duration_s": sum(route["duration_s"] for route in routes)}
