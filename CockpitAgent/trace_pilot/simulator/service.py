"""Thread-safe simulation state, isolated per browser session."""

from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from uuid import uuid4

from .catalog import BENCHMARK_TOOLS, REGISTERED_TOOLS, TOOL_LABELS, ToolError, public_catalog
from .city import City, TRAFFIC_PROFILES
from .examples import examples
from .media_library import PLAYLISTS, TRACKS
from .native import available
from .prefix import POLICIES, compare
from .profiles import create_world, invoke
from .replay import replay
from .scenarios import SCENARIOS, ScenarioRun


class Session:
    def __init__(self, city, scenario, profile, initial, calendar_id):
        self.id = uuid4().hex
        self.profile = profile
        if profile == "beijing":
            initial = {**scenario.config, **initial}
        self.world = create_world(city, profile, initial, calendar_id)
        self.run = ScenarioRun(city, scenario, self.world) if profile == "beijing" else None
        self.preview = self.run.preview() if self.run else None
        self.manual = []
        self.sequence = 0
        self.lock = Lock()

    def view(self):
        result = {"id": self.id, "profile": self.profile, "state": self.world.snapshot(),
                  "manual": self.manual, "sequence": self.sequence}
        if self.run:
            result.update(scenario=self.run.scenario.metadata(), preview=self.preview, steps=self.run.steps,
                          complete=self.run.complete, failed=self.run.failed)
        return deepcopy(result)

    def record(self, receipt):
        self.sequence += 1
        receipt["sequence"] = self.sequence


class Lab:
    def __init__(self, model_port=None):
        self.city = City.load()
        self.map = self.city.map_view()
        self.model_port = model_port
        self.sessions = OrderedDict()
        self.session_lock = Lock()
        self.model_lock = Lock()
        self.replay_lock = Lock()

    def bootstrap(self):
        return {"scenarios": [scenario.metadata() for scenario in SCENARIOS.values()], "model_available": bool(self.model_port),
                "benchmark_tool_count": len(BENCHMARK_TOOLS), "registered_tool_count": len(REGISTERED_TOOLS),
                "media_library": {"tracks": [dict(track) for track in TRACKS.values()],
                                  "playlists": [{"playlist_id": key, "name": value[0]} for key, value in PLAYLISTS.items()]},
                "native_available": available(), "catalog": public_catalog(examples()), "policies": POLICIES}

    def create(self, key, profile="beijing", initial=None, calendar_id=None):
        if not isinstance(key, str) or key not in SCENARIOS:
            raise ToolError("unknown_scenario", "请选择座舱场景。")
        if initial is not None and not isinstance(initial, dict):
            raise ToolError("invalid_initial", "请提供初始状态对象。")
        session = Session(self.city, SCENARIOS[key], profile, initial or {}, calendar_id)
        with self.session_lock:
            self.sessions[session.id] = session
            if len(self.sessions) > 64:
                self.sessions.popitem(last=False)
        return session.view()

    def session(self, session_id):
        if not isinstance(session_id, str):
            raise ToolError("unknown_session", "请先选定场景。")
        with self.session_lock:
            entry = self.sessions.get(session_id)
            if entry is None:
                raise ToolError("unknown_session", "模拟会话已结束，请重新载入场景。")
            self.sessions.move_to_end(session_id)
            return entry

    def handle(self, endpoint, body):
        if endpoint == "/api/session":
            return self.create(body.get("scenario", "meeting"), body.get("profile", "beijing"),
                               body.get("initial", body.get("context_init_config")), body.get("calendar_id"))
        if endpoint == "/api/replay":
            if not self.replay_lock.acquire(blocking=False):
                raise ToolError("replay_busy", "已有测试集在运行，请稍后重试。")
            try:
                return replay(self.city, body)
            finally:
                self.replay_lock.release()
        if endpoint == "/api/compare":
            scenario, policy = body.get("scenario", "meeting"), body.get("policy", "both")
            if not isinstance(scenario, str) or not isinstance(policy, str):
                raise ToolError("invalid_arguments", "场景和策略参数须为文本。")
            mode = body.get("mode", "offline")
            if mode == "offline":
                return compare(self.city, scenario, policy)
            if mode != "live" or not self.model_port:
                raise ToolError("model_unavailable", "请通过带本机模型的启动入口使用实测。")
            with self.model_lock:
                return compare(self.city, scenario, policy, model_port=self.model_port)
        if endpoint not in {"/api/step", "/api/run", "/api/tool", "/api/traffic", "/api/state", "/api/origin"}:
            raise ToolError("not_found", "该接口不存在。")
        session = self.session(body.get("session"))
        with session.lock:
            if endpoint not in ("/api/state", "/api/tool") and not session.run:
                raise ToolError("invalid_profile", "预设场景和路况仅用于北京仿真。")
            if endpoint == "/api/origin":
                key = body.get("location_id")
                if not isinstance(key, str) or key not in self.city.places:
                    raise ToolError("unknown_location", "请先选择地图内的地点。")
                nav = session.world.navigation
                if nav.active or session.run.steps:
                    raise ToolError("origin_locked", "执行场景或开始导航后，请重置场景再选择起点。")
                session.world.state.update(location=key, current_location=key)
                nav.cancel()
                session.preview = session.run.preview()
            if endpoint in ("/api/step", "/api/run"):
                start = len(session.run.steps)
                if endpoint == "/api/step":
                    session.run.step()
                else:
                    session.run.run_all()
                for step in session.run.steps[start:]:
                    for receipt in step["calls"]:
                        session.record(receipt)
            if endpoint == "/api/traffic":
                traffic = body.get("traffic")
                if not isinstance(traffic, str) or traffic not in TRAFFIC_PROFILES:
                    raise ToolError("invalid_traffic", "请选择畅通或晚高峰交通设定。")
                session.run.world.state["traffic"] = traffic
                if not session.run.steps and not session.run.world.navigation.active:
                    session.preview = session.run.preview()
            if endpoint == "/api/tool":
                receipt = invoke(session.world, session.profile, body)
                receipt["label"] = TOOL_LABELS.get(receipt["tool"], "未知工具")
                session.record(receipt)
                session.manual.append(receipt)
                session.manual = session.manual[-64:]
                if body.get("compact") is True:
                    return {"receipt": receipt, "session_id": session.id}
                return {"receipt": receipt, "session": session.view()}
            return session.view()
