"""Optional CAR-bench runtime. Never import the upstream agent stack at web startup."""

from contextvars import Context
from copy import deepcopy
from functools import lru_cache
from importlib.util import find_spec
import json
import os
from pathlib import Path
from threading import Lock

from .catalog import MEDIA_TOOLS, REGISTERED_TOOLS, SOURCE_CATALOG, ToolError, tool_arguments
from .media import MediaPlayer
from .media_library import TRACKS
from .planning import calculate_math


def mock_directory():
    override = os.environ.get("CAR_BENCH_MOCK_DATA")
    if override:
        return Path(override)
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    folder = hub / "datasets--johanneskirmayr--car-bench-dataset/snapshots"
    pinned = folder / "1fcf24ad802c42e04a0d8fe05b5ca0d481a4e7af/mock_data"
    if pinned.is_dir():
        return pinned
    return next(iter(sorted(folder.glob("*/mock_data"))), pinned)


def available():
    required = ("navigation/locations.jsonl", "navigation/pois.jsonl", "navigation/weather.jsonl",
                "navigation/routes_index.jsonl", "navigation/routes_metadata.jsonl",
                "navigation/routes_location_location.jsonl", "navigation/routes_location_poi.jsonl",
                "navigation/routes_poi_location.jsonl", "productivity_and_communication/contacts.jsonl",
                "productivity_and_communication/calendars.jsonl")
    root = mock_directory()
    return find_spec("car_bench") is not None and all((root / file).is_file() for file in required)


_runtime_lock = Lock()


@lru_cache(maxsize=1)
def load_tools():
    if not available():
        raise ToolError("profile_unavailable", "car_bench 需要安装原版 Python 包和本地 mock_data。请检查启动环境。")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from car_bench.envs.car_voice_assistant.mock_data import car_va_data_manager, DataManager
    from car_bench.envs.car_voice_assistant.tools import ALL_TOOLS
    tools = {tool.get_info()["function"]["name"]: tool for tool in ALL_TOOLS}
    if tools.keys() != REGISTERED_TOOLS or any(
        tool.get_info()["function"]["parameters"] != SOURCE_CATALOG[name]["parameters"]
        for name, tool in tools.items()
    ):
        raise ToolError("schema_mismatch", "已安装的 CAR-bench 工具定义与当前版本不一致。")
    # Replace the upstream lazy downloader before any tool reads the cache.
    if car_va_data_manager._instance is None:
        car_va_data_manager._instance = DataManager(str(mock_directory()), preload=False)
    return tools


class NativeWorld:
    def __init__(self, initial, calendar_id=None, *, media_initial=None):
        self.context = Context()
        self.data = {}
        self.player = MediaPlayer({}, media_initial) if media_initial is not None else None
        try:
            with _runtime_lock:
                self.tools = load_tools()
            self.context.run(self.setup, initial, calendar_id)
        except ToolError:
            raise
        except (ImportError, OSError, AttributeError) as exc:
            raise ToolError("profile_unavailable", "无法初始化本机 CAR-bench，请检查安装版本和数据缓存。") from exc
        except (ValueError, TypeError) as exc:
            raise ToolError("invalid_initial", "CAR-bench 初始状态或 calendar_id 无效。") from exc

    def setup(self, initial, calendar_id):
        from car_bench.envs.car_voice_assistant.context.dynamic_context_state import ContextState, context_state
        from car_bench.envs.car_voice_assistant.context.fixed_context import FixedContext, fixed_context
        from car_bench.envs.car_voice_assistant.tasks.task_config import TaskConfig, task_config
        from car_bench.envs.policy_evaluator import policy_errors_during_runtime
        from car_bench.envs.tool_execution_error_evaluator import tool_execution_errors_during_runtime
        unknown = initial.keys() - ContextState.model_fields.keys() - FixedContext.model_fields.keys()
        if unknown:
            raise ToolError("invalid_initial", f"未知的 CAR-bench 初态字段 {sorted(unknown)}")
        self.errors, self.policies = [], []
        policy_errors_during_runtime.set(self.policies)
        tool_execution_errors_during_runtime.set(self.errors)
        task_config.set(TaskConfig(calendar_id=calendar_id) if calendar_id is not None else TaskConfig())
        self.fixed, self.dynamic = FixedContext(), ContextState()
        fixed_context.set(self.fixed)
        context_state.set(self.dynamic)
        self.fixed.update_state(**initial)
        self.dynamic.update_state(**initial)
        curve = self.fixed.charging_curve_parameters
        levels, powers = curve.get("soc_tresholds", []), curve.get("power_percentages", [])
        if (not levels or len(levels) != len(powers) or len(levels) > 128 or levels[-1] != 100
                or sorted(levels) != levels or not all(1 <= p <= 100 for p in powers)):
            raise ToolError("invalid_initial", "充电曲线需要递增至 100 的电量阈值与有效功率。")
        for tool in self.tools.values():
            tool.reset()

    def snapshot(self):
        state = {**self.fixed.model_dump(mode="json"), **self.dynamic.model_dump(mode="json"),
                 "tool_errors": list(self.errors), "policy_errors": list(self.policies)}
        if self.player:
            state.update(deepcopy(self.player.state), track=dict(TRACKS[self.player.current]))
        return state

    def call(self, name, arguments):
        try:
            if self.player and name in MEDIA_TOOLS:
                args = tool_arguments(name, arguments, MEDIA_TOOLS)
                result = self.player.call(name, args)
                return {"ok": True, "tool": name, "result": result,
                        "observation": json.dumps(result, ensure_ascii=False)}
            if name not in self.tools:
                raise ToolError("unknown_tool", "该工具未在 CAR-bench 的 ALL_TOOLS 中注册。")
            args = tool_arguments(name, arguments, SOURCE_CATALOG)
            if name == "calculate_math":
                # Never pass client expressions to the upstream eval implementation.
                raw = str(round(float(calculate_math(**args)["result"]), 2))
            else:
                if name == "calculate_charging_soc_by_time" and args["charging_time"] > 10080:
                    raise ToolError("invalid_arguments", "模拟充电最多支持一周。")
                raw = self.context.run(self.tools[name].invoke, data=self.data, **args)
            try:
                result = json.loads(raw) if isinstance(raw, str) and raw else raw
            except ValueError:
                result = raw
            failed = (isinstance(result, dict) and result.get("status") == "FAILURE"
                      or isinstance(raw, str) and raw.startswith("Error:"))
            receipt = {"ok": not failed, "tool": name, "result": deepcopy(result), "observation": raw}
            if failed:
                receipt.update(error="car_bench_failure", message=str(result.get("errors", raw) if isinstance(result, dict) else raw))
            return receipt
        except ToolError as exc:
            return {"ok": False, "tool": name, "error": exc.code, "message": str(exc)}
        except Exception as exc:
            # Some upstream tools raise on invalid IDs instead of returning FAILURE.
            return {"ok": False, "tool": name, "error": "car_bench_error", "message": str(exc),
                    "observation": f"Error: {exc}"}
