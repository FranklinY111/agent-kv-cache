"""Matched planning request replay for prefix reuse experiments."""

from hashlib import sha256
import json
from statistics import median

from .catalog import ToolError
from .scenarios import SCENARIOS, ScenarioRun


POLICIES = {"none": "无复用", "dialog": "会话内复用", "shared": "公共前缀复用", "both": "组合复用"}
MAX_OUTPUT = 4
PUBLIC_SYSTEM = """你是中文座舱模拟器的任务规划器。每次选择一个已列出的工具，输出一个候选字母。
先满足当前用户意图和会话约束。操作车辆前读取必要的状态。设置温度应区分主驾、副驾或全车。
导航先解析有歧义的地点，再用地点编号算路。活动路线上优先编辑途经点和终点，核对前后路段是否连通。
查找补能设施时检查路线、开放时间、可用充电枪和功率。核对用户目标电量，展示补能时间与到达时间。
通讯应从模拟通讯录取得号码或地址。存在同名用户时先澄清。日历、天气和设施数据都以当前工具回执为准。
候选菜单只有当前请求的工具选择，车辆位置、动作参数、历史请求和回执属于该会话。"""


def longest_prefix(left, right):
    return next((index for index, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


class ByteLayout:
    """Fallback workload unit for a Python environment without the tokenizer."""

    def build(self, public_system, messages, max_tokens=MAX_OUTPUT):
        public = ("system\n" + public_system + "\n").encode("utf-8")
        parts = [f"{message['role']}\n{message['content']}\n".encode("utf-8") for message in messages]
        start = 0
        while len(public) + sum(map(len, parts[start:])) + 10 > 4096 and start + 2 < len(parts):
            start += 2
        return public + b"".join(parts[start:]) + b"assistant\n", public, start


def workload(city, scenario_id):
    if scenario_id not in SCENARIOS:
        raise ToolError("unknown_scenario", "该任务场景不存在。")
    partner = "rain" if scenario_id == "meeting" else "meeting"
    runs = [ScenarioRun(city, SCENARIOS[id_]).run_all() for id_ in (scenario_id, partner)]
    if not all(run.complete for run in runs):
        raise ToolError("replay_incomplete", "场景回放中有未完成的步骤。")
    return runs


def record(run, req, **metrics):
    return {"scenario": run.scenario.id, "step": req["stage"], "index": req["index"], "tool": req["tool"],
            "choices": req["choices"], "expected": req["expected"], **metrics}


def offline_replay(runs, engine, policy, token_hash=None):
    rows = []
    for run in runs:
        previous = None
        for req in run.requests:
            full, public, dropped = engine.build(PUBLIC_SYSTEM, req["messages"], MAX_OUTPUT)
            hits, path = 0, "full"
            if policy in ("dialog", "both") and previous is not None:
                hits, path = longest_prefix(previous, full), "dialog_resident"
            elif policy in ("shared", "both"):
                hits, path = len(public), "public_restore"
            prompt_hash = token_hash(full) if token_hash else sha256(full).hexdigest()
            rows.append(record(run, req, input_n=len(full), public_n=len(public), cached_n=hits,
                               prefill_n=len(full)-hits, cache_path=path, dropped=dropped, prompt_hash=prompt_hash))
            previous = full
    return rows


def model_replay(runs, engine, policy):
    rows = []
    preparation = engine.prepare(PUBLIC_SYSTEM) if policy in ("shared", "both") else {}
    try:
        for run in runs:
            session = f"simulation-{policy}-{run.scenario.id}"
            for req in run.requests:
                grammar = "root ::= " + " | ".join(json.dumps(key) for key in req["choices"])
                output = engine.plan(PUBLIC_SYSTEM, req["messages"], session, policy, grammar=grammar, max_tokens=MAX_OUTPUT)
                rows.append(record(run, req, input_n=output["input_n"], public_n=output["public_n"],
                                   cached_n=output["cache_n"], prefill_n=output["prompt_n"], cache_path=output["cache_path"],
                                   dropped=output["dropped_old_messages"], prompt_hash=output["prompt_hash"], choice=output["text"].strip(),
                                   ttft_ms=output["effective_ttft_ms"], prefill_ms=output["prompt_ms"],
                                   restore_ms=output["restore_ms"], erase_ms=output["erase_ms"], elapsed_ms=output["end_to_end_ms"]))
    finally:
        engine.reset()
    return rows, preparation


def metrics(rows, live):
    total = sum(row["input_n"] for row in rows)
    hits = sum(row["cached_n"] for row in rows)
    result = {"requests": len(rows), "input_n": total, "cached_n": hits, "prefill_n": total-hits,
              "cache_ratio": hits / total if total else 0, "ttft_median_ms": None, "prefill_ms": None,
              "restore_ms": None, "elapsed_ms": None, "erase_ms": None}
    if live:
        timings = [row["ttft_ms"] for row in rows if row["ttft_ms"] is not None]
        result.update(ttft_median_ms=median(timings) if timings else None,
                      matching_script_choices=sum(row["choice"] == row["expected"] for row in rows))
        for key in ("prefill_ms", "restore_ms", "elapsed_ms", "erase_ms"):
            result[key] = sum(row[key] for row in rows)
    return result


def compare(city, scenario_id, policy, *, model_port=None):
    if policy not in POLICIES or policy == "none":
        raise ToolError("invalid_policy", "请选择一种复用策略作为对照。")
    runs = workload(city, scenario_id)
    try:
        from trace_pilot.context_engine import ContextEngine, token_hash
    except ModuleNotFoundError as error:
        if error.name != "tokenizers":
            raise
        ContextEngine, token_hash = None, None
    if model_port and ContextEngine is None:
        raise ToolError("tokenizer_unavailable", "实测需要使用已安装 tokenizers 的 Python。")

    engine = ContextEngine(port=model_port or 18088) if ContextEngine else ByteLayout()
    if model_port:
        baseline, _ = model_replay(runs, engine, "none")
        current, setup = model_replay(runs, engine, policy)
    else:
        baseline = offline_replay(runs, engine, "none", token_hash)
        current = offline_replay(runs, engine, policy, token_hash)
        setup = {}
    if [row["prompt_hash"] for row in baseline] != [row["prompt_hash"] for row in current]:
        raise RuntimeError("Both KV policies must process identical prompts")
    unit = "Qwen3 token" if ContextEngine else "UTF-8 字节"
    return {"mode": "llama.cpp" if model_port else "offline", "unit": unit, "policy": policy,
            "policy_label": POLICIES[policy], "scenarios": [run.scenario.metadata() for run in runs],
            "baseline": metrics(baseline, model_port), "candidate": metrics(current, model_port),
            "input_match": True, "output_match": (sum(a["choice"] == b["choice"] for a, b in zip(baseline, current))
                                                  if model_port else None),
            "snapshot_setup_ms": setup.get("setup_ms"), "snapshot_prefill_ms": setup.get("seed_prefill_ms"),
            "baseline_requests": baseline, "candidate_requests": current}
