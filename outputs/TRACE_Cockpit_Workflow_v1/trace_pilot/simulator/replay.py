"""Replay actual tool calls, then compare their results and state against optional references."""

import json
from pathlib import Path

from .catalog import ToolError
from .examples import examples
from .profiles import create_world, invoke

DATA = Path(__file__).resolve().parents[1] / "test_data"
BUILTINS = {"zh500": DATA / "car_bench_zh_500.json", "dialogues": DATA / "car_bench_zh_500_cases.json",
            "media": Path(__file__).with_name("examples") / "media.jsonl"}


def read_cases(path):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def unpack(value, kind, label):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise ToolError("invalid_case", f"{label} 无法解析为 JSON。") from exc
    if not isinstance(value, kind):
        raise ToolError("invalid_case", f"请核对 {label} 的格式。")
    return value


def matches(actual, expected, partial=False):
    # JSON true and 1 must not compare equal. State assertions can name just the changed fields.
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and (partial or actual.keys() == expected.keys())
                and all(key in actual and matches(actual[key], val, partial) for key, val in expected.items()))
    if isinstance(expected, list):
        # Python tuples in map positions and opening hours serialize as JSON arrays.
        return (isinstance(actual, (list, tuple)) and len(actual) == len(expected)
                and all(matches(a, b) for a, b in zip(actual, expected)))
    return isinstance(actual, bool) == isinstance(expected, bool) and actual == expected


def run_turn(world, profile, turn, number):
    turn = unpack(turn, dict, "turn")
    fixture = unpack(turn.get("fixture", {}), dict, "fixture")
    expect = unpack(turn.get("expect", {}), dict, "expect")
    calls = turn.get("calls", turn.get("tool_calls", turn.get("actions",
                     turn.get("expected_tool_calls", expect.get("calls")))))
    calls = unpack(calls, list, "calls")
    if len(calls) > 256:
        raise ToolError("invalid_case", "每轮最多调用 256 次。")
    expected = turn.get("expected_results", fixture.get("tool_results"))
    expected_state = turn.get("expected_state", expect.get("state"))
    if expected is not None and (not isinstance(expected, list) or len(expected) != len(calls)):
        raise ToolError("invalid_case", "预期回执数必须与调用数一致。")
    if expected_state is not None and not isinstance(expected_state, dict):
        raise ToolError("invalid_case", "预期状态必须是对象。")
    receipts, errors = [], []
    for i, action in enumerate(calls):
        try:
            receipt = invoke(world, profile, action)
        except ToolError as exc:
            receipt = {"tool": None, "ok": False, "error": exc.code, "message": str(exc)}
        receipts.append(receipt)
        expected_error = action.get("expected_error") if isinstance(action, dict) else None
        if expected_error is not None:
            if receipt.get("error") != expected_error:
                errors.append(f"第 {i+1} 次调用应返回错误 {expected_error}")
        elif not receipt["ok"]:
            errors.append(f"第 {i+1} 次调用失败 · {receipt['message']}")
        if expected is not None and not matches(receipt.get("result"), expected[i]):
            errors.append(f"第 {i+1} 次回执与预期不符")
            receipt["expected_result"] = expected[i]
    state_diff = {}
    if expected_state:
        state = world.snapshot()
        for key, target in expected_state.items():
            if key not in state or not matches(state[key], target, partial=True):
                state_diff[key] = {"expected": target, "actual": state.get(key)}
        if state_diff:
            errors.append("状态不符 · " + "、".join(state_diff))
    return {"turn": number, "input": turn.get("input", turn.get("text", "")), "ok": not errors,
            "receipts": receipts, "errors": errors, "state_diff": state_diff,
            "result_checks": len(expected or []), "state_checks": len(expected_state or {})}


def run_case(city, row, profile, index):
    row = unpack(row, dict, "case")
    if "context_init_config" in row or "actions" in row:
        inferred = "car_bench"
    elif "fixture" in row or (isinstance(row.get("turns"), list) and any(
            isinstance(t, dict) and "expect" in t for t in row["turns"])):
        inferred = "zh"
    else:
        inferred = "beijing"
    profile = row.get("profile", profile or inferred)
    fixture = unpack(row.get("fixture", {}), dict, "fixture")
    initial = row.get("initial", row.get("context_init_config", fixture.get("state_overrides", {})))
    world = create_world(city, profile, unpack(initial, dict, "initial"), row.get("calendar_id"))
    turns = row.get("turns", [row])
    if not isinstance(turns, list) or not 1 <= len(turns) <= 500:
        raise ToolError("invalid_case", "每条用例需要 1 至 500 轮。")
    results = [run_turn(world, profile, turn, i+1) for i, turn in enumerate(turns)]
    return {"id": row.get("id", row.get("task_id", index)), "profile": profile, "domain": row.get("domain"),
            "ok": all(t["ok"] for t in results), "turns": results, "state": world.snapshot()}


def compact_case(entry):
    """Bound memory for long traces, retaining failure details and per-call status."""
    if entry["ok"]:
        entry.pop("state", None)
        for turn in entry["turns"]:
            turn["receipts"] = [{k: v for k, v in r.items() if k in ("tool", "ok", "error")}
                                for r in turn["receipts"]]
    return entry


def replay(city, payload):
    if isinstance(payload, list):
        payload = {"cases": payload}
    if not isinstance(payload, dict):
        raise ToolError("invalid_dataset", "请提交 JSON 数组或包含 cases 的对象。")
    dataset = payload.get("dataset")
    if dataset == "tools":
        rows = list(examples().values())
    elif isinstance(dataset, str) and dataset in BUILTINS:
        loaded = read_cases(BUILTINS[dataset])
        rows = loaded if isinstance(loaded, list) else loaded["cases"]
    elif dataset is None:
        rows = payload.get("cases", [payload])
    else:
        raise ToolError("unknown_dataset", "找不到该内置测试集。")
    if not isinstance(rows, list) or not rows:
        raise ToolError("invalid_dataset", "测试集需要至少一条用例。")
    if "dataset" in payload and "cases" in payload:
        raise ToolError("invalid_dataset", "内置测试集和自定义 cases 不能同时指定。")
    compact = payload.get("compact", len(rows) > 1000)
    results = []
    for index, row in enumerate(rows, 1):
        try:
            entry = run_case(city, row, payload.get("profile"), index)
        except ToolError as exc:
            if exc.code in {"profile_unavailable", "schema_mismatch"}:
                raise
            entry = {"id": row.get("id", index) if isinstance(row, dict) else index, "ok": False,
                     "error": exc.code, "message": str(exc), "turns": []}
        results.append(compact_case(entry) if compact else entry)
    turns = [t for entry in results for t in entry["turns"]]
    receipts = [r for t in turns for r in t["receipts"]]
    passed = sum(row["ok"] for row in results)
    return {"dataset": dataset or "custom", "compact": compact, "ok": passed == len(results), "total": len(results), "passed": passed,
            "failed": len(results)-passed, "turns": len(turns), "calls": len(receipts),
            "tools": sorted({r["tool"] for r in receipts if r["tool"]}),
            "result_checks": sum(t["result_checks"] for t in turns),
            "state_checks": sum(t["state_checks"] for t in turns), "cases": results}
