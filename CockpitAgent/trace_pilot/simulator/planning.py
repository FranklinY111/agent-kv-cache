"""Small deterministic utilities for the cross-domain tool group."""

import ast
from copy import deepcopy
from datetime import datetime, timedelta
import math
import operator

from .catalog import ToolError


ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def calculate_math(expression):
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            result = (-1 if isinstance(node.op, ast.USub) else 1) * value(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            result = ARITHMETIC[type(node.op)](value(node.left), value(node.right))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, exponent = value(node.left), value(node.right)
            if abs(exponent) > 20:
                raise ValueError
            result = base ** exponent
        else:
            raise ValueError
        if not isinstance(result, (int, float)) or abs(result) > 10**15 or not math.isfinite(result):
            raise ValueError
        return result

    try:
        if len(expression) > 256:
            raise ValueError
        return {"result": value(ast.parse(expression.strip().replace("^", "**"), mode="eval").body)}
    except (SyntaxError, ValueError, ArithmeticError, RecursionError) as exc:
        raise ToolError("invalid_expression", "请输入有效的四则运算或幂运算。") from exc


def calculate_datetime(original_datetime, times_to_add):
    fields = ("year", "month", "day", "hour", "minute")
    try:
        inputs = [original_datetime[field] for field in fields]
        if any(int(value) != value for value in inputs):
            raise ValueError
        clock = datetime(*(int(value) for value in inputs))
        for interval in times_to_add:
            clock += timedelta(hours=interval["hours"], minutes=interval["minutes"])
        return {"datetime": {field: getattr(clock, field) for field in fields}, "iso": clock.isoformat()}
    except (OverflowError, ValueError) as exc:
        raise ToolError("invalid_datetime", "日期或时间区间无效。") from exc


class PlanBook:
    def __init__(self):
        self.plans = {}
        self.active = None

    def run(self, command, plan_id=None, title=None, steps=None, step_updates=None):
        if command == "list":
            return {"plans": list(self.plans.values()), "active_plan_id": self.active}
        if command == "create":
            if not plan_id or not title or not steps or plan_id in self.plans:
                raise ToolError("invalid_plan", "新计划需要唯一 ID、名称和步骤。")
            plan = {"plan_id": plan_id, "title": title, "steps": self.prepare_steps(steps)}
            self.plans[plan_id] = plan
            self.active = plan_id
            return plan
        key = plan_id or self.active
        if key not in self.plans:
            raise ToolError("unknown_plan", "找不到该计划。")
        plan = self.plans[key]
        if command == "delete":
            del self.plans[key]
            if self.active == key:
                self.active = None
            return {"deleted_plan_id": key}
        if command == "set_active":
            self.active = key
        if command == "update":
            updated_steps = self.prepare_steps(steps) if steps is not None else plan["steps"]
            plan.update(title=title if title is not None else plan["title"], steps=updated_steps)
        if command == "mark_steps":
            updated_steps = deepcopy(plan["steps"])
            for update in step_updates or []:
                index = update["step_index"]
                if not 0 <= index < len(updated_steps):
                    raise ToolError("invalid_step", "计划步骤序号超出范围。")
                updated_steps[index].update({k: v for k, v in update.items() if k in ("step_status", "step_notes")})
            for step in updated_steps:
                if step["step_status"] in ("in_progress", "completed") and any(
                    updated_steps[index]["step_status"] != "completed" for index in step["step_dependent_on"]
                ):
                    raise ToolError("step_blocked", "请先完成该步骤的前置依赖。")
            plan["steps"] = updated_steps
        return plan

    @staticmethod
    def prepare_steps(steps):
        clean = []
        for index, step in enumerate(steps):
            if not step["step_description"].strip() or not all(0 <= dep < index for dep in step["step_dependent_on"]):
                raise ToolError("invalid_dependency", "步骤需有描述，且只能依赖它之前的步骤。")
            clean.append({"step_description": step["step_description"], "step_dependent_on": step["step_dependent_on"],
                          "step_status": "not_started", "step_notes": ""})
        return clean
