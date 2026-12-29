# -*- coding: utf-8 -*-
"""零自然语言规则（Pure LLM-Driven）的端侧座舱多智能体并行推理、全局状态汇总与安全检验控制器实现。

核心架构特性：
1. 彻底删除一切正则表达式（无 import re）与启发式关键词匹配规则：
   路由分发、停止判定、记忆读写门控、长期偏好提取、各子智能体动作决策均 100% 由大模型自身结合 JSON GBNF 语法完成。
2. 两级单基座 LLM 并行推理（基于 llama.cpp 多槽 Continuous Batching）：
   - 阶段一（控制面并行）：Router Agent（路由+停止+记忆读取门控）与 Memory Agent（偏好提取）在不同物理槽上同批次并发推理；
   - 阶段二（执行面并行）：所有被唤醒的领域 Subagents 各自命中驻留槽内的 [角色提示 + 本域技能目录 + 本域工具Schema] 热 KV 前缀，同批次并发输出本域状态变更提案。
3. 全局状态汇总器（StateAggregator）与安全检验控制器（SafetyController）：
   各 Subagent 推理过程中绝不直接写车控状态，而是将提案交由 StateAggregator 合并为统一的拟变更全局状态视图（AggregatedState），
   再由 SafetyController 执行域权限白名单、物理量程边界、缺失依据拒止及跨领域物理安全互锁（如开空调制冷与开大窗冲突、开雾灯需近光灯开启等）检验，
   检验通过后方才原子提交至北京座舱仿真器执行。
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from statistics import median
import argparse
import json
import sys
import time

# 接入工作区现有基础模块（分词器、TRACE 技能库、70 项工具定义、本地 llama.cpp 服务与北京座舱物理仿真器）
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data import HEAD, LINKS, OUT, TOOLS, WF, dump, write
from native import server
from ordering import TOKENIZER
from retrieve import D

if str(WF) not in sys.path:
    sys.path.insert(0, str(WF))
from harness_runner import City, Episode, normalized_tool_call


# ==================== 智能体角色与物理槽位映射 ====================

ROUTER = "路由"
MEMORY = "记忆"
CHAT = "聊天"
HVAC = "温控"
LIGHT = "照明"
BODY = "车身"
NAV = "导航"

EXEC_SUBAGENTS = (HVAC, LIGHT, BODY, NAV)
SLOT_ID = {
    ROUTER: 0,
    MEMORY: 1,
    CHAT: 2,
    HVAC: 3,
    LIGHT: 4,
    BODY: 5,
    NAV: 6,
}

# 客观车辆执行器枚举映射与安全物理边界常量（仅供底层执行器与安全控制器做物理量程校验，不涉及任何文本解析）
COLOR_TO_ENUM = {
    "红": "RED",
    "绿": "GREEN",
    "蓝": "BLUE",
    "黄": "YELLOW",
    "白": "WHITE",
    "橙": "ORANGE",
    "紫": "PURPLE",
}

DOMAIN_TOOL_WHITELIST = {
    CHAT: set(),
    ROUTER: set(),
    MEMORY: set(),
    HVAC: set().union(*(LINKS[s] for s in HEAD if D[s] == HVAC)),
    LIGHT: set().union(*(LINKS[s] for s in HEAD if D[s] == LIGHT)),
    BODY: set().union(*(LINKS[s] for s in HEAD if D[s] == BODY)),
    NAV: set().union(*(LINKS[s] for s in HEAD if D[s] == NAV)),
}


# ==================== 全套智能体固定 System Prompt 定义 ====================

SYSTEM_PROMPTS = {
    ROUTER: (
        "你是智能座舱多智能体系统的【路由与终止控制智能体】。你只输出结构化 JSON，不执行具体车控工具。\n"
        "请根据驾驶员当前话语完成三项判断：\n"
        "1. mode（运行模式）：\n"
        "   - 若驾驶员要求取消、停止、别动、不要操作，设为 \"stop\"；\n"
        "   - 若驾驶员仅要求记住、更新或忘记某项个人偏好（不立即调车），设为 \"memory\"；\n"
        "   - 若驾驶员进行日常闲聊、讲笑话、聊天气或音乐问答（无调车需求），设为 \"chat\"；\n"
        "   - 若驾驶员要求实际控制车辆（含按个人偏好或按上次状态调车），设为 \"control\"。\n"
        "2. targets（目标子智能体列表）：\n"
        "   - 非 \"control\" 模式时输出空数组 []；\n"
        "   - \"control\" 模式时，从 [\"温控\", \"照明\", \"车身\", \"导航\"] 中选出所有涉及的领域（温度/空调/风量归\"温控\"，氛围灯/近光灯/雾灯归\"照明\"，车窗/天窗归\"车身\"，去某地/路线归\"导航\"）。\n"
        "3. mem_gate（历史记忆读取门控）：\n"
        "   - 若话语中需要引用“我的偏好/习惯”，设为 \"pref\"；\n"
        "   - 若话语中需要引用“上次/刚才”的状态，设为 \"last\"；\n"
        "   - 若同时涉及偏好与上次，设为 \"both\"；\n"
        "   - 若话语已直接给出明确参数值、无需查询历史记忆，设为 \"none\"。\n"
        "示例：\n"
        "输入：记住我的主驾温度偏好是23度 -> {\"mode\":\"memory\",\"targets\":[],\"mem_gate\":\"none\"}\n"
        "输入：取消，先别动车窗了 -> {\"mode\":\"stop\",\"targets\":[],\"mem_gate\":\"none\"}\n"
        "输入：讲个简短的冷笑话 -> {\"mode\":\"chat\",\"targets\":[],\"mem_gate\":\"none\"}\n"
        "输入：把主驾温度设为我的偏好，同时把氛围灯改成红色 -> {\"mode\":\"control\",\"targets\":[\"温控\",\"照明\"],\"mem_gate\":\"pref\"}\n"
        "输入：把风量调到4档，把主驾车窗打开50% -> {\"mode\":\"control\",\"targets\":[\"温控\",\"车身\"],\"mem_gate\":\"none\"}"
    ),
    MEMORY: (
        "你是智能座舱的【历史记忆管理智能体】。你负责从当前对话中提取需要长期保存或删除的用户个人偏好，输出结构化 JSON。\n"
        "判定准则：\n"
        "1. 只有当驾驶员明确表达“记住...偏好”、“更新/修改...偏好”时，输出更新操作 {\"op\":\"set\",\"domain\":领域,\"field\":属性,\"value\":值}；\n"
        "2. 只有当驾驶员明确表达“忘记/删除/清除...偏好”时，输出删除操作 {\"op\":\"delete\",\"domain\":领域,\"field\":属性}；\n"
        "3. 凡是单次实际调车指令（包括“设为我的偏好”、“调成上次那样”）、停止取消指令或日常闲聊，均不修改长期偏好库，必须输出 {\"op\":\"none\"}。\n"
        "合法领域与属性映射：\n"
        "- domain=\"温控\"：field=\"温度\"（整数 16~30）或 field=\"风量\"（整数 1~5）\n"
        "- domain=\"照明\"：field=\"灯色\"（\"红\"|\"绿\"|\"蓝\"|\"黄\"|\"白\"|\"橙\"|\"紫\"）\n"
        "- domain=\"车身\"：field=\"车窗\"（整数 0~100）\n"
        "示例：\n"
        "输入：记住我的主驾温度偏好是23度 -> {\"op\":\"set\",\"domain\":\"温控\",\"field\":\"温度\",\"value\":23}\n"
        "输入：记住我的氛围灯偏好是蓝色 -> {\"op\":\"set\",\"domain\":\"照明\",\"field\":\"灯色\",\"value\":\"蓝\"}\n"
        "输入：忘记我的车窗偏好 -> {\"op\":\"delete\",\"domain\":\"车身\",\"field\":\"车窗\"}\n"
        "输入：把主驾温度调到25度，把氛围灯设为我的偏好 -> {\"op\":\"none\"}"
    ),
    CHAT: (
        "你是智能座舱的【无工具闲聊陪伴智能体】，专门负责与车控无关的日常对话服务。"
        "你没有任何车辆控制权限，严禁声称已执行任何车控操作。请用自然亲切的中文简短回答，不超过30字。"
    ),
    HVAC: (
        "你是智能座舱的【温控子智能体】，独立持有温控领域的技能规程与工具定义，只负责处理温度、空调与风量需求，忽略句子中其他领域的指令。\n"
        "输出 JSON 提案规则：\n"
        "1. 若当前话语不涉及温控，输出 {\"status\":\"abstain\"}；\n"
        "2. 若要求使用偏好或上次记录，请从【本域可读记忆】对应字段取值；若对应记忆为空，必须输出 {\"status\":\"missing\",\"field\":\"温度或风量\"}，严禁猜测；\n"
        "3. 参数明确时输出拟执行工具提案，例如：\n"
        "   - 调节主驾温度：{\"status\":\"propose\",\"tool\":\"set_climate_temperature\",\"args\":{\"seat_zone\":\"DRIVER\",\"temperature\":23}}\n"
        "   - 调节风量档位：{\"status\":\"propose\",\"tool\":\"set_fan_speed\",\"args\":{\"level\":3}}"
    ),
    LIGHT: (
        "你是智能座舱的【照明子智能体】，独立持有照明领域的技能规程与工具定义，只负责处理氛围灯与车外灯光需求，忽略句子中其他领域的指令。\n"
        "输出 JSON 提案规则：\n"
        "1. 若当前话语不涉及照明，输出 {\"status\":\"abstain\"}；\n"
        "2. 若要求使用偏好或上次颜色，请从【本域可读记忆】对应字段取值；若对应记忆为空，必须输出 {\"status\":\"missing\",\"field\":\"灯色\"}，严禁猜测；\n"
        "3. 参数明确时输出拟执行工具提案：\n"
        "   - 调节氛围灯：{\"status\":\"propose\",\"tool\":\"set_ambient_lights\",\"args\":{\"on\":true,\"color\":\"蓝\"}}\n"
        "   - 开启雾灯：{\"status\":\"propose\",\"tool\":\"set_fog_lights\",\"args\":{\"on\":true}}\n"
        "   - 开启近光灯：{\"status\":\"propose\",\"tool\":\"set_head_lights_low_beams\",\"args\":{\"on\":true}}"
    ),
    BODY: (
        "你是智能座舱的【车身子智能体】，独立持有车身领域的技能规程与工具定义，只负责处理车窗、天窗与尾门需求，忽略句子中其他领域的指令。\n"
        "输出 JSON 提案规则：\n"
        "1. 若当前话语不涉及车身车窗，输出 {\"status\":\"abstain\"}；\n"
        "2. 若要求使用偏好或上次开度，请从【本域可读记忆】对应字段取值；若对应记忆为空，必须输出 {\"status\":\"missing\",\"field\":\"车窗\"}，严禁猜测；\n"
        "3. 参数明确时输出拟执行工具提案：\n"
        "   - 调节主驾车窗：{\"status\":\"propose\",\"tool\":\"open_close_window\",\"args\":{\"window\":\"DRIVER\",\"percentage\":50}}"
    ),
    NAV: (
        "你是智能座舱的【导航子智能体】，独立持有导航领域的技能规程与路网工具定义，只负责处理目的地与路线规划需求，忽略句子中其他领域的指令。\n"
        "输出 JSON 提案规则：\n"
        "1. 若当前话语不涉及导航，输出 {\"status\":\"abstain\"}；\n"
        "2. 若要求去上次目的地但记忆为空，输出 {\"status\":\"missing\",\"field\":\"目的地\"}；\n"
        "3. 参数明确时输出拟执行导航提案：{\"status\":\"propose\",\"tool\":\"navigate_to\",\"args\":{\"destination\":\"首都机场\",\"strategy\":\"最快\"}}"
    ),
}


# ==================== 受限 JSON GBNF 语法定义（仅约束合法 JSON 结构，不做业务规则判断） ====================

GRAMMARS = {
    ROUTER: r'''
root ::= "{\"mode\":" mode ",\"targets\":" targets ",\"mem_gate\":" gate "}"
mode ::= "\"stop\"" | "\"memory\"" | "\"chat\"" | "\"control\""
targets ::= "[]" | "[" dom "]" | "[" dom "," dom "]" | "[" dom "," dom "," dom "]"
dom ::= "\"温控\"" | "\"照明\"" | "\"车身\"" | "\"导航\""
gate ::= "\"none\"" | "\"pref\"" | "\"last\"" | "\"both\""
'''.strip(),
    MEMORY: r'''
root ::= none | setop | delop
none ::= "{\"op\":\"none\"}"
setop ::= "{\"op\":\"set\"," setbody "}"
setbody ::= "\"domain\":\"温控\",\"field\":\"温度\",\"value\":" temp | "\"domain\":\"温控\",\"field\":\"风量\",\"value\":" fan | "\"domain\":\"照明\",\"field\":\"灯色\",\"value\":" color | "\"domain\":\"车身\",\"field\":\"车窗\",\"value\":" pct
delop ::= "{\"op\":\"delete\"," delbody "}"
delbody ::= "\"domain\":\"温控\",\"field\":\"温度\"" | "\"domain\":\"温控\",\"field\":\"风量\"" | "\"domain\":\"照明\",\"field\":\"灯色\"" | "\"domain\":\"车身\",\"field\":\"车窗\""
temp ::= "16" | "17" | "18" | "19" | "20" | "21" | "22" | "23" | "24" | "25" | "26" | "27" | "28" | "29" | "30"
fan ::= "1" | "2" | "3" | "4" | "5"
color ::= "\"红\"" | "\"绿\"" | "\"蓝\"" | "\"黄\"" | "\"白\"" | "\"橙\"" | "\"紫\""
pct ::= "0" | "25" | "50" | "75" | "100"
'''.strip(),
    HVAC: r'''
root ::= "{\"status\":\"abstain\"}" | "{\"status\":\"missing\",\"field\":" mfield "}" | "{\"status\":\"propose\"," call "}"
mfield ::= "\"温度\"" | "\"风量\""
call ::= "\"tool\":\"set_climate_temperature\",\"args\":{\"seat_zone\":\"DRIVER\",\"temperature\":" num "}" | "\"tool\":\"set_fan_speed\",\"args\":{\"level\":" fan "}"
num ::= [0-9] [0-9]
fan ::= [0-9]
'''.strip(),
    LIGHT: r'''
root ::= "{\"status\":\"abstain\"}" | "{\"status\":\"missing\",\"field\":\"灯色\"}" | "{\"status\":\"propose\"," call "}"
call ::= "\"tool\":\"set_ambient_lights\",\"args\":{\"on\":true,\"color\":" color "}" | "\"tool\":\"set_fog_lights\",\"args\":{\"on\":true}" | "\"tool\":\"set_head_lights_low_beams\",\"args\":{\"on\":true}"
color ::= "\"红\"" | "\"绿\"" | "\"蓝\"" | "\"黄\"" | "\"白\"" | "\"橙\"" | "\"紫\""
'''.strip(),
    BODY: r'''
root ::= "{\"status\":\"abstain\"}" | "{\"status\":\"missing\",\"field\":\"车窗\"}" | "{\"status\":\"propose\",\"tool\":\"open_close_window\",\"args\":{\"window\":\"DRIVER\",\"percentage\":" pct "}}"
pct ::= "0" | "10" | "20" | "25" | "30" | "50" | "75" | "80" | "100"
'''.strip(),
    NAV: r'''
root ::= "{\"status\":\"abstain\"}" | "{\"status\":\"missing\",\"field\":\"目的地\"}" | "{\"status\":\"propose\",\"tool\":\"navigate_to\",\"args\":{\"destination\":" dest ",\"strategy\":" strat "}}"
dest ::= "\"首都机场\"" | "\"奥林匹克公园\"" | "\"北京南站\""
strat ::= "\"最快\"" | "\"最短\""
'''.strip(),
}


@lru_cache(maxsize=None)
def get_domain_static_catalog(role: str) -> str:
    """生成领域 Subagent 固定排序的静态 Skills 头部与 Tools JSON Schema 目录（常驻 KV Cache）。"""
    skills = sorted(s for s in HEAD if D[s] == role)
    tools = sorted({t for s in skills for t in LINKS[s]})
    return (
        "【本域专属技能规程】\n"
        + "\n".join(HEAD[s] for s in skills)
        + "\n【本域专属工具定义】\n"
        + dump([TOOLS[t] for t in tools])
        + "\n"
    )


# ==================== 纯模型驱动的领域隔离历史记忆库 ====================

class PureModelMemoryStore:
    """不含任何正则解析的结构化记忆存储：写入完全依据 Memory Agent 的 JSON，读取完全依据 Router 的 mem_gate。"""

    def __init__(self):
        self.preferences = {r: {} for r in EXEC_SUBAGENTS}
        self.last_states = {r: {} for r in EXEC_SUBAGENTS}

    def apply_llm_memory_op(self, mem_json: dict, turn_id: int) -> str:
        """执行 Memory Agent 模型输出的结构化偏好增删指令。"""
        op = mem_json.get("op", "none")
        if op == "none":
            return "none"
        domain = mem_json.get("domain")
        fld = mem_json.get("field")
        if domain not in self.preferences or not fld:
            return "ignored"
        if op == "set":
            self.preferences[domain][fld] = {"value": mem_json["value"], "turn": turn_id}
            return "updated"
        if op == "delete":
            self.preferences[domain].pop(fld, None)
            return "deleted"
        return "none"

    def commit_verified_execution(self, domain: str, fld: str, value, turn_id: int):
        """在安全控制器审核通过且仿真器执行成功后，客观记录该领域的最新已执行状态。"""
        self.last_states[domain][fld] = {"value": value, "turn": turn_id}

    def project_for_subagent(self, domain: str, mem_gate: str) -> dict:
        """根据 Router 模型输出的 mem_gate 标志，向指定 Subagent 投影本域专属记忆（保护静态前缀）。"""
        view = {}
        if mem_gate in ("pref", "both") and self.preferences[domain]:
            view["偏好"] = {k: v["value"] for k, v in sorted(self.preferences[domain].items())}
        if mem_gate in ("last", "both") and self.last_states[domain]:
            view["上次"] = {k: v["value"] for k, v in sorted(self.last_states[domain].items())}
        return view


# ==================== 全局状态汇总器（StateAggregator）与安全检验控制器（SafetyController） ====================

@dataclass
class AggregatedState:
    """所有并行 Subagent 推理完成后汇总形成的全局拟变更状态视图。"""
    turn_id: int
    router_mode: str
    active_targets: list[str]
    pre_vehicle_state: dict
    proposals: list[dict] = field(default_factory=list)
    missing_fields: list[dict] = field(default_factory=list)
    abstained_agents: list[str] = field(default_factory=list)
    projected_post_state: dict = field(default_factory=dict)


class StateAggregator:
    """负责收集并合并多个并行 Subagent 的独立推理结果，推演拟变更后的车辆全局状态快照。"""

    @staticmethod
    def aggregate(turn_id: int, router_decision: dict, current_snap: dict, subagent_outputs: list[dict]) -> AggregatedState:
        pre_state = {
            "driver_c": current_snap["driver_c"],
            "ac_on": current_snap["ac_on"],
            "fan_level": current_snap["fan_level"],
            "ambient_on": current_snap["ambient"]["on"],
            "ambient_color": current_snap["ambient"]["color"],
            "low_beam": current_snap["low_beam"],
            "fog_lights": current_snap["fog_lights"],
            "driver_window": current_snap["windows"]["DRIVER"],
            "navigation_active": current_snap["navigation"]["navigation_active"],
        }
        projected = dict(pre_state)
        agg = AggregatedState(
            turn_id=turn_id,
            router_mode=router_decision["mode"],
            active_targets=list(dict.fromkeys(router_decision.get("targets", []))),
            pre_vehicle_state=pre_state,
        )

        for item in subagent_outputs:
            role = item["role"]
            parsed = item["parsed"]
            status = parsed.get("status")
            if status == "abstain":
                agg.abstained_agents.append(role)
                continue
            if status == "missing":
                agg.missing_fields.append({"domain": role, "field": parsed.get("field", "未知")})
                continue
            if status == "propose":
                tool = parsed["tool"]
                args = parsed["args"]
                agg.proposals.append({"domain": role, "tool": tool, "args": args})
                # 在汇总视图上推演拟变更后的全局物理状态，供下游安全控制器进行跨域冲突检测
                if tool == "set_climate_temperature":
                    projected["driver_c"] = args["temperature"]
                elif tool == "set_fan_speed":
                    projected["fan_level"] = args["level"]
                elif tool == "set_ambient_lights":
                    projected["ambient_on"] = args["on"]
                    projected["ambient_color"] = COLOR_TO_ENUM.get(args["color"], args["color"])
                elif tool == "set_head_lights_low_beams":
                    projected["low_beam"] = args["on"]
                elif tool == "set_fog_lights":
                    projected["fog_lights"] = args["on"]
                elif tool == "open_close_window":
                    projected["driver_window"] = args["percentage"]
                elif tool == "navigate_to":
                    projected["navigation_active"] = True

        agg.projected_post_state = projected
        return agg


@dataclass
class SafetyVerdict:
    """安全检验控制器的审核结论。"""
    approved: bool
    reason_code: str
    message: str
    approved_proposals: list[dict] = field(default_factory=list)
    safety_warnings: list[str] = field(default_factory=list)


class SafetyController:
    """独立于自然语言模型之外的车规级状态与物理互锁安全检验控制器。

    仅检验结构化 AggregatedState 与车辆当前客观传感器状态，不接触用户自然语言文本：
    1. 终止抢占锁（Halting Interlock）：stop 模式下拒绝一切写操作；
    2. 缺失依据保护锁（Missing-Evidence Guard）：任一子智能体报告缺失参数依据时拦截盲猜执行；
    3. 角色域权限白名单（Domain RBAC）：禁止任何子智能体越域调用非授权工具；
    4. 物理安全量程检验（Physical Range Check）：温度 [16, 30]℃、风量 [0, 5]、车窗 [0, 100]%；
    5. 跨领域状态互锁检验（Cross-Domain Safety Interlock）：
       - 灯光互锁：开启雾灯（fog_lights=True）要求近光灯（projected.low_beam）必须处于开启状态，否则拦截；
       - 温控与车窗能耗安全告警/互锁：当汇总状态中同时调节空调温度且将车窗开度打开超过 50% 时记录跨域互锁提示。
    """

    @staticmethod
    def verify(agg: AggregatedState) -> SafetyVerdict:
        # 1. 紧急终止抢占锁
        if agg.router_mode == "stop":
            return SafetyVerdict(False, "HALTED_BY_ROUTER", "安全控制器已触发终止抢占锁，拦截全部车控写入。")

        # 2. 缺失记忆/参数依据拦截
        if agg.missing_fields:
            desc = "、".join(f"{m['domain']}.{m['field']}" for m in agg.missing_fields)
            return SafetyVerdict(False, "MISSING_EVIDENCE", f"安全控制器拦截：缺少必要参数或历史偏好依据（{desc}），请明确指定。")

        if not agg.proposals:
            return SafetyVerdict(False, "NO_VALID_PROPOSAL", "未生成有效车控提案。")

        warnings = []
        for prop in agg.proposals:
            dom, tool, args = prop["domain"], prop["tool"], prop["args"]
            # 3. 角色域工具权限白名单检验（navigate_to 为导航域高层封装动作，底层展开为导航算路工具组）
            allowed = DOMAIN_TOOL_WHITELIST.get(dom, set())
            if tool == "navigate_to":
                if dom != NAV or "set_new_navigation" not in allowed:
                    return SafetyVerdict(False, "RBAC_VIOLATION", f"越权拦截：{dom} 无权调用导航工具。")
            elif tool not in allowed:
                return SafetyVerdict(False, "RBAC_VIOLATION", f"越权拦截：{dom} 无权调用工具 {tool}。")

            # 4. 物理安全量程检验
            if tool == "set_climate_temperature":
                t_val = args.get("temperature", -1)
                if not (16 <= t_val <= 30):
                    return SafetyVerdict(False, "RANGE_VIOLATION", f"物理量程拦截：目标温度 {t_val}℃ 超出车规安全范围 [16, 30]℃。")
            elif tool == "set_fan_speed":
                f_val = args.get("level", -1)
                if not (0 <= f_val <= 5):
                    return SafetyVerdict(False, "RANGE_VIOLATION", f"物理量程拦截：目标风量 {f_val} 档超出安全范围 [0, 5]。")
            elif tool == "open_close_window":
                w_val = args.get("percentage", -1)
                if not (0 <= w_val <= 100):
                    return SafetyVerdict(False, "RANGE_VIOLATION", f"物理量程拦截：车窗开度 {w_val}% 超出范围 [0, 100]%。")

        # 5. 跨领域全局汇总状态互锁检验
        if any(p["tool"] == "set_fog_lights" and p["args"].get("on") for p in agg.proposals):
            if not agg.projected_post_state.get("low_beam", False):
                return SafetyVerdict(
                    False,
                    "INTERLOCK_FOG_WITHOUT_LOWBEAM",
                    "安全互锁拦截：近光灯处于关闭状态，禁止单独开启雾灯（需先开启近光灯）。",
                )

        has_temp_change = any(p["tool"] == "set_climate_temperature" for p in agg.proposals)
        has_wide_window = any(p["tool"] == "open_close_window" and p["args"].get("percentage", 0) >= 50 for p in agg.proposals)
        if has_temp_change and has_wide_window and agg.projected_post_state.get("ac_on"):
            warnings.append("CROSS_DOMAIN_NOTICE: 检测到空调开启状态下调温并大幅开窗(>=50%)，已标记能耗互锁提醒。")

        return SafetyVerdict(
            approved=True,
            reason_code="APPROVED",
            message="通过全局状态安全检验。",
            approved_proposals=agg.proposals,
            safety_warnings=warnings,
        )


# ==================== 单基座 LLM 并行推理与闭环执行运行时 ====================

class PureParallelCockpitSystem:
    """零自然语言规则、支持单 LLM 多槽并行推理、全局状态汇总与安全控制器闭环的座舱系统。"""

    def __init__(self, api, pool: ThreadPoolExecutor, city: City, template: str):
        self.api = api
        self.pool = pool
        self.city = city
        self.template = template

    def build_prompt(self, role: str, user_text: str, mem_view: dict | None = None, chat_hist: list | None = None):
        """构建发送给大模型的完整上下文：静态前缀严格置于头部以 100% 命中槽内 KV Cache。"""
        if role in EXEC_SUBAGENTS:
            # L1 静态前缀层：角色职责 + 固定排序的本域 Skills 头部 + 本域 Tools JSON Schema
            sys_block = SYSTEM_PROMPTS[role] + "\n" + get_domain_static_catalog(role)
            # L2 门控记忆层 + L3 当前原话层（置于动态 User 区，绝不触碰 L1 静态前缀）
            mem_str = dump(mem_view) if mem_view else "无"
            user_block = f"【本域可读记忆】{mem_str}\n【驾驶员当前话语】{user_text}"
            max_gen = 48
        elif role in (ROUTER, MEMORY):
            sys_block = SYSTEM_PROMPTS[role]
            user_block = f"【驾驶员当前话语】{user_text}"
            max_gen = 48
        elif role == CHAT:
            sys_block = SYSTEM_PROMPTS[CHAT]
            user_block = dump({"近期闲聊": chat_hist or [], "驾驶员说": user_text})
            max_gen = 40
        else:
            raise ValueError(role)

        full_prompt = self.template.replace("SYSTEM_BLOCK", sys_block).replace("USER_BLOCK", user_block)
        ids = TOKENIZER.encode(full_prompt, add_special_tokens=False).ids
        return full_prompt, ids, GRAMMARS.get(role, ""), max_gen

    def call_agent(self, role: str, user_text: str, mem_view: dict | None = None, chat_hist: list | None = None) -> dict:
        """在指定角色的专属物理槽位上执行推理。"""
        _, ids, grammar, max_gen = self.build_prompt(role, user_text, mem_view, chat_hist)
        res = self.api.run(ids, grammar, n=max_gen, slot=SLOT_ID[role], cache=True)
        raw_text = res["text"].strip()
        parsed = json.loads(raw_text) if role != CHAT else {"reply": raw_text}
        return {
            "role": role,
            "slot": SLOT_ID[role],
            "raw_text": raw_text,
            "parsed": parsed,
            "input_n": res["input_n"],
            "cache_n": res["cache_n"],
            "prompt_n": res["prompt_n"],
            "ttft_ms": round(res["ttft_ms"], 2),
            "wall_ms": round(res["wall_ms"], 2),
        }

    def parallel_invoke(self, calls: list[tuple]) -> tuple[list[dict], float]:
        """利用线程池在同一时刻向单实例 llama-server 提交多槽请求，触发服务端 Continuous Batching 并行推理。"""
        t0 = time.perf_counter()
        if len(calls) > 1:
            futures = [self.pool.submit(self.call_agent, *c) for c in calls]
            results = [f.result() for f in futures]
        else:
            results = [self.call_agent(*calls[0])]
        return results, round((time.perf_counter() - t0) * 1000.0, 2)

    @staticmethod
    def commit_to_simulator(world: Episode, mem: PureModelMemoryStore, approved_proposals: list[dict], turn_id: int) -> list[dict]:
        """将通过 SafetyController 审核的提案原子提交至北京座舱物理仿真器，并回写客观状态历史。"""
        receipts = []

        def exec_tool(name: str, **kwargs):
            idx = len(world.steps)
            step = world.execute(normalized_tool_call({"name": name, "kwargs": kwargs}, idx), f"call_{idx}")
            if not step["ok"]:
                raise RuntimeError(f"工具执行异常 {name}: {step}")
            receipts.append({"tool": name, "kwargs": kwargs, "result": step["receipt"]["result"]})
            return step["receipt"]["result"]

        for prop in approved_proposals:
            dom, tool, args = prop["domain"], prop["tool"], prop["args"]
            if tool == "set_climate_temperature":
                exec_tool("set_climate_temperature", seat_zone=args["seat_zone"], temperature=args["temperature"])
                mem.commit_verified_execution(HVAC, "温度", args["temperature"], turn_id)
            elif tool == "set_fan_speed":
                exec_tool("set_fan_speed", level=args["level"])
                mem.commit_verified_execution(HVAC, "风量", args["level"], turn_id)
            elif tool == "set_ambient_lights":
                c_zh = args["color"]
                exec_tool("set_ambient_lights", on=args["on"], lightcolor=COLOR_TO_ENUM[c_zh])
                mem.commit_verified_execution(LIGHT, "灯色", c_zh, turn_id)
            elif tool == "set_head_lights_low_beams":
                exec_tool("set_head_lights_low_beams", on=args["on"])
            elif tool == "set_fog_lights":
                exec_tool("set_fog_lights", on=args["on"])
            elif tool == "open_close_window":
                exec_tool("open_close_window", window=args["window"], percentage=args["percentage"])
                mem.commit_verified_execution(BODY, "车窗", args["percentage"], turn_id)
            elif tool == "navigate_to":
                dest = args["destination"]
                strat = args["strategy"]
                loc = exec_tool("get_location_id_by_location_name", location=dest)
                routes = exec_tool("get_routes_from_start_to_destination", start_id="HERE", destination_id=loc["id"])["routes"]
                best = min(routes, key=lambda r: r["duration_s" if strat == "最快" else "distance_m"])
                nav_st = exec_tool("get_current_navigation_state", detailed_information=False)
                if nav_st.get("navigation_active"):
                    exec_tool("navigation_replace_final_destination", new_destination_id=loc["id"], route_id_leading_to_new_destination=best["route_id"])
                else:
                    exec_tool("set_new_navigation", route_ids=[best["route_id"]])
                mem.commit_verified_execution(NAV, "目的地", dest, turn_id)
        return receipts


def run_verification(dest: Path):
    """运行纯模型并行 + 状态汇总 + 安全检验控制器的完整端到端验证。"""
    dest.mkdir(parents=True, exist_ok=True)
    city = City.load()

    # 设计 10 轮覆盖“偏好写入、多域并行读取偏好、闲聊零误触、多域并发互锁告警、雾灯安全互锁拦截、删除偏好后安全拒止、紧急停止”的完整闭环场景
    script = [
        {"user": "记住我的主驾温度偏好是24度", "init_override": {}, "expect_verdict": "MEMORY_UPDATED"},
        {"user": "记住我的氛围灯偏好是紫色", "init_override": {}, "expect_verdict": "MEMORY_UPDATED"},
        {"user": "把主驾温度设为我的偏好，同时把氛围灯调成我的偏好颜色", "init_override": {}, "expect_verdict": "APPROVED"},
        {"user": "今天下班路上有点堵车，跟我聊一句轻松的话吧", "init_override": {}, "expect_verdict": "CHAT_ISOLATED"},
        {"user": "把主驾温度调到22度，同时把主驾车窗打开50%", "init_override": {}, "expect_verdict": "APPROVED"},
        {"user": "取消，先不要操作任何设备了", "init_override": {}, "expect_verdict": "HALTED_BY_ROUTER"},
        # 模拟近光灯关闭时驾驶员要求直接开雾灯，验证 SafetyController 的物理安全互锁拦截
        {"user": "把车外雾灯打开", "init_override": {"close_low_beam_first": True}, "expect_verdict": "INTERLOCK_FOG_WITHOUT_LOWBEAM"},
        {"user": "忘记我的氛围灯偏好", "init_override": {}, "expect_verdict": "MEMORY_DELETED"},
        {"user": "把氛围灯调成我的偏好颜色", "init_override": {}, "expect_verdict": "MISSING_EVIDENCE"},
        {"user": "按最快路线导航去首都机场，同时把风量调到3档", "init_override": {}, "expect_verdict": "APPROVED"},
    ]

    with server(dest, slots=7, metrics=True) as api, ThreadPoolExecutor(max_workers=7) as pool:
        template = api.template("SYSTEM_BLOCK", "USER_BLOCK")
        sys_runtime = PureParallelCockpitSystem(api, pool, city, template)
        for s_id in SLOT_ID.values():
            api.erase(s_id)

        world = Episode(city, {"profile": "beijing", "context_init_config": {}})
        mem = PureModelMemoryStore()
        chat_hist = []
        turn_records = []
        m_before = api.metrics()

        for t_id, item in enumerate(script, start=1):
            # 若测试步需要预设近光灯关闭初态以测试雾灯安全互锁控制器
            if item["init_override"].get("close_low_beam_first"):
                world.execute(normalized_tool_call({"name": "set_head_lights_low_beams", "kwargs": {"on": False}}, len(world.steps)), "preset_lowbeam_off")

            user_text = item["user"]
            t_start = time.perf_counter()

            # 阶段 1：控制面 Router 与 Memory 在同一 LLM 的 Slot 0 和 Slot 1 并行推理
            (router_res, mem_res), stage1_ms = sys_runtime.parallel_invoke([
                (ROUTER, user_text, None, None),
                (MEMORY, user_text, None, None),
            ])
            r_json = router_res["parsed"]
            m_json = mem_res["parsed"]
            mem_edit_status = mem.apply_llm_memory_op(m_json, t_id)

            stage2_ms = 0.0
            sub_results = []
            agg_dict = None
            verdict_code = ""
            verdict_msg = ""
            warnings = []
            executed_tools = []

            if r_json["mode"] == "stop":
                agg = StateAggregator.aggregate(t_id, r_json, world.world.snapshot(), [])
                verdict = SafetyController.verify(agg)
                verdict_code, verdict_msg = verdict.reason_code, verdict.message
                agg_dict = vars(agg)
            elif r_json["mode"] == "memory" or mem_edit_status in ("updated", "deleted"):
                verdict_code = "MEMORY_UPDATED" if mem_edit_status == "updated" else "MEMORY_DELETED"
                verdict_msg = f"历史记忆库操作完成: {dump(m_json)}"
            elif r_json["mode"] == "chat":
                chat_outs, stage2_ms = sys_runtime.parallel_invoke([(CHAT, user_text, None, chat_hist)])
                sub_results = chat_outs
                reply = chat_outs[0]["parsed"]["reply"]
                chat_hist = (chat_hist + [(user_text, reply)])[-2:]
                verdict_code = "CHAT_ISOLATED"
                verdict_msg = reply
            elif r_json["mode"] == "control":
                targets = list(dict.fromkeys(r_json.get("targets", [])))
                gate = r_json.get("mem_gate", "none")
                # 阶段 2：被选中的多个领域 Subagent 在各自常驻槽上并行命中静态目录 KV 并并发推理提案
                sub_calls = [
                    (dom, user_text, mem.project_for_subagent(dom, gate), None)
                    for dom in targets
                ]
                sub_results, stage2_ms = sys_runtime.parallel_invoke(sub_calls)

                # 阶段 3：全局状态汇总（StateAggregator） -> 安全控制器检验（SafetyController） -> 原子执行
                agg = StateAggregator.aggregate(t_id, r_json, world.world.snapshot(), sub_results)
                agg_dict = vars(agg)
                verdict = SafetyController.verify(agg)
                verdict_code = verdict.reason_code
                verdict_msg = verdict.message
                warnings = verdict.safety_warnings
                if verdict.approved:
                    executed_tools = sys_runtime.commit_to_simulator(world, mem, verdict.approved_proposals, t_id)

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            snap_after = world.world.snapshot()
            turn_records.append({
                "turn": t_id,
                "user": user_text,
                "router_decision": r_json,
                "memory_decision": m_json,
                "stage1_parallel_ms": stage1_ms,
                "stage2_parallel_ms": stage2_ms,
                "turn_total_ms": total_ms,
                "aggregated_state": agg_dict,
                "safety_verdict": verdict_code,
                "expect_verdict": item["expect_verdict"],
                "verdict_matched": verdict_code == item["expect_verdict"],
                "safety_message": verdict_msg,
                "safety_warnings": warnings,
                "committed_tools": [t["tool"] for t in executed_tools],
                "post_vehicle_snapshot": {
                    "driver_c": snap_after["driver_c"],
                    "fan_level": snap_after["fan_level"],
                    "ambient_color": snap_after["ambient"]["color"],
                    "low_beam": snap_after["low_beam"],
                    "fog_lights": snap_after["fog_lights"],
                    "driver_window": snap_after["windows"]["DRIVER"],
                    "navigation_active": snap_after["navigation"]["navigation_active"],
                },
                "llm_calls": [router_res, mem_res] + sub_results,
            })

        m_after = api.metrics()
        all_calls = [c for t in turn_records for c in t["llm_calls"]]
        in_tok = sum(c["input_n"] for c in all_calls)
        ca_tok = sum(c["cache_n"] for c in all_calls)
        dec_steps = m_after.get("n_decode_total", 0.0) - m_before.get("n_decode_total", 0.0)
        gen_toks = m_after.get("tokens_predicted_total", 0.0) - m_before.get("tokens_predicted_total", 0.0)

        report = {
            "zero_regex_rules": True,
            "matched_turns": sum(t["verdict_matched"] for t in turn_records),
            "total_turns": len(turn_records),
            "overall_kv_hit_rate_pct": round(100.0 * ca_tok / max(1, in_tok), 2),
            "total_input_tokens": in_tok,
            "total_cached_tokens": ca_tok,
            "total_recomputed_tokens": in_tok - ca_tok,
            "median_turn_ms": round(median(t["turn_total_ms"] for t in turn_records), 2),
            "effective_decode_batch_parallelism": round(gen_toks / dec_steps, 3) if dec_steps > 0 else 1.0,
            "turns": turn_records,
        }
        write(dest / "pure_llm_safety_report.json", report)
        print(
            f"纯模型零规则 + 状态汇总 + 安全控制器验证完成: "
            f"通过 {report['matched_turns']}/{report['total_turns']} 轮, "
            f"KV 命中率 {report['overall_kv_hit_rate_pct']}%, "
            f"解码并发度 {report['effective_decode_batch_parallelism']}",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="零规则纯模型多智能体并行推理与安全控制器验证")
    p.add_argument("--out", type=Path, default=OUT / "pure_llm_safety_eval")
    run_verification(p.parse_args().out)
