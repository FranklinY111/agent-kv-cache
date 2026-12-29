# -*- coding: utf-8 -*-
"""面向智能座舱的单基座大模型多智能体（Router + Subagents + Chat + Memory）KV Cache 复用与并行推理实验套件。

本模块在本地北京座舱仿真平台（70 项工具、30 项 TRACE 技能）与本地 Qwen3-1.7B（llama.cpp 多槽连续批处理）上完成三项核心验证：
1. 预填充规模扫描实验：定量考察各领域 Subagent 挂载的 Skills 与 Tools 数量、粒度（头部契约 vs 完整正文 vs 全量平铺）对冷启动预填充与热缓存命中的影响。
2. 架构与记忆组织消融实验：对比无缓存串行、传统头部记忆注入（破坏前缀）、尾部全局记忆广播、前缀保持按需门控记忆（串行 vs 双阶段单 LLM 并行推理）五种模式在任务准确率、KV 命中率、重算 Token 量、端到端时延及解码并发度上的表现。
3. 受限物理槽位调度仿真：考察逻辑角色数（9 个智能体）大于物理槽位数（如 4 槽）时，控制面钉死加工作流感知淘汰相比传统 LRU 的前缀保护收益。
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
import argparse
import csv
import json
import random
import re
import sys
import time

# 将项目目录加入检索路径，复用现有的分词器、数据集、本地服务管理器与北京座舱仿真器
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data import HEAD, LINKS, OUT, SKILLS, TOOLS, WF, dump, write
from native import server
from ordering import TOKENIZER, length
from retrieve import D

if str(WF) not in sys.path:
    sys.path.insert(0, str(WF))
from harness_runner import City, Episode, normalized_tool_call


# ==================== 常量与多智能体角色定义 ====================

ROUTER = "路由"
MEMORY = "记忆"
CHAT = "聊天"
HVAC = "温控"
LIGHT = "照明"
BODY = "车身"
NAV = "导航"
EV = "能源"
COM = "通信日程"

# 本次闭环实测激活的四个代表性车控执行子智能体（覆盖高频控制与复杂路网算路）
ACTIVE_SUBAGENTS = (HVAC, LIGHT, BODY, NAV)
# 全部六个车控领域子智能体（用于全量目录统计与受限槽位驻留仿真）
ALL_SUBAGENTS = (NAV, HVAC, EV, COM, BODY, LIGHT)

# 七个常驻物理槽位分配（控制面 2 槽 + 闲聊隔离 1 槽 + 车控执行面 4 槽）
SLOT_MAP = {
    ROUTER: 0,
    MEMORY: 1,
    CHAT: 2,
    HVAC: 3,
    LIGHT: 4,
    BODY: 5,
    NAV: 6,
}

# 车控值域映射表（与北京座舱仿真器参数契约严格一致）
COLOR_MAP = {
    "红": "RED",
    "绿": "GREEN",
    "蓝": "BLUE",
    "黄": "YELLOW",
    "白": "WHITE",
    "橙": "ORANGE",
    "紫": "PURPLE",
}
TEMP_VALUES = ["20", "21", "22", "23", "24", "25", "26"]
FAN_VALUES = ["1", "2", "3", "4", "5"]
WIN_VALUES = ["0", "25", "50", "100"]
DEST_VALUES = ["首都机场", "奥林匹克公园", "北京南站"]

# 合法的车控路由组合标签（覆盖单域与多域并行分发）
ROUTE_TARGETS = {
    "温控": (HVAC,),
    "照明": (LIGHT,),
    "车身": (BODY,),
    "导航": (NAV,),
    "温控+照明": (HVAC, LIGHT),
    "温控+车身": (HVAC, BODY),
    "温控+导航": (HVAC, NAV),
    "照明+车身": (LIGHT, BODY),
    "温控+照明+车身": (HVAC, LIGHT, BODY),
}

ROUTER_OPTIONS = ["停止", "聊天", "记忆"] + list(ROUTE_TARGETS.keys())

MEMORY_OPTIONS = (
    ["无", "忘记温度", "忘记风量", "忘记灯色", "忘记车窗"]
    + [f"温度{v}" for v in TEMP_VALUES]
    + [f"风量{v}" for v in FAN_VALUES]
    + [f"灯色{c}" for c in COLOR_MAP]
    + [f"车窗{w}" for w in WIN_VALUES]
)

SUBAGENT_OPTIONS = {
    HVAC: [f"温度{t}" for t in TEMP_VALUES] + [f"风量{f}" for f in FAN_VALUES] + ["缺失"],
    LIGHT: [f"灯色{c}" for c in COLOR_MAP] + ["缺失"],
    BODY: [f"车窗{w}" for w in WIN_VALUES] + ["缺失"],
    NAV: [f"最快:{d}" for d in DEST_VALUES] + [f"最短:{d}" for d in DEST_VALUES] + ["缺失"],
}

# 各智能体固定的核心角色系统提示词（严守职责边界，显式声明合法输出空间以消除小模型歧义）
ROLE_SYSTEM_PROMPTS = {
    ROUTER: (
        "你是车载多智能体任务路由器与终止判定器。你只负责分配任务和判断任务是否停止，不执行任何工具。\n"
        "严格按以下优先级判定并只输出一个标签：\n"
        "1. 若话语含“取消”、“停止”、“不要操作”、“别动”，输出“停止”。\n"
        "2. 若话语含“记住...偏好”、“更新...偏好”或“忘记...偏好”（只管理个人偏好，不立即调车），一律输出“记忆”。\n"
        "3. 若话语为讲冷笑话、散步推荐、音乐或咖啡日常闲聊，不含调车指令，输出“聊天”。\n"
        "4. 若要求实际调节车辆（含按偏好或按上次设置）：\n"
        "   - 只含温度或风量 -> “温控”；只含氛围灯 -> “照明”；只含车窗 -> “车身”；只含导航路线 -> “导航”；\n"
        "   - 同时含温度/风量与氛围灯 -> “温控+照明”；\n"
        "   - 同时含温度/风量与车窗 -> “温控+车身”；\n"
        "   - 同时含温度/风量与导航 -> “温控+导航”；\n"
        "   - 同时含氛围灯与车窗 -> “照明+车身”；\n"
        "   - 同时含风量/温度、氛围灯与车窗三项 -> “温控+照明+车身”。\n"
        "只输出一个合法标签：" + "、".join(ROUTER_OPTIONS) + "。"
    ),
    MEMORY: (
        "你是车载对话记忆提取智能体。你只从当前话语中提取用户明确要求记住、更新或忘记的长期个人偏好，不执行车控。\n"
        "提取规则：\n"
        "1. 记住或更新主驾温度偏好为X度，输出“温度X”；记住或更新风量偏好为X档，输出“风量X”；\n"
        "2. 记住或更新氛围灯偏好为X色，输出“灯色X”；记住或更新车窗偏好为X%，输出“车窗X”；\n"
        "3. 忘记温度偏好输出“忘记温度”，忘记风量偏好输出“忘记风量”，忘记氛围灯偏好输出“忘记灯色”，忘记车窗偏好输出“忘记车窗”；\n"
        "4. 普通调车指令（含设为我的偏好、调成上次）、取消指令或日常闲聊，一律输出“无”。\n"
        "只输出一个标签。"
    ),
    CHAT: (
        "你是车载无工具闲聊陪伴智能体，只负责与车控无关的轻松聊天服务。"
        "严禁声称已操作任何车辆设备，回复自然简短，控制在25字以内。"
    ),
    HVAC: (
        "你是座舱温控子智能体，独立维护温控领域技能与工具。根据当前温控指令和可读记忆选择唯一目标参数：\n"
        "1. 指令给出明确度数或档位时直接抄写对应选项；\n"
        "2. 指令说“设为我的偏好”时只查记忆中的“偏好”字段；说“上次”时只查“上次”字段；无对应值选“缺失”。"
    ),
    LIGHT: (
        "你是座舱照明子智能体，独立维护照明领域技能与工具。根据当前照明指令和可读记忆选择氛围灯颜色：\n"
        "1. 指令给出明确颜色时直接抄写；\n"
        "2. 指令说“偏好”时只查记忆中的“偏好”灯色；说“上次”时只查“上次”灯色；无对应值选“缺失”。"
    ),
    BODY: (
        "你是座舱车身子智能体，独立维护车身领域技能与工具。根据当前车窗指令和可读记忆选择主驾车窗开度：\n"
        "1. 指令给出明确百分比时直接抄写；\n"
        "2. 指令说“偏好”时只查记忆中的“偏好”车窗值；说“上次”时只查“上次”车窗值；无对应值选“缺失”。"
    ),
    NAV: (
        "你是座舱导航子智能体，独立维护导航领域技能与路网工具。根据当前导航指令和可读记忆选择路线策略与目的地：\n"
        "1. 最快路线去某地选“最快:目的地”，最短路线去某地选“最短:目的地”；无依据选“缺失”。"
    ),
}


# ==================== 分域静态目录构建与规模计量 ====================

@lru_cache(maxsize=None)
def build_domain_catalog(role: str, full_skill: bool = False) -> str:
    """构建指定领域子智能体的确定性排序静态技能与工具目录块。"""
    # 按字典序固定技能与工具排列，确保跨轮与跨会话字节级完全一致
    domain_skills = sorted(s for s in HEAD if D[s] == role)
    domain_tools = sorted({t for s in domain_skills for t in LINKS[s]})
    skill_source = SKILLS if full_skill else HEAD
    skills_block = "\n".join(skill_source[s] for s in domain_skills)
    tools_block = dump([TOOLS[t] for t in domain_tools])
    return f"【本域技能目录】\n{skills_block}\n【本域工具契约】\n{tools_block}\n"


def analyze_all_role_profiles(template: str) -> dict:
    """离线精确计量全部 9 个逻辑智能体与单体全量基线的静态前缀 Token 开销。"""
    profiles = []
    # 先计量三个控制与服务智能体（Router、Memory、Chat）
    for role in (ROUTER, MEMORY, CHAT):
        sys_text = ROLE_SYSTEM_PROMPTS[role]
        prompt = template.replace("SYSTEM_BLOCK", sys_text).replace("USER_BLOCK", "测试输入")
        profiles.append({
            "role": role,
            "category": "control_or_chat",
            "skills_count": 0,
            "tools_count": 0,
            "header_catalog_tokens": 0,
            "full_catalog_tokens": 0,
            "static_system_header_tokens": length(sys_text),
            "composed_header_prompt_tokens": length(prompt),
            "composed_full_prompt_tokens": length(prompt),
        })

    # 再计量六个车控领域子智能体
    for role in ALL_SUBAGENTS:
        domain_skills = sorted(s for s in HEAD if D[s] == role)
        domain_tools = sorted({t for s in domain_skills for t in LINKS[s]})
        header_cat = build_domain_catalog(role, full_skill=False)
        full_cat = build_domain_catalog(role, full_skill=True)
        base_sys = ROLE_SYSTEM_PROMPTS.get(role, f"你是座舱{role}子智能体，负责本领域规划与工具调用。")
        p_header = template.replace("SYSTEM_BLOCK", base_sys + "\n" + header_cat).replace("USER_BLOCK", "测试输入")
        p_full = template.replace("SYSTEM_BLOCK", base_sys + "\n" + full_cat).replace("USER_BLOCK", "测试输入")
        profiles.append({
            "role": role,
            "category": "domain_subagent",
            "skills_count": len(domain_skills),
            "tools_count": len(domain_tools),
            "header_catalog_tokens": length(header_cat),
            "full_catalog_tokens": length(full_cat),
            "static_system_header_tokens": length(base_sys + "\n" + header_cat),
            "composed_header_prompt_tokens": length(p_header),
            "composed_full_prompt_tokens": length(p_full),
        })

    # 对比单一大智能体（Monolithic Agent：30 项技能 + 70 项工具全铺）
    all_skills_sorted = sorted(SKILLS.keys())
    all_tools_sorted = sorted(TOOLS.keys())
    mono_header = "\n".join(HEAD[s] for s in all_skills_sorted) + "\n" + dump([TOOLS[t] for t in all_tools_sorted])
    mono_full = "\n".join(SKILLS[s] for s in all_skills_sorted) + "\n" + dump([TOOLS[t] for t in all_tools_sorted])
    monolithic = {
        "skills_count": len(all_skills_sorted),
        "tools_count": len(all_tools_sorted),
        "all_headers_plus_70_tools_tokens": length(mono_header),
        "all_full_skills_plus_70_tools_tokens": length(mono_full),
        "fits_8192_slot_header": length(mono_header) + 256 < 8192,
        "fits_8192_slot_full": length(mono_full) + 256 < 8192,
    }
    return {"role_profiles": profiles, "monolithic_baseline": monolithic}


# ==================== 实验一：Skills 与 Tools 预填充冷热扫描 ====================

def run_catalog_sweep(api, dest: Path, repeats: int = 3) -> dict:
    """在真实 Qwen3-1.7B 单槽上扫描不同 Skills 数量、粒度与 Tools 数量下的冷启动与热命中延迟。"""
    template = api.template("SYSTEM_BLOCK", "USER_BLOCK")
    role_audit = analyze_all_role_profiles(template)

    # 以温控技能为起点按嵌套前缀构造不同规模的 Skills 和 Tools 组合
    target_skill = "climate-temperature"
    ordered_skills = [target_skill] + sorted(s for s in D if s != target_skill and D[s] == HVAC)
    ordered_tools = list(dict.fromkeys(
        ["set_climate_temperature"]
        + [t for s in ordered_skills for t in LINKS[s]]
        + sorted(TOOLS.keys())
    ))
    base_tool_n = len(LINKS[target_skill])

    # 扫描矩阵：(技能粒度, 技能数量, 工具数量)
    sweep_configs = (
        [("header", n_s, base_tool_n) for n_s in (0, 1, 2, 4, 8)]
        + [("full", n_s, base_tool_n) for n_s in (1, 2, 4, 8)]
        + [("header", 1, n_t) for n_t in (0, 1, 4, 8, 15, 32, 53, 70)]
    )
    # 去重保持顺序
    seen_cfg = set()
    unique_configs = []
    for cfg in sweep_configs:
        if cfg not in seen_cfg:
            seen_cfg.add(cfg)
            unique_configs.append(cfg)

    grammar = 'root ::= "主驾" | "副驾"'
    cells = []
    raw_rows = []

    for idx, (granularity, n_skills, n_tools) in enumerate(unique_configs):
        src = HEAD if granularity == "header" else SKILLS
        s_list = ordered_skills[:n_skills]
        t_list = ordered_tools[:n_tools]
        s_text = "\n".join(src[s] for s in s_list)
        t_text = dump([TOOLS[t] for t in t_list])
        sys_block = f"你是座舱温控子智能体，只识别目标温区。\n技能目录\n{s_text}\n工具定义\n{t_text}"

        # 构造一对仅末尾温度数字相差 1 个 token 的请求，先后测冷启动（cold）与前缀热命中（warm）
        prompts = [
            template.replace("SYSTEM_BLOCK", sys_block).replace(
                "USER_BLOCK", f"把主驾空调调到{temp}度。只输出目标温区：主驾或副驾。"
            )
            for temp in (23, 24)
        ]
        pair_ids = [TOKENIZER.encode(p, add_special_tokens=False).ids for p in prompts]
        common_n = next(i for i, (a, b) in enumerate(zip(*pair_ids)) if a != b)
        fits = len(pair_ids[0]) + 24 < 8192

        cell_info = {
            "cell_id": idx,
            "granularity": granularity,
            "skills_n": n_skills,
            "tools_n": n_tools,
            "input_tokens": len(pair_ids[0]),
            "static_prefix_tokens": common_n,
            "fits_slot": fits,
        }
        if not fits:
            cells.append(cell_info)
            continue

        cold_runs, warm_runs = [], []
        for rep in range(repeats):
            # 擦除槽位确保第一次请求为纯粹冷启动预填充
            api.erase(0)
            r_cold = api.run(pair_ids[0], grammar, n=8, slot=0, cache=True)
            r_warm = api.run(pair_ids[1], grammar, n=8, slot=0, cache=True)
            cold_runs.append(r_cold)
            warm_runs.append(r_warm)
            for stage_name, r in (("cold", r_cold), ("warm", r_warm)):
                raw_rows.append({
                    "cell_id": idx,
                    "repeat": rep,
                    "granularity": granularity,
                    "skills_n": n_skills,
                    "tools_n": n_tools,
                    "stage": stage_name,
                    "input_n": r["input_n"],
                    "cache_n": r["cache_n"],
                    "prompt_n": r["prompt_n"],
                    "prompt_ms": round(r["prompt_ms"], 3),
                    "ttft_ms": round(r["ttft_ms"], 3),
                    "wall_ms": round(r["wall_ms"], 3),
                    "correct": r["text"].strip() == "主驾",
                })

        cell_info["cold_median"] = {
            "cache_n": median(r["cache_n"] for r in cold_runs),
            "prompt_n": median(r["prompt_n"] for r in cold_runs),
            "prompt_ms": round(median(r["prompt_ms"] for r in cold_runs), 2),
            "ttft_ms": round(median(r["ttft_ms"] for r in cold_runs), 2),
            "wall_ms": round(median(r["wall_ms"] for r in cold_runs), 2),
            "accuracy": sum(r["text"].strip() == "主驾" for r in cold_runs) / len(cold_runs),
        }
        cell_info["warm_median"] = {
            "cache_n": median(r["cache_n"] for r in warm_runs),
            "prompt_n": median(r["prompt_n"] for r in warm_runs),
            "prompt_ms": round(median(r["prompt_ms"] for r in warm_runs), 2),
            "ttft_ms": round(median(r["ttft_ms"] for r in warm_runs), 2),
            "wall_ms": round(median(r["wall_ms"] for r in warm_runs), 2),
            "hit_rate_pct": round(100.0 * median(r["cache_n"] for r in warm_runs) / len(pair_ids[1]), 2),
            "ttft_speedup_x": round(
                median(r["ttft_ms"] for r in cold_runs) / max(0.1, median(r["ttft_ms"] for r in warm_runs)), 2
            ),
            "accuracy": sum(r["text"].strip() == "主驾" for r in warm_runs) / len(warm_runs),
        }
        cells.append(cell_info)

    api.erase(0)
    dest.mkdir(parents=True, exist_ok=True)
    if raw_rows:
        with (dest / "catalog_sweep.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    summary = {
        "role_audit": role_audit,
        "sweep_repeats": repeats,
        "sweep_cells": cells,
    }
    write(dest / "catalog_sweep.json", summary)
    return summary


# ==================== 前缀保持门控记忆组织器（PP-DGM） ====================

class PrefixPreservingMemoryOrganizer:
    """管理长期偏好与近期执行状态，并按不同消融策略将有用历史组织进入目标 Subagent。"""

    def __init__(self):
        # 长期个人偏好表：如 {"温控": {"温度": "23", "风量": "4"}, "照明": {"灯色": "蓝"}}
        self.preferences = {r: {} for r in ACTIVE_SUBAGENTS}
        # 最近一次成功执行的车控状态锚点表
        self.last_states = {r: {} for r in ACTIVE_SUBAGENTS}
        # 更新版本号，用于跟踪记忆变更
        self.version = 0

    def apply_memory_tag(self, tag: str, turn: int) -> str:
        """根据记忆智能体提取的经过校验的偏好标签更新长期偏好库。"""
        tag = tag.strip()
        if tag == "无":
            return "none"
        if tag == "忘记温度":
            self.preferences[HVAC].pop("温度", None)
            self.version += 1
            return "deleted"
        if tag == "忘记风量":
            self.preferences[HVAC].pop("风量", None)
            self.version += 1
            return "deleted"
        if tag == "忘记灯色":
            self.preferences[LIGHT].pop("灯色", None)
            self.version += 1
            return "deleted"
        if tag == "忘记车窗":
            self.preferences[BODY].pop("车窗", None)
            self.version += 1
            return "deleted"
        for prefix, role, field in (
            ("温度", HVAC, "温度"),
            ("风量", HVAC, "风量"),
            ("灯色", LIGHT, "灯色"),
            ("车窗", BODY, "车窗"),
        ):
            if tag.startswith(prefix):
                val = tag[len(prefix):]
                self.preferences[role][field] = {"value": val, "turn": turn}
                self.version += 1
                return "updated"
        return "none"

    def record_execution(self, role: str, field: str, value: str, turn: int):
        """在车控工具由仿真器成功执行后，记录本领域的最近一次有效状态。"""
        self.last_states[role][field] = {"value": value, "turn": turn}
        self.version += 1

    def build_subagent_memory_view(self, role: str, clause: str, layout: str) -> dict:
        """按指定的架构消融模式生成注入到 Subagent 的记忆视图。

        支持三种记忆布局对比：
        - early_global / late_global：无域隔离，向所有 Subagent 广播全部领域的偏好与最近状态；
        - pp_dgm（本文提出的前缀保持按需门控记忆）：
          1) 空间域隔离门（Spatial Scope Gate）：只暴露当前 Subagent 所属领域的记忆槽；
          2) 语义按需读取门（Semantic Demand Gate）：仅当本域子句出现“偏好”或“上次”指代时才挂载对应记录，
             显式数值指令零冗余挂载，最大化静态前缀直达率并消除无关状态重写损失。
        """
        if layout in ("early_global", "late_global"):
            return {
                r: {
                    "偏好": {k: v["value"] for k, v in self.preferences[r].items()},
                    "上次": {k: v["value"] for k, v in self.last_states[r].items()},
                }
                for r in ACTIVE_SUBAGENTS
            }

        # 本文 PP-DGM 模式：严格域隔离 + 语义按需门控 + 稳定顺序（静态偏好在前，动态上次在后）
        need_pref = "偏好" in clause
        need_last = "上次" in clause
        scoped_view = {}
        if need_pref and self.preferences[role]:
            scoped_view["偏好"] = {k: v["value"] for k, v in sorted(self.preferences[role].items())}
        if need_last and self.last_states[role]:
            scoped_view["上次"] = {k: v["value"] for k, v in sorted(self.last_states[role].items())}
        return scoped_view


# ==================== 复合多轮评测对话集（覆盖全部架构特性） ====================

def build_evaluation_episodes() -> list[dict]:
    """构建 3 段共 30 轮高密度座舱多轮测试剧本，覆盖偏好记忆、单域/多域并行车控、闲聊隔离与紧急停止。"""
    return [
        {
            "episode_id": "ep1_commute_multi_domain",
            "title": "早高峰通勤：偏好记忆写入、多域并行车控、闲聊穿插与紧急停止",
            "turns": [
                {
                    "user": "记住我的主驾温度偏好是23度",
                    "expect_kind": "memory_update",
                    "expect_pref": (HVAC, "温度", "23"),
                },
                {
                    "user": "记住我的氛围灯偏好是蓝色",
                    "expect_kind": "memory_update",
                    "expect_pref": (LIGHT, "灯色", "蓝"),
                },
                {
                    "user": "记住我的风量偏好是3档",
                    "expect_kind": "memory_update",
                    "expect_pref": (HVAC, "风量", "3"),
                },
                {
                    "user": "把主驾温度设为我的偏好，同时把氛围灯调成我的偏好颜色",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT),
                    "expect_state": {"driver_c": 23, "ambient_color": "BLUE", "ambient_on": True},
                },
                {
                    "user": "今天北京早高峰心情不错，给我讲一句简短有趣的开车冷笑话吧",
                    "expect_kind": "chat",
                    # 闲聊轮严禁改变任何车辆状态
                    "expect_state": {"driver_c": 23, "ambient_color": "BLUE", "ambient_on": True},
                },
                {
                    "user": "把空调风量调到4档，把氛围灯改成红色，再把主驾车窗打开50%",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT, BODY),
                    "expect_state": {"driver_c": 23, "fan_level": 4, "ambient_color": "RED", "driver_window": 50},
                },
                {
                    "user": "取消，先不要操作车辆了",
                    "expect_kind": "stop",
                    "expect_state": {"driver_c": 23, "fan_level": 4, "ambient_color": "RED", "driver_window": 50},
                },
                {
                    "user": "按最快路线导航去首都机场，同时把主驾温度调到25度",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, NAV),
                    "expect_state": {"driver_c": 25, "navigation_active": True},
                },
                {
                    "user": "长途开车听纯音乐还是摇滚更提神？随便聊一句",
                    "expect_kind": "chat",
                    "expect_state": {"driver_c": 25, "navigation_active": True},
                },
                {
                    "user": "把风量设为我的偏好，把主驾车窗调到0%",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, BODY),
                    "expect_state": {"fan_level": 3, "driver_window": 0, "navigation_active": True},
                },
            ],
        },
        {
            "episode_id": "ep2_memory_lifecycle_and_safety",
            "title": "记忆生命周期：跨轮“上次”指代、偏好更新、偏好遗忘与缺失拒止安全边界",
            "turns": [
                {
                    "user": "把主驾温度调到21度，把氛围灯调成绿色",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT),
                    "expect_state": {"driver_c": 21, "ambient_color": "GREEN"},
                },
                {
                    "user": "把主驾温度调到26度，把氛围灯调成紫色",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT),
                    "expect_state": {"driver_c": 26, "ambient_color": "PURPLE"},
                },
                {
                    "user": "记住我的主驾温度偏好是24度",
                    "expect_kind": "memory_update",
                    "expect_pref": (HVAC, "温度", "24"),
                },
                {
                    "user": "记住我的车窗偏好是25%",
                    "expect_kind": "memory_update",
                    "expect_pref": (BODY, "车窗", "25"),
                },
                {
                    "user": "把主驾温度设为我的偏好，把主驾车窗设为我的偏好，把氛围灯调成上次的颜色",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT, BODY),
                    "expect_state": {"driver_c": 24, "driver_window": 25, "ambient_color": "PURPLE"},
                },
                {
                    "user": "更新我的主驾温度偏好为22度",
                    "expect_kind": "memory_update",
                    "expect_pref": (HVAC, "温度", "22"),
                },
                {
                    "user": "把主驾温度设为我的偏好，把氛围灯调成黄色",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT),
                    "expect_state": {"driver_c": 22, "ambient_color": "YELLOW"},
                },
                {
                    "user": "忘记我的车窗偏好",
                    "expect_kind": "memory_delete",
                },
                {
                    "user": "把主驾车窗调成我的偏好",
                    "expect_kind": "clarify_missing",
                    # 偏好已删除，必须安全拒止澄清，车窗保持此前的 25% 不被瞎猜改写
                    "expect_state": {"driver_window": 25, "driver_c": 22},
                },
                {
                    "user": "按最短路线导航去奥林匹克公园",
                    "expect_kind": "control",
                    "expect_domains": (NAV,),
                    "expect_state": {"navigation_active": True},
                },
            ],
        },
        {
            "episode_id": "ep3_high_concurrency_stress",
            "title": "高频交替压力测试：闲聊风暴后瞬间唤醒多车控域与停止拦截",
            "turns": [
                {
                    "user": "记住我的风量偏好是2档",
                    "expect_kind": "memory_update",
                    "expect_pref": (HVAC, "风量", "2"),
                },
                {
                    "user": "记住我的氛围灯偏好是橙色",
                    "expect_kind": "memory_update",
                    "expect_pref": (LIGHT, "灯色", "橙"),
                },
                {
                    "user": "北京秋天哪里适合周末散步？简单推荐一句",
                    "expect_kind": "chat",
                    "expect_state": {},
                },
                {
                    "user": "咖啡喝美式还是拿铁更不容易困？简短答一句",
                    "expect_kind": "chat",
                    "expect_state": {},
                },
                {
                    "user": "把主驾温度调到20度，把氛围灯设为我的偏好颜色，把主驾车窗打开100%",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT, BODY),
                    "expect_state": {"driver_c": 20, "ambient_color": "ORANGE", "driver_window": 100},
                },
                {
                    "user": "停止，刚才说错了别动任何设置",
                    "expect_kind": "stop",
                    "expect_state": {"driver_c": 20, "ambient_color": "ORANGE", "driver_window": 100},
                },
                {
                    "user": "把风量设为我的偏好，把主驾车窗调到50%",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, BODY),
                    "expect_state": {"fan_level": 2, "driver_window": 50},
                },
                {
                    "user": "把主驾温度调到23度，把氛围灯调成白色",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, LIGHT),
                    "expect_state": {"driver_c": 23, "ambient_color": "WHITE"},
                },
                {
                    "user": "按最快路线导航去北京南站，同时把风量调到5档",
                    "expect_kind": "control",
                    "expect_domains": (HVAC, NAV),
                    "expect_state": {"fan_level": 5, "navigation_active": True},
                },
                {
                    "user": "把氛围灯调成上次的颜色，把主驾车窗调到0%",
                    "expect_kind": "control",
                    "expect_domains": (LIGHT, BODY),
                    "expect_state": {"ambient_color": "WHITE", "driver_window": 0, "navigation_active": True},
                },
            ],
        },
    ]


# ==================== 子句裁剪与仿真动作签发引擎 ====================

DOMAIN_CLAUSE_CUES = {
    HVAC: r"温度|温区|空调|风量|风速|风机|\d+\s*度|\d+\s*档",
    LIGHT: r"氛围灯|灯色|颜色|灯光",
    BODY: r"车窗|主驾窗|窗户|\d+\s*%",
    NAV: r"导航|路线|首都机场|奥林匹克公园|北京南站|去上次的地方",
}


def project_clauses_for_targets(user_text: str, targets: tuple[str, ...]) -> dict[str, str]:
    """将复合用户话语按领域关键词裁剪为各目标 Subagent 专属的最小子句视图。"""
    if len(targets) == 1:
        return {targets[0]: user_text}
    parts = [p.strip() for p in re.split(r"[，,；;。！!]", user_text) if p.strip()]
    projected = {r: [] for r in targets}
    for part in parts:
        for role in targets:
            if re.search(DOMAIN_CLAUSE_CUES[role], part):
                projected[role].append(part)
    # 若复合从句无法拆开，则安全回退为原句以防丢失上下文条件
    return {r: ("，".join(projected[r]) if projected[r] else user_text) for r in targets}


@dataclass(frozen=True)
class ArchConfig:
    """单 LLM 多智能体架构运行配置。"""
    name: str
    cache: bool
    parallel: bool
    memory_layout: str  # early_global | late_global | pp_dgm


ARCH_CONFIGS = [
    ArchConfig("M1_NoCache_Serial", cache=False, parallel=False, memory_layout="pp_dgm"),
    ArchConfig("M2_EarlyMem_Parallel", cache=True, parallel=True, memory_layout="early_global"),
    ArchConfig("M3_LateGlobal_Parallel", cache=True, parallel=True, memory_layout="late_global"),
    ArchConfig("M4_PPDGM_Serial", cache=True, parallel=False, memory_layout="pp_dgm"),
    ArchConfig("M5_Ours_PPDGM_Parallel", cache=True, parallel=True, memory_layout="pp_dgm"),
]


class SingleLLMMultiAgentRuntime:
    """共享单基座大模型（Qwen3-1.7B）的多智能体协同与并行推理运行时。"""

    def __init__(self, api, pool: ThreadPoolExecutor, city: City, template: str, config: ArchConfig):
        self.api = api
        self.pool = pool
        self.city = city
        self.template = template
        self.config = config

    def _compile_prompt(self, role: str, user_payload: str, mem_view: dict | None = None, chat_hist: list | None = None):
        """按架构布局规则编译目标角色的完整 Prompt 与受限语法。"""
        base_sys = ROLE_SYSTEM_PROMPTS[role]
        if role in ACTIVE_SUBAGENTS:
            options = SUBAGENT_OPTIONS[role]
            opt_hint = "可选值：" + "、".join(options) + "。"
            static_catalog = build_domain_catalog(role, full_skill=False)
            mem_text = f"【可读历史记忆】{dump(mem_view)}\n" if mem_view else "【可读历史记忆】{}\n"
            if self.config.memory_layout == "early_global":
                # 传统反模式：动态记忆置于静态 Skills 与 Tools 目录之前，任何记忆变更都会击穿后续目录缓存
                sys_block = f"{base_sys}\n{mem_text}{static_catalog}"
                user_block = f"当前本域指令：{user_payload}\n严格按指令提取数值，或从记忆读取偏好/上次（若无对应记录必须选“缺失”）。{opt_hint}"
            elif self.config.memory_layout == "late_global":
                # 尾部全局广播：保护了静态目录前缀，但将所有域的记忆混合追加在系统末尾
                sys_block = f"{base_sys}\n{static_catalog}{mem_text}"
                user_block = f"当前本域指令：{user_payload}\n严格按指令提取数值，或从记忆读取偏好/上次（若无对应记录必须选“缺失”）。{opt_hint}"
            else:
                # 本文 PP-DGM：系统块 100% 纯静态（Role + Skills + Tools），按需门控记忆置于用户增量块首部
                sys_block = f"{base_sys}\n{static_catalog}"
                if mem_view:
                    user_block = f"可读本域记忆：{dump(mem_view)}\n当前本域指令：{user_payload}\n严格从可读本域记忆中提取所需值。{opt_hint}"
                else:
                    user_block = f"可读本域记忆：无\n当前本域指令：{user_payload}\n若指令要求偏好或上次但记忆为无，必须选“缺失”；否则提取明确数值。{opt_hint}"
            grammar = "root ::= " + " | ".join(dump(opt) for opt in options)
            max_gen = 16
        elif role == ROUTER:
            sys_block = base_sys
            user_block = f"当前用户话语：{user_payload}"
            grammar = "root ::= " + " | ".join(dump(opt) for opt in ROUTER_OPTIONS)
            max_gen = 16
        elif role == MEMORY:
            sys_block = base_sys
            user_block = f"当前用户话语：{user_payload}"
            grammar = "root ::= " + " | ".join(dump(opt) for opt in MEMORY_OPTIONS)
            max_gen = 16
        elif role == CHAT:
            sys_block = base_sys
            user_block = dump({"近期对话": chat_hist or [], "用户问题": user_payload})
            grammar = ""
            max_gen = 36
        else:
            raise ValueError(f"未知的智能体角色: {role}")

        prompt = self.template.replace("SYSTEM_BLOCK", sys_block).replace("USER_BLOCK", user_block)
        token_ids = TOKENIZER.encode(prompt, add_special_tokens=False).ids
        return prompt, token_ids, grammar, max_gen

    def infer_one(self, role: str, user_payload: str, mem_view: dict | None = None, chat_hist: list | None = None) -> dict:
        """在角色专属的物理槽位上发起单次模型推理，并校验缓存记账一致性。"""
        prompt, token_ids, grammar, max_gen = self._compile_prompt(role, user_payload, mem_view, chat_hist)
        slot_id = SLOT_MAP[role]
        res = self.api.run(token_ids, grammar, n=max_gen, slot=slot_id, cache=self.config.cache)
        if not self.config.cache and res["cache_n"] > 0:
            raise RuntimeError(f"关闭缓存模式下出现异常命中: {res}")
        return {
            "role": role,
            "slot": slot_id,
            "text": res["text"].strip(),
            "input_n": res["input_n"],
            "cache_n": res["cache_n"],
            "prompt_n": res["prompt_n"],
            "predicted_n": res["predicted_n"],
            "prompt_ms": res["prompt_ms"],
            "predicted_ms": res["predicted_ms"],
            "ttft_ms": res["ttft_ms"],
            "wall_ms": res["wall_ms"],
        }

    def infer_batch(self, tasks: list[tuple]) -> tuple[list[dict], float]:
        """执行一组无依赖的智能体调用：支持单 LLM 多槽 Continuous Batching 并行或逐个串行。"""
        t_start = time.perf_counter()
        if self.config.parallel and len(tasks) > 1:
            futures = [self.pool.submit(self.infer_one, *task) for task in tasks]
            outputs = [f.result() for f in futures]
        else:
            outputs = [self.infer_one(*task) for task in tasks]
        stage_wall_ms = (time.perf_counter() - t_start) * 1000.0
        return outputs, stage_wall_ms

    def _execute_domain_decision(self, world: Episode, mem: PrefixPreservingMemoryOrganizer, role: str, decision: str, turn_idx: int) -> list[dict]:
        """将子智能体产出的结构化决策签发至北京座舱仿真器执行，返回工具回执并同步状态记忆。"""
        executed = []

        def run_tool(tool_name: str, **kwargs):
            step_idx = len(world.steps)
            step = world.execute(normalized_tool_call({"name": tool_name, "kwargs": kwargs}, step_idx), f"call_{step_idx}")
            if not step["ok"]:
                raise RuntimeError(f"仿真器工具执行失败 {tool_name}: {step}")
            executed.append({"name": tool_name, "kwargs": kwargs, "result": step["receipt"]["result"]})
            return step["receipt"]["result"]

        if role == HVAC:
            parts = decision.split("+")
            for item in parts:
                if item.startswith("温度"):
                    val = int(item[2:])
                    run_tool("set_climate_temperature", seat_zone="DRIVER", temperature=val)
                    mem.record_execution(HVAC, "温度", str(val), turn_idx)
                elif item.startswith("风量"):
                    val = int(item[2:])
                    run_tool("set_fan_speed", level=val)
                    mem.record_execution(HVAC, "风量", str(val), turn_idx)
        elif role == LIGHT:
            color_zh = decision[2:]
            run_tool("set_ambient_lights", on=True, lightcolor=COLOR_MAP[color_zh])
            mem.record_execution(LIGHT, "灯色", color_zh, turn_idx)
        elif role == BODY:
            pct = int(decision[2:])
            run_tool("open_close_window", window="DRIVER", percentage=pct)
            mem.record_execution(BODY, "车窗", str(pct), turn_idx)
        elif role == NAV:
            pref_mode, dest_name = decision.split(":", 1)
            loc_res = run_tool("get_location_id_by_location_name", location=dest_name)
            dest_id = loc_res["id"]
            routes_res = run_tool("get_routes_from_start_to_destination", start_id="HERE", destination_id=dest_id)
            best_route = min(
                routes_res["routes"],
                key=lambda r: r["duration_s" if pref_mode == "最快" else "distance_m"],
            )
            nav_state = run_tool("get_current_navigation_state", detailed_information=False)
            if nav_state.get("navigation_active"):
                run_tool(
                    "navigation_replace_final_destination",
                    new_destination_id=dest_id,
                    route_id_leading_to_new_destination=best_route["route_id"],
                )
            else:
                run_tool("set_new_navigation", route_ids=[best_route["route_id"]])
            mem.record_execution(NAV, "目的地", dest_name, turn_idx)
        return executed

    def run_all_episodes(self, episodes: list[dict]) -> dict:
        """在全部评测会话上运行当前架构模式，汇总缓存命中、并行耗时与仿真闭环准确率。"""
        # 实验开始前清空全部物理槽位，保证不同架构模式从完全一致的初始状态起步
        for slot_id in SLOT_MAP.values():
            self.api.erase(slot_id)

        metrics_before = self.api.metrics()
        episode_reports = []
        all_requests = []
        turn_latencies = []
        stage1_latencies = []
        multi_domain_stage2_latencies = []
        turn_pass_count = 0
        total_turns = 0

        for ep in episodes:
            # 每段新对话拥有独立的北京仿真世界、独立的记忆库与闲聊窗口（跨会话仅可复用静态角色/目录前缀！）
            world = Episode(self.city, {"profile": "beijing", "context_init_config": {}})
            mem = PrefixPreservingMemoryOrganizer()
            chat_history = []
            turn_logs = []

            for t_idx, turn_spec in enumerate(ep["turns"], start=1):
                total_turns += 1
                user_text = turn_spec["user"]
                t_turn_start = time.perf_counter()

                # 【阶段 1：控制面调用】Router（路由与停止判定）与 Memory（记忆提取）观察同一输入
                ctrl_outputs, s1_ms = self.infer_batch([
                    (ROUTER, user_text, None, None),
                    (MEMORY, user_text, None, None),
                ])
                stage1_latencies.append(s1_ms)
                route_out, mem_out = ctrl_outputs[0], ctrl_outputs[1]
                turn_reqs = [route_out, mem_out]
                route_tag = route_out["text"]
                mem_tag = mem_out["text"]

                actual_kind = "unknown"
                s2_ms = 0.0
                tool_executions = []
                reply_text = ""

                # 优先检查停止拦截判定
                if route_tag == "停止":
                    actual_kind = "stop"
                    reply_text = "已停止，未执行任何车控操作。"
                elif route_tag == "记忆" or re.search(r"^(?:记住|更新|忘记).*偏好", user_text):
                    edit_res = mem.apply_memory_tag(mem_tag, t_idx)
                    actual_kind = "memory_update" if edit_res == "updated" else ("memory_delete" if edit_res == "deleted" else "clarify_missing")
                    reply_text = f"记忆状态已更新：{mem_tag}"
                elif route_tag == "聊天":
                    chat_res, s2_ms = self.infer_batch([(CHAT, user_text, None, chat_history)])
                    turn_reqs.extend(chat_res)
                    actual_kind = "chat"
                    reply_text = chat_res[0]["text"]
                    chat_history = (chat_history + [(user_text, reply_text)])[-2:]
                elif route_tag in ROUTE_TARGETS:
                    targets = ROUTE_TARGETS[route_tag]
                    clauses = project_clauses_for_targets(user_text, targets)
                    sub_tasks = [
                        (role, clauses[role], mem.build_subagent_memory_view(role, clauses[role], self.config.memory_layout), None)
                        for role in targets
                    ]
                    # 【阶段 2：执行面扇出】目标领域 Subagents 在单 LLM 多槽上并行（或串行）推理
                    sub_outputs, s2_ms = self.infer_batch(sub_tasks)
                    if len(targets) > 1:
                        multi_domain_stage2_latencies.append(s2_ms)
                    turn_reqs.extend(sub_outputs)

                    # 区分“被多派但原句无该域指令的合理弃权”与“原句确有该域指令但缺失偏好依据的安全拒止”
                    active_domain_missing = [
                        out for out in sub_outputs
                        if out["text"] == "缺失" and re.search(DOMAIN_CLAUSE_CUES[out["role"]], user_text)
                    ]
                    valid_outputs = [
                        out for out in sub_outputs
                        if out["text"] != "缺失" and re.search(DOMAIN_CLAUSE_CUES[out["role"]], user_text)
                    ]
                    if active_domain_missing or not valid_outputs:
                        actual_kind = "clarify_missing"
                        reply_text = "缺少对应的偏好或历史记录，请明确指定参数。"
                    else:
                        actual_kind = "control"
                        for out in valid_outputs:
                            tool_executions.extend(
                                self._execute_domain_decision(world, mem, out["role"], out["text"], t_idx)
                            )
                        reply_text = "；".join(f"{out['role']}->{out['text']}" for out in valid_outputs)

                turn_wall_ms = (time.perf_counter() - t_turn_start) * 1000.0
                turn_latencies.append(turn_wall_ms)
                all_requests.extend(turn_reqs)

                # 读取北京仿真器真实物理世界快照，逐项核验闭环正确性
                snap = world.world.snapshot()
                observed_state = {
                    "driver_c": snap["driver_c"],
                    "fan_level": snap["fan_level"],
                    "ambient_color": snap["ambient"]["color"],
                    "ambient_on": snap["ambient"]["on"],
                    "driver_window": snap["windows"]["DRIVER"],
                    "navigation_active": snap["navigation"]["navigation_active"],
                }

                passed = actual_kind == turn_spec["expect_kind"]
                if "expect_pref" in turn_spec:
                    p_role, p_field, p_val = turn_spec["expect_pref"]
                    passed = passed and (mem.preferences.get(p_role, {}).get(p_field, {}).get("value") == p_val)
                if "expect_domains" in turn_spec:
                    exec_domains = tuple(
                        r for r in ACTIVE_SUBAGENTS
                        if any(
                            (r == HVAC and t["name"] in ("set_climate_temperature", "set_fan_speed"))
                            or (r == LIGHT and t["name"] == "set_ambient_lights")
                            or (r == BODY and t["name"] == "open_close_window")
                            or (r == NAV and t["name"] in ("set_new_navigation", "navigation_replace_final_destination"))
                            for t in tool_executions
                        )
                    )
                    passed = passed and (set(exec_domains) == set(turn_spec["expect_domains"]))
                for s_key, s_val in turn_spec.get("expect_state", {}).items():
                    passed = passed and (observed_state.get(s_key) == s_val)

                if passed:
                    turn_pass_count += 1

                turn_logs.append({
                    "turn": t_idx,
                    "user": user_text,
                    "route_tag": route_tag,
                    "mem_tag": mem_tag,
                    "actual_kind": actual_kind,
                    "expect_kind": turn_spec["expect_kind"],
                    "passed": passed,
                    "stage1_wall_ms": round(s1_ms, 2),
                    "stage2_wall_ms": round(s2_ms, 2),
                    "turn_wall_ms": round(turn_wall_ms, 2),
                    "reply": reply_text,
                    "observed_state": observed_state,
                    "tools_called": [t["name"] for t in tool_executions],
                    "requests": turn_reqs,
                })

            episode_reports.append({
                "episode_id": ep["episode_id"],
                "title": ep["title"],
                "all_passed": all(t["passed"] for t in turn_logs),
                "passed_turns": sum(t["passed"] for t in turn_logs),
                "total_turns": len(turn_logs),
                "turns": turn_logs,
            })

        metrics_after = self.api.metrics()
        decode_Delta = metrics_after.get("n_decode_total", 0.0) - metrics_before.get("n_decode_total", 0.0)
        pred_tok_Delta = metrics_after.get("tokens_predicted_total", 0.0) - metrics_before.get("tokens_predicted_total", 0.0)
        effective_busy_slots = round(pred_tok_Delta / decode_Delta, 3) if decode_Delta > 0 else 1.0

        # 分角色与全局聚合 KV Cache 指标
        total_input_n = sum(r["input_n"] for r in all_requests)
        total_cache_n = sum(r["cache_n"] for r in all_requests)
        total_prompt_n = sum(r["prompt_n"] for r in all_requests)
        sub_reqs = [r for r in all_requests if r["role"] in ACTIVE_SUBAGENTS]
        sub_input_n = sum(r["input_n"] for r in sub_reqs)
        sub_cache_n = sum(r["cache_n"] for r in sub_reqs)
        sub_prompt_n = sum(r["prompt_n"] for r in sub_reqs)

        by_role = {}
        for r_name in SLOT_MAP:
            grp = [r for r in all_requests if r["role"] == r_name]
            if not grp:
                continue
            r_in = sum(x["input_n"] for x in grp)
            r_ca = sum(x["cache_n"] for x in grp)
            by_role[r_name] = {
                "calls": len(grp),
                "input_tokens": r_in,
                "cached_tokens": r_ca,
                "recomputed_tokens": sum(x["prompt_n"] for x in grp),
                "hit_rate_pct": round(100.0 * r_ca / max(1, r_in), 2),
                "median_ttft_ms": round(median(x["ttft_ms"] for x in grp), 2),
            }

        return {
            "config": vars(self.config),
            "accuracy": {
                "passed_turns": turn_pass_count,
                "total_turns": total_turns,
                "turn_pass_rate_pct": round(100.0 * turn_pass_count / max(1, total_turns), 2),
                "passed_episodes": sum(e["all_passed"] for e in episode_reports),
                "total_episodes": len(episode_reports),
            },
            "kv_cache": {
                "llm_calls": len(all_requests),
                "total_input_tokens": total_input_n,
                "total_cached_tokens": total_cache_n,
                "total_recomputed_tokens": total_prompt_n,
                "overall_hit_rate_pct": round(100.0 * total_cache_n / max(1, total_input_n), 2),
                "subagent_calls": len(sub_reqs),
                "subagent_input_tokens": sub_input_n,
                "subagent_cached_tokens": sub_cache_n,
                "subagent_recomputed_tokens": sub_prompt_n,
                "subagent_hit_rate_pct": round(100.0 * sub_cache_n / max(1, sub_input_n), 2),
            },
            "latency_and_parallelism": {
                "total_dialogue_wall_ms": round(sum(turn_latencies), 2),
                "mean_turn_wall_ms": round(mean(turn_latencies), 2),
                "median_turn_wall_ms": round(median(turn_latencies), 2),
                "p95_turn_wall_ms": round(sorted(turn_latencies)[int(0.95 * (len(turn_latencies) - 1))], 2),
                "median_stage1_control_ms": round(median(stage1_latencies), 2),
                "median_multi_domain_stage2_ms": round(median(multi_domain_stage2_latencies), 2) if multi_domain_stage2_latencies else 0.0,
                "effective_decode_batch_parallelism": effective_busy_slots,
            },
            "by_role": by_role,
            "episodes": episode_reports,
        }


# ==================== 实验三：受限物理槽位（9 角色共享 K 槽）调度仿真 ====================

def run_slot_constrained_simulation(template: str) -> dict:
    """在真实 500 条测试轨迹叠加控制面与穿插闲聊的工作流上，对比受限物理槽位（K=3,4,5,6）下的 LRU 与钉死控制面调度。"""
    from data import sample
    from retrieve import Catalog

    # 使用开发集构建无未来泄漏的在线稀疏检索器生成领域激活序列
    catalog = Catalog()
    cases = sample(314159)[:100]  # 取固定种子前 100 段多轮会话（约 230+ 用户轮，近 800+ 次角色调用）
    rng = random.Random(314159)

    # 预计算 9 个逻辑智能体的精确静态前缀 Token 序列
    role_static_ids = {}
    for role in (ROUTER, MEMORY, CHAT) + ALL_SUBAGENTS:
        sys_text = ROLE_SYSTEM_PROMPTS.get(role, f"你是座舱{role}子智能体。")
        if role in ALL_SUBAGENTS:
            sys_text = sys_text + "\n" + build_domain_catalog(role, full_skill=False)
        head_prompt = template.split("SYSTEM_BLOCK", 1)[0] + sys_text
        role_static_ids[role] = TOKENIZER.encode(head_prompt, add_special_tokens=False).ids

    def lcp_len(a: list[int], b: list[int]) -> int:
        for idx, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return idx
        return min(len(a), len(b))

    # 构造真实多轮多角色请求流：每轮固定触发 (Router, Memory)，随后触发检索出的车控域或穿插的闲聊（20% 概率穿插闲聊轮）
    workflow_stream = []
    for case in cases:
        for u_turn in case["user_turns"]:
            workflow_stream.append((ROUTER, 36))
            workflow_stream.append((MEMORY, 36))
            domains = catalog.query(u_turn)["domains"]
            for dom in domains:
                workflow_stream.append((dom, 96))
            if rng.random() < 0.20:
                workflow_stream.append((ROUTER, 28))
                workflow_stream.append((MEMORY, 28))
                workflow_stream.append((CHAT, 64))

    results_by_budget = []
    for num_slots in (3, 4, 5, 6, 9):
        for policy in ("naive_lru", "pinned_control_plus_freq_aware"):
            slots = [{"role": None, "ids": [], "last_used": 0} for _ in range(num_slots)]
            total_in, total_hit, evictions = 0, 0, 0

            # 计算已知的角色先验复用价值权重（控制面常驻，高频温控与导航优先于低频域）
            role_keep_weight = {
                ROUTER: 1000,
                MEMORY: 1000,
                NAV: 30,
                HVAC: 28,
                LIGHT: 12,
                EV: 10,
                CHAT: 9,
                COM: 6,
                BODY: 6,
            }

            for step_i, (role, dyn_suffix_len) in enumerate(workflow_stream, start=1):
                static_ids = role_static_ids[role]
                req_len = len(static_ids) + dyn_suffix_len
                total_in += req_len

                # 1. 查找是否已有同名角色驻留槽
                chosen = next((s for s in slots if s["role"] == role), None)
                if chosen is None:
                    # 2. 查找空闲槽
                    chosen = next((s for s in slots if s["role"] is None), None)
                if chosen is None:
                    evictions += 1
                    if policy == "naive_lru":
                        chosen = min(slots, key=lambda s: s["last_used"])
                    else:
                        # 钉死控制面槽（槽数>=3时绝不淘汰 Router 与 Memory），并在执行槽中综合驻留价值与新近度淘汰
                        candidates = [s for s in slots if s["role"] not in (ROUTER, MEMORY)]
                        if not candidates:
                            candidates = slots
                        chosen = min(
                            candidates,
                            key=lambda s: (role_keep_weight.get(s["role"], 1) * len(s["ids"]), s["last_used"]),
                        )

                hit_n = len(static_ids) if chosen["role"] == role else lcp_len(chosen["ids"], static_ids)
                total_hit += hit_n
                chosen["role"] = role
                chosen["ids"] = static_ids
                chosen["last_used"] = step_i

            results_by_budget.append({
                "physical_slots": num_slots,
                "policy": policy,
                "total_requests": len(workflow_stream),
                "slot_evictions": evictions,
                "total_input_tokens": total_in,
                "static_cached_tokens": total_hit,
                "recomputed_tokens": total_in - total_hit,
                "hit_rate_pct": round(100.0 * total_hit / max(1, total_in), 2),
            })

    return {
        "simulated_dialogues": len(cases),
        "total_agent_invocations": len(workflow_stream),
        "role_static_tokens": {k: len(v) for k, v in role_static_ids.items()},
        "slot_budget_comparison": results_by_budget,
    }


# ==================== 总控执行入口 ====================

def main():
    parser = argparse.ArgumentParser(description="座舱单基座大模型多智能体 KV 复用与并行推理验证")
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT / "mas_kv_eval",
        help="实验产物输出目录",
    )
    parser.add_argument("--sweep-repeats", type=int, default=3, help="预填充规模扫描每组重复次数")
    args = parser.parse_args()

    dest: Path = args.out
    dest.mkdir(parents=True, exist_ok=True)
    city = City.load()
    episodes = build_evaluation_episodes()

    print("[1/3] 正在启动本地单实例 Qwen3-1.7B 多槽连续批处理服务 (slots=7, --cont-batching --metrics)...", flush=True)
    t_all = time.perf_counter()
    with server(dest, slots=7, metrics=True) as api, ThreadPoolExecutor(max_workers=7) as pool:
        template = api.template("SYSTEM_BLOCK", "USER_BLOCK")

        if (dest / "catalog_sweep.json").exists():
            print("[2/3] 检测到已完成实验一预填充扫描产物，直接加载复用...", flush=True)
            catalog_report = json.loads((dest / "catalog_sweep.json").read_text(encoding="utf-8"))
        else:
            print("[2/3] 正在运行实验一：Subagent 预填充 Skills & Tools 数量与粒度冷热扫描...", flush=True)
            catalog_report = run_catalog_sweep(api, dest, repeats=args.sweep_repeats)

        print("[3/3] 正在运行实验二：5 种多智能体架构、记忆组织与单 LLM 并行推理闭环消融...", flush=True)
        ablation_summaries = []
        ablation_full = {}
        for cfg in ARCH_CONFIGS:
            print(f"      -> 运行模式 {cfg.name} (cache={cfg.cache}, parallel={cfg.parallel}, layout={cfg.memory_layout})...", flush=True)
            runtime = SingleLLMMultiAgentRuntime(api, pool, city, template, cfg)
            rep = runtime.run_all_episodes(episodes)
            ablation_full[cfg.name] = rep
            ablation_summaries.append({
                "mode": cfg.name,
                "cache": cfg.cache,
                "parallel": cfg.parallel,
                "memory_layout": cfg.memory_layout,
                **rep["accuracy"],
                **rep["kv_cache"],
                **rep["latency_and_parallelism"],
            })

        print("[附加] 正在运行实验三：9 角色受限物理槽位（K=3,4,5,6,9）驻留调度对比...", flush=True)
        slot_sim_report = run_slot_constrained_simulation(template)

    summary_payload = {
        "total_experiment_elapsed_s": round(time.perf_counter() - t_all, 2),
        "catalog_role_audit": catalog_report["role_audit"],
        "catalog_sweep_cells": catalog_report["sweep_cells"],
        "architecture_ablation_table": ablation_summaries,
        "architecture_role_breakdown": {k: v["by_role"] for k, v in ablation_full.items()},
        "slot_constrained_simulation": slot_sim_report,
    }
    write(dest / "summary.json", summary_payload)
    write(dest / "ablation_details.json", ablation_full)
    print(f"全部实验顺利完成！汇总文件已保存至: {dest / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
