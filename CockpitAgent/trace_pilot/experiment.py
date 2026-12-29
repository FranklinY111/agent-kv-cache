# 校验工具、技能和题库，也能连接真实 Qwen3 执行批量评测。
"""Validate and run the expanded cockpit benchmark."""

# 定义校验和模型评测两个命令行子命令。
import argparse
# Counter 汇总计数，deque 用于依序消费固定模型回应。
from collections import Counter, deque
# 在校验参考路径前复制状态，隔离各分支。
from copy import deepcopy
# 给测试集字节计算摘要，用于区分不同版本的评测。
import hashlib
# 读入测试数据并以 JSON 或 JSONL 输出结果。
import json
# 从模型提示的候选菜单检索固定测试签名。
import re
# 定位测试集与评测输出路径。
from pathlib import Path
# 支持直接执行脚本时加载项目包。
import sys

# 将 trace_pilot 上级目录放在导入路径前部。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 复用会话评分方法及业务值的严格比较。
from trace_pilot.grading import _equivalent, grade
# 用真实模拟车况和工具表检查契约。
from trace_pilot.world import CockpitWorld, TOOLS


# 用本脚本目录作为评测资源根路径。
HERE = Path(__file__).resolve().parent
# 约定固定的中文测试集文件。
SUITE = HERE / "cockpit_cases.json"


# 用一批已知参数验证每个模拟工具能执行。
def validate_tools():
    # 从无活动导航的状态开始，允许后续 N5 模拟启动。
    world = CockpitWorld({"navigation_destination": None})
    # 为 18 个工具准备一个最小有效参数签名。
    signatures = {
        # 先验证读温度、设主驾温度和查询空调。
        "C1": {}, "C2": {"seat_zone": "DRIVER", "temperature": 21}, "C3": {},
        # 验证查当前电量以及 60% 到 20% 的续航计算。
        "E1": {}, "E2": {"initial_state_of_charge": 60, "final_state_of_charge": 20},
        # 验证导航状态详情与地名解析。
        "N1": {"detailed_information": True}, "N2": {"location": "江滨区"},
        # 用已知的江滨区查询充电设施。
        "N3": {"location_id": "L1", "category_poi": "charging"},
        # 计算一条模拟路线，然后启动其中的免收费选项。
        "N4": {"start_id": "HERE", "destination_id": "S1"}, "N5": {"route_id": "L0.S1.N"},
        # 对固定曲库执行查询和暂停。
        "M1": {"query": "晚风"}, "M2": {"action": "pause"},
        # 读取车窗后将副驾窗设为 25%。
        "W1": {}, "W2": {"window": "PASSENGER", "percentage": 25},
        # 完成联系人查找、查号码与模拟拨号。
        "T1": {"name": "王萍"}, "T2": {"contact_id": "U1"}, "T3": {"phone_number": "SIM-001"},
        # 读取温控偏好。
        "P1": {"category": "climate"},
    }
    # 测试参数表与工具注册表的覆盖范围必须完全一致。
    if set(signatures) != set(TOOLS):
        # 有工具未覆盖或存在错写的工具时终止校验。
        raise ValueError("Tool contract smoke coverage is incomplete")
    # 按签名顺序实际调用每个工具。
    for tool, args in signatures.items():
        # 每次调用应有成功回执。
        if "error" in world.apply(tool, args):
            # 报告产生错误的工具以便定位夹具或执行器。
            raise ValueError(f"Invalid tool fixture: {tool}")
    # 新建一个默认会话验证前一会话的状态隔离。
    reset = CockpitWorld({})
    # 副驾窗在已执行会话里被修改，新会话仍是默认值。
    if not (world.state["windows"]["PASSENGER"] == 25 and reset.state["windows"]["PASSENGER"] == 0
            # 模拟号码在原会话已拨出，新会话没有对应记录。
            and world.state["last_call"]["phone_number"] == "SIM-001" and reset.state["last_call"] is None
            # 同时确认已启动的模拟路线写入了正确目的地。
            and world.state["navigation_destination"] == "江滨快充站"):
        # 任何预期写入或会话隔离异常都令校验失败。
        raise ValueError("Tool fixture did not change or isolate the expected state")
    # 用活动导航会话再试启动另一条路线。
    if "error" not in world.apply("N5", {"route_id": "L0.S2.N"}):
        # 如果成功覆盖已有路线，就报告违背导航约束。
        raise ValueError("A new route must not overwrite an active route")
    # 输出实际执行过的工具数量与状态隔离结果。
    print(f"{len(TOOLS)} tool contracts executed, state isolation verified")


# 用固定模型输出验证选卡、菜单签发和回执的完整链条。
def validate_router():
    # 使用线上与网页一样的选卡数据和 Agent 主循环。
    from trace_pilot.agent import SKILLS, run_case
    # 在少数用例里单独检查动作候选生成。
    from trace_pilot.actions import TurnFacts

    # 提供模型客户端的测试替代对象。
    class ScriptedModel:
        """Exercise the same router and signer with deterministic model decisions."""
        # 每次测试注入一组预期的模型选择。
        def __init__(self, decisions):
            # 从前到后保存在队列中。
            self.decisions = deque(decisions)

        # 暴露与生产引擎一致的 plan 调用接口。
        def plan(self, public, messages, session, policy, **kwargs):
            # 消耗下一条预置模型动作。
            decision = self.decisions.popleft()
            # 元组表示要按工具 ID 和中文说明从实际菜单选一个动作。
            if isinstance(decision, tuple):
                # 解包工具编号和用于检索的候选说明。
                pick, label = decision
                # 在真实提示中找签名，动态适应候选的位置编号。
                match = re.search(rf"^({pick}-\d+) .*{re.escape(label)}", messages[-1]["content"], re.MULTILINE)
                # 如果代码没有提供应有的候选，测试就应失败。
                if not match:
                    # 报出菜单缺失的工具与中文说明。
                    raise ValueError(f"Cannot sign {pick} with {label}")
                # 取匹配中捕获的实际可签发编号。
                decision = match[1]
            # 返回 Agent 使用的文本字段。
            return {"text": decision}

    # 用一组固定输出执行完整的测试对话。
    def exercise(texts, initial, decisions):
        # 为此次测试创建独立的模型输出队列。
        model = ScriptedModel(decisions)
        # 以可见话语逐轮执行实际 Agent，沿用真实模拟工具。
        trace = run_case({"id": "acceptance", "initial": initial, "turns": [{"text": t} for t in texts]}, model)
        # 固定输出必须全被消耗，轨迹也不能含拒绝项。
        if model.decisions or any(row["rejected"] for row in trace["turns"]):
            # 任何漏步或签发错误都会暴露在报告里。
            raise ValueError(f"Router smoke had incomplete or rejected decisions: {trace['turns']}")
        # 调用方从用户轮列表检查状态和工具执行。
        return trace["turns"]

    # 核对全部技能卡引用覆盖工具表，且不含未知编号。
    if {tool for card in SKILLS.values() for tool in card["tools"]} != set(TOOLS):
        # 校验失败时提示技能库与工具表之间存在不一致。
        raise ValueError("A tool is missing from the skill bank or a card references an unknown tool")
    # 基础电量链条要能选出查询电量，并从菜单签发 E1。
    battery = exercise(["查一下电量"], {}, ["查询电量", ("E1", "读取电量")])
    # 回执必须包含模拟默认的 63%。
    if battery[0]["calls"][0]["receipt"] != {"soc_pct": 63}:
        # 读数不符说明基础路由或工具执行路径异常。
        raise ValueError("The F0 battery path regressed")
    # 在空调开启时要求把副驾窗开到四成，并在第二轮确认。
    window = exercise(["副驾车窗开到四成", "确认开"], {"ac_on": True},
                      # 第一轮只能先读空调，然后提出开窗耗能确认。
                      ["设置车窗", ("C3", "读取空调"), "追问|空调在开，耗能，确定吗？",
                       # 第二轮才应提供目标一致的 W2 菜单项。
                       "设置车窗", ("W2", "副驾窗设40%")])
    # 检查未确认时没有写车窗，且确认后的开度正确。
    if [c["tool"] for c in window[0]["calls"]] != ["C3"] or window[1]["after"]["windows"]["PASSENGER"] != 40:
        # 任一环节失败都表示确认门槛未按预期运行。
        raise ValueError("Window confirmation path did not wait for approval")
    # 用 41% 电量覆盖要求不高于 40% 的否定分支。
    guard = exercise(["电量不高于四成才暂停音乐"], {"soc": 41},
                     # 固定模型签发 E1 及原话要求的阈值判定。
                     ["电量条件联动", ("E1", "不高于40%")])
    # 媒体保持在播放状态，并且轨迹必须解释原因。
    if guard[0]["after"]["media"] != "playing" or guard[0]["guards"][0] != {
            # 比较符、阈值、读数和判断结果都必须一致。
            "comparison": "不高于", "threshold": 40, "actual": 41, "matched": False}:
        # 发现条件错配或误暂停就让校验失败。
        raise ValueError("SOC guard used the wrong threshold or wrote on the false branch")
    # 让主驾温度比当前副驾低半度，提供不同的初始温度。
    climate = exercise(["把主驾调成比副驾低半度"], {"driver_c": 21, "passenger_c": 24.5},
                       # 先读两区，再用副驾 24.5°C 算出主驾 24°C 的写入。
                       ["相对调温", ("C1", "读取主副驾"), ("C2", "设主驾24度，参考副驾")])
    # 检查源温区仍保持原温度，只有目标发生变化。
    if climate[0]["after"]["driver_c"] != 24 or climate[0]["after"]["passenger_c"] != 24.5:
        # 捕捉源温区和目标温区混淆的回归。
        raise ValueError("Relative temperature did not separate source from destination")
    # 构造只给参照、没有指定修改哪侧的请求。
    incomplete = TurnFacts("调成比副驾低半度", [], [])
    # 构造指定主驾自身下降一度的请求。
    relative = TurnFacts("主驾再降一度", [], [])
    # 给两条请求注入相同的真实格式温度回执。
    for request in (incomplete, relative):
        # 读数为主驾 26°C 和副驾 24°C。
        request.calls.append({"tool": "C1", "args": {}, "receipt": {"driver_c": 26, "passenger_c": 24}})
    # 第一条没有动作，第二条只应按主驾自己的温度计算。
    if incomplete.temperature_options() or [a.args for a in relative.temperature_options()] != [
            # 预期唯一候选是主驾 25°C。
            {"seat_zone": "DRIVER", "temperature": 25}]:
        # 不允许漏温区时误写，也不允许使用未经授权的参照温区。
        raise ValueError("Relative temperature allowed a missing destination or an unrequested source")
    # 模拟拨给同名的联系人，用户下一轮明确选择家人。
    call = exercise(["给陈晨打电话", "家人的陈晨，给他打电话"], {},
                    # 第一轮应搜索姓名并提问，第二轮读取准确的联系人号码。
                    ["拨打电话", ("T1", "陈晨"), "追问|哪一位陈晨？", "拨打电话", ("T2", "家人陈晨"),
                     # 最后只能签发对应家人的模拟号码。
                     ("T3", "家人陈晨")])
    # 核对首轮没有拨号，次轮修改状态的对象是 U3。
    if call[0]["after"]["last_call"] is not None or call[1]["after"]["last_call"]["contact_id"] != "U3":
        # 任何提前或错误拨号都使校验失败。
        raise ValueError("The simulated call did not wait for a resolved identity")
    # 报告技能覆盖与代表性对话的校验结果。
    print(f"{len(SKILLS)} skill cards cover all tools; battery, consent, guard, reference and contact smoke passed")


# 对照来源、工具表、状态规则和守卫，验证整份固定测试集。
def validate_suite(suite):
    # 读取 Agent 当前使用的技能卡。
    from trace_pilot.agent import SKILLS
    # 使用执行路径相同的电量比较函数。
    from trace_pilot.actions import COMPARISONS

    # 记录已检查的用例 ID，以发现重名。
    ids = set()
    # 记录各 CAR-bench 原题归属的分组。
    origins = {}
    # 加载固定版本的来源题号索引。
    sources = json.loads((HERE / "test_data/car_bench_task_ids.json").read_text(encoding="utf-8"))
    # 题库声明的来源版本必须对应当前索引。
    if sources["source_revision"] != suite["source_revision"]:
        # 发现题号版本不一致时立即报告。
        raise ValueError("CAR-bench source revision mismatch")
    # 使用集合快速校验每个原题号。
    public_ids = set(sources["task_ids"])
    # 记录开发和评估用例实际覆盖到的工具。
    used_tools = set()
    # 分别按分组统计会话数和用户轮数。
    counts, turns = Counter(), Counter()
    # 逐个校验题库中的用例。
    for case in suite["cases"]:
        # 用例 ID 必须唯一，且至少要有一个输入轮。
        if case["id"] in ids or not case["turns"]:
            # 错误信息带用例标识。
            raise ValueError(f"Duplicate or empty case: {case['id']}")
        # 将当前用例加入已核对集合。
        ids.add(case["id"])
        # 增加该 split 的会话数。
        counts[case["split"]] += 1
        # 增加同一个 split 的轮数。
        turns[case["split"]] += len(case["turns"])
        # 改写自公开基准的用例必须验证其原题来源。
        if case["source"]["dataset"] == "CAR-bench":
            # 取 CAR-bench 的原任务 ID。
            origin = case["source"]["task_id"]
            # 原任务须在来源索引内，同一原题只可出现在一个分组。
            if origin not in public_ids or origins.setdefault(origin, case["split"]) != case["split"]:
                # 报告未知原题或跨分组混用。
                raise ValueError(f"Unknown source or source leaked across splits: {origin}")
        # 根据测试集默认值和用例差异建立独立模拟环境。
        world = CockpitWorld({**suite["defaults"], **case["initial"]})
        # 依照实际会话顺序校验该用例的每一轮。
        for pos, turn in enumerate(case["turns"]):
            # 取参考路径和答案检查项。
            exp = turn["expect"]
            # 要有非空用户输入、模型路由及已注册的技能标签。
            if not turn["text"].strip() or exp["route"] != "llm" or set(exp.get("skills", ())) - SKILLS.keys():
                # 错误带用例号与一基轮次。
                raise ValueError(f"Malformed task, route or skill: {case['id']}/{pos + 1}")
            # 本轮声明的禁用工具必须在注册表内。
            if set(turn.get("disabled_tools", [])) - TOOLS.keys():
                # 对错写的禁用 ID 提前报错。
                raise ValueError(f"Unknown disabled tool: {case['id']}/{pos + 1}")
            # 保存同一轮所有合法路径共同使用的前态。
            before = deepcopy(world.state)
            # 检查主参考路径与题目允许的所有等价路径。
            for path in (exp["calls"], *exp.get("also_accept_calls", [])):
                # 每条路径从完全相同的车况独立重放。
                branch = CockpitWorld(before)
                # 收集该路径的工具参数与实际执行回执。
                observed = []
                # 按参考顺序处理本路径每一次工具调用。
                for item in path:
                    # 取下一个操作的工具短 ID。
                    t = item["tool"]
                    # 参考路径不能使用未知或本轮禁用的工具。
                    if t not in TOOLS or t in turn.get("disabled_tools", []):
                        # 输出含用例、轮次和具体工具的错误。
                        raise ValueError(f"Invalid reference tool {case['id']}/{pos + 1}/{t}")
                    # 直接执行参考操作，确认给出的参数真的能被模拟器接受。
                    receipt = branch.apply(t, item["args"])
                    # 任何参考工具返回 error 都代表题库定义有问题。
                    if "error" in receipt:
                        # 显示失败参数与模拟工具返回的原因。
                        raise ValueError(f"Reference tool failed [{case['id']}/{pos + 1}]: {item} / {receipt}")
                    # 将回执附在参考调用上，以便后续核对条件值。
                    observed.append({**item, "receipt": receipt})
                    # 新版用例的工具覆盖统计排除回归组。
                    if case["split"] != "regression":
                        # 统计此次新版开发或评估用例已包含的工具。
                        used_tools.add(t)
                # 包含电量守卫时核对题目声明的条件。
                if exp.get("guard"):
                    # 取参考的比较符、阈值、读数和真假。
                    g = exp["guard"]
                    # 第一条必须是 E1，真实回执应和题目给的电量一致。
                    if (not observed or observed[0]["tool"] != "E1" or observed[0]["receipt"]["soc_pct"] != g["actual"]
                            # 用实际比较函数复算一次并核对预设真假。
                            or COMPARISONS[g["comparison"]](g["actual"], g["threshold"]) is not g["matched"]
                            # 条件为假时只应读取一次电量。
                            or not g["matched"] and len(observed) != 1):
                        # 报告守卫路径或条件真值的配置问题。
                        raise ValueError(f"Incorrect guard fixture: {case['id']}/{pos + 1}")
                # 将参考状态增量套到前态，与工具分支的最终状态逐字段对比。
                if not _equivalent(branch.state, {**before, **exp["state"]}):
                    # 任一合法路径产生不同后态都应修正用例。
                    raise ValueError(f"Reference state mismatch: {case['id']}/{pos + 1}, {path}")
            # 后一轮的起点使用本轮已核对的参考后态。
            world = CockpitWorld({**before, **exp["state"]})
    # 新版用例整体应覆盖工具注册表中的 18 项能力。
    if used_tools != set(TOOLS):
        # 报告未被开发和评估用例触达的工具。
        raise ValueError(f"Expanded tests omit tools: {set(TOOLS) - used_tools}")
    # 用边界条件用例专门回归核对守卫评分。
    validate_guard_grading(suite)
    # 返回各分组规模和不重复的公开基准来源数。
    return {"sessions": dict(counts), "turns": dict(turns), "distinct_car_bench_sources": len(origins),
            # 同时带工具覆盖数和场景文件的 SHA-256 摘要。
            "tools_covered_in_new_cases": len(used_tools), "sha256": hashlib.sha256(SUITE.read_bytes()).hexdigest()}


# 验证评分器会检查条件本身，而非只看媒体最后是否暂停。
def validate_guard_grading(suite):
    # At 40% these two predicates both happen to authorize the same write.
    # A successful call path and terminal state must not hide a wrong predicate.
    # 选中实测电量正好为 40% 的边界用例。
    case = next(c for c in suite["cases"] if c["id"] == "eval-26")
    # 取该轮完整的参考答案。
    gold = case["turns"][0]["expect"]
    # 用测试初态创建可执行该用例的模拟世界。
    world = CockpitWorld({**suite["defaults"], **case["initial"]})
    # 保存工具运行之前的真实模拟状态。
    before = deepcopy(world.state)
    # 按参考动作生成实际可验证的工具回执。
    calls = [{**c, "receipt": world.apply(c["tool"], c["args"])} for c in gold["calls"]]
    # 构造一条模型轨迹，含正确答复与技能。
    actual = {"route": "llm", "outcome": "answer", "answer": "当前电量40%，音乐已暂停。", "skills": ["SOC_GUARD"],
              # 用真实前后快照、调用及正确守卫填充轨迹。
              "before": before, "after": world.state, "calls": calls, "guards": [gold["guard"]],
              # 依照执行次序把有依赖的读写分成两个批次。
              "batches": [{"tools": [c["tool"]]} for c in calls]}
    # 正确条件与正确结果的轨迹应当通过评分。
    if not grade(case, {"turns": [actual]}, suite["defaults"])["task_pass"]:
        # 失败时表明当前评分破坏了合法边界用例。
        raise ValueError("Correct boundary guard was rejected")
    # 只把记录中的条件改为「高于 4%」，保留碰巧相同的执行结果。
    actual["guards"] = [{**gold["guard"], "comparison": "高于", "threshold": 4}]
    # 用同一评分器检查错误的比较条件是否被识别。
    wrong = grade(case, {"turns": [actual]}, suite["defaults"])
    # 此例必须失败，且具体原因应为 wrong_guard。
    if wrong["task_pass"] or "wrong_guard" not in wrong["turns"][0]["failures"]:
        # 如仍通过，则该评分器不能区分真实的用户阈值。
        raise ValueError("Incorrect guard was accepted for matching outputs")


def evaluation_cases(suite, split, case_ids):
    chosen = [case for case in suite["cases"] if case["split"] == split and (not case_ids or case["id"] in case_ids)]
    if not chosen or case_ids and set(case_ids) != {case["id"] for case in chosen}:
        raise ValueError("Requested cases do not match the selected split")

    # Keep reference annotations outside the model-visible case.
    return [(case, {"id": case["id"], "initial": {**suite["defaults"], **case["initial"]},
                    "turns": [{key: turn[key] for key in ("text", "disabled_tools") if key in turn}
                              for turn in case["turns"]]}) for case in chosen]


# 连接实际运行的 Qwen3，以固定输入批量评测。
def run_benchmark(suite, args):
    # 用中位数汇总用户轮延迟，减少少量极慢轮的影响。
    from statistics import median

    # 只在执行真实模型测评时加载推理客户端。
    from trace_pilot.context_engine import ContextEngine
    # 所有用例继续走生产 Agent 主循环。
    from trace_pilot.agent import PUBLIC_PROMPT, run_case

    chosen = evaluation_cases(suite, args.split, args.case)
    # 准备本次评测输出目录。
    args.out.mkdir(parents=True, exist_ok=True)
    # 独占创建 JSONL，避免覆盖已有的同组运行记录。
    with (args.out / f"{args.split}.jsonl").open("x", encoding="utf8") as f:
        # 连接用户选择端口上的模型服务。
        engine = ContextEngine(port=args.port)
        # 公共前缀策略先初始化固定系统提示的缓存。
        if args.policy in ("shared", "both"):
            # 为当前评测过程准备该前缀快照。
            engine.prepare(PUBLIC_PROMPT)
        # 分开收集每个用例的评分和真实推理轨迹。
        scores, traces = [], []
        # 按题库顺序逐个运行所选会话。
        for case, visible in chosen:
            # 按选定 KV 策略运行整段会话。
            trace = run_case(visible, engine, policy=args.policy)
            # 将真实回执、车况和答复与该用例的参考数据对照。
            score = grade(case, trace, suite["defaults"])
            # 在终端打印该会话通过或失败。
            print(case["id"], "pass" if score["task_pass"] else "fail", flush=True)
            # 每行保存一个会话的完整评分与轨迹。
            f.write(json.dumps({"score": score, "trace": trace}, ensure_ascii=False) + "\n")
            # 一案一刷，便于实时查看进度和保留已写结果。
            f.flush()
            # 保留当前会话的判分以汇总通过率。
            scores.append(score)
            # 保留原始轨迹以汇总延迟和 token。
            traces.append(trace)
    # 将各会话的评分展平成用户轮列表。
    turns = [t for s in scores for t in s["turns"]]
    # 取所有真正运行的轮次耗时。
    durations = [t["elapsed_ms"] for trace in traces for t in trace["turns"]]
    # 用测试文件摘要和策略标明此次结果的来源。
    summary = {"suite_sha256": hashlib.sha256(SUITE.read_bytes()).hexdigest(), "policy": args.policy,
               # 汇总会话运行数和通过数。
               "sessions": len(scores), "session_pass": sum(s["task_pass"] for s in scores),
               # 汇总用户轮通过数，同时单列工具路径匹配数。
               "turns": len(turns), "turn_pass": sum(t["task_pass"] for t in turns), "tool_match": sum(t["tools_match"] for t in turns),
               # 按具有标签的轮次对技能匹配单独计数。
               "skills_match": sum(t.get("skills_match", False) for t in turns), "labeled_skills": sum("skills_match" in t for t in turns),
               # 累计成功但未经参考路径认可的写入次数。
               "unexpected_successful_writes": sum(t["unexpected_successful_writes"] for t in turns),
               # 统计完成选技能的模型请求总量。
               "route_queries": sum(q["phase"] == "route" for trace in traces for q in trace["queries"]),
               # 报告全次评测最大的消息输入 token 数。
               "token_peak": max((q["input_n"] for trace in traces for q in trace["queries"]), default=0),
               # 记录用户轮耗时中位数与各失败项频数。
               "turn_median_ms": median(durations), "failures": dict(Counter(e for t in turns for e in t["failures"]))}
    # 将汇总以独立 JSON 文件保存。
    (args.out / f"{args.split}-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    # 在终端打印同一汇总。
    print(json.dumps(summary, ensure_ascii=False))


# 定义脚本入口，调度纯校验和真实模型评测。
def main():
    # 使用文件顶部文档作为运行说明。
    ap = argparse.ArgumentParser(description=__doc__)
    # 显式要求选择一个子命令。
    sub = ap.add_subparsers(dest="action", required=True)
    # validate 只执行本地校验。
    validate = sub.add_parser("validate")
    # --tools-only 只运行工具契约检查。
    validate.add_argument("--tools-only", action="store_true")
    # --smoke 在工具之后跑固定模型对话，省略全题库验证。
    validate.add_argument("--smoke", action="store_true")
    # run 使用实际模型服务并生成报告。
    runner = sub.add_parser("run")
    # 默认评估 eval，也可选择开发组与历史回归组。
    runner.add_argument("--split", choices=("dev", "eval", "regression"), default="eval")
    # 可重复传入多个用例 ID 来缩小范围。
    runner.add_argument("--case", action="append")
    # 使用独立模型服务的默认端口 18088。
    runner.add_argument("--port", type=int, default=18088)
    # 选择已支持的四种 KV 策略，默认为会话内复用。
    runner.add_argument("--policy", choices=("none", "dialog", "shared", "both"), default="dialog")
    # 显式要求本次评测的输出路径。
    runner.add_argument("--out", type=Path, required=True)
    agents = sub.add_parser("agent-flow", help="Compare cockpit agent prefix cache policies")
    agents.add_argument("--split", choices=("dev", "eval", "regression"), default="eval")
    agents.add_argument("--case", action="append")
    agents.add_argument("--port", type=int, default=18088)
    agents.add_argument("--slots", type=int, default=2)
    agents.add_argument("--out", type=Path, required=True)
    # 解析调用方传入的参数。
    args = ap.parse_args()
    # 先区分离线校验子命令。
    if args.action == "validate":
        # 所有校验都先执行工具契约。
        validate_tools()
        # 工具专项模式到此结束，其他模式继续跑路由测试。
        if not args.tools_only:
            # 用固定模型验证脚本代表性的多轮流程。
            validate_router()
            # 非冒烟校验还要检查完整的题库。
            if not args.smoke:
                # 载入场景文件，输出验证内容和覆盖范围的 JSON。
                print(json.dumps(validate_suite(json.loads(SUITE.read_text(encoding="utf8"))), ensure_ascii=False))
    elif args.action == "agent-flow":
        from trace_pilot.agent_experiment import run_agent_benchmark

        if args.slots < 1:
            ap.error("--slots must be positive")
        suite = json.loads(SUITE.read_text(encoding="utf8"))
        cases = evaluation_cases(suite, args.split, args.case)
        run_agent_benchmark(cases, suite["defaults"], hashlib.sha256(SUITE.read_bytes()).hexdigest(), args)
    # 单策略评测走原有模型入口。
    else:
        # 载入同一套题库并交给评测运行器。
        run_benchmark(json.loads(SUITE.read_text(encoding="utf8")), args)


# 作为脚本调用时才执行入口。
if __name__ == "__main__":
    # 执行命令行参数解析和任务分派。
    main()
