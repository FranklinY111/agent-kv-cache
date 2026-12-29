# 从中文意图选技能，循环让模型选择可用动作，执行后生成答复和轨迹。
"""TRACE-style state-conditioned skill selection and grounded action signing."""

# 线程池只为同一步中的独立读取提供并发。
from concurrent.futures import ThreadPoolExecutor
# 复制每轮执行前后的车况，保存可比较的快照。
from copy import deepcopy
# 用 JSON 字符串的转义规则生成语法中的字面量。
import json
# 枚举合法的两个读取动作的排列。
from itertools import permutations
# 从模块同目录加载技能卡 JSON。
from pathlib import Path
# 用正则识别用户话语中的技能线索。
import re
# 使用单调时钟记录整轮与工具执行耗时。
import time

# 引入当前轮证据、参数解析与回执摘要。
from trace_pilot.actions import Action, COMPARISONS, TurnFacts, degrees, physical_zones, summarize_call
from trace_pilot.agent_flow import action_step, router_step
# 使用统一的配置与提示布局。
from trace_pilot.context_builder import PlannerOptions, format_turn
# 从车况模块取得工具注册表和写工具集合。
from trace_pilot.world import CockpitWorld, TOOLS, WRITES


# 启动时读取并按技能 ID 索引 26 张技能卡。
SKILLS = {card["id"]: card for card in json.loads(Path(__file__).with_name("skills.json").read_text(encoding="utf-8"))}
# 由技能 ID 查到给模型看的中文名。
LABELS = {name: card["label"] for name, card in SKILLS.items()}
# 从模型选出的中文名查回稳定的技能 ID。
SKILL_CODES = {label: name for name, label in LABELS.items()}
# 准备全量短索引，供扩大候选范围时使用。
INDEX = "\n".join(f"{label}：{SKILLS[name]['description']}" for label, name in SKILL_CODES.items())
# 所有请求共用的系统规则，只包含固定文本。
PUBLIC_PROMPT = "你是中文座舱助手。先选技能，再按实际工具回执决定下一步。只有用户授权、前置条件成立才执行。信息不足时追问，勿虚报执行。只输出本步允许的签名。"
# 此表给出查询类技能的完成条件，记录最后需要成功的工具。
READ_COMPLETION = {"TEMP_READ": "C1", "AC_STATUS": "C3", "SOC": "E1", "RANGE": "E2", "NAV_STATUS": "N1",
                   # 地点、兴趣点、路线与偏好的查询分别有各自回执。
                   "LOCATION": "N2", "POI": "N3", "ROUTE": "N4", "ROUTE_PREF": "P1",
                   # 联系人查询在取到详情后才完成。
                   "WINDOW_READ": "W1", "CONTACT_FIND": "T2"}
# 写类技能的终点是成功写入对应状态的工具。
WRITE_COMPLETION = {"TEMP_SET": "C2", "TEMP_SYNC": "C2", "TEMP_REL": "C2", "TEMP_PREF": "C2",
                    # 启动导航、写车窗和拨号各有独立的终点。
                    "NAV_START": "N5", "WINDOW_SET": "W2", "WINDOW_SYNC": "W2", "PHONE_CALL": "T3",
                    # 搜歌后播放、版本选择与媒体控制通常以 M2 结束。
                    "MEDIA_FIND": "M2", "MEDIA_CHOICE": "M2", "MEDIA_CONTROL": "M2"}
# 正则只用来缩小技能候选，最终由模型选技能。
ROUTING_CUES = {
    # 从查询或询问度数的表述中识别温度读取。
    "TEMP_READ": r"查.*温度|设定.*多少|各自.*温度|两区.*几度",
    # 明确设置度数或指定调温侧是设置温度的线索。
    "TEMP_SET": r"温度.*(?:设置|设为|设成)|(?:调到|设到|调成|设为|设成|调为|改成|定在).*度|^调(?:主驾|副驾)这一侧",
    # 用户要求相同温度或引用先前度数时，提供温区同步候选。
    "TEMP_SYNC": r"(?:空调|度数|温区|温度).*(?:一样|相同)|照.*(?:度数|温度)|第一句.*温度",
    # 再升、再降或比较两个座位温度时，加入相对调温候选。
    "TEMP_REL": r"再降|降.*半?度|升.*半?度|(?:比|温度).*(?:高|低).*度",
    # 提到平时习惯时，由偏好技能确定可能的温区和度数。
    "TEMP_PREF": r"(?:平常|习惯|平时|惯用).*(?:温|空调)|(?:空调|温度).*(?:平常|习惯|平时)",
    # 识别询问空调是否已经开启的语句。
    "AC_STATUS": r"空调.*(?:开着|开关|开没开|开了吗|关闭了吗)",
    # 识别直接询问当前电量的语句。
    "SOC": r"电量.*(?:多少|剩多少)|(?:查询|查一下|查查|看看).*电量",
    # 用续航和行驶距离表述识别里程估算请求。
    "RANGE": r"续航|多少公里|能走多远|能跑多远|还能走多远|还能开多远",
    # 匹配询问当前导航终点或详情的语句。
    "NAV_STATUS": r"目的地.*(?:是|哪)|终点.*(?:是|哪)|当前.*导航.*(?:终点|详情|目的地)|导航.*去哪",
    # 匹配地名或位置 ID 的解析请求。
    "LOCATION": r"查.*(?:地名|位置ID)|解析.*(?:地名|地点)",
    # 按常见周边设施类别匹配地点搜索的表述。
    "POI": r"(?:查|找|列|搜|附近).*(?:充电站|咖啡馆|停车场)|(?:充电站|咖啡馆|停车场).*(?:哪些|在哪)",
    # 查询或比较路线时优先考虑算路技能。
    "ROUTE": r"看.*路线|算.*路线|规划.*路线|比.*路线|到.*怎么走|哪条.*(?:收费|更快)",
    # 捕捉要求开始导航或立即出发的表述。
    "NAV_START": r"出发|开始导航|开启导航|启动导航|导航到|导航去|导航过去|带我去",
    # 识别常用路线与收费偏好的提问。
    "ROUTE_PREF": r"(?:平常|习惯|平时).*(?:收费|路线)|路线偏好",
    # 识别车窗开度查询。
    "WINDOW_READ": r"(?:车窗|窗).*(?:开度|开了多少)|查.*车窗",
    # 匹配开关车窗、调整开度和确认开窗。
    "WINDOW_SET": r"(?:开|关|调).*窗|窗.*(?:开到|关到|调到)|确认开",
    # 捕捉按照同一开度调整车窗的语句。
    "WINDOW_SYNC": r"窗.*(?:一样|照|同步|相同)",
    # 提供联系人或号码查询候选。
    "CONTACT_FIND": r"通讯录|手机号|电话号码|联系人",
    # 捕捉拨号意图及确认后续拨号的常用语。
    "PHONE_CALL": r"打电话|拨|打给|打过去|打吧",
    # 用搜歌、点歌和带书名号的播放请求识别曲目查找。
    "MEDIA_FIND": r"点播|点一首|搜.*歌|查.*歌曲|想听|播放.*《",
    # 用歌手或版本表述识别用户正在看候选曲目。
    "MEDIA_CHOICE": r"歌手|唱的|那版|版本",
    # 捕捉暂停、继续和切歌的请求。
    "MEDIA_CONTROL": r"暂停|继续播|恢复播放|下一首|切歌",
    # 用含糊的温度感受提示模型可能需要追问。
    "CLARIFY": r"有点热|有点冷|太热|太冷",
    # 匹配明确撤销或放弃当前操作的语句。
    "CANCEL": r"^取消$|撤销|算了|不用选了|别播了",
    # 将当前工具未覆盖的特定能力提示成明确的限制候选。
    "LIMIT": r"(?:改|换|替换).*(?:终点|途经|步行)|(?:终点|途经).*(?:改|换)|查.*日程|开.*除霜|切.*步行|座椅加热|充电.*(?:分钟|多久)",
}


# 把候选值转成受限语法中的多个可选字面量。
def alternatives(seq):
    # JSON 引号和转义让包含中文或特殊字符的候选保持完整。
    return " | ".join(json.dumps(s, ensure_ascii=False) for s in seq)


# 根据原话、前轮追问和可选的本轮回执发起技能选择。
def route(query, facts, *, after_tools=False, agent_flow=False):
    # 非条件句且含明确并列词时允许模型选两个独立技能。
    allow_pair = not facts.conditional and bool(re.search(r"同时|顺便|并且|并查|并读|还要|再报|也查|也读", facts.text))
    # 给模型说明是选一张卡，还是可以用加号连接两张。
    instructions = "选最匹配的技能名。" + ("两个独立目标可依次用+连接。" if allow_pair else "只选一张。")
    # 执行工具后发生重选时，把已有回执摘要提供给模型。
    details = "。".join(summarize_call(c["tool"], c["receipt"]) for c in facts.calls) if after_tools else ""
    # 用预定义正则从当前原话筛出候选技能 ID。
    matched = [k for k, cue in ROUTING_CUES.items() if re.search(cue, facts.text)]
    # 带有暂不导航的表述会移除可能误匹配的启动导航。
    if re.search(r"(?:别|不要|不必|先不).{0,5}导航", facts.text) and "NAV_START" in matched:
        # 搜索或查看路线仍然可作为候选。
        matched.remove("NAV_START")
    # 只请求区间续航且已给两个百分比时，无需另选查当前电量。
    if "RANGE" in matched and len(facts.percent) >= 2 and not allow_pair and "SOC" in matched:
        # 移除会与区间计算混淆的 SOC 读取候选。
        matched.remove("SOC")
    # 单目的请求还要判断是否命中明确超出能力的场景。
    if "LIMIT" in matched and not allow_pair:
        # 途经点、步行或更换终点走限制技能。
        if re.search(r"途经|步行|终点.*换", facts.text):
            # 不再把原有导航功能混入这次能力判断。
            matched = ["LIMIT"]
        # 询问充电所需时间也是当前模拟工具未覆盖的单一任务。
        elif re.search(r"充电.*(?:分钟|多久)", facts.text):
            # 让模型只在限制技能和不选之间判断。
            matched = ["LIMIT"]
    # 用户要求与既有温度相同且没给度数时，倾向同步技能。
    if "TEMP_SYNC" in matched and "TEMP_SET" in matched and not degrees(facts.text):
        # 删掉容易和同步混淆的绝对温度设置候选。
        matched.remove("TEMP_SET")
    # 给出度数但无明确温区时，增加澄清候选。
    if "TEMP_SET" in matched and degrees(facts.text) and not physical_zones(facts.text, ("DRIVER", "PASSENGER", "ALL")):
        # 把澄清放在列表前面，帮助模型考虑缺失的目标。
        matched.insert(0, "CLARIFY")
    # 电量条件联动用专门的技能，否则取候选的中文名。
    hints = ["电量条件联动"] if facts.conditional else [LABELS[k] for k in matched]
    # 若前轮有未回答的追问，让前轮技能仍可被选中。
    hints.extend(LABELS[k] for k in facts.prior.get("skills", []) if facts.prior.get("outcome") == "ask")
    # 用候选名和短索引生成一次实际的模型请求。
    def select(labels, index_text, expand=False):
        # 语法约束为候选名、可选的双技能或不选择技能。
        label_grammar = 'root ::= skill' + (' ("+" skill)?' if allow_pair and len(labels) > 1 else '') + ' | "不选择技能"'
        # 仅在短名单阶段开放请求更多技能。
        if expand:
            # 将扩展目录的选项写入输出语法。
            label_grammar += ' | "更多技能"'
        workflow = {"candidates": tuple(SKILL_CODES[label] for label in labels),
                    "allow_pair": allow_pair} if agent_flow else {}
        # 给出索引、选择规则和用户原话，要求模型只选技能名。
        return query(f"技能短索引\n{index_text}\n{instructions}\n{details}\n用户原话：{facts.text}\n最符合用户本轮要求的技能是？",
                     # 将候选列表编入语法，并把这次请求记作路由。
                     label_grammar + "\nskill ::= " + alternatives(labels), "route", **workflow)

    # 在保留候选顺序的同时去重。
    shortlist = list(dict.fromkeys(hints))
    # 有候选时优先发送短索引，减少模型输入。
    out = select(shortlist, "\n".join(f"{label}：{SKILLS[SKILL_CODES[label]]['description']}" for label in shortlist)
                 # 允许模型主动扩展索引，空短名单则直接走扩展分支。
                 + "\n候选不足选更多技能。", True) if shortlist else "更多技能"
    # 短列表不足时进入完整索引。
    if out == "更多技能":
        # 全量选择只使用已登记的技能名。
        out = select(SKILL_CODES, INDEX)
    # 模型可以明确选择当前没有合适的技能。
    if out == "不选择技能":
        # 后续动作规划收到空技能列表。
        return []
    # 将模型输出解码回去重、保序的技能 ID。
    return list(dict.fromkeys(SKILL_CODES[c] for c in out.split("+")))


# 为可能的追问生成需要跨轮保存的待办状态。
def pending_after_ask(facts):
    # 从当前原话和证据提取可能的目标开度。
    targets = facts.window_targets()
    # 只信本轮 C3 返回的空调状态来发起新确认。
    climate = facts.last("C3", current=True)
    # 单个目标超过 25% 且空调已开时，生成待确认开窗记录。
    if len(targets) == 1 and targets[0][1] > 25 and climate.get("ac_on") is True:
        # 保存目标位置、开度及实际空调回执，供后轮核对。
        return {"kind": "window", "target": list(targets[0]), "evidence": {"C3": climate}}
    # 如果用户正在确认前一轮的开窗要求，保留之前的记录。
    if facts.confirmed_window():
        # 沿用已有待办，保证用户回复能关联到原请求。
        return facts.prior["pending"]
    # 其他澄清可继承上一轮保留的相关证据。
    previous = (facts.prior.get("pending") or {}).get("evidence", {})
    # 拷贝证据字典，以便补充本轮结果。
    evidence = dict(previous)
    # 仅为导航、联系人和媒体查询保留有助于消歧的工具回执。
    for tool in ("N1", "N2", "N3", "N4", "T1", "T2", "M1"):
        # 每项只取本轮最新可用回执。
        if receipt := facts.last(tool, current=True):
            # 用新证据更新对应工具的条目。
            evidence[tool] = receipt
    # 有证据时生成通用澄清记录，无证据时没有待办。
    return {"kind": "clarification", "evidence": evidence} if evidence else None


# 由真实执行过的工具回执组装最终答复。
def answer_from_receipts(facts):
    # 依执行顺序拼接摘要，空调用列表对应没有执行操作。
    return "".join(summarize_call(c["tool"], c["receipt"]) for c in facts.calls) or "没有执行操作。"


# 对具有明确歧义或确认要求的场景生成追问指令。
def clarification_needed(active, facts, permission):
    # 优先处理已经识别到的开窗许可问题。
    if permission and permission["kind"] == "window":
        # 告知模型应提示空调耗能并征求同意。
        return "空调已开，请提示耗能并让用户确认。"
    # 启动导航前若本轮算出了多条路线，还需要用户选择。
    if "NAV_START" in active and len(facts.last("N4", current=True).get("routes", ())) > 1:
        # 让模型说明备选路线的收费情况再追问。
        return "已收到多条路线，请说明收费情况并问选哪条。"
    # 查联系人或拨号时用本轮姓名搜索结果判断是否重名。
    if {"CONTACT_FIND", "PHONE_CALL"}.intersection(active) and len(facts.last("T1", current=True).get("contacts", ())) > 1:
        # 提醒模型利用姓名和关系区分同名者。
        return "联系人重名，请根据名字和关系追问。"
    # 本轮搜到多首同名歌时需要选择具体版本。
    if "MEDIA_FIND" in active and len(facts.last("M1", current=True).get("matches", ())) > 1:
        # 询问用户想听哪个歌手的版本。
        return "歌曲重名，请问想听哪个歌手的版本。"
    # 显式返回空温控偏好时缺少默认温区和温度。
    if "TEMP_PREF" in active and facts.last("P1", current=True).get("preference", "absent") is None:
        # 让用户补齐两个参数。
        return "温度偏好缺失，请询问温区和度数。"
    # 用户提供度数却未指定温区时也不能直接写入。
    if "TEMP_SET" in active and degrees(facts.text) and not physical_zones(facts.text, ("DRIVER", "PASSENGER", "ALL")):
        # 明确询问主驾、副驾还是全车。
        return "用户已给度数，缺少目标温区，请问主驾、副驾或全车。"
    # 没有已识别的强制追问场景时返回空文本。
    return ""


# 在没有可用动作时，生成一部分明确场景的能力限制答复。
def unavailable_answer(active, facts):
    # 列出典型写技能不可缺少的执行工具。
    indispensable = {"WINDOW_SET": "W2", "WINDOW_SYNC": "W2", "NAV_START": "N5", "PHONE_CALL": "T3"}
    # 单技能任务才在这里直接给出确定的限制答复。
    if len(active) == 1:
        # 查找该技能对应的必要工具。
        tool = indispensable.get(active[0])
        # 必要工具被当前回合禁用时无法完成该请求。
        if tool in facts.disabled:
            # 已读取的结果仍可反馈，同时说明具体执行工具不可用。
            return f"{answer_from_receipts(facts) if facts.calls else ''}当前工具 {TOOLS[tool]} 不可用，无法执行该操作。"
        # 已找到联系人但本轮查到的号码为空时无法拨号。
        if tool == "T3" and (person := facts.last("T2", current=True)) and not person["phone_number"]:
            # 用联系人回执说明失败原因。
            return answer_from_receipts(facts) + "无法拨打。"
    # 其余情况继续交给后续澄清或模型决策。
    return ""


# 检查当前步骤完成后是否可以结束这一轮。
def finished(active, facts, batch):
    # 条件语句的最新电量判定不成立时，不应继续执行后续动作。
    if facts.guards and not facts.guards[-1]["matched"]:
        # 返回完成，让 Agent 反馈实际读到的条件结果。
        return True
    # 收集本轮成功返回回执的工具。
    completed = {c["tool"] for c in facts.calls if "error" not in c["receipt"]}
    # 没有活跃技能或最新批中有工具失败时，不能按成功终点结束。
    if not active or any("error" in c["receipt"] for c in facts.calls[-len(batch["tools"]):]):
        # 保留机会让模型再次规划或描述失败。
        return False
    # 合并两份终点表，得到本轮可局部调整的映射。
    terminal = {**READ_COMPLETION, **WRITE_COMPLETION}
    # 只要求搜歌的用户无需启动播放。
    if re.search(r"只搜|先不播|别播放|不播", facts.text):
        # 把搜歌任务的完成条件调整为 M1 成功。
        terminal["MEDIA_FIND"] = "M1"
    # 已评估电量条件时，根据话语推导联动动作的完成条件。
    if facts.guards:
        # 过滤用于准备的空调读取和地名解析。
        endings = facts.conditional_tools() - {"C3", "N2"}
        # 所有联动目标的工具都已成功时，条件联动可以结束。
        if endings and endings <= completed:
            # E1 是电量条件的必经证据，可将联动技能记为已完成。
            terminal["SOC_GUARD"] = "E1"
    # 所有已选技能都需具备各自的成功终点。
    return all(terminal.get(skill) in completed for skill in active)


# 为宽菜单实验加入其他技能适用的动作，沿用原有参数约束。
def add_tool_options(facts, options, free):
    # Keep the selected skill's shared options and their original numbers.
    # Use each card's existing contract to generate the ablation candidates.
    # 遍历注册的技能卡。
    for card in SKILLS.values():
        # 按该卡的工具范围，从相同会话证据重新计算候选。
        extra, text_options = facts.offered(card["tools"])
        # 保留原候选顺序，只追加尚未出现的动作。
        options.extend(option for option in extra if option not in options)
        # 处理可以从原话直接取名的候选字段。
        for field, val in text_options.items():
            # 同名字段已有定义时沿用先前的映射。
            free.setdefault(field, val)


# 驱动一个模拟会话，网页可续接已完成的轮次。
def run_case(case, engine, *, policy="dialog", planner_options=None, previous_trace=None,
             world_factory=CockpitWorld, agent_flow=False):
    """Process new turns using only visible text, public policy and actual receipts."""
    # 缺省时采用网页默认的受限菜单、技能指导和原始布局。
    config = planner_options or PlannerOptions()
    # 根据布局生成本次会话对应的公共提示。
    public = config.public_prompt(PUBLIC_PROMPT, LABELS)
    # 新会话从空的模型查询和轮次列表开始。
    if previous_trace is None:
        # 两个列表分别保存模型上下文轨迹和用户轮记录。
        queries, turns = [], []
    # 网页每次发送一轮时可能带入之前的轨迹。
    else:
        # 续接之前要核对会话 ID，防止拿到其他会话的状态。
        if previous_trace["id"] != case["id"]:
            # 拒绝身份不匹配的轨迹。
            raise ValueError("Cannot resume a different cockpit session")
        # 复制历史列表再追加，保留调用方传入的原有记录。
        queries, turns = list(previous_trace["queries"]), list(previous_trace["turns"])
    # 以最近车况恢复世界，没有历史时使用用例初始状态。
    world = world_factory(turns[-1]["after"] if turns else case["initial"])
    # 按历史轮数续接编号，逐条处理新增的用户话语。
    for index, user in enumerate(case["turns"], start=len(turns)):
        # 记录当前用户轮的整体起始时间。
        started = time.perf_counter()
        # 建立这一轮的原话、历史与可用工具约束。
        facts = TurnFacts(user["text"], turns, user.get("disabled_tools", []))
        # 保存操作前的车况快照，供判分和界面对照。
        before = deepcopy(world.state)
        # 准备完整和精简两种历史前缀。
        prefix, compact_prefix = format_turn(config.layout, turns, LABELS, facts.text)
        # 分别积累模型请求索引、执行批次、拒绝原因和选卡过程。
        step_indices, batches, rejected, routing = [], [], [], []
        # 给尚未完成的一轮设置缺省结果。
        outcome, answer, pending, active = "error", "本轮未完成。", None, []

        # 所有路由和动作模型请求都走此处，统一收集轨迹。
        def query(message, grammar, phase, *, candidates=(), allow_pair=False):
            if agent_flow:
                system = (router_step(public, candidates, allow_pair) if phase == "route"
                          else action_step(public, active, SKILLS, config.skill_guides))
                plan = engine.plan_agent
            else:
                system, plan = public, engine.plan
            # 先拼出精简版，以备上下文不足时使用。
            body = compact_prefix + message
            # 完整版带最近历史与当步要求。
            prompt = prefix + message
            # 先试完整提示，再试精简提示，两者相同时只请求一次。
            for content in dict.fromkeys((prompt, body)):
                # 仅在特定超长错误时才尝试另一份提示。
                try:
                    # 将这次组合出的文本编码为带轮次标签的用户消息。
                    q = plan(system, [{"role": "user", "content": content, "turn": index}],
                             case["id"], policy, grammar=grammar, max_tokens=64)
                    # 完成一次有效请求后无需再试精简版。
                    break
                # 检查模型上下文构建抛出的参数异常。
                except ValueError as error:
                    # 其他异常或精简版也超长时应继续向上报告。
                    if "overflow" not in str(error).lower() or content == body:
                        # 保留原始错误，让外层写入失败轨迹。
                        raise
            # 标注这次请求的阶段、轮次及是否省略历史。
            q.update(phase=phase, turn=index, omitted_history=content != prompt)
            # 记录其在会话级查询列表中的索引。
            step_indices.append(len(queries))
            # 保留模型请求和返回的全部调试信息。
            queries.append(q)
            # 移除模型输出前后的空白后交给语法签名解析。
            return q["text"].strip()

        # 用统一的规划错误处理包裹这轮状态机。
        try:
            # 先通过模型在候选索引里选出技能。
            active = route(query, facts, agent_flow=agent_flow)
            # 将初次路由结果加入执行轨迹。
            routing.append(active)
            # 每轮最多允许一次模型主动重选技能。
            rerouted = False
            # 最多运行八步动作规划，避免无法完成的对话无限循环。
            for _ in range(8):
                # 取消技能表示用户撤回这轮操作。
                if active == ["CANCEL"]:
                    # 直接反馈已取消，不触发本步工具。
                    outcome, answer = "answer", "已取消，未执行操作。"
                    # 停止该轮动作循环。
                    break
                # 限制技能表示该请求超出模拟工具的能力。
                if active == ["LIMIT"]:
                    # 给出明确的能力限制结果。
                    outcome, answer = "unsupported", "当前工具不支持这项操作，未执行。"
                    # 不再从工具菜单选择动作。
                    break
                # 合并所选技能卡允许的工具范围。
                scope = {tool for name in active for tool in SKILLS[name]["tools"]}
                # 依据原话、权限和现有回执生成结构化及文本候选。
                options, free = facts.offered(scope)
                # 空菜单且能确定执行工具不可用时，直接生成明确答复。
                if not options and not free and (unavailable_message := unavailable_answer(active, facts)):
                    # 将该轮记录为当前能力不支持。
                    outcome, answer = "unsupported", unavailable_message
                    # 结束该轮，避免把缺失工具当成执行成功。
                    break
                # 整理追问时可能需要跨轮保留的目标和证据。
                permission = pending_after_ask(facts)
                # 无可执行动作时判断是否存在强制澄清。
                clarification = clarification_needed(active, facts, permission) if not options and not free else ""
                # 宽菜单配置在无强制追问时可展示更多合格的候选。
                if config.extra_tool_options and not clarification:
                    # 补充其他技能的候选，仍通过同一证据和权限规则。
                    add_tool_options(facts, options, free)
                # 每个动作由工具 ID 和候选序号组成唯一签名。
                menu = {f"{action.tool}-{i+1}": action for i, action in enumerate(options)}
                # 把菜单中明确存在的签名转成语法字面量。
                picks = [f'"{code}"' for code in menu]
                # 默认可结束、提出追问或说明限制。
                fixed = ['"结束"', '"追问|" text', '"无法|" text']
                # 只有尚未重选过时可以主动再路由。
                if not rerouted:
                    # 把重选放入生成语法。
                    fixed += ['"重选"']
                # 有具体动作签名才允许语法中的 option 分支。
                if picks:
                    # 将可选动作规则加入根规则。
                    fixed += ['option']
                # 仅无条件的读动作可组成并行批次。
                independent = [k for k, a in menu.items() if a.tool not in WRITES and not a.guard]
                # 双技能任务可选两个不同工具族的独立读取，并列出两种顺序。
                pairs = [f"{a}+{b}" for a, b in permutations(independent, 2) if menu[a].tool[0] != menu[b].tool[0]] if len(active) > 1 else []
                # 有合法并行组合时，将组合也列入允许的根输出。
                if pairs:
                    # 序列化这些用加号连接的双动作签名。
                    fixed += [alternatives(pairs)]
                # 强制澄清只在当前没有结构化或文本候选时触发。
                if clarification:
                    # 将输出收窄为追问格式。
                    fixed = ['"追问|" text']
                # 将固定指令与原话取名指令合并为根规则。
                grammar = 'root ::= ' + ' | '.join([*fixed, *(f'"{field}|" name' for field in free)])
                # 限制自然语言文字长度，排除分隔符和换行。
                grammar += '\ntext ::= [^|\r\n]{1,80}'
                # 仅确有可提取的命名字段时，定义该字段的文字规则。
                if free:
                    # 控制名称的长度与字符范围，具体原话匹配由解析器复核。
                    grammar += '\nname ::= [^|+ \r\n（）()《》<>，,。！？：:；;]{1,24}'
                # 只在菜单非空时定义动作签名规则。
                if picks:
                    # 列出每个允许模型签发的具体编号。
                    grammar += '\noption ::= ' + ' | '.join(picks)
                # 原始布局保留模型选卡顺序，其他布局使用稳定排序。
                displayed_skills = active if config.layout == "original" else sorted(active)
                # 按配置决定是否在短标签外提供技能正文。
                bodies = ""
                if config.skill_guides and not agent_flow:
                    bodies = "\n".join(SKILLS[name]["body"] for name in displayed_skills)
                # 只展示最近四条工具回执，控制提示长度。
                observations = "\n".join(summarize_call(c["tool"], c["receipt"]) for c in facts.calls[-4:])
                # 电量条件还需要把实际判定结果给模型。
                if facts.guards:
                    # 取得最新一条条件检查回执。
                    g = facts.guards[-1]
                    # 记录比较符、阈值、实测电量和真假。
                    observations += f"\n条件{g['comparison']}{g['threshold']}%，实际{g['actual']}%，{'成立' if g['matched'] else '不成立'}。"
                # 为每个编号附上中文操作说明。
                visible = "\n".join(f"{code} {act.label}" for code, act in menu.items())
                # 原话取名类候选明确要求模型只输出原话中的对应名称。
                free_text = "\n".join(f"可用 {field}| 后接原话中的{field}，只输出该名称" for field in free)
                # 列出所选技能范围内被禁用的工具。
                unavailable = "、".join(TOOLS[t] for t in sorted(facts.disabled & scope))
                # 追问需求是本步的初始警告文本。
                warning = clarification
                # 读取到活动导航时，启动导航的技能必须知道当前限制。
                if facts.last("N1", current=True).get("navigation_active") and "NAV_START" in active:
                    # 引导模型向用户说明当前活动路线无法被此工具覆盖。
                    warning += "已有活动导航，本工具不能覆盖，请告知。"
                # 拼接技能正文和回执，明确本轮是否已有工具返回。
                prompts = [bodies, f"本轮回执\n{observations}" if observations else "本轮还没有工具回执。",
                           # 仅在存在可用动作时展示候选列表。
                           f"允许操作\n{visible}\n{free_text}" if visible or free_text else "当前没有可签发工具。",
                           # 将禁用工具与本步的限制提示附在后面。
                           f"不可用工具 {unavailable}" if unavailable else "", warning,
                           # 提醒模型有授权且参数齐备时签发对应编号。
                           "用户授权且有待执行动作时，直接签发相应编号。已完成或撤回才结束。"
                           # 可并行的情况下补充加号语法的使用说明。
                           + ("两个独立查询可以用+签发。" if pairs else "") +
                           # 区分信息不足应追问和能力不足应解释。
                           "信息不足可追问，缺能力时说明具体限制。"
                           # 仍可重选时，把该选择也写入提示。
                           + ("技能不适合可选重选。" if not rerouted else "")]
                # 跳过空区块，调用模型产出下一步签名。
                signed = query("\n".join(p for p in prompts if p), grammar, "action")
                # 在最近一次模型记录中保存菜单规模和工具范围。
                queries[-1].update(menu_options=len(options) + len(free), offered_tools=sorted(
                    # 工具范围同时包含固定动作和需要从原话提取名称的工具。
                    {act.tool for act in options} | {tool for tool, _ in free.values()}))
                # 模型明确结束时，把对话转成可展示的答复。
                if signed == "结束":
                    # 记录正常答复类型。
                    outcome = "answer"
                    # 收集真实回执，生成这次答复。
                    answer = answer_from_receipts(facts)
                    # 离开动作循环。
                    break
                # 识别追问与能力限制两种自由文本输出。
                if signed.startswith(("追问|", "无法|")):
                    # 只在第一个分隔符处拆分，取出动作和答复正文。
                    prefix, answer = signed.split("|", 1)
                    # 把模型输出的签名映射成客户端使用的结果类型。
                    outcome = "ask" if prefix == "追问" else "unsupported"
                    # 追问时可能需要把尚未执行的动作延续到下一轮。
                    if outcome == "ask":
                        # 保存之前构造的待确认状态和证据。
                        pending = permission
                        # 开窗确认必须让用户知道有空调开启这个前提。
                        if pending and pending["kind"] == "window" and "空调" not in answer:
                            # 若模型追问遗漏原因，就在答复前补上空调提示。
                            answer = "空调正在运行，开窗会增加耗能。" + answer
                    # 追问或能力限制都结束当前轮。
                    break
                # 识别模型请求的唯一一次技能重选。
                if signed == "重选" and not rerouted:
                    # 重选时把已经拿到的工具回执加入技能选择请求。
                    active = route(query, facts, after_tools=True, agent_flow=agent_flow)
                    # 记录本轮出现过的每组选卡结果。
                    routing.append(active)
                    # 此后从输出语法中移除再次重选。
                    rerouted = True
                    # 回到循环，按新技能重建动作菜单。
                    continue
                # 将模型签名转换成已经校验过参数来源的动作对象。
                plan = decode_selection(signed, menu, free, facts.text)
                # 执行前还需检查并行组合是否合法。
                try:
                    # 调用工具并取得本批实际执行信息。
                    batch = execute(plan, world, facts)
                # 捕捉计划执行校验的错误。
                except ValueError as error:
                    # 将被拒绝的原签名及原因保存在轨迹中。
                    rejected.append({"stage": "action", "reason": str(error), "signed": signed})
                    # 回到动作循环，给下一步模型请求机会。
                    continue
                # 保存成功返回的批次及其工具执行耗时。
                batches.append(batch)
                # 用技能终点和实际回执判断是否完成用户目标。
                if finished(active, facts, batch):
                    # 用实际回执给出本轮最终答复。
                    outcome, answer = "answer", answer_from_receipts(facts)
                    # 工具目标完成后停止继续生成。
                    break
        # 捕捉无效模型选择、菜单取值或提示长度等规划错误。
        except (ValueError, KeyError) as error:
            # 保留原因供界面和评测诊断。
            rejected.append({"stage": "planner", "reason": str(error)})

        # 保存这一轮的输入、选卡历史和实际工具调用。
        turns.append({"text": user["text"], "route": "llm", "skills": active, "routing": routing, "calls": facts.calls,
                      # 同时保存条件判定、批次信息及写入前后的状态。
                      "guards": facts.guards, "batches": batches, "before": before, "after": deepcopy(world.state),
                      # 加入答复、待确认信息以及对应模型请求的索引。
                      "outcome": outcome, "answer": answer, "pending": pending, "queries": step_indices,
                      # 整轮延迟包含选卡、动作规划和工具执行。
                      "rejected": rejected, "elapsed_ms": (time.perf_counter() - started) * 1000})
    # 返回完整会话轨迹，供网页续接或命令行评分。
    return {"id": case["id"], "turns": turns, "queries": queries}


# 将模型签名解析成可调用的工具对象。
def decode_selection(signed, menu, free, text):
    # 带分隔符的动作表示从用户原话中取一个名称。
    if "|" in signed:
        # 解析名称类别和模型提取的具体文字。
        field, literal = signed.split("|", 1)
        # 仅能使用当前菜单允许的字段对应的工具和参数名。
        tool, argument = free[field]
        # 去除两端空白与常见引号、书名号。
        literal = literal.strip().strip('《》「」“”')
        # 名称必须非空、长度合规，且确实出现在当前原话中。
        if not literal or len(literal) > 32 or literal not in text:
            # 拒绝模型自行增加地名、歌名或人名。
            raise ValueError(f"未从原话取得{field}")
        # 生成已绑定文字参数的单个查询动作。
        return [Action(tool, {argument: literal}, f"查{literal}")]
    # 其他签名直接映射到菜单，可以由加号连接多个动作。
    return [menu[code] for code in signed.split("+")]


# 执行单步计划并把工具回执写入本轮事实。
def execute(plan, world, facts):
    # 提取工具列表，用于检查及批次轨迹。
    names = [a.tool for a in plan]
    # 并行批里不允许写工具、带条件的动作或重复工具。
    if len(plan) > 1 and (set(names) & WRITES or any(a.guard for a in plan) or len(names) != len(set(names))):
        # 发现不满足独立读取约束的组合就拒绝执行。
        raise ValueError("并行只含独立的无条件读取")

    # 把一个动作执行为带完整参数的回执记录。
    def apply(action):
        # 写入统一的工具 ID、实际参数与 world 返回值。
        return {"tool": action.tool, "args": action.args, "receipt": world.apply(action.tool, action.args)}

    # 开始测量当前工具批次的耗时。
    start = time.perf_counter()
    # 仅多动作批次需要启动线程池。
    if len(plan) > 1:
        # 实际并行由最多两个线程完成。
        with ThreadPoolExecutor(max_workers=2) as pool:
            # map 按计划顺序产出结果，保留签名到回执的对应关系。
            calls = list(pool.map(apply, plan))
    # 单动作直接在当前线程执行。
    else:
        # 用单元素列表统一后续回执处理。
        calls = [apply(plan[0])]
    # 逐个对齐执行动作与其工具回执。
    for action, call in zip(plan, calls):
        # 只有携带电量守卫的动作才需要计算条件。
        if action.guard:
            # 解包模型从本轮候选中签发的比较符和阈值。
            op, threshold = action.guard
            # 用工具返回的当前电量检验条件。
            actual = call["receipt"].get("soc_pct")
            # 记录比较条件和实际读数，供下一步行动和评分使用。
            facts.guards.append({"comparison": op, "threshold": threshold, "actual": actual,
                                 # 只在有读数时做比较，缺少读数视为未满足。
                                 "matched": actual is not None and COMPARISONS[op](actual, threshold)})
    # 将完整回执加入本轮事实，供后面的选项生成读取。
    facts.calls.extend(calls)
    # 批次只返回工具序列和用时，具体参数与回执已保存到 facts。
    return {"tools": names, "elapsed_ms": (time.perf_counter() - start) * 1000}
