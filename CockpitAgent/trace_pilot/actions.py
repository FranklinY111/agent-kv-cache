# 把用户原话和已获取的回执转换成模型能够签发的工具候选。
"""Build signable tool options from the request and actual session receipts."""

# 用数据类保存一个完整候选动作。
from dataclasses import dataclass
# 将中文比较符映射到 Python 的比较函数。
import operator
# 用正则提取数值、对象、意图线索和名称。
import re
# 在规则匹配前统一中文和全角字符格式。
import unicodedata

# 使用模拟工具共享的地点类别及车窗定义。
from trace_pilot.world import CATEGORIES, WINDOWS


# 中文整数、小数以及阿拉伯数字共用这一段正则。
NUM = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+(?:点[零一二三四五六七八九]+)?)"
# 将前排的位置叫法映射到固定的温区或车窗编号。
ZONE_WORDS = {"DRIVER": "主驾|驾驶位|司机位|驾驶座", "PASSENGER": "副驾|前排乘客",
              # 加入左右后窗和全车范围的常见叫法。
              "REAR_LEFT": "左后", "REAR_RIGHT": "右后", "ALL": "全车|所有车窗|全部车窗|全关|全部座位"}
# 为候选说明和回执摘要提供中文显示名。
ZONE_NAMES = {**WINDOWS, "ALL": "全部", "ALL_ZONES": "全车"}
# 温度读取只提供主驾和副驾两个独立的数据字段。
TEMP_FIELDS = {"DRIVER": "driver_c", "PASSENGER": "passenger_c"}
# 这些比较符的函数用于对实际电量评估阈值。
COMPARISONS = {"不高于": operator.le, "低于": operator.lt, "不低于": operator.ge,
               # 同一映射也支持高于和等于。
               "高于": operator.gt, "等于": operator.eq}
# 为媒体暂停动作收集常用语。
MEDIA_ACTIONS = {"pause": "暂停|先停|停一下|停一停|音乐先停",
                 # 用继续和切歌的词组对应其他媒体控制动作。
                 "resume": "继续播放|恢复|继续播|接着放", "next": "切歌|下一首|换一首"}
# 文本查询的对话字段和实际工具参数名通过此表对应。
TEXT_TOOLS = {"N2": ("地名", "location"), "M1": ("歌名", "query"), "T1": ("姓名", "name")}
# 每类具名工具各自定义从原话截取参数的模式。
SPAN_PATTERNS = {
    # 提取导航、查找或地点说明里的地名，并用后续词语限定边界。
    "N2": (r"(?:导航(?:到|去)|去|从|在|找|解析地名|查地名)\s*([\w·]{1,18}?)(?=的(?:路线|充电站|咖啡馆|停车场)|[，,。！？；]|有哪些|找一家|选项|$)",
           # 单独支持「在某区找」这类不带标点的表述。
           r"(?:在|查找)([\w·]{1,12}?区)(?=找|查|搜|看看)"),
    # 截取呼叫或查询联系人时说出的姓名。
    "T1": (r"(?:给|拨给|打给|通讯录里|找)\s*([\w·]{1,12}?)(?=打电话|的(?:通讯录|联络方式|手机|电话|号码)|[，,。！？；]|$)",),
    # 优先识别书名号括起来的歌曲，再匹配常见点歌句式。
    "M1": (r"《([^》]{1,24})》", r"(?:歌名|点播|点一首|想听)\s*([\w·]{1,18}?)(?=[，,。！？；]|$)"),
}
# 记录常用状态读取动作的中文标题。
READS = {"C1": "读取主副驾温度", "C3": "读取空调开关", "E1": "读取电量",
         # 车窗和导航读取也可直接生成候选。
         "W1": "读取车窗开度", "N1": "读当前导航"}


# 冻结动作的字段绑定，让一条菜单签名始终指向同一动作。
@dataclass(frozen=True)
# 一条可供模型选择的工具调用。
class Action:
    # 注册表中的工具短编号。
    tool: str
    # 即将传给模拟工具的结构化参数。
    args: dict
    # 写进模型菜单的中文说明。
    label: str
    # 条件动作保存比较符和电量阈值。
    guard: tuple | None = None


# 将一段匹配到的中文或阿拉伯数字转为数值。
def value(fragment):
    """Parse a single matched quantity, including Chinese decimals and half degrees."""
    # 按当前支持的十、百结构解析中文整数。
    def whole(part):
        # total 保存已乘过单位的部分，digit 保存当前数字。
        total = digit = 0
        # 依次消费每个数字或单位字符。
        for char in part:
            # 读到十或百就结算前面的数字。
            if char in "十百":
                # 若单位前省略数字，按一计算，例如「十」为 10。
                total += (digit or 1) * (10 if char == "十" else 100)
                # 单位结算后清空当前数字，继续解析个位等后续输入。
                digit = 0
            # 字符为数字时，留待遇到单位或结束时结算。
            else:
                # 将「两」「〇」统一后，用位置确定对应数值。
                digit = "零一二三四五六七八九".index(char.replace("两", "二").replace("〇", "零"))
        # 把结算过的部分和最后的数字相加。
        return total + digit

    # 先做 NFKC，兼容全角数字和符号。
    text = unicodedata.normalize("NFKC", fragment)
    # 在短片段中寻找第一个可识别的数字。
    match = re.search(NUM, text)
    # 无主体数字时还要识别独立的「半度」。
    if not match:
        # 半度本身也是有效的温度量。
        if "半度" in text:
            # 返回 0.5°C 对应的数值。
            return 0.5
        # 其余无法解析的片段报告原输入。
        raise ValueError(f"缺少数值 {fragment}")
    # 取正则匹配出的数字文本。
    token = match.group()
    # 数字开头表示阿拉伯数字分支。
    if token[0].isdigit():
        # 转为浮点数，兼容整数与小数。
        amount = float(token)
    # 中文数字按整数部分与小数部分分别处理。
    else:
        # 用「点」拆开整数和逐位小数。
        integer, _, fraction = token.partition("点")
        # 逐字解码小数部分，保留如「零五」的前导零。
        decimal = "".join(str(whole(c)) for c in fraction)
        # 组合出 Python 可解析的小数形式。
        amount = float(f"{whole(integer)}.{decimal}")
    # 数字后带半或度半时额外加 0.5。
    return amount + 0.5 if re.match("度?半", text[match.end():]) else amount


# 从同一句话中提取涉及电量或开度的整数百分比。
def percentages(text):
    # 支持「百分之」「%」「个百分点」以及「成」。
    pattern = rf"百分之({NUM})|({NUM})\s*(%|个百分点|成)"
    # 维护按输入顺序出现的去重结果。
    values = []
    # 顺序处理所有带百分比单位的匹配。
    for match in re.finditer(pattern, text):
        # 一成等于十个百分点，其他格式直接使用解析数值。
        amount = value(match[1] or match[2]) * (10 if match[3] == "成" else 1)
        # 只接受 0 到 100 的整数百分比，并跳过重复值。
        if 0 <= amount <= 100 and float(amount).is_integer() and int(amount) not in values:
            # 转为整数以符合工具参数的类型。
            values.append(int(amount))
    # 返回保持原出现顺序的候选百分比。
    return values


# 查找含摄氏度单位的温度或温差。
def degrees(text):
    # 使用完整匹配片段解析「22度半」等说法。
    found = [value(m[0]) for m in re.finditer(rf"{NUM}\s*(?:°C|℃|度)(?:半)?", text)]
    # 单独的「半度」没有前置数字，由此补进结果。
    if "半度" in text:
        # 加入半度这个候选值。
        found.append(.5)
    # 保留出现顺序并去掉重复度数。
    return list(dict.fromkeys(found))


# 判断用户是否正在主动撤回当轮操作。
def cancel(text):
    # 从句首匹配常见取消指令，避免把其他上下文里的词误作撤回。
    return re.match(r"^(?:算了|取消(?:[。！!]?$|刚才|这次|选择|点歌|开窗)|撤销|不用了|不用选了|不要了|先别开了|都别播|别打了)", text.strip()) is not None


# 从当前允许的窗位或温区中找到用户提到的位置。
def physical_zones(text, allowed):
    # 按传入范围顺序检查各位置的别称。
    return [zone for zone in allowed if re.search(ZONE_WORDS[zone], text)]


# 尝试识别相对设置时被当作参照的位置。
def named_reference(text, allowed):
    # 识别「照」「比」「跟」等词后面的温区或窗位。
    return next((zone for zone in allowed if re.search(r"(?:照着|照|比|跟|参照|参考|按着|对齐|和|与)\s*(?:"
                                                       # 每个位置使用自己的别称，无法找出参照时返回空值。
                                                       + ZONE_WORDS[zone] + ")", text)), None)


# 结合原话从已知的回执候选中选择一个条目。
def choose_item(items, text, labels):
    # 没有候选时无法解析指代。
    if not items:
        # 返回空列表，交由 Agent 追问或继续查找。
        return []
    # 先识别「第二家」「第三条」「第一个」等序号。
    ordinal = re.search(r"第([1-9一二两三四五六七八九])(?:个|家|首|条|项|位|版)", text)
    # 命中序号时优先按候选返回顺序处理。
    if ordinal:
        # 用户序号从一开始，转成 Python 下标。
        i = int(value(ordinal[1])) - 1
        # 用切片安全取得一个候选，序号越界时自然为空。
        return items[i:i + 1]
    # 没有序号时按指定优先级检查标签字段。
    for label in labels:
        # 找出在原话中出现了真实标签的条目。
        exact = [row for row in items if str(row.get(label) or "\0") in text]
        # 只有标签唯一命中时才能直接选择。
        if len(exact) == 1:
            # 返回由该标签确定的条目。
            return exact
    # 所有标签仍有歧义时，仅在候选本就唯一的情况下返回。
    return items if len(items) == 1 else []


# 从用户原话直接抽出地名、歌名或姓名候选。
def named_options(tool, text):
    # 查出该文本工具的显示字段和真实参数名。
    field, argument = TEXT_TOOLS[tool]
    # 「那家」「他」等指代需先走已有回执，「出发」等是操作词。
    deictic = {"那里", "那儿", "那边", "这里", "这儿", "这边", "那家", "这家", "他", "她", "它", "开始导航", "启动导航", "出发"}
    # 用各类匹配式找出文本片段，过滤指代并按顺序去重。
    found = dict.fromkeys(m[1] for pattern in SPAN_PATTERNS[tool] for m in re.finditer(pattern, text) if m[1] not in deictic)
    # 为每个匹配的名称生成带工具参数的候选。
    return [Action(tool, {argument: name}, f"查{field} {name}") for name in found]


# 收集一轮规划可依赖的事实，并从事实中计算下一步菜单。
class TurnFacts:
    # 接收本轮话语、已有会话历史和被禁用的工具。
    def __init__(self, text, history, disabled):
        # 统一兼容字符并清理首尾空白，作为规则和名称核对的文本。
        self.text = unicodedata.normalize("NFKC", text).strip()
        # 最近一轮可提供直接追问、回执和待确认状态。
        self.prior = history[-1] if history else {}
        # 保存完整历史，让用户能引用较早一轮的温度。
        self.history = history
        # 本轮实际执行的工具回执从空列表开始。
        self.calls = []
        # 实测电量触发的条件比较结果也从空列表开始。
        self.guards = []
        # 将禁用工具冻结为集合，用于过滤候选。
        self.disabled = frozenset(disabled)
        # 预先抽取本轮的百分比参数。
        self.percent = percentages(self.text)
        # 同时出现百分比和电量相关词时才可能是电量守卫。
        self.conditional = bool(self.percent and re.search(r"电量|电池|SOC", self.text, re.I)
                                # 还要求出现条件或联动语气。
                                and re.search(r"若|如果|才|就|否则|再|只要", self.text))
        # 计算当前是否是撤销请求。
        self.cancelled = cancel(self.text)

    # 查找指定工具最近一次成功的回执。
    def last(self, tool, current=False):
        # current 模式仅看当前轮，否则允许回看上一轮。
        seen = [self.calls] if current else [self.calls, self.prior.get("calls", [])]
        # 优先扫描本轮回执列表。
        for batch in seen:
            # 从最近执行的调用往前找。
            for call in reversed(batch):
                # 只接收匹配工具 ID 且回执没有 error 的结果。
                if call["tool"] == tool and "error" not in call["receipt"]:
                    # 第一个满足条件的就是最近可用证据。
                    return call["receipt"]
        # 允许看历史时，还可从此前保存的追问状态取证据。
        if not current and self.prior.get("pending"):
            # 根据工具 ID 返回追问期间延续的对应回执。
            return self.prior["pending"].get("evidence", {}).get(tool, {})
        # 缺失时使用空字典，便于调用方用 get 读取。
        return {}

    # 根据选中技能、当前状态和实际业务证据生成可签发菜单。
    def offered(self, scope):
        # 已撤销或电量守卫已判断为假时，不再提供动作。
        if self.cancelled or self.conditional and self.guards and not self.guards[-1]["matched"]:
            # 固定候选和原话取名候选均为空。
            return [], {}
        # 记住技能范围最初是否包括车窗写入。
        window_scope = "W2" in scope
        # 从卡片允许的工具中减掉本轮禁用的工具。
        scope = set(scope) - self.disabled
        # 开窗分支只在确有前置要求时保留额外的 C3。
        if window_scope and not re.search(r"(?:查|问|读).*空调|空调.*(?:开没开|开着吗)", self.text):
            # 窗写不可用、已有确认或没有超过 25% 的目标时，C3 不是本次开窗的必需前置。
            if "W2" not in scope or self.confirmed_window() or not any(n > 25 for _, n in self.window_targets()):
                # 从有效范围移除空调读取候选。
                scope.discard("C3")
        # 启动新导航依赖于本轮导航状态。
        if "N5" in scope:
            # 查询 N1 本轮最新的有效回执。
            status = self.last("N1", current=True)
            # 尚未读取状态或正在导航时，不能继续启动路线。
            if not status or status.get("navigation_active"):
                # 移除该链路的地名解析、算路及启动候选，保留可用的状态查询。
                scope -= {"N2", "N4", "N5"}
        # 条件联动在尚未实测电量前不能继续到目标动作。
        if self.conditional and not self.guards:
            # 当前阶段只允许读取电量并判断条件。
            scope &= {"E1"}
        # 随后可从原话计算条件成立时的工具范围。
        elif self.conditional:
            # 把范围收窄到本次用户实际请求的联动工具。
            scope &= self.conditional_tools()
        # 区间续航若已给出起止百分比，通常无需再获取现有电量。
        elif ("E2" in scope and len(self.percent) >= 2
              # 同时要求查询当前或剩余电量时保留 E1。
              and not re.search(r"(?:同时|顺便|此外).*?(?:当前|剩余).*?电量", self.text)):
            # 只请求区间距离时从菜单移除 E1。
            scope.discard("E1")
        # 准备带确定参数的候选列表。
        options = []
        # 以固定顺序遍历工具，保持菜单编号可复现。
        for tool in TOOLS_ORDER:
            # 普通工具在范围内才生成，原话取名工具在后面处理。
            if tool in scope and tool not in TEXT_TOOLS:
                # 将当前证据能支持的具体动作加入菜单。
                options.extend(self.for_tool(tool))
        # 另建字典存放可由模型从原话摘取的文本字段。
        free = {}
        # 遍历地名、歌名和姓名三种工具。
        for tool, (verb, arg) in TEXT_TOOLS.items():
            # 禁用或超出范围的工具跳过，同一轮已查到有效结果也跳过。
            if tool not in scope or self.last(tool, current=True):
                # 只让仍需要查询的名字进入候选。
                continue
            # 已能选定联系人时应从已有候选接续。
            if tool == "T1" and self.contact_choice():
                # 不重复调用姓名搜索。
                continue
            # 已选定地点或者正在引用上次路线时，优先使用已有回执。
            if tool == "N2" and (self.place_choice() or self.last("N4") and re.search(r"那条|最快|免收费|现在出发", self.text)):
                # 当前原话有新的明确地名时仍可解析。
                if not named_options(tool, self.text):
                    # 没有新地名就沿用已有证据，不提供新的地名搜索。
                    continue
            # 从原话提取该工具已明确匹配的名称。
            named = named_options(tool, self.text)
            # 能直接提取时，把具体参数写进候选。
            if named:
                # 加入已有明确地名、歌名或姓名的操作。
                options.extend(named)
            # 对纯路线指代或开始导航的说法，要有新地名线索才允许自由取名。
            elif tool != "N2" or not re.search(r"那条|出发|开始导航|启动导航", self.text) or re.search(r"去|到", self.text):
                # 记录领域字段到工具 ID 和参数名的映射。
                free[verb] = (tool, arg)
        # 收集本轮执行过的工具和参数对。
        seen = [(c["tool"], c["args"]) for c in self.calls]
        # 从结构化菜单滤掉重复动作，同时返回可从原话取名的字段。
        return [a for a in options if (a.tool, a.args) not in seen], free

    # 对通过电量检查的联动任务，找出原话支持的后续工具。
    def conditional_tools(self):
        # 对几个支持联动的领域给出意图词。
        cues = {
            # 支持读取或调节温度及部分媒体控制。
            "C1": r"查.*温度|读.*温度|报.*温度", "C2": r"设.*度|调.*度", "M2": r"暂停|恢复|切歌|下一首",
            # 同时覆盖导航状态读取、地点查找、设施搜索和车窗控制。
            "N1": r"当前.*导航|查.*目的地", "N2": r"找.*区", "N3": r"找.*充电站|找.*停车场", "W2": r"[开关].*窗",
        }
        # 只启用当前文字匹配到的工具。
        allowed = {tool for tool, pattern in cues.items() if re.search(pattern, self.text)}
        # 车窗设置还可能依赖空调状态前置检查。
        if "W2" in allowed:
            # 为后续的车窗许可判断保留空调查询。
            allowed.add("C3")
        # 将原话支持的工具集合与技能范围交叉使用。
        return allowed

    # 从已经获得的联系人候选中解析用户确认的对象。
    def contact_choice(self):
        # 优先看本轮 T1 的最新搜索结果。
        current = self.last("T1", current=True).get("contacts", [])
        # 无本轮结果时也可取直接上一轮或追问保存的候选。
        prior = self.last("T1").get("contacts", [])
        # 判定原话是否明确用序号或指示词选择联系人。
        selected = re.search(r"第[\d一二三四五].{0,2}(?:位|个)|那位|那个", self.text)
        # 只在原话指向历史候选的序号、关系或姓名时保留它。
        visible = current or [p for p in prior if selected or p["label"] in self.text or p["name"] in self.text]
        # 依序号、关系和姓名做消歧，避免任选同名者。
        return choose_item(visible, self.text, ("label", "name"))

    # 判断用户是否在选择当前或前一个设施列表里的条目。
    def place_choice(self):
        # 需要序号或指向已知地点的明显说法。
        if not re.search(r"第[\d一二两三四五六七八九].{0,2}(?:家|个)|那里|那家|它", self.text):
            # 缺少选择线索就不从列表猜测。
            return []
        # 利用 N3 的真实搜索回执进行选择。
        return choose_item(self.last("N3").get("places", []), self.text, ("name",))

    # 为指定的工具生成符合当前证据的候选动作。
    def for_tool(self, tool):
        # 统一使用规范化后的本轮原话。
        text = self.text
        # 电量条件的第一步是获取实测的当前电量。
        if tool == "E1" and self.conditional:
            # 每条候选同时带比较符和阈值，执行阶段根据实际回执比较。
            return [Action(tool, {}, f"读电量，判断电量{op}{n}%", (op, n))
                    # 阈值只来自原话中的百分比，具体比较方式由模型签发。
                    for n in self.percent for op in COMPARISONS]
        # 常用读取可直接按工具签名生成。
        if tool in READS:
            # 导航状态读取附带详情标记，其余常用读取无需参数。
            return [Action(tool, {"detailed_information": True} if tool == "N1" else {}, READS[tool])]
        # 调温涉及数值、温区与相对参照的专门逻辑。
        if tool == "C2":
            # 将候选构造交给温控规则。
            return self.temperature_options()
        # 对 E2 计算合规的起止电量。
        if tool == "E2":
            # 需要当前电量时只使用本轮读到的 E1 结果。
            start = self.last("E1", current=True).get("soc_pct")
            # 已提取的百分比按原话顺序使用。
            numerals = self.percent
            # 用户提供至少两个百分比时可直接决定区间。
            if len(numerals) >= 2:
                # 前两个用户给出的数值分别作为起点和终点。
                begin, end = numerals[:2]
            # 用户只给保留电量时，起点来自实时读数。
            elif len(numerals) == 1 and start is not None:
                # 当前电量作起点，原话给出的值作终点。
                begin, end = start, numerals[0]
            # 用户问剩余续航且已经读到当前电量时使用零作为终点。
            elif start is not None and re.search(r"还能跑|剩余续航|还能开", text):
                # 用实测起点估算剩余可行驶里程。
                begin, end = start, 0
            # 缺少能确定的起点或终点时停止提供计算。
            else:
                # 等待先完成读电量或让用户补足参数。
                return []
            # 仅提供非递增的电量区间。
            if begin >= end:
                # 将有效的起点和终点写进 E2 参数。
                return [Action(tool, {"initial_state_of_charge": begin, "final_state_of_charge": end},
                               # 在菜单说明中显示本次计算使用的区间。
                               f"算{begin}%至{end}%公里数")]
            # 结束电量高于起始电量时不提供候选。
            return []
        # 对 W2 计算窗位与允许的开度。
        if tool == "W2":
            # 先得到用户提到的目标或已经确认的目标。
            targets = self.window_targets()
            # 仅用本轮读取的空调开关来判断可否直接开窗。
            ac = self.last("C3", current=True).get("ac_on")
            # 也检查用户是否明确确认过之前的同一个目标。
            confirmed = self.confirmed_window()
            # 把合规窗位和比例绑定到车窗工具参数。
            return [Action(tool, {"window": zone, "percentage": n}, f"{ZONE_NAMES[zone]}窗设{n}%")
                    # 开度不超过 25%、空调关闭或确认目标完全一致时可签发。
                    for zone, n in targets if n <= 25 or ac is False or confirmed == (zone, n)]
        # P1 按领域读取偏好。
        if tool == "P1":
            # 原话应提供与偏好、习惯或默认值有关的线索。
            if not re.search(r"偏好|平常|平时|习惯|惯用|默认", text):
                # 没有偏好语义时不生成读偏好的动作。
                return []
            # 温度和路线偏好分别用领域词识别。
            items = (("climate", "温度", "空调|温度|温区"), ("route", "路线", "导航|路线|收费"))
            # 匹配到的类别才加入对应偏好查询。
            return [Action(tool, {"category": k}, f"查{label}偏好") for k, label, terms in items if re.search(terms, text)]
        # N3 根据类别与地点信息查附近设施。
        if tool == "N3":
            # 根据用户提到的类别选兴趣点类型，并兼容只说「充电」。
            choices = [key for key, label in CATEGORIES.items() if label in text or key == "charging" and "充电" in text]
            # 优先使用本轮已解析的地点列表。
            areas = self.last("N2", current=True).get("locations", [])
            # 未做过地名解析且原话也没提示外部区域时，可用当前位置。
            if not areas and not self.last("N2", current=True) and not re.search(r"[\w]区|园区|附近的[\w]+镇", text):
                # 以 HERE 作为工具能识别的本地起点。
                areas = [{"location_id": "HERE", "name": "当前位置"}]
            # 为明确的地点与类别组织请求参数和说明。
            return [Action(tool, {"location_id": a["location_id"], "category_poi": k}, f"在{a['name']}搜{CATEGORIES[k]}")
                    # 每个区域可以分别查相关类别。
                    for a in areas for k in choices]
        # N4 必须从已有证据获得目的地 ID。
        if tool == "N4":
            # 优先取本轮地名解析的结果。
            places = self.last("N2", current=True).get("locations", [])
            # 没有新解析结果或待解析新地名时，可以看上下文候选。
            if not places and not self.last("N2", current=True) and not named_options("N2", text):
                # 先接受已解析的设施选择，或在设施列表里消歧。
                places = self.place_choice() or choose_item(self.last("N3").get("places", []), text, ("name",))
                # 没有设施回执时，再看上一次成功的地名解析。
                if not places and not self.last("N3"):
                    # 从地名候选按用户表达确定具体目的地。
                    places = choose_item(self.last("N2").get("locations", []), text, ("name",))
            # 已有路线且用户只是在选择或要求出发时，可直接用已有路线信息。
            if not self.last("N4", current=True) and self.last("N4") and re.search(r"那条|第[一二三四\d].?条|现在出发", text):
                # 清空待算路的地点，防止重复计算。
                places = []
            # 将确认后的目的地 ID 与当前定位组合成算路请求。
            return [Action(tool, {"start_id": "HERE", "destination_id": p["location_id"]}, f"算去{p['name']}的路线")
                    # 为每个有效目的地生成一条候选。
                    for p in places]
        # 开始导航有自己的状态和路线选择约束。
        if tool == "N5":
            # 把判断委托给导航专用方法。
            return self.navigation_options()
        # 查联系人详情需要已有的联系人 ID。
        if tool == "T2":
            # 将选定联系人对应的 ID 作为 T2 参数。
            return [Action(tool, {"contact_id": p["contact_id"]}, f"查{p['label']}{p['name']}的号码")
                    # 避免从未经消歧的姓名直接取号码。
                    for p in self.contact_choice()]
        # 拨号候选必须有明确的来电意图。
        if (tool == "T3" and re.search(r"拨|打给|打电话|给.*打|打过去|打吧|打那|打一下", text)
                # 用户表达暂不拨号或撤回时不出现 T3 候选。
                and not re.search(r"(?:别|不用|不要|不必|先不).{0,6}(?:拨|打)", text)):
            # T3 只使用本轮得到的 T2 回执。
            person = self.last("T2", current=True)
            # 有可用号码才可显示拨号操作。
            if person.get("phone_number"):
                # 以查到的实际号码为参数，并在候选上展示联系人姓名与关系。
                return [Action(tool, {"phone_number": person["phone_number"]}, f"模拟拨给{person['label']}{person['name']}")]
        # 媒体播放候选统一由媒体方法计算。
        if tool == "M2":
            # 该方法负责媒体的权限和曲目选择条件。
            return self.media_options()
        # 该工具此时没有支持的动作时返回空列表。
        return []

    # 从最近一轮的待确认记录解析本轮许可。
    def confirmed_window(self):
        # 读取可选的 pending 对象。
        pending = self.prior.get("pending") or {}
        # 只有待确认类型为开窗且整句话是明确同意时才确认。
        if pending.get("kind") == "window" and re.fullmatch(r"(?:可以|同意|确认|确认开|可以开|就这么开|开吧|对|是的)(?:[。！!])?", self.text):
            # 返回先前要求确认的同一窗位与开度。
            return tuple(pending["target"])
        # 未得到明确确认时不提供额外许可。
        return None

    # 收集用户明确请求或确认的车窗目标。
    def window_targets(self):
        # 优先检查是否刚确认了上一轮的待办。
        if confirmed := self.confirmed_window():
            # 直接沿用已确认的单个目标。
            return [confirmed]
        # 否则从本轮原话重新提取目标。
        text = self.text
        # 只保留明确提到的四个实际窗位。
        zones = physical_zones(text, WINDOWS)
        # 「全车」「全开」等覆盖单个窗位的表达。
        if re.search(r"全车|所有|全部|全关|全开", text):
            # 用工具的 ALL 参数代表全车。
            zones = ["ALL"]
        # 已明确提供比例时沿用原话中的值。
        amounts = self.percent
        # 「关上」等没给百分比的说法表示归零。
        if not amounts and re.search(r"关上|关闭|关掉|全关", text):
            # 将关窗设为 0%。
            amounts = [0]
        # 全开未给具体比例时，默认达到最大开度。
        if not amounts and "全开" in text:
            # 将全开设为 100%。
            amounts = [100]
        # 同步开度要以本轮读取的 W1 回执为准。
        positions = self.last("W1", current=True).get("windows", {})
        # 用户要求同步时从另一扇车窗获取参照开度。
        if re.search(r"一样|同步|照着|相同", text):
            # 同步必须能识别恰好两个位置。
            if len(zones) != 2:
                # 窗位不足时返回空列表，让调用方继续澄清。
                return []
            # 尝试用「照着某窗」确定作为源的一侧。
            reference = named_reference(text, WINDOWS)
            # 在两个位置间枚举目标和参照的组合。
            return [(z, positions[s]) for z, s in ((zones[0], zones[1]), (zones[1], zones[0]))
                    # 按语言线索限定参照，并要求其历史开度为有效整数。
                    if (reference is None or reference == s) and type(positions.get(s)) is int]
        # 绝对设置通过窗位与有效百分比组合。
        return [(z, n) for z in zones for n in amounts]

    # 根据话语和回执构造允许的调温动作。
    def temperature_options(self):
        # 使用当前规范化请求。
        text = self.text
        # 从原话提取前排两侧或全车温区。
        zones = physical_zones(text, (*TEMP_FIELDS, "ALL"))
        # 全车请求有专用的工具参数枚举。
        if "ALL" in zones:
            # 转换为 C2 接受的 ALL_ZONES。
            zones = ["ALL_ZONES"]
        # 仅在上轮是追问时读取对应的原始请求，支持分两轮补参数。
        prior_request = self.prior.get("text", "") if self.prior.get("outcome") == "ask" else ""
        # 当用户用「那侧」指代刚调过的温区时查找回执。
        if not zones and re.search(r"那侧|那一侧|刚改的|刚才设的", text):
            # 取上一份成功写温度的具体温区。
            zone = self.last("C2").get("seat_zone")
            # 只有明确的主驾或副驾可用于这种单侧指代。
            zones = [zone] if zone in TEMP_FIELDS else []
        # 从待补全的上一轮原话提取已知温区。
        prev_zones = physical_zones(prior_request, (*TEMP_FIELDS, "ALL"))
        # 本轮仍未说明作用范围时，可补用上一轮明确的温区。
        if not zones:
            # 进入工具菜单前同样转换全车枚举。
            zones = ["ALL_ZONES" if z == "ALL" else z for z in prev_zones]
        # 优先用本轮给出的度数，其次使用上一轮已给出的值。
        values = degrees(text) or degrees(prior_request)
        # 相对调温和同步优先依赖本轮读到的温度。
        observed = self.last("C1", current=True)
        # 支持「第一句」「第二轮」之类对明确历史轮次的引用。
        if match := re.search(r"第([一二三四五六七八九1-9])(?:句|轮)", text):
            # 把用户使用的一基序号转成历史数组下标。
            prior_index = int(value(match[1])) - 1
            # 仅在索引存在时取那一轮的温度记录。
            if 0 <= prior_index < len(self.history):
                # 从指定历史轮里查找实际读取的温度。
                observed = next((c["receipt"] for c in self.history[prior_index]["calls"]
                                 # 只认可成功的 C1 回执，缺失时使用空字典。
                                 if c["tool"] == "C1" and "error" not in c["receipt"]), {})
        # 收集最终符合工具签名的候选。
        result = []

        # 添加候选前统一核对目标温度及显示文字。
        def add(zone, n, reason=""):
            # 模拟范围为 16 到 28°C，步长为 0.5°C。
            if type(n) in (int, float) and 16 <= n <= 28 and float(2*n).is_integer():
                # 把温区和数值绑定到 C2 的工具参数。
                result.append(Action("C2", {"seat_zone": zone, "temperature": n},
                                     # 菜单显示温区、目标温度以及需要时使用的参照。
                                     f"设{ZONE_NAMES[zone]}{n:g}度{reason}"))

        # 从原话判断这次是按温差调高或调低。
        relative = re.search(r"再降|往下降|调低|降低|再低|低于|低半|低[一两二三\d]|少[一两二三\d]|下调|升高|再升|高半|高[一两二三\d]|提高|上调|调高", text)
        # 检查是否在做无温差的同步或使用历史温度。
        sync = re.search(r"同温|一样|相同|照|看齐|对齐|那个温度|刚才的度数", text)
        # 相对调整与温度同步都需要读取参照温度。
        if relative or sync:
            # 若用户显式指定参照温区，优先使用该温区。
            reference = named_reference(text, TEMP_FIELDS)
            # 提高类表达对应正偏移，其余相对表达使用负偏移。
            sign = 1 if re.search(r"升高|再升|高半|高[一两二三\d]|提高|上调|调高", text) else -1
            # 相对调整采用原话偏移值，单纯同步用零偏移。
            offset = values if relative else [0]
            # 遍历用户要求修改的目标温区。
            for target in zones:
                # 参照温度只能来自 C1 实际提供的主副驾字段。
                for source, key in TEMP_FIELDS.items():
                    # 跳过缺少读数的温区，也跳过与显式参照不符的来源。
                    if (key not in observed or reference and source != reference
                            # 用户明确给了参照时，目标不能还是同一个参照温区。
                            or reference and target == reference
                            # 无显式参照的相对调整以目标自身为基线。
                            or not reference and relative and source != target
                            # 无温差的同步需要另一侧作为来源。
                            or sync and not relative and target == source):
                        # 排除任一不满足约束的目标与参照组合。
                        continue
                    # 为每个有效偏移求目标温度。
                    for diff in offset:
                        # 用实际温度加减偏移，并把来源写入候选说明。
                        add(target, observed[key] + sign * diff, f"，参考{ZONE_NAMES[source]}{observed[key]:g}度")
        # 绝对设置或按常用偏好设置走此分支。
        else:
            # 优先用本轮实际读取到的偏好。
            pref = self.last("P1", current=True)
            # 只有温控类别且偏好对象为字典时能补齐参数。
            if pref.get("category") == "climate" and isinstance(pref.get("preference"), dict):
                # 取出具体的座位温区和温度信息。
                pref = pref["preference"]
                # 明确温区优先，只在缺失时使用偏好温区。
                zones = zones or [pref.get("seat_zone")]
                # 明确温度优先，只在缺失时使用偏好度数。
                values = values or [pref.get("temperature")]
            # 检查每个请求或补齐的目标温区。
            for zone in zones:
                # 忽略缺失或不受支持的温区标识。
                if zone in (*TEMP_FIELDS, "ALL_ZONES"):
                    # 对每个允许的目标度数尝试生成候选。
                    for n in values:
                        # 统一经过范围和步长检查后再加入菜单。
                        add(zone, n)
        # 返回本轮能用证据支撑的全部调温候选。
        return result

    # 从导航状态、候选路线和用户选择生成启动导航的菜单。
    def navigation_options(self):
        # 取当前用户原话，确认有明确的启动意图。
        text = self.text
        # 要用本轮重新查到的当前导航状态。
        status = self.last("N1", current=True)
        # 必须已经确认没有活动导航。
        if (status.get("navigation_active") is not False
                # 原话也必须表达开始导航或出发。
                or not re.search(r"出发|开始导航|开启导航|启动导航|导航到|导航去|带我去|导航过去", text)
                # 否定表达优先，用户暂不出发时不提供写入。
                or re.search(r"(?:别|不用|不要|不必|先不).{0,5}(?:导航|出发)", text)):
            # 未满足任一启动条件就返回空候选。
            return []
        # 优先使用本轮实际算出的路线。
        options = self.last("N4", current=True).get("routes", [])
        # 本轮没有算路回执时可以利用历史候选。
        if not self.last("N4", current=True):
            # 从最近成功的 N4 回执取得之前路线。
            prior = self.last("N4").get("routes", [])
            # 检查用户这轮是否提出了新的明确地点。
            fresh_name = named_options("N2", text)
            # 有新地点时只保留目的地相同的历史路线。
            options = [r for r in prior if not fresh_name or any(x.args["location"] == r["destination"] for x in fresh_name)]
        # 路线偏好也要求本轮实际读取。
        pref = self.last("P1", current=True)
        # 明确要求避开收费时使用免收费过滤。
        if re.search(r"免收费|不收费|免费|不走收费|避开收费", text):
            # 只保留 toll 明确为 False 的路线。
            selected = [r for r in options if r["toll"] is False]
        # 明确要求最快时使用最快路线标签。
        elif "最快" in text:
            # 从当前可用路线中筛选最快路线。
            selected = [r for r in options if r["label"] == "最快路线"]
        # 没有明确条件时，可以使用本轮得到的路线偏好。
        elif pref.get("category") == "route" and pref.get("preference") in ("no_tolls", "fastest"):
            # 偏好为最快时按路线标签选取。
            selected = ([r for r in options if r["label"] == "最快路线"] if pref["preference"] == "fastest"
                        # 偏好为免收费时筛掉收费路线。
                        else [r for r in options if r["toll"] is False])
        # 没有条件或偏好时尝试按原话的序号或路线标签选择。
        else:
            # 用实际候选做可验证的消歧。
            selected = choose_item(options, text, ("label",))
        # 只提交由真实算路回执提供的路线 ID。
        return [Action("N5", {"route_id": r["route_id"]}, f"启动{r['destination']}的{r['label']}") for r in selected]

    # 生成符合用户授权和实际媒体回执的播放控制选项。
    def media_options(self):
        # 匹配动作时使用当前轮规范化原话。
        text = self.text
        # 收集暂停、继续、切歌和播放具体曲目的候选。
        allowed = []
        # 遍历各类直接媒体控制的说法。
        for name, pattern in MEDIA_ACTIONS.items():
            # 同一个语句片段中必须命中动作且没有否定词。
            if any(re.search(pattern, part) and not re.search(r"别|不用|不要|不必|取消", part)
                   # 先用标点分句，避免一个分句的否定影响其他请求。
                   for part in re.split(r"[，,。；;！？]", text)):
                # 将匹配的控制动作编码成固定的 M2 参数。
                allowed.append(Action("M2", {"action": name}, {"pause": "暂停", "resume": "继续播放", "next": "下一首"}[name]))
        # 播放具体曲目需要积极的播放或选择意图，且用户没有要求只搜或先不播。
        if re.search(r"点播|点一首|播放|帮我放|想听|选|版本|唱|演唱", text) and not re.search(r"别播|不要播|只搜|先不播", text):
            # 优先使用本轮实际搜索到的曲目。
            matches = self.last("M1", current=True).get("matches", [])
            # 无本轮回执且没有新歌名时，才可以引用之前的搜索结果。
            if not self.last("M1", current=True) and not named_options("M1", text):
                # 从上一份 M1 回执取候选歌曲。
                matches = self.last("M1").get("matches", [])
            # 用歌手、曲名或序号消歧到具体版本。
            choices = choose_item(matches, text, ("artist", "title"))
            # 选定后用回执提供的 media_id 生成播放候选。
            allowed.extend(Action("M2", {"action": "play", "media_id": c["media_id"]}, f"播{c['artist']}的{c['title']}")
                           # 为能够唯一选出的曲目添加播放动作。
                           for c in choices)
        # 返回所有支持的媒体控制动作。
        return allowed


# 固定非文本工具的遍历顺序，使菜单与记录可重复对照。
TOOLS_ORDER = ("C1", "C2", "C3", "E1", "E2", "N1", "N3", "N4", "N5", "M2", "W1", "W2", "T2", "T3", "P1")


# 将实际工具回执转成一句或几句简短的中文说明。
def summarize_call(tool, rec):
    # 工具返回错误时，避免把请求本身叙述为成功。
    if "error" in rec:
        # 返回通用失败摘要。
        return "工具失败。"
    # 空调状态根据 C3 的布尔回执显示。
    if tool == "C3":
        # 输出当前开启或关闭。
        return "空调已开启。" if rec["ac_on"] else "空调已关闭。"
    # 车窗读取和设置都返回窗位与开度。
    if tool in ("W1", "W2"):
        # 按窗位显示百分比，缺少有效整数时显示开度未知。
        return "，".join(ZONE_NAMES[k] + (f"窗开度{v}%" if type(v) is int else "窗开度未知")
                        # 将本次回执涉及的车窗连接成句。
                        for k, v in rec["windows"].items()) + "。"
    # 地名查询和周边搜索都汇报找到的地点。
    if tool in ("N2", "N3"):
        # 分别读取 locations 或 places 列表。
        items = rec["locations" if tool == "N2" else "places"]
        # 用地点名列出结果，空列表时报告未找到。
        return "、".join(row["name"] for row in items) + "。" if items else "未找到地点。"
    # 算路回执可以包含多个备选方案。
    if tool == "N4":
        # 展示各路线的标签、目的地、距离与预计分钟数。
        return "，".join(f"{r['label']}到{r['destination']}，{r['distance_km']}公里、{r['minutes']}分钟"
                        # 空路线列表时反馈没有可用方案。
                        for r in rec["routes"]) + "。" if rec["routes"] else "未找到可用路线。"
    # 已启动导航时根据回执类型决定措辞。
    if tool == "N5":
        # 离线实图工具会显式标记模拟导航。
        if rec.get("simulated_navigation"):
            # 在使用实图算路时也向用户说明已启动模拟导航。
            return f"已开始按{rec['label']}模拟导航到{rec['destination']}。"
        # 默认虚构地图同样返回已采用的目的地和路线。
        return f"已启动到{rec['destination']}的{rec['label']}。"
    # 姓名查询回执用于报告联系人候选。
    if tool == "T1":
        # 显示名字和关系，便于识别同名者。
        return "、".join(c["name"] + "（" + c["label"] + "）" for c in rec["contacts"]) + "。" if rec["contacts"] else "未找到联系人。"
    # 联系人详情可包含有效号码或缺失号码。
    if tool == "T2":
        # 按实际回执报告号码或说明该记录没有可拨号码。
        return f"{rec['name']}的号码为{rec['phone_number']}。" if rec["phone_number"] else f"{rec['name']}没有可用号码。"
    # 模拟拨号成功后给出对应对象。
    if tool == "T3":
        # 在回执摘要中明确为模拟拨号。
        return f"已模拟拨打{rec['label']}{rec['name']}。"
    # 偏好摘要根据工具回执里的类别和对象生成。
    if tool == "P1":
        # 取实际检索到的偏好值。
        pref = rec["preference"]
        # 无有效偏好时只汇报没有找到。
        if not pref:
            # 将缺失结果交给用户判断或后续澄清。
            return "未找到相关偏好。"
        # 温控偏好包含温区及设定温度。
        if rec["category"] == "climate":
            # 翻译温区显示名并读出对应温度。
            return f"偏好为{ZONE_NAMES[pref['seat_zone']]}{pref['temperature']:g}度。"
        # 路线偏好按免收费或最快表述。
        return "平时优先免收费路线。" if pref == "no_tolls" else "平时优先最快路线。"
    # C1 读取的是两侧设定值。
    if tool == "C1":
        # 报告主驾和副驾温度，保留实际数值。
        return f"主驾设定{rec['driver_c']:g}度，副驾设定{rec['passenger_c']:g}度。"
    # C2 返回本次实际写入的结果。
    if tool == "C2":
        # 显示对应温区和写入后设定值。
        return f"{ZONE_NAMES[rec['seat_zone']]}已设为{rec['temperature']:g}度。"
    # 电量读取只需要报告百分比。
    if tool == "E1":
        # 使用工具给出的实测模拟电量。
        return f"当前电量{rec['soc_pct']:g}%。"
    # 区间能量估算用公里作为单位。
    if tool == "E2":
        # 从 E2 回执取里程估计。
        return f"这段电量可行驶{rec['range_km']:g}公里。"
    # 搜歌回执可能含同名曲目的不同歌手。
    if tool == "M1":
        # 按歌手和歌名列出匹配结果，空结果给出明确提示。
        return "、".join(item["artist"] + "的《" + item["title"] + "》" for item in rec["matches"]) or "没有找到匹配的曲目。"
    # 播放控制回执包含最终播放器状态。
    if tool == "M2":
        # 用 paused 或 playing 显示操作后状态。
        return "音乐已暂停。" if rec["player_state"] == "paused" else "音乐已播放。"
    # 导航状态读取可以汇报当前目的地。
    if tool == "N1":
        # 活跃时展示目的地，否则说明当前没有活动导航。
        return f"当前导航目的地是{rec['destination']}。" if rec["navigation_active"] else "当前没有活动导航。"
    # 未定义摘要的工具使用统一的无操作文本。
    return "没有执行操作。"
