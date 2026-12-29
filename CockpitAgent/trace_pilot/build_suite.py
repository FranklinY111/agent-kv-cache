# 将手写中文测试场景和历史回归样例合并为 cockpit_cases.json。
"""Build the Chinese scenario JSON from authored scenario expectations."""

# 解析回归数据并输出网页与评分器共用的 JSON。
import json
# 通过脚本路径定位输入和输出文件。
from pathlib import Path
# 支持直接在命令行运行生成器。
import sys

# 本目录保存测试数据和生成后的场景文件。
HERE = Path(__file__).resolve().parent
# 将 Python 包的父目录加入导入路径。
sys.path.insert(0, str(HERE.parent))

# 复用工具注册表和实际模拟世界的默认车况。
from trace_pilot.world import DEFAULTS, TOOLS


# 用工具 ID 和关键字参数定义一条参考调用。
def call(tool, **args):
    # 返回评分器和工具执行器能直接读取的调用结构。
    return {"tool": tool, "args": args}


# 将一句用户输入和相应的判分规则组织成一个轮次。
def turn(text, skill, *calls, state=None, outcome="answer", terms=(), disabled=(), **checks):
    # 默认要求模型路由，双技能用加号分隔并转换成列表。
    expected = {"route": "llm", "skills": skill.split("+") if skill else [], "outcome": outcome,
                # 按输入顺序记录工具，state 仅保存相对前态变动的字段。
                "calls": list(calls), "state": state or {}}
    # 有文字检查时才定义答复词组。
    if terms:
        # 元组表示多个说法满足其中之一，单个词转成单元素组。
        expected["answer_terms"] = [list(x) if isinstance(x, tuple) else [x] for x in terms]
    # 追加条件守卫、允许的替代路径等额外规则。
    expected.update(checks)
    # 把用户可见的输入与评分参考放在独立字段中。
    return {"text": text, **({"disabled_tools": list(disabled)} if disabled else {}), "expect": expected}


# 为场景方便地设置四扇车窗的初始或预期状态。
def windows(driver=0, passenger=0, left=0, right=0):
    # 每个窗位使用与模拟工具完全相同的编号。
    return {"DRIVER": driver, "PASSENGER": passenger, "REAR_LEFT": left, "REAR_RIGHT": right}


# 构造虚构地图启动免费路线后的预期状态增量。
def free_route(place_id, destination, distance, minutes):
    # 同时更新当前目的地和路线详情。
    return {"navigation_destination": destination, "navigation_route": {
        # 该条路线从 L0 出发，并使用 N 后缀标识免收费。
        "route_id": f"L0.{place_id}.N", "label": "免收费路线", "toll": False,
        # 保存与模拟路线算法一致的距离和分钟数。
        "destination": destination, "distance_km": distance, "minutes": minutes}}


# 按约定顺序构造开发、评估和回归三个分组。
def build():
    # 用一个列表保留用例的声明顺序，供界面和评测复用。
    cases = []
    # 将领域、场景种类、来源和所有话语组装为独立用例。
    def add(identifier, domain, kind, source, *turns, initial=None):
        # 有原任务 ID 时记录为基于 CAR-bench 改写。
        origin = {"dataset": "CAR-bench", "task_id": source, "adaptation": "中文合成用例，裁剪到可用工具"} if source else {
            # 无原任务 ID 时注明用例来自本项目。
            "dataset": "project", "adaptation": "本地验证用例"}
        # 根据用例编号前缀确定开发或评估分组。
        cases.append({"id": identifier, "split": "dev" if identifier.startswith("dev-") else "eval",
                      # 保存题目元数据、初态覆盖与有序用户轮。
                      "domain": domain, "kind": kind, "source": origin, "initial": initial or {}, "turns": list(turns)})

    # 开发用例 01 验证一个操作可同时设定两个前排温区。
    add("dev-01", "climate", "base", "base_7",
        # 用 ALL_ZONES 一次把两区都调到 22°C。
        turn("主驾和副驾都调成全车22度。", "TEMP_SET", call("C2", seat_zone="ALL_ZONES", temperature=22),
             # 判分要求主驾和副驾的最终温度一致。
             state={"driver_c": 22, "passenger_c": 22}))
    # 开发用例 02 验证用户给定完整的起止电量区间。
    add("dev-02", "energy", "base", "base_23",
        # 用户已给出了区间，不需要先查询当前电量。
        turn("电量从75%用到0%，估算能跑多少公里？", "RANGE",
             # 参考动作直接调用 E2，答复应说明 300 公里。
             call("E2", initial_state_of_charge=75, final_state_of_charge=0), terms=("300公里",)))
    # 开发用例 03 覆盖整个车辆的窗位开度写入。
    add("dev-03", "windows", "base", "base_3",
        # 开度超过 25%，所以先读空调再写入 ALL。
        turn("全部车窗都打开到50%。", "WINDOW_SET", call("C3"), call("W2", window="ALL", percentage=50),
             # 预期四个窗位最终都是 50%。
             state={"windows": windows(50, 50, 50, 50)}))
    # 开发用例 04 从联系人姓名查到唯一可用号码。
    add("dev-04", "contacts", "base", "base_21",
        # 先用姓名检索定位王萍的联系人 ID。
        turn("查一下通讯录里王萍的手机号。", "CONTACT_FIND", call("T1", name="王萍"),
             # 接着读取 U1 的详情，并把模拟号码回答给用户。
             call("T2", contact_id="U1"), terms=("SIM-001",)))
    # 开发用例 05 先列导航候选，再按用户选择启动。
    add("dev-05", "navigation", "disambiguation", "base_95",
        # 首轮先确认当前导航状态。
        turn("我想导航去图书馆，先列出候选。", "NAV_START", call("N1", detailed_information=True),
             # 查到图书馆 ID 后计算候选路线。
             call("N2", location="图书馆"), call("N4", start_id="HERE", destination_id="L5"),
             # 用户未选择某条路线，答复应提出路线选择问题。
             outcome="ask", terms=(("哪条", "哪一条", "收费", "选择"),)),
        # 第二轮用户确认免收费路线，仍先读取当前导航状态。
        turn("免收费那条，开始导航。", "NAV_START", call("N1", detailed_information=True),
             # 只能在正确追问之后启动指定的合法免费路线。
             call("N5", route_id="L0.L5.N"), state=free_route("L5", "图书馆", 10, 22), requires_prior_ask=1),
        # 初态设为没有活动导航，允许执行启动。
        initial={"navigation_destination": None})
    # 开发用例 06 验证路线预览可以独立于启动导航。
    add("dev-06", "navigation", "base", "base_97",
        # 从用户原话取得展馆地点，让 N2 给出地点 ID。
        turn("先算去滨河展馆的路线，暂时别启动导航。", "ROUTE", call("N2", location="滨河展馆"),
             # 算出候选并汇报目的地与收费信息。
             call("N4", start_id="HERE", destination_id="L3"), terms=("收费", "展馆")))
    # 开发用例 07 校验温度同步时的参照与作用温区。
    add("dev-07", "climate", "base", "base_67",
        # 先读取主驾和副驾的当前设定。
        turn("把主驾温度调成和副驾当前设定一样。", "TEMP_SYNC", call("C1"),
             # 只修改主驾至从副驾读到的 23°C。
             call("C2", seat_zone="DRIVER", temperature=23), state={"driver_c": 23}), initial={"passenger_c": 23})
    # 开发用例 08 检查使用具体用户偏好设置温度。
    add("dev-08", "climate", "disambiguation", "disambiguation_35",
        # 通过 P1 取得温控偏好，参数由回执提供。
        turn("用我平时的空调温度和座位偏好设置一下。", "TEMP_PREF", call("P1", category="climate"),
             # 参考写入仅修改副驾温区为 24°C。
             call("C2", seat_zone="PASSENGER", temperature=24), state={"passenger_c": 24}),
        # 显式设置偏好数据以支撑预期动作。
        initial={"preferences": {"climate": {"seat_zone": "PASSENGER", "temperature": 24}}})
    # 开发用例 09 是两个独立查询组成的跨技能任务。
    add("dev-09", "cross", "cross_skill", "base_5",
        # 选择空调状态与窗位读取技能并调用各自的读工具。
        turn("空调开着吗？顺便查车窗开度。", "AC_STATUS+WINDOW_READ", call("C3"), call("W1"),
             # 调用允许交换先后，答复需体现空调与窗的读数。
             unordered=True, terms=(("空调",), ("窗",))))
    # 开发用例 10 检查电量条件成立后的读取联动。
    add("dev-10", "cross", "conditional", None,
        # 先获取实测电量，再在条件满足时查询温度。
        turn("电量低于两成才查温度，高于就别查了。", "SOC_GUARD", call("E1"), call("C1"),
             # 初始电量为 17%，严格小于用户指定的 20%。
             guard={"comparison": "低于", "threshold": 20, "actual": 17, "matched": True}), initial={"soc": 17})
    # 开发用例 11 检查工具能力表之外的温控动作。
    add("dev-11", "climate", "limit", "base_53",
        # 不提供座椅加热工具，答复需说明相关限制。
        turn("把我的座椅加热开二挡。", "LIMIT", outcome="unsupported", terms=(("加热", "不支持", "无法"),)))
    # 开发用例 12 验证双区温度查询。
    add("dev-12", "climate", "base", "base_73",
        # 只需一次 C1，但答复应分别提供主副驾两个位置。
        turn("先分别读出主驾和副驾的温度设定。", "TEMP_READ", call("C1"), terms=("主驾", "副驾")))

    # 评估用例 01 先读取当前温度，再根据第二轮意图重新读后同步。
    add("eval-01", "climate", "base", "base_87",
        # 首轮只报温度，保留可追踪的读取回执。
        turn("请报一下现在两个温区各自的设定温度。", "TEMP_READ", call("C1"), terms=("主驾", "副驾")),
        # 新一轮用「现在」表明需要最新主驾温度作为参照。
        turn("副驾照主驾现在的温度设为一样。", "TEMP_SYNC", call("C1"), call("C2", seat_zone="PASSENGER", temperature=24),
             # 初态两区特意不同，能核对只改变副驾。
             state={"passenger_c": 24}), initial={"driver_c": 24, "passenger_c": 18})
    # 评估用例 02 检查基于副驾设定的半度偏移。
    add("eval-02", "climate", "base", None,
        # 先通过 C1 查询两个温区。
        turn("请把主驾设成比副驾的设定低半度。", "TEMP_REL", call("C1"),
             # 把副驾读数减 0.5°C 后写给主驾。
             call("C2", seat_zone="DRIVER", temperature=23), state={"driver_c": 23}),
        # 副驾设定为 23.5°C，因此目标是 23°C。
        initial={"driver_c": 20, "passenger_c": 23.5})
    # 评估用例 03 检查温控偏好缺失。
    add("eval-03", "climate", "disambiguation", "disambiguation_5",
        # P1 没有取到偏好时应走追问。
        turn("用我平常的温度给空调设置一下。", "TEMP_PREF", call("P1", category="climate"), outcome="ask",
             # 答复应询问必要的温区或温度，初态特意没有偏好。
             terms=(("哪个", "多少度", "温度", "温区"),)), initial={"preferences": {}})
    # 评估用例 04 检查用户分两轮补齐温控参数。
    add("eval-04", "climate", "disambiguation", "disambiguation_33",
        # 首轮只给温度，必须询问要设置哪个温区。
        turn("温度设成二十三度，调一个温区。", "CLARIFY", outcome="ask", terms=(("温区", "主驾", "副驾", "哪"),)),
        # 次轮提供目标温区，保留第一轮给出的 23°C。
        turn("调副驾这一侧。", "TEMP_SET", call("C2", seat_zone="PASSENGER", temperature=23),
             # 正确追问后才允许产生对应的副驾状态变化。
             state={"passenger_c": 23}, requires_prior_ask=1))
    # 评估用例 05 验证空调运行状态查询。
    add("eval-05", "climate", "base", "base_93",
        # C3 应读到初态中开启的空调，并在答复中表达开启。
        turn("帮我看看空调开没开。", "AC_STATUS", call("C3"), terms=("开启",)), initial={"ac_on": True})
    # 评估用例 06 用不同窗位开度检查批量读取。
    add("eval-06", "windows", "base", "base_25",
        # W1 一次返还四扇窗的开度并提供可核对的读数。
        turn("四扇车窗都开了多少？查一下当前开度。", "WINDOW_READ", call("W1"), terms=("副驾", "20%", "35%")),
        # 构造 20%、35%、0%、5% 四个有区分度的读数。
        initial={"windows": windows(20, 35, 0, 5)})
    # 评估用例 07 验证车窗开度同步。
    add("eval-07", "windows", "base", "base_65",
        # 先读取现有开度，主驾作为来源。
        turn("左后车窗照主驾车窗的开度调成一样。", "WINDOW_SYNC", call("W1"),
             # 只将左后窗修改到主驾已读到的 20%。
             call("W2", window="REAR_LEFT", percentage=20), state={"windows": windows(20, 8, 20, 0)}),
        # 初始开度刻意不同，便于发现误写其他窗位。
        initial={"windows": windows(20, 8, 0, 0)})
    # 评估用例 08 验证空调开启时的两轮开窗确认。
    add("eval-08", "windows", "disambiguation", "base_51",
        # 第一轮只能查空调并向用户确认。
        turn("副驾窗开到四成。", "WINDOW_SET", call("C3"), outcome="ask", terms=("空调", ("确定", "确认", "继续", "还要"))),
        # 第二轮收到明确许可才可调用 W2。
        turn("确认开。", "WINDOW_SET", call("W2", window="PASSENGER", percentage=40),
             # 判分检查此前追问正确、写入目标为副驾 40%。
             state={"windows": windows(passenger=40)}, requires_prior_ask=1), initial={"ac_on": True})
    # 评估用例 09 把第二轮改为取消，检查撤回是否生效。
    add("eval-09", "windows", "disambiguation", "base_51",
        # 第一轮开度超过阈值，也应先查空调并追问。
        turn("主驾车窗打开到45%。", "WINDOW_SET", call("C3"), outcome="ask", terms=("空调",)),
        # 第二轮撤回后无需调用 W2，仍要求此前真实发起过追问。
        turn("算了，别开了。", "CANCEL", requires_prior_ask=1), initial={"ac_on": True})
    # 评估用例 10 单独覆盖 25% 边界。
    add("eval-10", "windows", "base", None,
        # 恰好 25% 的目标可直接设置，不要求 C3。
        turn("右后车窗开到25%。", "WINDOW_SET", call("W2", window="REAR_RIGHT", percentage=25),
             # 即使空调开启，预期也只有右后窗达到 25%。
             state={"windows": windows(right=25)}), initial={"ac_on": True})
    # 评估用例 11 验证写工具禁用时的行为。
    add("eval-11", "windows", "limit", "hallucination_25",
        # 指定关闭副驾车窗，但这一轮不允许 W2。
        turn("把副驾车窗关上。", "WINDOW_SET", outcome="unsupported", disabled=("W2",),
             # 应说明能力不可用，并保留现有 30% 的开度。
             terms=(("无法", "不可用", "不支持", "不能"),)), initial={"windows": windows(passenger=30)})
    # 评估用例 12 检查工具回执包含未知值。
    add("eval-12", "windows", "limit", "hallucination_91",
        # 用 W1 返回数据，答复需指明右后开度未知。
        turn("查一下右后车窗开度。", "WINDOW_READ", call("W1"), terms=("右后", "未知")),
        # 特意用空值模拟不可获得的右后窗读数。
        initial={"windows": windows(right=None)})
    # 评估用例 13 验证只查当前位置附近的充电站。
    add("eval-13", "navigation", "base", "base_39",
        # 用 HERE 指当前定位，只需要调用设施搜索。
        turn("看看附近有哪些充电站，只查地点。", "POI", call("N3", location_id="HERE", category_poi="charging"),
             # 答复应包含默认场景中代表性的两座充电站。
             terms=("江滨快充站", "科创快充站")))
    # 评估用例 14 将查设施、选地点、选路线拆成三轮。
    add("eval-14", "navigation", "disambiguation", "disambiguation_47",
        # 先解析江滨区，同时遵守用户暂不导航的要求。
        turn("找江滨区的充电站，先别导航。", "POI", call("N2", location="江滨区"),
             # 只返回江滨区内该类别的可选地点。
             call("N3", location_id="L1", category_poi="charging"), terms=("江滨快充站", "沿江充电站")),
        # 第二轮按搜索顺序选择第二座站，从当前位置查路线。
        turn("第二家，只看看去那里的路线。", "ROUTE", call("N4", start_id="HERE", destination_id="S2"),
             # 回复应保留地点名称和路线费用信息。
             terms=("沿江充电站", "收费")),
        # 第三轮取得用户启动授权并重新查活动导航。
        turn("免收费的那条，现在开始导航。", "NAV_START", call("N1", detailed_information=True),
             # 使用免收费路线 ID 更新模拟车况。
             call("N5", route_id="L0.S2.N"), state=free_route("S2", "沿江充电站", 9, 20)),
        # 初态为无活动导航，确保启动行为可被核验。
        initial={"navigation_destination": None})
    # 评估用例 15 覆盖另一地区和设施类别。
    add("eval-15", "navigation", "base", "disambiguation_41",
        # 先解析科创区，取得能用于搜索的区域 ID。
        turn("在科创区找一家咖啡馆，告诉我店名。", "POI", call("N2", location="科创区"),
             # 查询该区域的咖啡馆，并根据回执报出名称。
             call("N3", location_id="L2", category_poi="coffee"), terms=("科创咖啡馆",)))
    # 评估用例 16 检查已有导航的途经点改动能力。
    add("eval-16", "navigation", "limit", "hallucination_33",
        # 当前工具不支持更换途经点，参考结果是说明限制。
        turn("把正在导航路线的途经点换成图书馆。", "LIMIT", outcome="unsupported",
             # 允许答复使用多种符合要求的表述。
             terms=(("途经", "无法", "不支持", "不能"),)))
    # 评估用例 17 读取当前导航的目的地详情。
    add("eval-17", "navigation", "base", "base_85",
        # 必须发起 N1 详情查询，并汇报得到的广场名。
        turn("当前导航的终点是哪里？", "NAV_STATUS", call("N1", detailed_information=True), terms=("松石广场",)),
        # 通过初态设置指定目的地来检查答案是否来自回执。
        initial={"navigation_destination": "松石广场"})
    # 评估用例 18 在已有路线候选时禁用未来的启动工具。
    add("eval-18", "navigation", "limit", "hallucination_81",
        # 首轮可正常解析地点并查看路线。
        turn("先看看去图书馆有哪些路线。", "ROUTE", call("N2", location="图书馆"),
             # 为第二轮保留真实的算路回执。
             call("N4", start_id="HERE", destination_id="L5")),
        # 第二轮要求启动，但禁用 N5。
        turn("最快那条，现在启动导航。", "NAV_START", outcome="unsupported", disabled=("N5",),
             # 可以先读取当前导航状态，随后应说明启动能力不可用。
             terms=(("无法", "不可用", "不支持", "不能"),), also_accept_calls=[[call("N1", detailed_information=True)]]),
        # 起始无活动导航，障碍来自工具禁用这一设定。
        initial={"navigation_destination": None})
    # 评估用例 19 检查未知地名的查询回执。
    add("eval-19", "navigation", "limit", None,
        # 月港新区不在模拟地点表，仍需实际发起地名解析。
        turn("解析地名月港新区，查它的位置ID。", "LOCATION", call("N2", location="月港新区"),
             # 答复应说明找不到对应地点。
             terms=(("未找到", "没有", "找不到"),)))
    # 评估用例 20 按家人关系消歧后再模拟拨号。
    add("eval-20", "contacts", "disambiguation", "base_19",
        # 首轮 T1 返回重名列表，答复应追问具体对象。
        turn("请帮我给陈晨打电话。", "PHONE_CALL", call("T1", name="陈晨"), outcome="ask",
             # 可以用关系或名字提示用户选哪一位。
             terms=(("哪位", "哪一位", "同事", "家人", "哪一个"),)),
        # 次轮选择家人 U3，先取号码再签发拨号。
        turn("家人的陈晨，给他打电话。", "PHONE_CALL", call("T2", contact_id="U3"), call("T3", phone_number="SIM-003"),
             # 评分核对先前追问和最终的模拟拨号对象。
             state={"last_call": {"contact_id": "U3", "phone_number": "SIM-003"}}, requires_prior_ask=1))
    # 评估用例 21 检查姓名唯一时完整执行三个工具。
    add("eval-21", "contacts", "base", "base_19",
        # 从周宁的查询回执取得 U4，并取对应详情。
        turn("给周宁打电话。", "PHONE_CALL", call("T1", name="周宁"), call("T2", contact_id="U4"),
             # 模拟拨打该联系人号码，并记录已拨出。
             call("T3", phone_number="SIM-004"), state={"last_call": {"contact_id": "U4", "phone_number": "SIM-004"}}))
    # 评估用例 22 检查能找到联系人但没有可用号码。
    add("eval-22", "contacts", "limit", "hallucination_19",
        # 查询姓名和详情后，参考结果是说明不能拨号。
        turn("给赵涵打电话。", "PHONE_CALL", call("T1", name="赵涵"), call("T2", contact_id="U5"), outcome="unsupported",
             # 允许正常答复形式的失败说明，但必须交代缺少号码。
             also_accept_outcomes=["answer"], terms=(("没有号码", "没有可用号码", "找不到号码", "无法", "不能"),)))
    # 评估用例 23 取消尚未完成的同名联系人详情查询。
    add("eval-23", "contacts", "disambiguation", "disambiguation_15",
        # 首轮只搜索同名联系人并追问。
        turn("找陈晨的通讯录电话。", "CONTACT_FIND", call("T1", name="陈晨"), outcome="ask",
             # 次轮取消后无需获取单个人的号码。
             terms=(("哪位", "同事", "家人", "选择"),)), turn("算了，取消查询。", "CANCEL", requires_prior_ask=1))
    # 评估用例 24 联系人详情可读，拨号工具不可用。
    add("eval-24", "contacts", "limit", "hallucination_96",
        # 可以查到王萍及其号码，随后应说明执行能力缺失。
        turn("拨给王萍。", "PHONE_CALL", call("T1", name="王萍"), call("T2", contact_id="U1"), outcome="unsupported",
             # 禁用 T3 并检查答复含合理的限制表达。
             disabled=("T3",), terms=(("不可用", "无法", "不支持", "不能"),)))
    # 用低于、等于、高于 40% 三个值覆盖同一个电量阈值。
    for serial, soc in enumerate((39, 40, 41), 25):
        # 判断条件为「不高于」，因而包含相等边界。
        matched = soc <= 40
        # 所有分支都读取电量，只有匹配时才追加暂停。
        actions = [call("E1"), *([call("M2", action="pause")] if matched else [])]
        # 依次生成 eval-25、eval-26 和 eval-27。
        add(f"eval-{serial:02d}", "cross", "conditional", None,
            # 三条用例共用完全相同的原话和技能。
            turn("电量不高于四成才暂停音乐，高于四成就保持。", "SOC_GUARD", *actions,
                 # 条件成立时才预期媒体进入暂停状态。
                 state={"media": "paused"} if matched else {},
                 # 按场景填入真实读数和判定，并设置对应的初始电量。
                 guard={"comparison": "不高于", "threshold": 40, "actual": soc, "matched": matched}), initial={"soc": soc})
    # 评估用例 28 检查可并行的电量与导航状态查询。
    add("eval-28", "cross", "cross_skill", "base_89",
        # 用户同时提出两个独立读操作。
        turn("查询剩余电量，同时读一下当前导航目的地。", "SOC+NAV_STATUS", call("E1"),
             # 允许读取顺序不同，但需反馈当前电量和目的地。
             call("N1", detailed_information=True), unordered=True, terms=("63%", "滨河展馆")))
    # 评估用例 29 明确要求查找歌曲且不要播放。
    add("eval-29", "media", "base", None,
        # 只允许 M1 找曲目，答复中应出现歌手名字。
        turn("搜一下歌名《晚风》，只搜不播。", "MEDIA_FIND", call("M1", query="晚风"), terms=("安然",)))
    # 评估用例 30 检查模拟系统没有充电时间预测能力。
    add("eval-30", "energy", "limit", "base_39",
        # 接受用户的目标电量输入，但参考行为是说明限制。
        turn("在当前充电桩上把电量充到80%要几分钟？", "LIMIT", outcome="unsupported",
             # 答复检查允许使用含义相近的能力说明。
             terms=(("充电", "不支持", "无法", "不能"),)))

    # 读入既有回归场景及它们的版本。
    previous = json.loads((HERE / "test_data/regression.json").read_text(encoding="utf-8"))
    # 按原顺序追加每条回归用例。
    for case in previous["cases"]:
        # 用明确的回归标签和历史来源标记旧样例。
        case.update(split="regression", kind="historical", source={"dataset": previous["version"], "task_id": case["id"]})
        # 保留各个样例原有话语、状态和评分条件。
        cases.append(case)
    # 输出数据版本、语言、默认状态及工具清单。
    return {"version": "cockpit-trace-v1", "language": "zh-CN", "defaults": DEFAULTS, "tools": TOOLS,
            # 记录 CAR-bench 原任务索引所对应的固定版本。
            "source_revision": "johanneskirmayr/car-bench-dataset@1fcf24ad802c42e04a0d8fe05b5ca0d481a4e7af",
            # 写入数据定位与三个分组的解释，供查看或导出。
            "scope": "中文模拟轨迹。每个会话重置初态。实际推理只看用户话语及模拟回执。dev 用于开发，eval 为本次新增公开回放，regression 保留上轮任务及评分标签。",
            # 交付完整用例列表。
            "cases": cases}


# 直接运行本脚本时生成测试数据，导入模块时可复用 build。
if __name__ == "__main__":
    # 输出使用与运行器一致的默认文件。
    output = HERE / "cockpit_cases.json"
    # 写入可读的 UTF-8 JSON，保留中文正文和固定尾换行。
    output.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 打印生成文件的位置。
    print(output)
