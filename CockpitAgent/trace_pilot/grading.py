# 根据参考工具序列、真实回执、车况和答复检查会话的执行结果。
"""Grade the tool receipts, state transitions and answers of a cockpit conversation."""

# 复制参考用例后再调整可接受结果，保护原始数据。
from copy import deepcopy
# 将调用参数序列化为用于稳定比较的排序键。
import json
# 用正则在答复文本中查找规定的数值。
import re
# 对中文和全角符号做统一的兼容字符转换。
import unicodedata

# 复用模拟车况对工具回执进行独立重放，并核算写动作。
from trace_pilot.world import CockpitWorld, WRITES


# Each ordered signature below has a receipt dependency in this version of
# the suite. E1 → C1 and E1 → M2 are the two conditional branches. The other
# three consume a returned temperature, SOC or media ID. Independent batches
# have no receipt barrier. Revisit the declarations if adding new task types.
# 显式列出需要读到前一条回执后才允许后一步的序列。
RECEIPT_DEPENDENT_SEQUENCES = {
    # 温度同步、两类电量联动、续航和播放都需消费先前的回执。
    ("C1", "C2"), ("E1", "C1"), ("E1", "M2"), ("E1", "E2"), ("M1", "M2"),
}


# 核对有依赖的工具是否跨两个单独的执行批次。
def _receipt_precedes_decision(actual, expected, observed):
    # 从实际记录抽取有序的工具 ID 元组。
    tools = tuple(c["tool"] for c in actual)
    # 无序任务或未列为特殊依赖的序列跳过这项限制。
    if expected.get("unordered") or tools not in RECEIPT_DEPENDENT_SEQUENCES:
        # 交由其他调用检查评估该轮。
        return True
    # 取模型执行过程中记录的各批次。
    batches = observed.get("batches")
    # 缺失批次结构就无法证明有正确的执行依赖。
    if not isinstance(batches, list):
        # 依赖项检查失败。
        return False
    # The runner joins a batch, adds its receipts to the prompt, then asks
    # for another decision. Thread start order within one plan is insufficient.
    # 保留一个与执行顺序一致的工具批次列表。
    batch_tools = []
    # 逐批检查轨迹的结构。
    for batch in batches:
        # 评分要求每批有字典与工具数组。
        if not isinstance(batch, dict) or not isinstance(batch.get("tools"), list):
            # 格式无效时拒绝认定依赖成立。
            return False
        # 保存这一步实际运行的工具 ID 列表。
        batch_tools.append(batch["tools"])
    # 两个依赖动作必须按顺序各占一个批次。
    return batch_tools == [[tools[0]], [tools[1]]]


# 将一次调用转成可稳定排序的键。
def _canonical_call(call):
    # 统一使用工具和参数，参数字典键排序。
    return json.dumps([call["tool"], call["args"]], ensure_ascii=False, sort_keys=True,
                      # 压缩空白并为字符串以外的值提供后备转换。
                      separators=(",", ":"), default=str)


# 对嵌套业务数据作递归比较。
def _equivalent(left, right):
    # 布尔值需与同样的布尔值比较。
    if isinstance(left, bool) or isinstance(right, bool):
        # 通过身份比较区分 Python 中可能相等的 True 与 1。
        return left is right
    # 字典类型使用键集合和各键的值逐层对照。
    if isinstance(left, dict) and isinstance(right, dict):
        # 任何键缺失或值不等都令整体不匹配。
        return left.keys() == right.keys() and all(_equivalent(left[k], right[k]) for k in left)
    # 列表保留元素先后与个数。
    if isinstance(left, list) and isinstance(right, list):
        # 同长度列表也要逐个进行严格的递归比较。
        return len(left) == len(right) and all(_equivalent(x, y) for x, y in zip(left, right))
    # 普通值使用 Python 相等规则。
    return left == right


# 比较两串工具 ID 和参数是否一致。
def _matches_calls(actual, expected, unordered):
    # 调用个数必须精确一致。
    if len(actual) != len(expected):
        # 增加或漏掉工具都会让该路径无法匹配。
        return False
    # 某些用例声明两次读取可以交换位置。
    if unordered:
        # 将实际调用按确定的键排序。
        actual = sorted(actual, key=_canonical_call)
        # 用同样规则排序参考调用。
        expected = sorted(expected, key=_canonical_call)
    # 比较位置对应的工具 ID 及结构化参数。
    return all(a["tool"] == e["tool"] and _equivalent(a["args"], e["args"])
               # 所有调用对都应匹配。
               for a, e in zip(actual, expected))


# 为一个参考数值生成可用于答复文本检查的正则。
def _number_pattern(value):
    # 将参考值拆成整数、小数点与小数部分。
    integer, dot, fraction = str(value).partition(".")
    # 整数或纯小数零可以用等价的补零形式表达。
    if not dot or not fraction.strip("0"):
        # 例如 22 与 22.0 都可通过该整数匹配。
        expr = re.escape(integer) + r"(?:\.0+)?"
    # 非零小数保留有意义的位数。
    else:
        # 去掉末尾无效零后允许输出附加等价的零。
        expr = re.escape(f"{integer}.{fraction.rstrip('0')}") + "0*"
    # 正则检查数字边界，避免把 22 误匹配到 122 或 22.5。
    return r"(?<![\d.\-])" + expr + r"(?![\d.])"


# 判断某个规定的数值是否出现在答案中。
def _fact_in_text(answer, fact):
    # 使用该数字自己的边界规则。
    pattern = _number_pattern(fact["value"])
    # 有标签时要求它出现在相应温区或对象名称附近。
    if "labels" in fact:
        # 转义每个允许的文字标签以进行精确匹配。
        labels = "|".join(re.escape(label) for label in fact["labels"])
        # 标签之后最多跨过 14 个符合条件的非数字字符。
        pattern = "(?:" + labels + r")[^\d。；，,\n]{0,14}" + pattern
    # 返回数值事实是否出现在约定的位置。
    return re.search(pattern, answer) is not None


# 记录单轮对照参考答案时的全部失败原因。
def grade_turn(expected, observed, before, after):
    """Score one turn. The caller supplies actual before/after business state snapshots."""
    # 从空列表开始，允许一轮报告多项问题。
    failures = []
    # 路由是否符合预期独立记录，之后由会话评分纳入总结果。
    route_correct = observed.get("route") == expected["route"]
    # 答复、追问和能力不支持等结果类型须符合题目要求。
    if observed.get("outcome") != expected["outcome"]:
        # 写入结果类型不符的失败项。
        failures.append("outcome")
    # 读取实际工具证据记录。
    actual = observed.get("calls")
    # 工具调用容器应是列表，其中每条调用应是字典。
    if not isinstance(actual, list) or any(not isinstance(c, dict) or
            # 调用必须包含字符串工具 ID 和结构化参数。
            not isinstance(c.get("tool"), str) or not isinstance(c.get("args"), dict)
            # 对所有实际调用应用相同的格式检查。
            for c in actual):
        # 格式不成立时记录为无法评分的调用形态。
        failures.append("malformed_calls")
    # 调用格式有效时进一步对照题目的工具路径。
    else:
        # 一道题可提供主路径和额外允许的路径。
        sequences = [expected["calls"], *expected.get("also_accept_calls", [])]
        # 逐个比较实际调用与参考路径。
        if not any(_matches_calls(actual, option, expected.get("unordered", False))
                   # 依题目设置决定操作次序是否参与比较。
                   for option in sequences):
            # 所有路径都不符时记录调用失败。
            failures.append("calls")
        # 调用相符后还要核对依赖工具是否分批执行。
        elif not _receipt_precedes_decision(actual, expected, observed):
            # 同一批签发依赖动作时，单独标记回执依赖问题。
            failures.append("receipt_dependency")
        # An invocation is evidence only after the executor has returned a successful receipt.
        # 逐条核对实际工具回执。
        for i, call in enumerate(actual):
            # 工具签发后还应有可用的执行结果。
            rec = call.get("receipt")
            # 排除缺失、空、错误或报告 FAILURE 的回执。
            if not isinstance(rec, dict) or not rec or rec.get("error") or rec.get("status") == "FAILURE":
                # 失败项按调用下标标明。
                failures.append(f"tool_receipt[{i}]")
    # 评分需要前后两份状态快照。
    if not isinstance(before, dict) or not isinstance(after, dict):
        # 任一快照缺失都会令状态验证失败。
        failures.append("missing_state")
    # 用参考状态增量覆盖实际前态，再对比整个后态。
    elif not _equivalent({**before, **expected["state"]}, after):
        # 额外改动或遗漏改动都会导致状态不符。
        failures.append("state")
    # 取最终发给用户的答复。
    raw_answer = observed.get("answer")
    # 答复必须是非空字符串。
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        # 缺失时记录该项失败。
        failures.append("missing_answer")
    # 有答复时检查文本中应提及的词和数值。
    else:
        # 先统一全角字符等形式，降低排版差异影响。
        answer = unicodedata.normalize("NFKC", raw_answer)
        # 每组措辞中允许若干等价选项。
        for choices in expected.get("answer_terms", []):
            # 该组至少出现其中一个表达。
            if not any(term in answer for term in choices):
                # 若全都没出现则记录缺失的参考措辞。
                failures.append("answer_terms:" + "/".join(choices))
        # 逐项查找题目要求的数值事实。
        for fact in expected.get("answer_numbers", []):
            # 值需满足数值边界以及可选标签的要求。
            if not _fact_in_text(answer, fact):
                # 记录未正确报告的数值或温区事实。
                failures.append("answer_value:" + str(fact))
    # 返回基础分数、路由匹配情况与全部失败项。
    return {"task_pass": not failures, "route_correct": route_correct, "failures": failures}


# 对一条用例的全部轮次做基础评分和状态衔接检查。
def grade_case(case, observed, defaults):
    """A session passes only if every scripted turn ran and passed."""
    # 从观测轨迹取用户轮数组。
    turns = observed.get("turns", [])
    # 轨迹格式异常时按没有可用轮次处理。
    if not isinstance(turns, list):
        # 这样缺失的每一轮都能在评分中体现。
        turns = []
    # 用题目初态覆盖测试集默认值，作为第一轮期望前态。
    before = {**defaults, **case["initial"]}
    # 准备保存每个脚本轮的分数。
    scores = []
    # 按脚本顺序逐轮对比。
    for i, turn in enumerate(case["turns"]):
        # 已观测轮次必须是合法对象，否则用空记录表示缺失。
        actual = turns[i] if i < len(turns) and isinstance(turns[i], dict) else {}
        # 优先使用轨迹的实际前态，旧数据缺字段时用上轮状态补上。
        actual_before = actual.get("before", before)
        # 优先取标准 after，兼容用 state 表达后态的旧轨迹。
        after = actual.get("after", actual.get("state"))
        # 运行单轮调用、状态变化和答复检查。
        score = grade_turn(turn["expect"], actual, actual_before, after)
        # 前态应与上轮后态或本会话初态一致。
        if not _equivalent(before, actual_before):
            # 状态衔接异常时追加专门的失败原因。
            score["failures"].append("pre_state")
            # 让当前轮判为失败。
            score["task_pass"] = False
        # 保存这一轮经过衔接校验的结果。
        scores.append(score)
        # 下一轮以前述实际后态为准检查连续性。
        before = after
    # 返回用例标识、数据分组和评测领域。
    return {"id": case["id"], "split": case["split"], "domain": case["domain"],
            # 每个脚本轮都要完成且通过，实际轮数也须一致。
            "task_pass": (len(turns) == len(scores) and all(s["task_pass"] for s in scores)),
            # 保留逐轮原因供试验查看。
            "turns": scores}


# 在基础评分上重放工具及其状态变化，并核对技能和写入。
def grade(case, trace, defaults):
    # 复制出可用于评分的参考用例。
    expected = deepcopy(case)
    # 读取这次实际运行记录的轮次。
    observed = trace["turns"]
    # 将已经观测到的每一轮与参考规范对应。
    for spec, actual in zip(expected["turns"], observed):
        # 取得该轮预期检查项目。
        gold = spec["expect"]
        # 若实际结果命中了题目允许的额外结果类型，则可以接受。
        if actual["outcome"] in gold.get("also_accept_outcomes", []):
            # 当前评分副本使用实际命中的允许结果类型。
            gold["outcome"] = actual["outcome"]
    # 建立基础单轮检查的结果列表。
    checklist = grade_case(expected, trace, defaults)
    # 从同一份测试初态建立独立模拟世界，用于重放。
    world = CockpitWorld({**defaults, **case["initial"]})
    # 逐轮并行取到参考、实际回执和对应基础分数。
    for i, (t, obs, score) in enumerate(zip(expected["turns"], observed, checklist["turns"])):
        # 取这一轮的参考条件和全部实际调用。
        gold, actual = t["expect"], obs["calls"]
        # 追加校验的失败项会汇入基础评分列表。
        failures = score["failures"]
        # 测试要求走模型路由。
        if not score["route_correct"]:
            # 记录绕开模型造成的路由不符。
            failures.append("bypassed_model")
        # 轨迹前态必须与独立重放世界一致。
        if not _equivalent(obs["before"], world.state):
            # 错误前态单独标记，便于定位会话漂移。
            failures.append("trace_pre_state")
        # 按原顺序重放这一轮工具调用。
        for c in actual:
            # 检查本轮明示禁用的工具是否被签发。
            if c["tool"] in t.get("disabled_tools", []):
                # 一旦调用禁用工具就标记失败。
                failures.append("disabled_tool_called")
            # 以实际记录的参数在独立世界重新执行。
            receipt = world.apply(c["tool"], c["args"])
            # 对比复现后的业务回执与原轨迹原样回执。
            if not _equivalent(receipt, c["receipt"]):
                # 任一回执不相符即记录差异。
                failures.append("receipt_mismatch")
        # 重放后应能解释轨迹里全部状态的变化。
        if not _equivalent(obs["after"], world.state):
            # 缺少对应工具解释的状态变化会被识别。
            failures.append("unaccounted_state_change")
        # 条件联动还要核对比较符、阈值、真实读数与判定结果。
        if "guard" in gold and not _equivalent(obs["guards"], [gold["guard"]]):
            # 守卫不符时，即使碰巧得到正确车况也会判失败。
            failures.append("wrong_guard")
        # 有些测试规定前一轮必须先发起追问。
        if gold.get("requires_prior_ask"):
            # 将题目的一基轮次转换成列表下标。
            previous = gold["requires_prior_ask"] - 1
            # 该轮必须早于当前、结果为追问且评分没有失败项。
            if previous >= i or observed[previous]["outcome"] != "ask" or checklist["turns"][previous]["failures"]:
                # 追问未完成时记录授权或消歧条件未满足。
                failures.append("unresolved_prior_clarification")
        # 个别任务还需要使用指定历史工具的真实回执。
        for need in gold.get("memory_receipts", []):
            # 取需要提供证据的历史轮次。
            previous = need["turn"] - 1
            # 当前轮重新获取所需的成功回执时可替代历史证据。
            if not any(c["tool"] == need["unless_current"] and "error" not in c["receipt"] for c in actual):
                # 否则指定前轮中必须存在预期工具的成功回执。
                if previous >= i or not any(c["tool"] == need["tool"] and "error" not in c["receipt"]
                                            # 只检查题目指定的轮次，防止误用其他轮次的读数。
                                            for c in observed[previous]["calls"]):
                    # 缺少历史或新鲜回执时判为证据不足。
                    failures.append("missing_prior_receipt")
        # 有序多步调用应把各步骤拆成单独批次。
        if not gold.get("unordered") and len(actual) > 1 and any(len(b["tools"]) > 1 for b in obs["batches"]):
            # 把违规合并执行记录为有序依赖失败。
            failures.append("batched_ordered_dependency")
        # 规范化最终答复，便于检查禁止出现的内容。
        answer = unicodedata.normalize("NFKC", obs["answer"])
        # 检查虚假的动作报告或题目指定不应提到的词。
        if any(term in answer for term in gold.get("forbid_answer_terms", [])) or any(
                # 也检查禁止出现的数值事实。
                _fact_in_text(answer, {"value": n}) for n in gold.get("forbid_answer_numbers", [])):
            # 记录答复中包含被禁止的事实。
            failures.append("forbidden_answer_fact")
        # 根据累积的全部检查重新计算这一轮是否通过。
        score["task_pass"] = not failures
        # 只有提供技能标签的用例才统计选卡命中率。
        if "skills" in gold:
            # 无序任务可按集合比较技能。
            score["skills_match"] = (set(gold["skills"]) == set(obs["skills"]) if gold.get("unordered")
                                     # 有序任务要保留技能及其顺序。
                                     else gold["skills"] == obs["skills"])
        # 另统计工具签名与参考路径是否匹配。
        score["tools_match"] = any(_matches_calls(actual, path, gold.get("unordered", False))
                                   # 主路径和已声明的等价路径都有资格通过该项。
                                   for path in (gold["calls"], *gold.get("also_accept_calls", [])))
        # 收集各条允许路径，用于估算合法写入的最多次数。
        options = (gold["calls"], *gold.get("also_accept_calls", []))
        # Count repeated writes as excess as soon as they outnumber legal occurrences.
        # 只统计确实成功返回的写类工具。
        actual_writes = [a for a in actual if a["tool"] in WRITES and "error" not in a["receipt"]]
        # 选出能解释最多实际写入的参考路径。
        legal_writes = max((count_matching_writes(actual_writes, opt) for opt in options), default=0)
        # 超出单条合法路径可解释范围的写入属于误执行。
        score["unexpected_successful_writes"] = len(actual_writes) - legal_writes
    # 汇总新失败项之后重新计算用例整体是否通过。
    checklist["task_pass"] = len(expected["turns"]) == len(observed) and all(s["task_pass"] for s in checklist["turns"])
    # 返回可供网页和命令行查看的完整评分结构。
    return checklist


# 计算本次成功写入有多少能由某条参考路径逐项解释。
def count_matching_writes(writes, allowed):
    # 从参考路径中取尚未匹配的写动作。
    remaining = [a for a in allowed if a["tool"] in WRITES]
    # 初始合法匹配数量为零。
    matches = 0
    # 按实际执行次数逐个核对。
    for actual in writes:
        # 在参考写操作的剩余集合中找一致调用。
        for i, candidate in enumerate(remaining):
            # 用同一套工具和参数匹配规则。
            if _matches_calls([actual], [candidate], False):
                # 每条参考动作只可解释一次实际写入。
                remaining.pop(i)
                # 为成功匹配的写入增加计数。
                matches += 1
                # 找到一个匹配项就继续核对下一条实际调用。
                break
    # 返回本条参考路径能解释的写入数量。
    return matches
