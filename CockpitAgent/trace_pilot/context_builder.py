# 将对话历史与工具回执整理成模型提示所用的短文本。
"""Render the existing prompt or a prefix-stable conversational layout."""

# 用数据类定义显式且不可变的规划配置。
from dataclasses import dataclass
# 使用 NFKC 将全角等兼容字符统一。
import unicodedata

# 复用各模拟工具的回执摘要。
from trace_pilot.actions import summarize_call


# 建立工具 ID 到中文短名的映射，供公共索引和网页使用。
TOOL_LABELS = {
    # C 类是温控，E 类是电量与续航。
    "C1": "读温区", "C2": "设温度", "C3": "读空调", "E1": "读SOC", "E2": "算区间续航",
    # M 类控制媒体，N 类从导航状态和地点查找开始。
    "M1": "搜歌", "M2": "控制播放", "N1": "读导航", "N2": "解析地名", "N3": "搜地点",
    # N4、N5 分别算路与启动导航，同时列出偏好和联系人查询工具。
    "N4": "算路线", "N5": "启动导航", "P1": "读偏好", "T1": "查联系人", "T2": "读号码",
    # 电话执行和车窗读写也使用同一套短名。
    "T3": "模拟拨号", "W1": "读车窗", "W2": "设车窗",
}


# 冻结配置对象，避免一次会话中途修改布局或菜单策略。
@dataclass(frozen=True)
# 保存一次规划会话使用的菜单和上下文选项。
class PlannerOptions:
    # 开启时活跃技能以外的合格动作也可进入菜单。
    extra_tool_options: bool = False
    # 开启时提示中包含所选技能卡的操作指导。
    skill_guides: bool = True
    # 默认保持网页的原始对话布局。
    layout: str = "original"

    # 在配置对象构建完成时校验布局取值。
    def __post_init__(self):
        # 三种布局由这里统一限制。
        if self.layout not in ("original", "spine", "catalog"):
            # 尽早拒绝未知布局，避免构造出含义不明的提示。
            raise ValueError(f"Unknown context layout: {self.layout}")

    # 按布局决定公共系统提示是否附带固定目录。
    def public_prompt(self, base, labels):
        # original 和 spine 都沿用传入的公共提示。
        if self.layout != "catalog":
            # 直接返回基础文本，以保持这两种布局的公共前缀一致。
            return base
        # 按工具 ID 排序，使工具索引字节顺序稳定。
        tools = "；".join(f"{tool} {TOOL_LABELS[tool]}" for tool in sorted(TOOL_LABELS))
        # 按技能 ID 排序后取中文名，保证同配置得到相同的技能索引。
        cards = "、".join(labels[name] for name in sorted(labels))
        # 将公共提示与固定技能列表合并，提示模型以本轮菜单为准。
        return (base + "\n固定索引仅作参考。当前选项以本轮菜单为准。\n技能\n" + cards
                # 在相同公共前缀末尾附上固定工具目录。
                + "\n工具\n" + tools)


# 把一轮已完成的执行压缩成可供后轮引用的摘要。
def turn_facts(turn, labels):
    # 依次概括工具回执，最多保留最后 110 个字符。
    facts = " ".join(summarize_call(c["tool"], c["receipt"]) for c in turn["calls"])[-110:]
    # 有待回答的追问时保留原回复的前 85 字，无回执时也用回复。
    answer = turn["answer"][:85] if turn["outcome"] == "ask" or not facts else facts
    # 将机器使用的技能 ID 转成模型容易阅读的中文名。
    selected = "、".join(labels[name] for name in turn["skills"])
    # 把已选技能和该轮结果拼成一条摘要。
    return f"{selected} {answer}"


# 提取当前仍等待用户确认的开窗操作。
def pending_notice(history):
    # 只从最近一轮取 pending，并要求其类型为 window。
    if history and (pending := history[-1].get("pending")) and pending.get("kind") == "window":
        # 拆出待确认的车窗温区和目标开度。
        zone, amount = pending["target"]
        # 明确提示目标开度及当时空调开启的原因。
        return f"待确认开窗 {zone} {amount}%，空调开启。"
    # 没有待确认开窗时返回空字符串。
    return ""


# 生成 original 布局使用的紧凑历史。
def old_history(history, labels):
    # 最多保留最近两轮，每轮用户原话上限为 90 字，并附上结果。
    parts = [f"用户 {turn['text'][:90]} → {turn_facts(turn, labels)}" for turn in history[-2:]]
    # 开窗确认的状态需要在历史摘要外单独提示。
    if pending := pending_notice(history):
        # 把确认提示放在历史末尾，紧靠本轮输入。
        parts.append(pending)
    # 用换行分开各轮摘要与确认提示。
    return "\n".join(parts)


# 为每次模型请求生成完整前缀和节省上下文的简短前缀。
def format_turn(layout, history, labels, current_text):
    """Return full and compact prefixes before the per-query instructions."""
    # 原始布局把历史和本轮输入分成两个标有标题的区块。
    if layout == "original":
        # 保留传入的本轮原话，供后续拼接动作说明。
        current = f"当前用户说\n{current_text}\n"
        # 先把历史轮次压成简短文本。
        prior = old_history(history, labels)
        # 完整版带历史，省略历史的版本只保留当前输入。
        return (f"历史\n{prior}\n{current}" if prior else current), current

    # 用固定的标题包装每条用户输入。
    def user_line(text):
        # 固定换行和标签，让保存的历史与后续轮次保持一致。
        return f"用户原话\n{text}\n"

    # 其他布局采用按轮顺序追加的会话记录。
    recent = "".join(
        # 规范化每轮历史用户原话，去掉首尾空白并限制为 90 字。
        user_line(unicodedata.normalize("NFKC", turn["text"]).strip()[:90])
        # 把该历史轮的结果紧跟在其原话之后。
        + f"这轮结果\n{turn_facts(turn, labels)}\n"
        # 仅拼接最近两轮，控制提示长度。
        for turn in history[-2:]
    )
    # 单独取得待确认状态，这样压缩版也能保留它。
    pending = pending_notice(history)
    # 当前轮包含原话，必要时附上开窗确认提醒。
    current = user_line(current_text) + (pending + "\n" if pending else "")
    # 两种长度的提示共用会话记录标题。
    lead = "会话记录\n"
    # 返回含历史和省略历史的前缀，供 Agent 在超限时切换。
    return lead + recent + current, lead + current
