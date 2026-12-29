# 在模型客户端之上构造 Qwen3 提示，并管理会话内和跨会话的 KV 复用。
"""Single-slot Qwen3 context builder and isolated public/dialog KV policies."""
# 为 token 序列计算稳定的 SHA-256 摘要。
import hashlib
# 使用固定字节序和宽度编码 token ID。
import struct
# 用单调时钟测量构建、恢复与推理各阶段。
import time
# 记录轨迹时复制消息内容，避免后续修改污染记录。
from copy import deepcopy

# 在 llama.cpp 客户端之上复用槽管理和公共前缀比较。
from trace_pilot.engine import LocalEngine, common_prefix


# 四种策略分别是关闭复用、会话内复用、公共前缀复用和两者结合。
POLICIES = ("none", "dialog", "shared", "both")
# 为 Qwen3 加入 assistant 标记与空的思考段，提示模型直接生成决策。
GENERATION = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
# 标记每条消息的结束位置。
END = "<|im_end|>\n"
# 首个 user 角色标记属于固定前缀，用户正文随后拼接。
FIRST_ROLE = "<|im_start|>user"


# 用 token 序列为公共提示生成可比较的身份。
def token_hash(ids):
    # 以小端无符号整数打包后取摘要，保留顺序信息。
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


# 将某个单调计时起点到现在的差值转换成毫秒。
def elapsed(start):
    # 与 HTTP 推理客户端使用相同的计时基准。
    return 1000 * (time.perf_counter() - start)


# 管理单槽模型的提示组装、公共快照和会话隔离。
class ContextEngine(LocalEngine):
    """The caller owns the slot exclusively. Only prepare() can create a public snapshot."""
    # 默认端口与独立模型服务保持一致。
    def __init__(self, port=18088):
        # 初始化底层分词器与客户端槽状态。
        super().__init__(port)
        # 用公共提示文本索引已经存储的 token ID 和快照信息。
        self.registered = {}
        # 记录当前槽对应的会话、公共提示和策略，初始为空。
        self.resident = None

    # 清空客户端的驻留标识及服务端的唯一槽。
    def reset(self, session=None):
        # 先让驻留标识失效，避免后续误认为旧缓存可用。
        self.resident = None
        # 将实际的擦除与会话重置交给父类。
        return super().reset(session)

    # 将模板已拼好的文本转换为 token ID。
    def encode(self, content):
        # 模板已经写入所需的特殊标记，分词时不再次附加。
        return self.tokenizer.encode(content, add_special_tokens=False).ids

    # 文本拼接规则独立于模型连接实例。
    @staticmethod
    # 渲染可以跨会话复用的系统提示部分。
    def public_text(system):
        # 要求公共提示是有内容的字符串。
        if not isinstance(system, str) or not system.strip():
            # 拒绝空公共提示，避免构建无效的前缀快照。
            raise ValueError("A nonempty public system policy is required")
        # 系统内容结束后抵达首个 user 标记，尚未加入用户文本。
        return "<|im_start|>system\n" + system + END + FIRST_ROLE

    # 私有消息格式也无需读取实例状态。
    @staticmethod
    # 渲染用户历史、先前助手输出和生成起始标记。
    def private_text(messages):
        # 按消息顺序收集各段文本。
        parts = []
        # 公共部分已带 user 角色，因此私有段应从一条用户消息开始。
        if not messages or messages[0]["role"] != "user":
            # 拒绝空消息和无法与公共前缀正确衔接的会话格式。
            raise ValueError("The retained private transcript must begin with a user message")
        # 顺序处理需要保留的每一条私有消息。
        for index,m in enumerate(messages):
            # 提取该轮的原始文本。
            content = m["content"]
            # 这里只支持纯文本消息。
            if not isinstance(content, str):
                # 避免将对象隐式转成字符串，导致提示或 token 对不上。
                raise ValueError("Planner messages require text content")
            # 历史助手消息要与当初生成时的模板格式一致。
            if m["role"] == "assistant":
                # Preserve the exact original non-thinking generation prefix on later requests.
                # 用与生成阶段相同的 assistant 标记包装历史回复。
                parts.append(GENERATION + content + END)
            # 用户消息通常需要自己的角色和结束标记。
            elif m["role"] == "user":
                # 第一条复用前缀末尾的 user 标记，后续 user 消息单独加标记。
                parts.append(("" if index == 0 else FIRST_ROLE) + "\n" + content + END)
            # 遇到 user、assistant 以外的角色即报告格式问题。
            else:
                # 私有段不能插入额外的 system 消息。
                raise ValueError(f"Invalid private role {m['role']}")
        # 将全部消息拼接，并为当前待生成的 assistant 回复追加起始标记。
        return "".join(parts) + GENERATION

    # 构建完整输入并校验公共前缀和上下文预算。
    def build(self, public_system, messages, max_tokens=96):
        # 先构造公共文本。
        public = self.public_text(public_system)
        # 已注册时直接复用其 token 序列，令校验基准与快照一致。
        prefix = self.registered.get(public_system, {}).get("ids")
        # 初次看到这份公共提示时没有注册记录。
        if prefix is None:
            # 独立编码公共文本，得到期望共享的前缀。
            prefix = self.encode(public)
        # 生成请求必须以用户消息收尾，且输出预算在 1 到 128 token 之间。
        if not messages or messages[-1]["role"] != "user" or not 1 <= max_tokens <= 128:
            # 在访问缓存槽之前拒绝无效的请求。
            raise ValueError("Expected pending private input and 1–128 output tokens")
        # 从第一条消息开始尝试保留全部历史。
        start = 0
        # 仅在长度不足时迭代裁剪。
        while True:
            # 一次分词完整文本，因为片段拼接后可能改变 token 边界。
            ids = self.encode(public + self.private_text(messages[start:]))
            # 检查整体分词的开头是否仍是单独编码的公共前缀。
            if ids[:len(prefix)] != prefix:
                # 边界变化时拒绝请求，防止快照复用与实际 token 序列错位。
                raise RuntimeError("Public boundary changed during full-prompt tokenization")
            # 保留输出预算及 32 token 余量。
            if len(ids) + max_tokens + 32 <= 1024:
                # 返回完整 token、公共 token 与省略的消息条数。
                return ids, prefix, start
            # 超限时找最旧消息所属的轮次，用轮次边界裁剪。
            tag = messages[start].get("turn")
            # 无轮次标记就无法确定完整的可丢弃对话段。
            if tag is None:
                # 停止裁剪并走统一的超限错误。
                break
            # 从当前位置向后寻找第一个不同轮次的消息序号。
            next_turn = next((i for i in range(start+1, len(messages))
                              # 找不到下一轮时说明已经没有可再丢弃的历史。
                              if messages[i].get("turn") != tag), None)
            # 只剩当前轮时应由调用方缩短其提示。
            if next_turn is None:
                # 结束裁剪循环。
                break
            # 移到下一轮开头，再生成一次完整 token。
            start = next_turn
        # 说明输入、输出预算和固定余量，Agent 可据此切换精简提示。
        raise ValueError(f"Planner input overflow: {len(ids)} + {max_tokens} + 32 > 1024")

    # 为完全固定的公共提示预计算并存储缓存快照。
    def prepare(self, public_system):
        """Trusted setup with a static system constant, before any user traffic."""
        # 同一份公共文本只需准备一次。
        if public_system in self.registered:
            # 已注册时直接返回本地保存的统计和快照元数据。
            return self.registered[public_system]["setup"]
        # 从准备开始记录公共快照的总耗时。
        start = time.perf_counter()
        # 构造系统提示加首个 user 标记组成的公共前缀。
        public = self.public_text(public_system)
        # 用客户端分词器计算公共片段的 token。
        ids = self.encode(public)
        # 公共前缀还要给私有输入和最大输出预留容量。
        if len(ids) + 128 + 32 >= 1024:
            # 过长时立即拒绝，避免写出不可用快照。
            raise ValueError("Public prefix leaves no private input budget")
        # 调服务端分词接口，保留模板特殊标记并避免额外添加标记。
        server_ids = self.post("/tokenize", {"content": public,"add_special":False,"parse_special":True})["tokens"]
        # 两端 token 必须完全一致才能安全使用同一快照。
        if server_ids != ids:
            # 报告模型与分词器的协议不一致。
            raise RuntimeError("Native public tokenization disagrees with client")
        # 用公共 token 的摘要生成稳定的缓存键。
        digest = token_hash(ids)
        # 快照文件名由摘要组成，不存放用户文本。
        filename = "qwen3-public-" + digest + ".bin"
        # 擦除槽并切换到公共快照准备所用的会话标识。
        self.reset("public-setup")
        # One predicted token is returned but has not itself been evaluated into the KV.
        # 仅提交公共 token，生成一个 token，关闭对旧提示的复用。
        seed = super().complete(ids, "public-setup", False, max_tokens=1)
        # 单独记录写快照的起始时刻。
        save_start = time.perf_counter()
        # 让 llama-server 将 0 号槽的状态写入自己的快照目录。
        saved = self.post("/slots/0?action=save", {"filename": filename})
        # 记录保存请求往返耗时。
        save_ms = elapsed(save_start)
        # 已保存的 token 数必须等于公共前缀长度。
        if saved.get("n_saved") != len(ids):
            # 长度不符时拒绝登记这份快照。
            raise RuntimeError(f"Snapshot token count differs from the isolated public request: {saved}")
        # 保存完成后再次擦除槽，留给后续用户请求恢复。
        self.reset()
        # 单独编码去掉固定 user 角色标记的文本，统计纯系统段长度。
        system_n = len(self.encode(public[:-len(FIRST_ROLE)]))
        # 记录快照的内容身份和长度拆分。
        setup = {"hash": digest, "public_n": len(ids), "system_n":system_n,
                 # 包括固定 user 标记所占 token、快照文件名和服务端回执。
                 "fixed_role_n":len(ids)-system_n, "filename": filename, "response": saved,
                 # 区分写快照的时间和公共提示的预填充统计。
                 "save_ms": save_ms, "seed_prefill_n": seed["prompt_n"], "seed_prefill_ms": seed["prompt_ms"],
                 # 记录准备过程的完整耗时。
                 "setup_ms": elapsed(start)}
        # 同时缓存 token 序列和准备记录，供恢复和后续构建使用。
        self.registered[public_system] = {"ids": ids, "setup": setup}
        # 返回快照准备情况。
        return setup

    # 为一次规划请求确定缓存来源、调用底层推理并记录统计。
    def plan(self, public_system, messages, session, policy, *, grammar=None, max_tokens=96):
        # 从上下文构建开始计入本次调用的耗时。
        start = time.perf_counter()
        # 校验 KV 策略，无效配置不能进入槽操作。
        if policy not in POLICIES:
            # 报出未知策略。
            raise ValueError(f"Unknown KV policy: {policy}")
        # 获取完整输入、共享部分以及裁减的消息条数。
        ids, public_ids, dropped = self.build(public_system, messages, max_tokens)
        # 统计公共前缀的 token 数，稍后核对快照恢复。
        public_n = len(public_ids)
        # 记录生成输入和校验边界所花的时间。
        build_ms = elapsed(start)
        # 会话、公共 token 摘要和策略共同标识可继续使用的驻留状态。
        key = (session, token_hash(public_ids), policy)
        # shared 和 both 允许恢复公共快照。
        shared = policy in ("shared", "both")
        # 跨会话使用前缀前，必须先登记完全相同的公共提示。
        if shared and public_system not in self.registered:
            # 避免把临时构建的用户提示误当作可信快照来源。
            raise ValueError("The runner must register this exact public constant before shared reuse")
        # 仅在三项身份一致时视为同一模型上下文。
        same_context = key == self.resident
        # 只有对话复用策略会直接保留同一上下文的槽。
        keep_dialog = same_context and policy in ("dialog", "both")
        # 在操作槽之前统计上一份提示和本次提示的共同前缀。
        previous_prefix = common_prefix(self.previous, ids) if same_context else 0
        # 未执行擦除或恢复时，该阶段耗时记为零。
        erase_ms = restore_ms = 0.0
        # 允许公共复用但无法沿用会话槽时，从公共快照开始。
        if shared and not keep_dialog:
            # Restore replaces the entire slot. Erase explicitly before restore to prove
            # that bytes from an old passenger cannot participate in the new completion.
            # 记录擦除开始的时间。
            step = time.perf_counter()
            # 将槽擦干净，并把它标为当前会话。
            self.reset(session)
            # 记录擦除的往返耗时。
            erase_ms = elapsed(step)
            # 查出与公共提示完全匹配的快照记录。
            snapshot = self.registered[public_system]["setup"]
            # 记录开始恢复快照的时间。
            step = time.perf_counter()
            # 令服务端把该快照装入 0 号槽。
            restored = self.post("/slots/0?action=restore", {"filename": snapshot["filename"]})
            # 统计恢复耗时，和擦除时间分开记录。
            restore_ms = elapsed(step)
            # 恢复的 token 数必须只覆盖该公共前缀。
            if restored.get("n_restored") != public_n:
                # 数量不符时终止流程，避免错误的缓存结论。
                raise RuntimeError(f"Unexpected public restore: {restored}")
            # 将已恢复的公共 token 登记为当前槽的已知输入。
            self.previous = public_ids
            # 记录本次推理从公共快照开始。
            path = "public_restore"
        # 不恢复公共快照且驻留身份变了，就先擦除槽。
        elif not same_context:
            # 从此刻开始测量这次擦除。
            step = time.perf_counter()
            # 清掉旧上下文，建立当前会话的槽归属。
            self.reset(session)
            # 将擦除耗时计入本次请求。
            erase_ms = elapsed(step)
            # 这种路径需要重新计算整份输入。
            path = "full"
        # 驻留身份一致时可以直接根据策略决定复用行为。
        else:
            # 允许的话沿用会话 KV，否则由底层关闭复用。
            path = "dialog_resident" if keep_dialog else "full"
        # 保存真正调用模型客户端之前的累计耗时。
        until_client_ms = elapsed(start)
        # 推理失败可能使客户端的槽状态猜测失效。
        try:
            # 传给底层语法和输出上限，只有复用路径才启用提示缓存。
            q = super().complete(ids, session, path != "full", grammar=grammar, max_tokens=max_tokens)
        # 统一清理推理异常时的驻留标记。
        except Exception:
            # 后续请求必须重新建立可靠的槽状态。
            self.resident = None
            # 继续向调用方报告原始错误。
            raise
        # 公共快照恢复后的命中数不得跨过公共前缀。
        if path == "public_restore" and q["cache_n"] > public_n:
            # 禁止后续请求延用这次可疑的驻留状态。
            self.resident = None
            # 把超出公共边界的命中视为无效结果。
            raise RuntimeError("Private tokens reused from a public-only snapshot")
        # 推理及复用核对均通过后，登记当前槽身份。
        self.resident = key
        # 结束整次规划调用的计时。
        total = elapsed(start)
        # 填入公共文本、私有消息副本与实际选用的策略。
        q.update({"public_system":public_system, "messages":deepcopy(messages), "policy":policy,
                  # 记录便于检查复用边界的摘要及公私 token 数。
                  "public_hash":key[1], "public_n":public_n, "private_n":len(ids)-public_n,
                  # 附上历史裁减数量和本次使用的缓存路径。
                  "dropped_old_messages":dropped, "cache_path":path,
                  # 保留新旧上下文关系及擦除前理论上能复用的长度。
                  "same_context":same_context, "dialog_lcp_before_setup":previous_prefix,
                  # 将输入构建、擦除与恢复分成独立时间指标。
                  "build_ms":build_ms, "erase_ms":erase_ms, "restore_ms":restore_ms,
                  # 缓存准备耗时等于擦除加恢复，整次调用另行计时。
                  "setup_ms":erase_ms+restore_ms, "end_to_end_ms":total,
                  # 有效首 token 延迟还包含上下文处理及模型客户端发送前的时间。
                  "effective_ttft_ms":until_client_ms + q["wall_ms"] - q["query_ms"] + q["ttft_ms"]
                  # 服务未返回可用首 token 时间时保留空值。
                  if q["ttft_ms"] is not None else None})
        # 将推理结果和本次处理的可观测数据交给 Agent。
        return q
