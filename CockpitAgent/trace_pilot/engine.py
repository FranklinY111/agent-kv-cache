# 负责与单槽 llama-server 通信，并以单调时钟统计流式生成时间。
"""Single-slot local llama.cpp client. Times streaming generation with a monotonic clock."""
# 对输入 token 序列计算可复核的摘要。
import hashlib
# 仅通过 HTTP 访问本机模型服务。
import http.client
# 编解码请求和流式返回的 JSON。
import json
# 把 token ID 按固定字节序打包后再计算摘要。
import struct
# 用高精度单调时钟测量推理耗时。
import time
# 根据当前文件的位置找到随项目分发的模型资源。
from pathlib import Path

# 使用本地 tokenizer.json 对 Qwen3 的提示进行分词。
from tokenizers import Tokenizer


# 模型目录跟随 Python 模块的位置，与终端的当前目录无关。
MODEL_DIR = Path(__file__).resolve().parent / "models"
# 指定默认的 Qwen3-1.7B 量化权重。
DEFAULT_MODEL = MODEL_DIR / "Qwen3-1.7B-Q4_K_M.gguf"


# 返回两个序列从开头起连续一致的长度。
def common_prefix(a, b):
    # 将两个序列逐对比较，zip 会在较短序列结束时停下。
    for i, (x, y) in enumerate(zip(a, b)):
        # 发现第一个不同 token 时，后续内容已超出公共前缀。
        if x != y:
            # 下标恰好等于此前一致的 token 数。
            return i
    # 未发现不同值时，短序列全长就是公共前缀长度。
    return min(len(a), len(b))


# 封装分词器、当前槽状态与 llama-server 的请求。
class LocalEngine:
    # 命令行模式默认连接 18088，网页模式传入另选的本机端口。
    def __init__(self, port=18088, *, slot_id=0, tokenizer=None):
        # 保存模型服务的端口。
        self.port = port
        self.slot_id = slot_id
        # 加载与默认权重配套的本地分词器。
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        # 客户端初始化时槽尚未归属某个会话。
        self.session = None
        # 上次确认的 token 列表初始为空。
        self.previous = []
        # 至少有一个相同的开头 token 才请求复用。
        self.minimum_match = 1

    # 封装分词和槽管理使用的普通 JSON POST。
    def post(self, path, payload):
        # 每次操作建立新连接，超时上限为 90 秒。
        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=90)
        # 把关闭连接放入 finally，覆盖成功和异常路径。
        try:
            # 将对象序列化并以 JSON 请求体发给目标接口。
            con.request("POST", path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            # 等待服务器返回 HTTP 响应头。
            res = con.getresponse()
            # 完整读出响应正文后再检查状态和解析。
            data = res.read()
            # 这些模型管理接口约定 HTTP 200 表示成功。
            if res.status != 200:
                # 返回简短的错误正文，帮助定位失败接口。
                raise RuntimeError(f"llama-server {res.status} {path}: {data[:600]!r}")
            # 把成功的 JSON 响应解成 Python 对象。
            return json.loads(data)
        # 无论处理过程中是否抛错，连接都要关闭。
        finally:
            # 释放本次请求的 HTTP 连接。
            con.close()

    # 清空这个客户端负责的槽，并将槽归属同步到传入会话。
    def reset(self, session=None):
        # 调用服务端的槽擦除接口，以服务端成功作为状态切换依据。
        stats = self.post(f"/slots/{self.slot_id}?action=erase", {})
        # 保存当前会话标识，供后续请求判断是否换了会话。
        self.session = session
        # 擦除后，客户端也丢弃上一份 token 记录。
        self.previous = []
        # 保留擦除操作的服务器返回信息。
        return stats

    # 发起一次受可选语法约束的流式生成。
    def complete(self, ids, session, cache, *, max_tokens=128, grammar=None):
        # 先记录完整客户端调用的起始时间。
        started = time.perf_counter()
        # 换会话后可能仍驻留旧会话的 KV。
        if self.session != session:
            # 先擦除槽，再开始当前会话的生成。
            self.reset(session)
        # 在 1,024 token 窗口内为输出和额外 32 token 留出空间。
        if len(ids) + max_tokens + 32 > 1024:
            # 输入超限时交给上层决定是否缩短历史。
            raise ValueError(f"Planner input overflow: {len(ids)} + {max_tokens} + 32 > 1024")
        # 计算理论上可复用的共同前缀长度。
        match = common_prefix(self.previous, ids)
        # 只有上层允许复用且达到最小长度才开启服务端提示缓存。
        reuse = bool(cache and match >= self.minimum_match)
        # 直接传 token ID，选择指定槽，固定温度和种子。
        body = {"prompt": ids, "id_slot": self.slot_id, "cache_prompt": reuse, "temperature": 0, "seed": 42,
                # 限制生成长度并要求流式返回文字与 token ID。
                "n_predict": max_tokens, "stream": True, "return_tokens": True}
        # 路由和动作选择可传入对应的受限语法。
        if grammar:
            # 把语法一并交给模型服务执行。
            body["grammar"] = grammar
        # 为此次推理建立独立 HTTP 连接。
        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=90)
        # 用两个列表分别收集可见文本片段和生成 token。
        text_parts, tokens = [], []
        # 首 token、首文本到达时间和终止帧尚未出现。
        first_token = first_text = final = None
        # 单独记录发送时间，作为查询耗时的起点。
        sent = time.perf_counter()
        # 在可失败的网络操作外围保证连接能关闭。
        try:
            # 用 llama-server 的原生补全接口提交请求。
            con.request("POST", "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
            # 准备读取流式响应。
            response = con.getresponse()
            # 先检查 HTTP 状态，再解析流事件。
            if response.status != 200:
                # 将服务端错误正文附在异常中。
                raise RuntimeError(f"Completion HTTP {response.status}: {response.read()[:600]!r}")
            # 按行消费服务器发送事件。
            for line in response:
                # 仅 data 行包含要处理的事件负载。
                if not line.startswith(b"data:"):
                    # 略过空行和其他事件字段。
                    continue
                # 去掉 data 前缀以及负载周围的空白。
                payload = line[5:].strip()
                # 流的结束标记本身没有 JSON 对象。
                if payload == b"[DONE]":
                    # 结束读取循环。
                    break
                # 将这一条事件解析为字典。
                event = json.loads(payload)
                # 推理过程中仍可能收到流内错误。
                if "error" in event:
                    # 将模型错误抛给上层以结束这次不完整生成。
                    raise RuntimeError(f"Generation failed: {event['error']}")
                # 在读到当前事件时记录客户端到达时间。
                now = time.perf_counter()
                # 取本帧中的可见文本，可能为空字符串。
                part = event.get("content", "")
                # 取本帧中的生成 token ID，可能为空列表。
                generated = event.get("tokens", [])
                # 第一次出现文本或 token 时才记录首 token 到达。
                if (part or generated) and first_token is None:
                    # 将该帧的到达时间作为 TTFT 的终点。
                    first_token = now
                # 首次出现可见文字的时间可与首 token 时间不同。
                if part and first_text is None:
                    # 独立记录首文本到达时间。
                    first_text = now
                # 只有非空文本才加入待拼接的结果。
                if part:
                    # 追加这一次收到的文本片段。
                    text_parts.append(part)
                # 按流到达的顺序积累 token ID。
                tokens.extend(generated)
                # 服务端用 stop 标识携带结束信息的事件。
                if event.get("stop"):
                    # 保存终止帧，随后检查模型的实际计时。
                    final = event
            # 流读取完成后记录查询结束时刻。
            finished = time.perf_counter()
        # 连接的回收对正常完成和异常同样适用。
        finally:
            # 关闭这次流式请求的连接。
            con.close()
        # 终止帧必须包含服务器计时字段，否则本轮无法核算。
        if final is None or "timings" not in final:
            # 明确区分缺少结果计时和正常结束。
            raise RuntimeError("Missing final llama-server timing event")
        # 取服务器报告的统计值。
        stats = final["timings"]
        # 要求命中、预填充与解码的核心统计字段齐全。
        for key in ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms"):
            # 逐一检查服务端是否返回必需的数据。
            if key not in stats:
                # 报出缺失字段，便于识别推理服务版本或配置问题。
                raise RuntimeError(f"Missing llama-server timing field {key}: {stats}")
        # 请求不允许截断，关闭复用的请求也不能报告命中 token。
        if final.get("truncated") or (not reuse and stats["cache_n"]):
            # 不符合评测条件的生成结果不会返回给 Agent。
            raise RuntimeError(f"Invalid experiment conditions: reuse={reuse}, timings={stats}, truncated={final.get('truncated')}")
        # 已命中的输入和新计算的输入应覆盖完整提示。
        if stats["cache_n"] + stats["prompt_n"] != len(ids):
            # 数量无法对齐时，后续命中率和延迟记录都不可信。
            raise RuntimeError(f"Unaccounted input tokens: {len(ids)} vs {stats}")
        # 共同前缀中途分叉时，服务端命中不能越过第一个不同 token。
        if match < min(len(self.previous), len(ids)) and stats["cache_n"] > match:
            # 报告该边界异常，不把它算成有效复用。
            raise RuntimeError(f"Reported cache passed the first different input token: {stats} vs {match}")
        # 只有通过全部检查后才把本次输入记为上一份提示。
        self.previous = ids
        # 将流片段拼成原始模型文本，并保留生成 token。
        return {"text": "".join(text_parts), "tokens": tokens,
                # 固定用小端无符号整数序列表示输入，便于对比两轮提示。
                "prompt_hash": hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
                # 同时返回输入长度、理论可复用量与实际发送的复用开关。
                "input_n": len(ids), "eligible_input_prefix": match, "cache_enabled": reuse,
                # TTFT 从发送到首个 token 事件，用毫秒表示。
                "ttft_ms": (first_token - sent) * 1000 if first_token else None,
                # 首次可见文本也单独计时，供前端展示。
                "first_text_ms": (first_text - sent) * 1000 if first_text else None,
                # query_ms 从发送到读完，wall_ms 还包含发送前的客户端工作。
                "query_ms": (finished - sent) * 1000, "wall_ms": (finished - started) * 1000,
                # 携带停止原因、原始计时和本次输出约束。
                "stop_type": final.get("stop_type"), "timings": stats, "grammar": grammar, "max_tokens": max_tokens,
                # 展开常用的服务端统计字段，方便上层汇总。
                **{k: stats[k] for k in ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms")}}
