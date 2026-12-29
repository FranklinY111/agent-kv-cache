# 命令行入口，在同一模拟会话中执行一条或多条用户指令。
"""Run one simulated TRACE conversation against a local Qwen3 server."""

# 用标准库解析命令行选项。
import argparse
# 将每轮运行结果序列化为一行 JSON。
import json
# 通过脚本自身的位置定位 Python 导入路径。
from pathlib import Path
# 路径调整用于支持直接执行本文件。
import sys
# 用随机 UUID 区分各次运行的会话。
import uuid

# 将 trace_pilot 的上级目录加入导入路径，支持从任意目录直接运行。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 复用网页使用的 Agent 编排逻辑与公共提示。
from trace_pilot.agent import PUBLIC_PROMPT, run_case
# 连接本机模型服务，并用引擎定义的策略限制参数取值。
from trace_pilot.context_engine import ContextEngine, POLICIES


# 解析一次会话的输入，运行模型并逐轮输出结果。
def main():
    # 使用顶部文档字符串作为帮助页的说明。
    parser = argparse.ArgumentParser(description=__doc__)
    # 每出现一次 --say 就追加一条用户消息，保留传入顺序。
    parser.add_argument("--say", action="append", required=True, help="中文输入，多轮对话时重复使用 --say")
    # 默认允许同一对话复用模型 KV。
    parser.add_argument("--policy", choices=POLICIES, default="dialog")
    # 默认连接 serve.ps1 使用的模型端口。
    parser.add_argument("--port", type=int, default=18088)
    # 读取本次调用的参数。
    args = parser.parse_args()
    # 空字符串和纯空白都没有可执行的请求。
    if any(not text.strip() for text in args.say):
        # 通过参数解析器报告错误并结束本次调用。
        parser.error("请输入非空话语")
    # 构造已启动的 llama-server 的客户端。
    engine = ContextEngine(port=args.port)
    # 公共前缀复用需要预先建好快照。
    if args.policy in ("shared", "both"):
        # 这里预计算的是固定公共提示的 KV。
        engine.prepare(PUBLIC_PROMPT)
    # 新建会话 ID，空初态让模拟器补上默认车况。
    case = {"id": uuid.uuid4().hex, "initial": {}, "turns": [{"text": text} for text in args.say]}
    # 将全部话语交给同一个会话执行，后轮可以使用前轮的回执。
    result = run_case(case, engine, policy=args.policy)
    # 逐条输出 Agent 返回的轮次记录。
    for turn in result["turns"]:
        # 输出 UTF-8 JSON，便于人工阅读和脚本读取。
        print(json.dumps({
            # 同时展示原话、所选技能及带回执的工具调用。
            "输入": turn["text"], "技能": turn["skills"], "工具和回执": turn["calls"],
            # 用实际答复和整轮用时展示用户侧结果，耗时单位是毫秒。
            "答复": turn["answer"], "本轮毫秒": round(turn["elapsed_ms"], 1),
        # 保留中文字符原文。
        }, ensure_ascii=False))


# 直接执行脚本才启动命令行流程。
if __name__ == "__main__":
    # 调用入口函数。
    main()
