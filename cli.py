"""命令行入口 —— 最小 agent 的交互式 REPL。

用法：
    python -m agent.cli              # 默认会话 id = cli
    python -m agent.cli my-session   # 指定会话 id（换 id = 开新会话）

会话内的命令：
    /state   打印当前状态摘要
    /new     换一个会话 id（清空上下文）
    exit / quit / q   退出

参考：deep-search-pro 的 CLI/REPL 形态、emotional-companion 的 src/index.ts REPL
"""
from __future__ import annotations

import sys

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent.main.graph import build_graph, get_checkpointer

# Windows 控制台默认 GBK：
#   · stdout 用 GBK → 打印 emoji 报 UnicodeEncodeError
#   · stdin  用 GBK → 读进来的 UTF-8 中文被误解码，产生孤立代理字符 \udcae，
#     发给 API 时会报 "surrogates not allowed"
for _s in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

BANNER = """\
DocMind CLI —— 输入问题开始对话（/state 看状态，/new 换会话，exit 退出）"""


def _last_answer(result: dict) -> str | None:
    """取最后一条"没有 tool_call 的 AI 消息" —— 那才是给人看的答案。

    注意：human_feedback 节点也会写一条 AIMessage（澄清问题），
    所以不能简单取 messages[-1]。
    """
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            if msg.content:
                return msg.content
    return None


def _print_trace(result: dict) -> None:
    """打印本轮的决策痕迹，方便调试。"""
    action = result.get("action")
    count = result.get("search_count", 0)
    sources = result.get("sources", [])
    if action:
        print(f"   [决策] action={action}  已检索={count} 次  来源={len(sources)} 条")
    for src in sources:
        title = src.get("doc_title", "?")
        path = src.get("section_path", "")
        print(f"          {src.get('source_id')}: {title} {path}".rstrip())


def _print_state(graph, cfg) -> None:
    state = graph.get_state(cfg)
    print(f"   thread_id : {cfg['configurable']['thread_id']}")
    print(f"   挂起的节点 : {state.next or '（无）'}")
    print(f"   消息条数   : {len(state.values.get('messages', []))}")
    print(f"   action     : {state.values.get('action')}")
    print(f"   search_count: {state.values.get('search_count')}")
    print(f"   sources    : {[s.get('source_id') for s in state.values.get('sources', [])]}")


def main() -> int:
    thread_id = sys.argv[1] if len(sys.argv) > 1 else "cli"
    cfg = {"configurable": {"thread_id": thread_id}}

    print(BANNER)

    # SqliteSaver.from_conn_string 是上下文管理器，必须用 with 打开
    with get_checkpointer() as saver:
        graph = build_graph(checkpointer=saver)

        while True:
            try:
                user = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user:
                continue

            if user.lower() in ("exit", "quit", "q"):
                break

            if user == "/state":
                _print_state(graph, cfg)
                continue

            if user == "/new":
                thread_id = f"cli-{thread_id.split('-')[-1]}-{int(__import__('time').time())}"
                cfg = {"configurable": {"thread_id": thread_id}}
                print(f"   已切换到新会话：{thread_id}")
                continue

            # 图正挂起（等澄清）→ 本轮输入就是对澄清问题的回答
            if graph.get_state(cfg).next:
                result = graph.invoke(Command(resume=user), config=cfg)
            else:
                result = graph.invoke(
                    {"messages": [HumanMessage(content=user)]}, config=cfg
                )

            # 又挂起了 → 打印澄清问题，继续等用户回答
            interrupts = result.get("__interrupt__", [])
            if interrupts:
                for intr in interrupts:
                    payload = intr.value if isinstance(intr.value, dict) else {"question": str(intr.value)}
                    print(f"\n🤖 {payload.get('question', '（需要你补充信息）')}")
                continue

            answer = _last_answer(result)
            if answer:
                print(f"\n🤖 {answer}")
            _print_trace(result)

    print("再见 🐾")
    return 0


if __name__ == "__main__":
    sys.exit(main())
