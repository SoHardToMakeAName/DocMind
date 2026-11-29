"""对话核心 —— 【纯 Python generator】，不依赖 Gradio 也不依赖 CLI。

为什么要有这一层（DEVELOPMENT_PLAN §7.4）：
    对话逻辑写一次，两个薄适配器：
        chat_core.stream(query, thread_id)
            ├─→ cli.py       打印（调试用：快、无浏览器 round-trip、traceback 直接看）
            └─→ gui.py       yield（演示用）

    早期是 CLI 和 GUI 各写一套 → 行为会慢慢分叉（"GUI 里能问，CLI 里不行"）。
    合成一层就只有一个真相。

事件（yield 出去的 dict）：
    {"kind": "user",       "content": str}
    {"kind": "answer",     "content": str, "clarify": bool}
    {"kind": "metadata",   "title": str, "log": str, "duration": float|None}
    {"kind": "sources",    "items": [ {...} ]}
    {"kind": "error",      "content": str}

⚠️ 澄清（interrupt）也走同一个流：kind="answer" 且 clarify=True。
   主人回答后再调一次 stream()，图会从挂起的地方继续。
"""
from __future__ import annotations

import time
from contextlib import ExitStack
from typing import Any, Iterator

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

# ── 进程内的图 + checkpointer（懒加载，只建一次）────────
_STACK = ExitStack()
_GRAPH = None
_SAVER = None


def get_graph():
    """拿到【同一个】主图实例。

    ⚠️ 为什么缓存在进程级：
       每轮重建图 = 每轮 new 一遍 ChatOpenAI + 两个子图 + 各种对象，
       虽然不加载本地模型（那是懒加载单例），但也是白花的开销。
    """
    global _GRAPH, _SAVER
    if _GRAPH is None:
        from agent.main.graph import build_graph, get_checkpointer

        _SAVER = _STACK.enter_context(get_checkpointer())
        _GRAPH = build_graph(checkpointer=_SAVER)
    return _GRAPH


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


def _fmt_sources(sources: list[dict]) -> list[dict]:
    """把来源整理成给 UI 用的结构。"""
    out = []
    for s in sources:
        out.append(
            {
                "id": s.get("source_id", ""),
                "title": s.get("doc_title", "") or s.get("source_title", ""),
                "kind": s.get("kind", ""),
                "path": s.get("section_path", "") or s.get("url", ""),
                "page": s.get("page_no"),
                "snippet": (s.get("snippet", "") or "")[:200],
            }
        )
    return out


def stream(query: str, thread_id: str) -> Iterator[dict]:
    """跑一轮对话，把过程和结果一条条 yield 出来。

    ⚠️ 这个函数【不会】在中断（要澄清）时抛异常 ——
       它把问题当成一条 answer 事件 yield 出去（clarify=True），
       主人回答后再调一次就行。
    """
    graph = get_graph()
    cfg = {"configurable": {"thread_id": thread_id}}
    t0 = time.time()

    yield {"kind": "user", "content": query}

    try:
        # 图正挂起（等澄清）→ 本轮输入就是对澄清问题的回答
        if graph.get_state(cfg).next:
            result = graph.invoke(Command(resume=query), config=cfg)
        else:
            result = graph.invoke(
                {"messages": [HumanMessage(content=query)]}, config=cfg
            )
    except Exception as exc:  # noqa: BLE001 —— 别把整个 UI 搞崩
        yield {"kind": "error", "content": f"{type(exc).__name__}: {exc}"}
        return

    duration = time.time() - t0

    # ── 挂起 = 要澄清 ──
    interrupts = result.get("__interrupt__", [])
    if interrupts:
        for intr in interrupts:
            value = intr.value
            payload = value if isinstance(value, dict) else {"question": str(value)}
            yield {
                "kind": "answer",
                "content": payload.get("question", "（需要你补充信息）"),
                "clarify": True,
            }
        return

    # ── 正常答案 ──
    answer = _last_answer(result)
    if answer:
        yield {"kind": "answer", "content": answer, "clarify": False}

    # ── 决策痕迹（给 UI 的折叠块）──
    action = result.get("action", "")
    sources = result.get("sources", [])
    search_count = result.get("search_count", 0)

    yield {
        "kind": "metadata",
        "title": "🧭 路由与检索",
        "log": f"动作={action or '-'} · 检索 {search_count} 次 · "
        f"来源 {len(sources)} 条 · 耗时 {duration:.1f}s",
        "duration": round(duration, 2),
    }

    if sources:
        yield {"kind": "sources", "items": _fmt_sources(sources)}


def new_thread_id(prefix: str = "gui") -> str:
    """新会话 id。"""
    import time as _time

    return f"{prefix}-{int(_time.time())}"
