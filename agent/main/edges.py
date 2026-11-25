"""条件边 —— 决定下一步去哪。

【边 vs 节点】
  节点干活，边做决策。边是【程序逻辑】，不是 LLM 判断：
    · LLM 决定搜不搜 → 体现在 orchestrator 产出的 state["action"]
    · 程序决定去哪个节点 → 体现在这里的路由函数

参考：agentic-rag-for-dummies-main/project/rag_agent/edges.py
"""
from __future__ import annotations

from typing import Literal

from agent.main.state import DocMindState

Route = Literal["search_document", "search_web", "clarify", "answer"]


def route_after_orchestrator(
    state: DocMindState,
    max_searches: int,
    max_clarify: int,
) -> Route:
    """orchestrator 之后：按 action 路由。

    两条【防打转】兜底（不是覆盖模型的决策，是拦住一定会出问题的循环）：
      1. 搜索次数上限：orchestrator 说"再搜一次"，但已经搜够 max_searches 次了 →
         强制走 answer（model 节点），不再搜。
      2. 追问次数上限：已经追问过 max_clarify 次了 → 强制走 answer。
         防止"问一句、答一句、再问一句"的无限循环。

    这是【非 LLM 判据的分支】——middleware 表达不了，必须手写图。

    ⚠️ 阈值由 graph.py 用 partial 注入，不在这里 import config：
       测试可以传不同的值，不会污染全局。
    """
    action = state.get("action") or "answer"

    if action in ("search_document", "search_web"):
        if (state.get("search_count") or 0) >= max_searches:
            return "answer"

    if action == "clarify":
        if (state.get("clarify_count") or 0) >= max_clarify:
            return "answer"

    return action
