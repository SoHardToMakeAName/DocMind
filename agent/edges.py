"""条件边 —— 决定下一步去哪。

【边 vs 节点】
  节点干活，边做决策。边是【程序逻辑】，不是 LLM 判断：
    · LLM 决定搜不搜 → 体现在 orchestrator 产出的 state["action"]
    · 程序决定去哪个节点 → 体现在这里的路由函数

参考：agentic-rag-for-dummies-main/project/rag_agent/edges.py
"""
from __future__ import annotations

from typing import Literal

import config
from agent.state import DocMindState

Route = Literal["search_document", "search_web", "clarify", "answer"]


def route_after_orchestrator(state: DocMindState) -> Route:
    """orchestrator 之后：按 action 路由。

    唯一的额外逻辑是【搜索次数上限】：
    orchestrator 说"再搜一次"，但已经搜够 MAX_SEARCHES 次了 →
    强制走 answer（model 节点），不再搜。

    这是【非 LLM 判据的分支】——middleware 表达不了，必须手写图。
    """
    action = state.get("action") or "answer"

    if action in ("search_document", "search_web"):
        if (state.get("search_count") or 0) >= config.MAX_SEARCHES:
            return "answer"

    return action
