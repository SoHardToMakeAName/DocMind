"""本地检索子 agent 的条件边。

只有一处分支：router 判 query 够不够明确。
不够明确 → 直接去 answer 写"需要澄清"的报告（不浪费检索）。
"""
from __future__ import annotations

from typing import Literal

from agent.doc.state import DocState

Route = Literal["rag_search", "answer"]


def route_after_router(state: DocState) -> Route:
    """query 够明确 → 去检索；不够明确 → 直接收工写澄清报告。"""
    if state.get("query_clear", True):
        return "rag_search"
    return "answer"
