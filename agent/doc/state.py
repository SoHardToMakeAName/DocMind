"""子 agent：本地文档检索。

它和父 agent 的关系：
  · 父 agent 给它一个【自包含的 query】（指代已经消解过）
  · 它自己搜本地文档、自己判断够不够，最后交一份【三段式报告】
  · 它【不追问用户】—— 缺口只写进报告的【缺口】段，由父 agent 决定要不要问

拓扑（见 graph.py）：
    START → router → rag_search → graph_search → answer → END
             ↓(query 不够明确，直接收工)
            END

⚠️ 消息通道叫 `msgs`，**不叫 `messages`** —— 和 agent/web/ 同理，
   父子图同名 key 会共享，子 agent 的内部消息会污染父的上下文。
"""
from __future__ import annotations

from typing import Any, TypedDict


class DocState(TypedDict):
    """本地检索子 agent 的内部状态。

    ⚠️ 全部是【子 agent 私有】的，父 agent 只收最终的 report + doc_sources。
    """

    query: str
    """父 agent 给的自包含 query。"""

    turn_id: str
    """父 agent 这一轮的 id —— 信号采集器用它把子 agent 的动作挂到同一轮上。"""

    source_offset: int
    """父 agent 已有多少条 source —— 本次命中的 S 号从 offset+1 开始编。"""

    # ── router 的判断 ────────────────────────────────────
    query_clear: bool
    """query 是否足够明确。False → 直接收工，向父 agent 报告要追问什么。"""

    clarify_question: str
    """query 不明确时，要问用户的问题（写进报告的【缺口】段）。"""

    # ── 检索结果 ──────────────────────────────────────────
    hits: list[dict]
    """RAG 命中的父块（含全文）。"""

    graph_hits: list[dict]
    """图搜索额外命中的父块。"""

    doc_sources: list[dict]
    """本次新增的结构化来源（已编好全局 S 号），出子图时交给父 agent 追加。"""

    # ── 最终报告 ──────────────────────────────────────────
    report: str
    """三段式散文报告（结论/依据/缺口）。"""
