"""主图状态定义。

设计原则（与 LangGraph 语义对齐）：
  · State 是节点之间【唯一的通信媒介】。节点返回 dict，只更新返回的那几个 key
  · 默认合并语义是【覆盖】（LastValue channel，一步内只能写一次）
  · 需要【累加】的字段必须显式挂 reducer，否则并行写会抛 InvalidUpdateError
  · State 会被 checkpointer 反复序列化，别放大对象进去

参考：agentic-rag-for-dummies-main/project/rag_agent/graph_state.py
"""
from __future__ import annotations

from typing import Annotated, Any

from langgraph.graph import MessagesState

# ── 跨轮重置的哨兵 ─────────────────────────────────────────
# State 会被 checkpointer 持久化，所以"本轮搜了几次"这类计数器
# 如果不重置，第 N 轮之后会永久触发上限。
# 写法：累加 reducer 收到哨兵值时，返回初始值而不是相加。
RESET = -1
"""整数累加字段的重置哨兵。写 -1 表示"清零"。"""

RESET_FLAG = {"__reset__": True}
"""列表累加字段的重置哨兵。写它表示"清空"。

（参考 agentic-rag-for-dummies 的 accumulate_or_reset，同样的思路）
"""


def _count_reducer(existing: int | None, new: int) -> int:
    """整数累加，支持重置。"""
    if new == RESET:
        return 0
    return (existing or 0) + new


def _list_reducer(existing: list[Any] | None, new: list[Any]) -> list[Any]:
    """列表累加，支持重置（遇到 RESET_FLAG 就清空）。"""
    if new and any(isinstance(i, dict) and i.get("__reset__") for i in new):
        return []
    return (existing or []) + list(new)


class DocMindState(MessagesState):
    """DocMind 主图状态。

    MessagesState 已提供 messages: Annotated[list[AnyMessage], add_messages]
    """

    # ── orchestrator 的决策 ────────────────────────────────────
    turn_id: str
    """本轮对话的 id。由 prepare_turn 生成，用来给信号采集器串起
    这一轮里发生的所有动作（父 agent + 子 agent）。"""

    action: str
    """orchestrator 决定的下一步。取值：
        "search_document" | "search_web" | "clarify" | "answer"
    条件边直接读这个字段路由。"""

    search_query: str
    """action=search_* 时，orchestrator 给出的检索词（已改写成自包含的查询）"""

    clarification_question: str
    """action=clarify 时，要问用户的问题"""

    # ── 检索结果 ──────────────────────────────────────────────
    results: Annotated[list[dict], _list_reducer]
    """历次检索的结果块，累加；跨轮重置。

    每一块 = "一次检索的产出"，包含【材料】和【结论】两部分：
      · 本地检索 → text 是原文片段
      · 联网检索 → text 是子 agent 的三段式报告（结论/依据/缺口）

    每项形如 {"kind": "document"|"web", "query": str, "text": str,
              "best_score": float, "hit_count": int}
    """

    sources: Annotated[list[dict], _list_reducer]
    """结构化来源列表，累加；跨轮重置。source_id 全局唯一（S1、S2…）。
    每项形如 {"source_id": str, "kind": str, "doc_title": str,
              "section_path": str, "page_no": int|None, "snippet": str, "score": float}"""

    # ── 预算控制 ──────────────────────────────────────────────
    search_count: Annotated[int, _count_reducer]
    """本轮已发起的检索次数，累加；跨轮重置。

    ⚠️ reducer 是累加，所以节点必须返回【增量】1，不能返回总数。
    ⚠️ 跨轮重置由 prepare_turn 节点负责（见 nodes.py）。
    """

    clarify_count: Annotated[int, _count_reducer]
    """本轮已追问用户的次数，累加；跨轮重置。

    上限由 config.MAX_CLARIFY 控制，超过后 edges 强制走 answer，
    防止"问一句、答一句、再问一句"的无限循环。
    """

    # ── 上下文压缩 ──────────────────────────────────────────
    context_summary: str
    """被压缩掉的老对话的摘要。

    ⚠️ 【跨轮保留】（不重置）—— 摘要代表的是"这个会话到目前为止"的记忆，
       清掉它等于忘掉之前聊过什么。
    """
