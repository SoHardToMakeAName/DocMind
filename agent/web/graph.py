"""联网子 agent 的图组装。

拓扑：
    START → plan ─┬─(search/finish)→ tools ─┬─(已收工)→ END
                   │                         └─(继续)───→ plan
                   └─(没调工具 / 预算耗尽)→ finalize → END

和父 agent 的主图同构：LLM 决策 → 程序执行 → 回到 LLM。

⚠️ 这个子图【不挂 checkpointer】：
   它没有 interrupt，每次调用都是"一次任务跑到完"，不需要断点续跑。
   而且它用命令式调用（父节点里 web_graph.invoke(...)），
   这样子 agent 的内部轨迹不会污染父 agent 的 messages / state。
"""
from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.web.edges import route_after_plan, route_after_tools
from agent.web.nodes import finalize, plan, run_tools
from agent.web.state import WebState


def build_web_graph(
    llm: Any,
    max_rounds: int,
    max_queries: int,
    max_results: int,
    max_hits: int,
    content_chars: int,
    timeout: int,
    search_depth: str,
    max_evidence: int,
):
    """组装并编译联网子图。

    阈值全部由外部传入（父 agent 的 graph.py 从 config 读），
    子图自己不 import config —— 依赖显式，测试好覆盖。
    """
    g = StateGraph(WebState)

    # ── 节点 ──
    g.add_node(
        "plan",
        partial(plan, llm=llm, max_rounds=max_rounds, max_evidence=max_evidence),
    )
    g.add_node(
        "tools",
        partial(
            run_tools,
            max_queries=max_queries,
            max_results=max_results,
            max_hits=max_hits,
            content_chars=content_chars,
            timeout=timeout,
            search_depth=search_depth,
        ),
    )
    g.add_node(
        "finalize",
        partial(finalize, llm=llm, max_evidence=max_evidence),
    )

    # ── 边 ──
    g.add_edge(START, "plan")

    g.add_conditional_edges(
        "plan",
        partial(route_after_plan, max_rounds=max_rounds),
        {"tools": "tools", "finalize": "finalize"},
    )

    g.add_conditional_edges(
        "tools",
        route_after_tools,
        {"plan": "plan", "end": END},
    )

    g.add_edge("finalize", END)

    return g.compile()
