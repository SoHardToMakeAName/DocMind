"""本地检索子 agent 的图组装。

拓扑：
    START → router ─┬─(query 明确)→ rag_search → graph_search → answer → END
                   └─(query 不明确)────────────────────────────→ answer

⚠️ 这个子图【不挂 checkpointer】：
   它没有 interrupt，每次调用都是"一次任务跑到完"。
   而且它用命令式调用（父节点里 doc_graph.invoke(...)），
   这样子 agent 的内部轨迹不会污染父 agent 的 messages / state。
"""
from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.doc.edges import route_after_router
from agent.doc.nodes import answer, graph_search, rag_search, router
from agent.doc.state import DocState


def build_doc_graph(
    llm: Any,
    max_evidence: int = 5,
    graph_max_docs: int = 10,
    graph_max_hits: int = 5,
    max_read_rounds: int = 2,
):
    """组装并编译本地检索子图。

    阈值全部由外部传入（父 agent 的 graph.py 从 config 读），
    子图自己不 import config —— 依赖显式，测试好覆盖。
    """
    g = StateGraph(DocState)

    # ── 节点 ──
    #    ⚠️ source_offset 【不能】用 partial 注进来 —— 它每次调用都不同
    #       （取决于父 agent 此刻已有多少条 source），所以走 state。
    g.add_node("router", partial(router, llm=llm))
    g.add_node("rag_search", rag_search)
    g.add_node(
        "graph_search",
        partial(
            graph_search,
            max_docs=graph_max_docs,
            max_hits=graph_max_hits,
        ),
    )
    g.add_node(
        "answer",
        partial(
            answer,
            llm=llm,
            max_evidence=max_evidence,
            max_read_rounds=max_read_rounds,
        ),
    )

    # ── 边 ──
    g.add_edge(START, "router")

    g.add_conditional_edges(
        "router",
        route_after_router,
        {"rag_search": "rag_search", "answer": "answer"},
    )

    g.add_edge("rag_search", "graph_search")
    g.add_edge("graph_search", "answer")
    g.add_edge("answer", END)

    return g.compile()
