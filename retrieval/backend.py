"""检索后端 —— 唯一实现。

节点（nodes.py）和工具（tools.py）都调这里的函数，避免出现两份检索逻辑。
两个入口：
  · node 入口 → 拿结构化 hits，用于生成 sources
  · tool 入口 → 包成字符串（tool 的返回值必须是 str），供 LLM 读

Day 3 只需要把 _retrieve_local 换成真实实现，其余代码一行不动。
"""
from __future__ import annotations


def _retrieve_local(query: str) -> list[dict]:
    """TODO(Day 3): 接真实检索。

    计划里的链路（DEVELOPMENT_PLAN.md §4.5）：
        query 改写 → Qdrant hybrid 召回 top20 → bge-reranker-v2-m3 精排 top5
        → 映射回父块，取父块全文

    返回的每个 hit 应该包含：
        doc_title / section_path / page_no / text / score
    """
    return [
        {
            "doc_title": "占位文档.md",
            "section_path": "1 > 1.1",
            "page_no": None,
            "text": f"[占位] 关于「{query}」的本地检索结果片段。",
            "score": 0.87,
        }
    ]


def _search_web_tavily(query: str) -> list[dict]:
    """TODO(Day 5): 接 Tavily。

    返回结构要和 _retrieve_local 一致，这样下游不用区分来源类型。
    """
    return [
        {
            "doc_title": "占位网页",
            "section_path": "",
            "page_no": None,
            "text": f"[占位] 关于「{query}」的联网搜索结果。",
            "score": 0.75,
        }
    ]


# ── 公开别名（给 nodes / tools 用）─────────────────────────
retrieve_local = _retrieve_local
search_web_tavily = _search_web_tavily


def format_hits(hits: list[dict]) -> str:
    """把 hits 包成 LLM 可读的字符串（tool 入口用）。"""
    if not hits:
        return "NO_RESULTS"
    return "\n\n".join(hit.get("text", "") for hit in hits)
