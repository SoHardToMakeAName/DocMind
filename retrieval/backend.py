"""检索后端 —— 唯一实现。

节点（agent/main/nodes.py）和子 agent（agent/web/）都调这里的函数，
避免出现两份检索逻辑。

两个入口：
  · node 入口 → 拿结构化 hits，用于生成 sources
  · tool 入口 → 包成字符串（tool 的返回值必须是 str），供 LLM 读

Day 2 只需要把 _retrieve_local 换成真实实现，其余代码一行不动。

【hit 的结构契约】——所有来源（本地 / 联网）统一：
    {
        "doc_title": str,      # 标题 / 网页标题
        "section_path": str,   # 章节路径 / URL
        "page_no": int | None, # 页码（联网为 None）
        "text": str,           # 正文
        "score": float,        # 相关性分数
        "url": str,            # 联网来源的 URL（本地为空）
    }
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import config


# ── 本地文档检索 ──────────────────────────────────────────
def _retrieve_local(query: str) -> list[dict]:
    """TODO(Day 2): 接真实检索。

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


# ── 联网检索（Tavily）──────────────────────────────────────
def search_web_tavily(
    query: str,
    max_results: int = 5,
    timeout: int = 30,
    search_depth: str = "basic",
) -> list[dict]:
    """真实实现：Tavily 联网搜索。

    ⚠️ 失败不抛异常，返回空列表 —— 一个 query 搜挂了不该拖垮整批检索，
       子 agent 会把它当成"这个角度没搜到"，然后换个角度再搜。
    """
    from tavily import TavilyClient

    try:
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        resp = client.search(
            query=query,
            max_results=max_results,
            include_raw_content=True,
            search_depth=search_depth,
            topic="general",
            timeout=timeout,
        )
    except Exception:  # noqa: BLE001 —— 网络/额度/格式问题一律降级
        return []

    return [_tavily_hit(r) for r in (resp.get("results") or [])]


def search_web_tavily_multi(
    queries: list[str],
    max_results: int = 5,
    timeout: int = 30,
    search_depth: str = "basic",
) -> list[dict]:
    """并发搜多个 query，合并去重。

    去重规则：URL 归一化后相同 → 只留分高的那条。
    """
    if not queries:
        return []

    with ThreadPoolExecutor(max_workers=min(len(queries), 5)) as pool:
        batches = pool.map(
            lambda q: search_web_tavily(
                q,
                max_results=max_results,
                timeout=timeout,
                search_depth=search_depth,
            ),
            queries,
        )

    merged: dict[str, dict] = {}
    for hits in batches:
        for hit in hits:
            key = _hit_key(hit)
            old = merged.get(key)
            if old is None or (hit.get("score") or 0.0) > (old.get("score") or 0.0):
                merged[key] = hit

    return sorted(merged.values(), key=lambda h: h.get("score") or 0.0, reverse=True)


def _tavily_hit(raw: dict) -> dict:
    """Tavily 的返回 → 统一的 hit 结构。"""
    url = raw.get("url") or ""
    content = raw.get("raw_content") or raw.get("content") or ""
    return {
        "doc_title": raw.get("title") or url or "（无标题）",
        "section_path": url,
        "page_no": None,
        "text": content,
        "score": raw.get("score") or 0.0,
        "url": url,
    }


def _hit_key(hit: dict) -> str:
    """去重键：优先 URL，没有 URL 就用标题+正文前 80 字。"""
    url = (hit.get("url") or "").strip().rstrip("/")
    if url:
        return url.lower()
    return (hit.get("doc_title") or "") + "|" + (hit.get("text") or "")[:80]


# ── 公开别名（给 nodes / tools 用）─────────────────────────
retrieve_local = _retrieve_local


# ── 格式化 ────────────────────────────────────────────────
def format_hits(hits: list[dict]) -> str:
    """把 hits 包成 LLM 可读的字符串（tool 入口用）。"""
    if not hits:
        return "NO_RESULTS"
    return "\n\n".join(hit.get("text", "") for hit in hits)
