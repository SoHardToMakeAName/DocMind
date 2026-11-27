"""检索后端 —— 唯一实现。

节点（agent/main/nodes.py）和子 agent（agent/web/、未来的 search_document）都调这里，
避免出现两份检索逻辑。

两个入口：
  · node 入口 → 拿结构化 hits，用于生成 sources
  · tool 入口 → 包成字符串（tool 的返回值必须是 str），供 LLM 读

【本地检索链路】
    ① 召回：Qdrant hybrid（dense + sparse）→ top20 子块
    ② 精排：bge-reranker-v2-m3 交叉编码器 → 相关性分
    ③ 断层：按分数的"断崖"决定保留几个（见 rerank.cut_by_gap）
    ④ 去重：同一父块的多个子块只留一个（LLM 不该看两遍同一段）
    ⑤ 回溯：按 parent_id 取父块全文（small-to-big）

【hit 的结构契约】——本地和联网统一：
    {
        "doc_title": str,      # 文件名 / 网页标题
        "section_path": str,   # 章节路径 / URL
        "page_no": int | None, # 页码（本地 pdf 有，联网为 None）
        "text": str,           # 【材料】父块全文（本地）或正文（联网）
        "snippet": str,        # 【命中依据】具体是哪一段（本地才有）
        "score": float,        # 相关性分
        "parent_id": str,      # 本地才有：父块 id（回溯用）
        "parent_size": int,    # 本地才有：父块共有几个子块
        "n_matched": int,      # 本地才有：这个父块里有几个命中的子块
    }
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import config

# ── 本地检索 ──────────────────────────────────────────────
_store = None
_store_lock = threading.Lock()


def get_store():
    """向量库单例（懒加载：嵌入模型 + Qdrant 都要几秒）。"""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                from retrieval.vector_db import Embedder, VectorStore

                _store = VectorStore(Embedder())
    return _store


def retrieve_local(
    query: str,
    recall_k: int = 20,
    min_k: int | None = None,
    max_k: int | None = None,
) -> list[dict]:
    """本地文档检索：召回 → rerank → 断层 → 去重 → 父块回溯。

    返回的 hits 按相关性降序，每条带父块全文（text）和命中片段（snippet）。

    ⚠️ min_k 默认取 rerank.MIN_KEEP(=1)，不是"至少给 3 个"：
       用户的要求是"topk 用 rerank 分数的断层决定"——断层判断本身就够，
       再压一个下限会把这个规则架空（26 倍的断崖被强行补回第 3 名）。
    """
    from retrieval.rerank import MAX_KEEP, MIN_KEEP, cut_by_gap, get_reranker

    min_k = MIN_KEEP if min_k is None else min_k
    max_k = MAX_KEEP if max_k is None else max_k

    store = get_store()
    hits = store.search(query, limit=recall_k)
    if not hits:
        return []

    payloads = [h["payload"] for h in hits]
    texts = [p.get("text", "") for p in payloads]

    # ── ② 精排 ──
    scores = get_reranker().score(query, texts)
    order = sorted(range(len(hits)), key=lambda i: -scores[i])

    # ── ③ 断层切分 ──
    keep = cut_by_gap([scores[i] for i in order], min_k=min_k, max_k=max_k)
    selected = [order[i] for i in keep]

    # ── ④ 按 parent_id 去重（同一父块只留分数最高的那个子块）──
    #    顺带统计"这个父块里有几个子块也命中了" → 告诉 LLM 这个父块有多相关
    by_parent: dict[str, dict] = {}
    for i in selected:
        payload = payloads[i]
        pid = payload.get("parent_id") or payload.get("child_id") or str(i)
        entry = by_parent.get(pid)
        if entry is None:
            by_parent[pid] = {
                "payload": payload,
                "score": scores[i],
                "child_id": payload.get("child_id"),
                "n_matched": 1,
            }
        else:
            entry["n_matched"] += 1

    # ── ⑤ 回溯父块全文 ──
    results: list[dict] = []
    for entry in by_parent.values():
        payload = entry["payload"]
        parent_id = payload.get("parent_id")
        parent = read_parent(parent_id) if parent_id else None
        section_paths = payload.get("section_paths") or []

        results.append(
            {
                "doc_title": payload.get("source", ""),
                "section_path": section_paths[0] if section_paths else "",
                "page_no": payload.get("page_no"),
                # text = 父块全文（喂给 LLM 的完整材料）
                "text": parent["text"] if parent else payload.get("text", ""),
                # snippet = 命中的那个子块（引用的具体依据）
                "snippet": payload.get("text", ""),
                "score": entry["score"],
                "parent_id": parent_id,
                "parent_size": payload.get("parent_size"),
                "n_matched": entry["n_matched"],
                "child_id": entry["child_id"],
            }
        )

    return results


def read_parent(parent_id: str) -> dict | None:
    """按 parent_id 读父块全文。

    ⚠️ parent_id 格式 = f"{doc_id}_p{{i}}" → **doc_id 可以直接解析出来**
       → 路径可推导，**不需要任何索引表**，O(1) 定位。

    返回 {"parent_id", "text", "metadata"} 或 None。
    """
    if not parent_id:
        return None
    doc_id = parent_id.rsplit("_p", 1)[0]
    path = config.PARENT_STORE_DIR / doc_id / f"{parent_id}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return {
        "parent_id": parent_id,
        "text": data.get("page_content", ""),
        "metadata": data.get("metadata", {}),
    }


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
        "snippet": content,
        "score": raw.get("score") or 0.0,
        "url": url,
    }


def _hit_key(hit: dict) -> str:
    """去重键：优先 URL，没有 URL 就用标题+正文前 80 字。"""
    url = (hit.get("url") or "").strip().rstrip("/")
    if url:
        return url.lower()
    return (hit.get("doc_title") or "") + "|" + (hit.get("text") or "")[:80]


# ── 格式化 ────────────────────────────────────────────────
def format_hits(hits: list[dict]) -> str:
    """把 hits 包成 LLM 可读的字符串（tool 入口用）。"""
    if not hits:
        return "NO_RESULTS"
    return "\n\n".join(hit.get("text", "") for hit in hits)
