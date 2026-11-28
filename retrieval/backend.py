"""检索后端 —— 唯一实现。

节点（agent/main/nodes.py）和子 agent（agent/web/、未来的 search_document）都调这里，
避免出现两份检索逻辑。

两个入口：
  · node 入口 → 拿结构化 hits，用于生成 sources
  · tool 入口 → 包成字符串（tool 的返回值必须是 str），供 LLM 读

【本地检索链路】
    ① 召回：Qdrant hybrid（dense + sparse）→ top20 子块
    ② 精排：bge-reranker-v2-m3 交叉编码器 → 相关性分
    ③ 聚合：按 parent_id 归并（每个父块取其最高分的命中子块）
    ④ 断层：按父块分数的"断崖"决定保留几个（见 rerank.cut_by_gap）
    ⑤ 回溯：按 parent_id 取父块全文（small-to-big）

⚠️ 为什么断层在【父块层】而不是子块层（实测）：
    子块层切 → 同一父块的多个子块会【重复占名额】，候选池多样性被吃掉。
    实测「怎么做 RAG 的向量检索」：
        子块层：8 个名额被 3 个父块瓜分 → 只剩 5 个父块
        父块层：同样 8 个名额 → 8 个不同父块
    先聚合再断层，父块分数 = 该父块内命中子块的最大分（small-to-big 的语义没变：
    命中的是子块，喂给 LLM 的是父块）。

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

    # ── ③ 按 parent_id 聚合 ──
    #    同一父块可能命中多个子块（它们都很相关），但对 LLM 来说这是【同一段材料】，
    #    只能算一份。所以先归并：一个父块 = 一条候选，分数 = 其命中子块的最大分。
    #    顺带统计 n_matched（这个父块里有几个子块也命中了）→ 命中越多的父块越可信。
    by_parent: dict[str, dict] = {}
    for i in order:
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
            # order 已按分数降序 → 第一个见到的就是最高分，不用再比较

    # ── ④ 父块层断层切分 ──
    parent_entries = sorted(by_parent.values(), key=lambda e: -e["score"])
    keep = cut_by_gap(
        [e["score"] for e in parent_entries], min_k=min_k, max_k=max_k
    )
    selected = [parent_entries[i] for i in keep]

    # ── ⑤ 回溯父块全文（按长度决定给全文还是片段）──
    results: list[dict] = []
    for entry in selected:
        payload = entry["payload"]
        parent_id = payload.get("parent_id")
        parent = read_parent(parent_id) if parent_id else None
        section_paths = payload.get("section_paths") or []

        snippet = payload.get("text", "")
        parent_text = parent["text"] if parent else ""
        is_full = bool(parent_text) and len(parent_text) <= config.PARENT_FULL_CHARS

        results.append(
            {
                "doc_id": payload.get("doc_id"),
                "doc_title": payload.get("source", ""),
                "section_path": section_paths[0] if section_paths else "",
                "page_no": payload.get("page_no"),
                # text = 喂给 LLM 的材料
                #   短父块 → 全文；长父块 → 命中的子块片段
                #   （长父块要全文的话，LLM 调 read_parent 工具拉）
                "text": parent_text if is_full else snippet,
                # text_is_full = True  → text 已经是父块全文
                # text_is_full = False → text 只是片段，LLM 可按需拉全文
                "text_is_full": is_full,
                "parent_char_len": len(parent_text),
                # snippet = 命中的那个子块（引用的具体依据）
                "snippet": snippet,
                "score": entry["score"],
                "parent_id": parent_id,
                "parent_size": payload.get("parent_size"),
                "n_matched": entry["n_matched"],
                "child_id": entry["child_id"],
            }
        )

    return results


def retrieve_by_doc_ids(
    query: str,
    doc_ids: list[str],
    max_hits: int = 5,
) -> list[dict]:
    """在【指定的文档】内部检索（图搜索用）。

    PPR 扩散到一篇新文档后，PPR 只告诉你"这篇文档相关"，
    不告诉你"哪一段相关" —— 这一步进去取具体段落。

    流程：在这些 doc_id 里 dense 召回 → rerank → 断层 → 去重 → 回溯父块。
    """
    from retrieval.rerank import cut_by_gap, get_reranker

    if not doc_ids:
        return []

    store = get_store()
    raw = store.search_by_doc_ids(query, doc_ids, limit=20)
    if not raw:
        return []

    payloads = [r["payload"] for r in raw]
    texts = [p.get("text", "") for p in payloads]
    scores = get_reranker().score(query, texts)
    order = sorted(range(len(raw)), key=lambda i: -scores[i])

    # 断层切分（父块层）
    by_parent: dict[str, dict] = {}
    for i in order:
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

    parent_entries = sorted(by_parent.values(), key=lambda e: -e["score"])
    keep = cut_by_gap([e["score"] for e in parent_entries], max_k=max_hits)
    selected = [parent_entries[i] for i in keep]

    results: list[dict] = []
    for entry in selected:
        payload = entry["payload"]
        parent_id = payload.get("parent_id")
        parent = read_parent(parent_id) if parent_id else None
        section_paths = payload.get("section_paths") or []

        snippet = payload.get("text", "")
        parent_text = parent["text"] if parent else ""
        is_full = bool(parent_text) and len(parent_text) <= config.PARENT_FULL_CHARS

        results.append(
            {
                "doc_id": payload.get("doc_id"),
                "doc_title": payload.get("source", ""),
                "section_path": section_paths[0] if section_paths else "",
                "page_no": payload.get("page_no"),
                "text": parent_text if is_full else snippet,
                "text_is_full": is_full,
                "parent_char_len": len(parent_text),
                "snippet": snippet,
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


# ── 文档管理（/listdoc /deldoc）──────────────────────────
def list_documents() -> list[dict]:
    """列出所有已入库的文档（按入库顺序）。

    给 /listdoc 用。返回的每一项带够定位的信息：doc_id、标题、路径、格式、
    大小、父块/子块数、tags、图上的度数。
    """
    from retrieval.doc_graph import get_graph
    from retrieval.registry import DocRegistry

    registry = DocRegistry()
    rows = registry.list_all()

    try:
        degree = get_graph().degree()
    except Exception:  # noqa: BLE001 —— 图坏了不该让 /listdoc 挂掉
        degree = {}

    out = []
    for r in rows:
        out.append(
            {
                "doc_id": r["doc_id"],
                "title": r.get("title", ""),
                "path": r.get("path", ""),
                "format": r.get("format", ""),
                "char_len": r.get("char_len", 0),
                "n_parents": r.get("n_parents", 0),
                "n_children": r.get("n_children", 0),
                "tags": r.get("tags", []),
                "degree": degree.get(r["doc_id"], 0),
                "ingested_at": r.get("ingested_at", 0),
            }
        )
    return out


def delete_document(doc_id: str) -> dict:
    """删除一篇文档的【全部痕迹】。

    ⚠️ 四处都要删，漏一处就是脏数据：
      1. registry.sqlite  的 documents 行
      2. parent_store/{doc_id}/ 的父块 json
      3. Qdrant 里该 doc_id 的全部子块向量
      4. graph.sqlite 里该文档的所有边

    返回 {"ok": bool, "doc_id": str, "removed": {...}, "error": str|None}
    """
    import shutil

    from retrieval.doc_graph import get_graph
    from retrieval.registry import DocRegistry

    removed = {"registry": False, "parent_store": False, "vectors": False, "edges": 0}
    error: str | None = None

    registry = DocRegistry()
    row = registry.get(doc_id)
    if not row:
        return {
            "ok": False,
            "doc_id": doc_id,
            "removed": removed,
            "error": "文档不存在（可能 doc_id 写错了）",
        }

    # 1. 父块目录
    try:
        doc_dir = config.PARENT_STORE_DIR / doc_id
        if doc_dir.exists():
            shutil.rmtree(doc_dir)
            removed["parent_store"] = True
    except OSError as exc:
        error = f"父块目录删除失败：{exc}"

    # 2. 向量
    #    ⚠️ 必须用【已有的单例】，不能新建 VectorStore ——
    #       嵌入式 Qdrant 的存储目录被一个 client 占着，
    #       第二个 client 打开会报 "already accessed by another instance"。
    try:
        removed["vectors"] = bool(get_store().delete_by_doc_id(doc_id))
    except Exception as exc:  # noqa: BLE001
        error = f"向量删除失败：{exc}"

    # 3. 图上的边
    try:
        removed["edges"] = get_graph().remove_doc(doc_id)
    except Exception as exc:  # noqa: BLE001
        error = f"建边删除失败：{exc}"

    # 4. 注册表（最后删 —— 前面的失败还能靠它恢复）
    try:
        registry.delete(doc_id)
        removed["registry"] = True
    except Exception as exc:  # noqa: BLE001
        error = f"注册表删除失败：{exc}"

    return {
        "ok": removed["registry"],
        "doc_id": doc_id,
        "title": row.get("title", ""),
        "removed": removed,
        "error": error,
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
