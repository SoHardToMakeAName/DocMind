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

⚠️ 为什么断层在【父块层】而不是子块层：
    子块层切 → 同一父块的多个子块会【重复占名额】，候选池多样性被吃掉。
    以「怎么做 RAG 的向量检索」为例：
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


def is_qa_doc(doc_id: str) -> bool:
    """这篇文档是不是【QA 文档】（用户保存过的问答记录）。

    ⚠️ 判据是【路径】而不是 tag ——
       主人的决定：QA 文档【不打 tag】（tag 是给内容分类用的，
       QA 是"指针"，不该参与 tag 语义建边）。
       而且 qa 边是无向的，从边本身分不出谁是 QA 谁是原始文档
       → 只能靠"它是不是在 qa/ 目录下"来判断。
    """
    from retrieval.registry import DocRegistry

    row = DocRegistry().get(doc_id)
    if not row:
        return False
    return (row.get("path") or "").startswith("qa/")


def qa_doc_ids_of(hits: list[dict]) -> list[str]:
    """这些命中里，哪些是 QA 文档（按注册表里的路径判断）。

    ⚠️ QA 文档 = 用户保存过的问答记录，落在 documents/qa/ 下。
       判据是路径而不是 tag —— 主人的决定：QA 不打 tag
       （tag 是给内容分类用的，QA 是"指针"，不该参与 tag 语义建边）。
    """
    from retrieval.registry import DocRegistry

    registry = DocRegistry()
    out: list[str] = []
    for h in hits or []:
        did = h.get("doc_id")
        if not did or did in out:
            continue
        row = registry.get(did)
        if row and (row.get("path") or "").startswith("qa/"):
            out.append(did)
    return out


def expand_qa_hits(
    query: str,
    hits: list[dict],
    max_hits: int = 5,
    max_qa: int = 3,
) -> list[dict]:
    """命中 QA 文档 → 顺着它的 qa 边找到【当初引用的原始文档】→ 重新检索。

    ⚠️ 为什么需要这一步（二轮 RAG）：
       QA 文档天然更容易被检索命中 ——
         ① 它正文第一行就是「## Q: 主人的原话」，和 query 同构 → dense 必中
         ② 它短、单一主题 → rerank 给它的分数天然高
         ③ 它通过 qa 边连着一堆原始文档 → 图上是 hub → 图搜索也会捞回它
       文档多了以后，一半的引用会变成"引用二手总结"
       （LLM 总结时的错误被固化进 QA 文档，之后每次引用都在传播它）。

    ⇒ 所以命中 QA 之后：**借它的"文档范围"，不用它的"答案"** ——
       顺着 qa 边拿到当初引用的原始文档，
       用【当前 query】在那几篇里重新定位段落。
       （不用 QA 里的旧段落：它对应的是旧问题，可能是同一主题的另一个切面）

    ⚠️ 展开是【追加】不是【替换】——
       QA 当初引用的文档，对当前 query 不一定是最优的
       （原问题问 A，现在问 B）。所以原检索结果保留，展开的并进去。

    返回：追加的 hits（原始文档的命中）。
    """
    from retrieval.doc_graph import get_graph

    if not hits:
        return []

    # ── 1. 哪些命中是 QA 文档 ──
    qa_doc_ids = qa_doc_ids_of(hits)
    if not qa_doc_ids:
        return []
    qa_doc_ids = qa_doc_ids[:max_qa]

    # ── 2. 顺 qa 边找原始文档 ──
    graph = get_graph()
    origin_ids: list[str] = []
    for qid in qa_doc_ids:
        for other in graph.neighbors_by_kind(qid, "qa"):
            # ⚠️ qa 边是无向的 → 邻居里可能也有 QA 文档（QA 引用 QA），要排掉
            if other in origin_ids or is_qa_doc(other):
                continue
            origin_ids.append(other)
    if not origin_ids:
        return []

    # ── 3. 在这些原始文档里，用当前 query 重新检索 ──
    expanded = retrieve_by_doc_ids(query, origin_ids, max_hits=max_hits)
    if not expanded:
        return []

    # ── 4. 去重（已经在结果里的段落不要重复）──
    seen = {(h.get("doc_id"), h.get("child_id")) for h in hits if h.get("child_id")}
    seen |= {(h.get("doc_id"), h.get("child_id")) for h in hits if not h.get("child_id")}
    out = []
    for h in expanded:
        key = (h.get("doc_id"), h.get("child_id"))
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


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
    大小、父块/子块数、tags、图上的度数，**以及它的一跳邻居**。

    ⚠️ neighbors 是【无向】的：图上存的是 (src<dst) 一条边，读的时候当无向处理。
       同一对文档可能有好几种边（显式引用 + tag 语义），所以 kinds 是列表。
    ⚠️ degree = **邻居数**（按邻居去重），所以它恒等于 len(neighbors)。
       一对文档有 link+sem 两条边也只算一个邻居 —— 用户问"和几篇文档相关"
       时这个数才对得上。
    """
    from retrieval.doc_graph import get_graph
    from retrieval.registry import DocRegistry

    registry = DocRegistry()
    rows = registry.list_all()

    # ── 图：一跳邻居 ──
    #    一次扫全部边建邻接表（O(E)），比每篇调一次 graph.neighbors() 省。
    #
    #    ⚠️ 这里报的 degree 是【邻居数】（按邻居去重），不是边行数 ——
    #       对用户来说"和几篇文档相关"更符合直觉，而且和下面 neighbors 的
    #       条数一致（否则同一篇会给出两个对不上的数）。
    #       注意 DocGraph.degree() 仍是【按边行数】的口径（运维脚本在用），
    #       两者故意不同：那边算的是"图上的边数"，这边算的是"相关的文档数"。
    adj: dict[str, dict[str, set[str]]] = {}
    try:
        for src, dst, kind in get_graph().edges():
            adj.setdefault(src, {}).setdefault(dst, set()).add(kind)
            adj.setdefault(dst, {}).setdefault(src, set()).add(kind)
    except Exception:  # noqa: BLE001 —— 图坏了不该让 /listdoc 挂掉
        adj = {}

    titles = {r["doc_id"]: r.get("title", "") for r in rows}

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
                "degree": len(adj.get(r["doc_id"], {})),
                "neighbors": [
                    {
                        "doc_id": nid,
                        "title": titles.get(nid, ""),
                        "kinds": sorted(kinds),
                    }
                    for nid, kinds in sorted(adj.get(r["doc_id"], {}).items())
                ],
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
    #       【嵌入式模式】下存储目录被一个 client 占着，
    #       第二个 client 打开会报 "already accessed by another instance"。
    #       【server 模式】（配了 QDRANT_URL）下没有这个限制，
    #       但仍然走单例 —— 免得每次都重建 client 连接。
    #
    #    ⚠️【失败就【不要删注册表】】——
    #       嵌入式模式下同一时刻只能被一个进程打开，
    #       所以在【另一个 GUI/CLI 正开着】的时候删文档，向量这一步会失败。
    #       如果这时还把注册表删了，就留下一地【幽灵向量】：
    #       向量还在索引里、注册表里已经没这篇文档了 →
    #       检索会召回它（标题显示成一个 doc_id），建边也会把它当邻居连上。
    #       文档被删后重新上传会换 doc_id，
    #       旧 doc_id 的 5 个 chunk 永远留在索引里。
    try:
        removed["vectors"] = bool(get_store().delete_by_doc_id(doc_id))
    except Exception as exc:  # noqa: BLE001
        error = f"向量删除失败：{exc}"
        return {
            "ok": False,
            "doc_id": doc_id,
            "removed": removed,
            "error": (
                f"{error}\n"
                "注册表【没有删】—— 因为向量没删干净，删了就留下幽灵向量。\n"
                + (
                    "请检查 Qdrant server 是否还在运行（QDRANT_URL 已配）。"
                    if config.QDRANT_URL
                    else "请关掉其它正在运行的 DocMind 进程（GUI/CLI）再删一次。"
                )
                + "还是不行的话，备份后删掉向量库和 data/registry.sqlite，"
                "再重新导入文档（会丢掉已有的全部索引）。"
            ),
        }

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
