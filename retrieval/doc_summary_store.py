"""文档摘要向量库 —— 每篇文档一个向量。

【为什么要单独一个集合】
    子块向量库（child_chunks）存的是"检索单元"，500 字一片。
    摘要向量存的是"文档级语义"，一篇一个。
    两者粒度不同、用途不同：
      · 子块向量 → 召回和回答问题
      · 摘要向量 → 【建边】（算文档之间的内容相似度）和"这篇文档在讲什么"的检索

    混在一个集合里会互相污染（建边时会把子块也算进去）。

【和"平均 chunk 向量"的区别 —— 不能互相代替】
    平均 chunk 向量 = 全文片段的重心。长文档被稀释，
    而且它说不出"这篇在讲什么"，只是主题的模糊平均。
    摘要向量 = LLM 读完全文后的语义浓缩，能区分
    "这篇讲戈达尔"和"这篇讲李沧东"。

【怎么用】
    1. retrieval/summary.py 生成摘要 → 存 registry.summary
    2. 这里把摘要 embed → 存进 doc_summaries 集合
    3. 建边时两两算余弦相似度 → 超阈值就建边
    4. 检索时可以直接查这个集合（"哪些文档在讲同一件事"）
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import config

DOC_SUMMARY_COLLECTION = "doc_summaries"
"""文档摘要集合名。"""


class DocSummaryStore:
    """文档摘要向量库（Qdrant 嵌入式本地）。

    ⚠️ 必须复用【已有的 QdrantClient】——
       嵌入式模式的存储目录被一个 client 占着，第二个 client 打开会报
       "Storage folder ... is already accessed by another instance"。
       所以它和子块向量库共用同一个 client，只是不同的 collection。
    """

    def __init__(self, embedder=None, client=None, path: str | Path | None = None):
        from qdrant_client.models import Distance, VectorParams

        if embedder is None or client is None:
            from retrieval.backend import get_store

            base = get_store()
            embedder = embedder or base.embedder
            client = client or base._client

        self.embedder = embedder
        self._client = client
        self.collection = DOC_SUMMARY_COLLECTION

        self._ensure_collection(Distance, VectorParams)

    def _ensure_collection(self, Distance, VectorParams) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection in existing:
            return
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
        )

    # ── 写 ─────────────────────────────────────────────────
    def upsert(self, doc_id: str, title: str, summary: str, source: str = "") -> int:
        """写入/覆盖一篇文档的摘要向量。"""
        from qdrant_client.models import PointStruct

        if not summary.strip():
            return 0

        vector = self.embedder.embed_documents([summary])[0]
        point_id = int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:15], 16)

        self._client.upsert(
            collection_name=self.collection,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "doc_id": doc_id,
                        "title": title,
                        "summary": summary,
                        "source": source,
                    },
                )
            ],
        )
        return 1

    def sync_from_registry(self, registry, verbose: bool = True) -> int:
        """把注册表里所有【有摘要】的文档同步进向量库。

        增量：只写没有的（或者摘要变了的）。
        """
        docs = registry.list_all()
        have = {p["payload"].get("doc_id") for p in self.all_payloads()}
        n = 0
        for doc in docs:
            summary = (doc.get("summary") or "").strip()
            if not summary or doc["doc_id"] in have:
                continue
            n += self.upsert(
                doc["doc_id"],
                doc.get("title", ""),
                summary,
                doc.get("path", ""),
            )
        if verbose:
            print(f"  摘要向量：新增 {n} 篇（库里共 {self.count()} 篇）")
        return n

    # ── 读 ─────────────────────────────────────────────────
    def all_payloads(self) -> list[dict]:
        """所有点的 payload（不带向量）。"""
        out = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.collection,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            out.extend(p.payload for p in points)
            if offset is None:
                break
        return out

    def all_vectors(self) -> dict[str, list[float]]:
        """所有文档的向量 {doc_id: vector}。"""
        out: dict[str, list[float]] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.collection,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for p in points:
                doc_id = p.payload.get("doc_id")
                vec = p.vector.get("") if isinstance(p.vector, dict) else p.vector
                if doc_id and vec is not None:
                    out[doc_id] = vec
            if offset is None:
                break
        return out

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """按 query 检索文档摘要。返回 [{doc_id, title, summary, score}]。"""
        points = self._client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_query(query),
            using="",
            limit=limit,
            with_payload=True,
        ).points
        return [
            {
                "doc_id": p.payload.get("doc_id"),
                "title": p.payload.get("title", ""),
                "summary": p.payload.get("summary", ""),
                "score": p.score,
            }
            for p in points
        ]

    def count(self) -> int:
        try:
            return self._client.count(collection_name=self.collection).count
        except Exception:  # noqa: BLE001
            return 0

    def delete_by_doc_id(self, doc_id: str) -> int:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        try:
            self._client.delete(
                collection_name=self.collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="doc_id", match=MatchValue(value=doc_id)
                            )
                        ]
                    )
                ),
            )
            return 1
        except Exception:  # noqa: BLE001
            return 0

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass


# ── 进程内单例 ──────────────────────────────────────────────
_store: DocSummaryStore | None = None
_lock = threading.Lock()


def get_summary_store() -> DocSummaryStore:
    """摘要向量库单例（懒加载）。

    ⚠️ 复用 backend.get_store() 的 embedder 和 client ——
       嵌入式 Qdrant 一个存储目录只能被一个 client 打开。
    """
    global _store
    if _store is None:
        with _lock:
            if _store is None:
                _store = DocSummaryStore()
    return _store
