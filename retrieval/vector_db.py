"""向量库 —— Qdrant（嵌入式本地）。

【两个向量通道】
  · dense  ：Qwen3-Embedding-0.6B（本地，1024 维）—— 语义
  · sparse ：**Qdrant BM42** —— 字面

  ⚠️ 为什么不用 `Qdrant/bm25`：它按【空白】分词，中文整句会被当成一个词
     （实测 14 字的中文句 → 1 个 token，两段完全不同的中文 token 交集 = 0，
      BM25 直接失效）。
     BM42 用的是多语言 MiniLM 的分词器，中文能切出真正的词。

【为什么不用 langchain_qdrant】
本地嵌入式模式下 QdrantVectorStore **不会自动建 collection**，必须先显式
create_collection 再构造 store，否则报 Collection not found。这里直接用
qdrant_client，行为完全可控。
"""
from __future__ import annotations

import threading
from pathlib import Path

import config

SPARSE_MODEL = "Qdrant/bm42-all-minilm-l6-v2-attentions"
"""稀疏模型。Qdrant 官方出品，多语言分词器（中文可用）。"""

FASTEMBED_CACHE = Path(
    __file__).resolve().parents[1] / "models" / "fastembed_cache"
"""fastembed 的模型缓存目录。放项目里，避免清系统临时目录就重下 88MB。"""


# ── 嵌入模型 ──────────────────────────────────────────────
class Embedder:
    """dense + sparse 双通道嵌入器（都是本地模型）。"""

    QUERY_INSTRUCTION = (
        "Instruct: Given a user query to retrieve relevant passages from a "
        "knowledge base, retrieve passages that answer the query\nQuery: "
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cuda",
        use_sparse: bool = True,
    ):
        self.model_path = str(model_path or config.EMBEDDING_MODEL_PATH)
        self._use_sparse = use_sparse
        self._lock = threading.Lock()

        from sentence_transformers import SentenceTransformer

        # ⚠️ device 是 SentenceTransformer 的【顶层参数】，不能塞进 model_kwargs
        #    （塞进去会被 splat 给 transformer 的构造器 → Qwen3Model 不认）
        #    dtype 才走 model_kwargs（transformers 5.x 认 dtype）
        self._dense = SentenceTransformer(
            self.model_path,
            device=device,
            model_kwargs={"dtype": "float16"},
        )
        self._dim = self._dense.get_embedding_dimension()  # 老名字有 FutureWarning

        self._sparse = None
        if use_sparse:
            from fastembed import SparseTextEmbedding

            FASTEMBED_CACHE.mkdir(parents=True, exist_ok=True)
            self._sparse = SparseTextEmbedding(
                model_name=SPARSE_MODEL, cache_dir=str(FASTEMBED_CACHE)
            )

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """文档侧：不加 instruction。"""
        vectors = self._dense.encode(
            texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        """查询侧：加 instruction（Qwen3-Embedding 的推荐用法）。"""
        vector = self._dense.encode(
            self.QUERY_INSTRUCTION + text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        """稀疏向量（BM42）。"""
        if self._sparse is None:
            return []
        return [
            (s.indices.tolist(), s.values.tolist()) for s in self._sparse.embed(texts)
        ]


# ── Qdrant ────────────────────────────────────────────────
class VectorStore:
    """子块向量库。"""

    def __init__(self, embedder: Embedder, path: str | Path | None = None):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, SparseVectorParams, VectorParams

        self.embedder = embedder
        self.path = Path(path or config.QDRANT_PATH)
        self.path.mkdir(parents=True, exist_ok=True)
        self.collection = config.QDRANT_COLLECTION

        self._client = QdrantClient(path=str(self.path))
        self._ensure_collection(Distance, SparseVectorParams, VectorParams)

    def _ensure_collection(self, Distance, SparseVectorParams, VectorParams) -> None:
        """⚠️ 嵌入式模式下必须显式建 collection，否则 upsert 报 Collection not found。

        ⚠️ dense 是【未命名】向量（vectors_config 直接给 VectorParams），
           sparse 必须走【另一个参数】 sparse_vectors_config。
           写成 vectors_config={"": ..., "sparse": ...} 会被当成"命名 dense 向量"，
           然后报 "'SparseVectorParams' object has no attribute 'size'"。
        """
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection in existing:
            return

        self._client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )

    def upsert_children(self, children: list) -> int:
        """写入子块。返回写入条数。"""
        from qdrant_client.models import PointStruct, SparseVector

        if not children:
            return 0

        texts = [c.text for c in children]
        dense = self.embedder.embed_documents(texts)
        sparse = self.embedder.embed_sparse(texts)

        points = []
        for i, child in enumerate(children):
            payload = {
                "child_id": child.child_id,
                "parent_id": child.parent_id,
                "doc_id": child.doc_id,
                "source": child.source,
                "text": child.text,
                "index": child.index,
                "section_paths": child.section_paths,
                "is_table": child.is_table,
            }
            vector: dict = {"": dense[i]}
            if sparse:
                indices, values = sparse[i]
                if indices:
                    vector["sparse"] = SparseVector(indices=indices, values=values)
            points.append(PointStruct(id=abs(hash(child.child_id)), vector=vector, payload=payload))

        self._client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def count(self) -> int:
        try:
            return self._client.count(collection_name=self.collection).count
        except Exception:  # noqa: BLE001
            return 0

    def close(self) -> None:
        """显式关闭（嵌入式 Qdrant 会锁文件，不关的话解释器退出时会报 portalocker 错）。"""
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass

    def search(
        self,
        query: str,
        limit: int = 20,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ) -> list[dict]:
        """混合检索：dense + sparse 两路各自检索，用 RRF 融合。

        alpha 是 dense 的权重（0 = 纯 BM25，1 = 纯向量）。

        为什么不直接用 qdrant 的 prefetch 混合：那个 API 的版本差异大，
        自己融合更可控，也能把两路的原始排名记下来（Day 6 评测要看）。
        """
        from qdrant_client.models import SparseVector

        # ── dense 路 ──
        dense_hits = self._client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_query(query),
            using="",
            limit=limit,
            with_payload=True,
        ).points

        # ── sparse 路 ──
        sparse_hits = []
        sparse = self.embedder.embed_sparse([query])
        if sparse and sparse[0][0]:
            sparse_hits = self._client.query_points(
                collection_name=self.collection,
                query=SparseVector(indices=sparse[0][0], values=sparse[0][1]),
                using="sparse",
                limit=limit,
                with_payload=True,
            ).points

        # ── RRF 融合 ──
        fused: dict[int, dict] = {}

        def _add(hits, weight: float, tag: str) -> None:
            for rank, hit in enumerate(hits, start=1):
                key = hit.id
                entry = fused.setdefault(
                    key,
                    {"id": key, "score": 0.0, "payload": hit.payload, "dense_rank": None, "sparse_rank": None},
                )
                entry["score"] += weight / (rrf_k + rank)
                entry[f"{tag}_rank"] = rank

        _add(dense_hits, alpha, "dense")
        _add(sparse_hits, 1.0 - alpha, "sparse")

        results = sorted(fused.values(), key=lambda r: -r["score"])
        return results[:limit]
