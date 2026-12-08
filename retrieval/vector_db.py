"""向量库 —— Qdrant（嵌入式本地）。

【两个向量通道】
  · dense  ：Qwen3-Embedding-0.6B（本地，1024 维）—— 语义
  · sparse ：**Qdrant BM42** —— 字面

  ⚠️ 为什么不用 `Qdrant/bm25`：它按【空白】分词，中文整句会被当成一个词
     （14 字的中文句 → 1 个 token，两段完全不同的中文 token 交集 = 0，
      BM25 直接失效）。
     BM42 用的是多语言 MiniLM 的分词器，中文能切出真正的词。

【为什么不用 langchain_qdrant】
本地嵌入式模式下 QdrantVectorStore **不会自动建 collection**，必须先显式
create_collection 再构造 store，否则报 Collection not found。这里直接用
qdrant_client，行为完全可控。
"""
from __future__ import annotations

import atexit
import hashlib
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
        device: str | None = None,
        use_sparse: bool = True,
    ):
        self.model_path = str(model_path or config.EMBEDDING_MODEL_PATH)
        self._use_sparse = use_sparse
        self._lock = threading.Lock()

        if device is None:
            import torch

            # ⚠️ 没显卡不能直接崩 —— 降到 CPU 照样能用（慢一些）。
            device = config.DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        from sentence_transformers import SentenceTransformer

        # ⚠️ device 是 SentenceTransformer 的【顶层参数】，不能塞进 model_kwargs
        #    （塞进去会被 splat 给 transformer 的构造器 → Qwen3Model 不认）
        #    dtype 才走 model_kwargs（transformers 5.x 认 dtype）。
        #    fp16 只在 CUDA 上开；CPU 上显式用 float32 ——
        #    模型 config 里写的是 bfloat16，CPU 上跑半精度反而更慢。
        self._dense = SentenceTransformer(
            self.model_path,
            device=device,
            model_kwargs={"dtype": "float16" if device == "cuda" else "float32"},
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
def _make_client(path: Path):
    """建 Qdrant 客户端：配了 QDRANT_URL 就连 server，否则用嵌入式本地目录。

    ⚠️ 为什么要分两种（而不是统一用 server）：
      · 嵌入式 = 零运维（不用先起进程），但【同一时刻只能被一个进程打开】
        —— 多个 MCP 客户端 / GUI+CLI 同时开，只有一个能检索
      · server  = 多进程可共享 + payload index 真正生效（pre-filter），
        但要自己起进程

    ⚠️ 两者的【API 完全一样】（嵌入式就是把 server 引擎嵌进进程），
       所以上层代码一行都不用改 —— 切模式只改这一个函数。
    """
    from qdrant_client import QdrantClient

    if config.QDRANT_URL:
        return QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY or None,
            timeout=config.QDRANT_TIMEOUT,
        )
    return QdrantClient(path=str(path))


class VectorStore:
    """子块向量库。"""

    def __init__(self, embedder: Embedder, path: str | Path | None = None):
        from qdrant_client.models import Distance, SparseVectorParams, VectorParams

        self.embedder = embedder
        self.path = Path(path or config.QDRANT_PATH)
        self.collection = config.QDRANT_COLLECTION

        # ⚠️ 只有嵌入式模式才需要建目录 —— server 模式的数据在 server 自己的
        #    storage 目录里，这边不该碰（也不该留下一个空目录骗人）
        if not config.QDRANT_URL:
            self.path.mkdir(parents=True, exist_ok=True)

        self._client = _make_client(self.path)
        self._ensure_collection(Distance, SparseVectorParams, VectorParams)

        # ⚠️ 嵌入式 Qdrant 在【解释器退出】时析构会炸：
        #    "ImportError: sys.meta_path is None, Python is likely shutting down"
        #    （qdrant-client 的 __del__ 在关停期还想 import）
        #    注册一个 atexit 先关掉 client，把那条噪音盖掉。
        atexit.register(self.close)

    def close(self) -> None:
        """关掉客户端（幂等）。"""
        client = getattr(self, "_client", None)
        if client is None:
            return
        try:
            client.close()
        except Exception:  # noqa: BLE001 —— 关不关得掉都无所谓
            pass

    def _ensure_collection(self, Distance, SparseVectorParams, VectorParams) -> None:
        """⚠️ 嵌入式模式下必须显式建 collection，否则 upsert 报 Collection not found。

        ⚠️ dense 是【未命名】向量（vectors_config 直接给 VectorParams），
           sparse 必须走【另一个参数】 sparse_vectors_config。
           写成 vectors_config={"": ..., "sparse": ...} 会被当成"命名 dense 向量"，
           然后报 "'SparseVectorParams' object has no attribute 'size'"。
        """
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection not in existing:
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self.embedder.dim, distance=Distance.COSINE
                ),
                sparse_vectors_config={"sparse": SparseVectorParams()},
            )
        self._ensure_payload_index()

    def _ensure_payload_index(self) -> None:
        """给 doc_id 建 payload 索引（倒排表）。

        ⚠️ 为什么需要：
           Qdrant 的 payload 默认【不建索引】→ 带 filter 的查询只能
           "先按向量搜、拿到候选再逐个检查 filter"（后置过滤），
           不够 limit 时得继续往回扫，扫描量不可控。

           有了 payload index，filter 就能【前置】下推：
           先查倒排表拿到"满足 doc_id IN (...) 的那批 point id"，
           再只在这批点里做向量搜索 —— 候选集一开始就是小的。

           ⚠️ 二轮 RAG（命中 QA → 在它引用的那几篇原始文档里搜）
              正好是"高频 + 强过滤"的场景，后置过滤最吃亏 → 值得建。

           ⚠️ payload index 只影响【速度】，不影响检索结果 ——
              它是加速器，不是规则。

        ⚠️ 只建 doc_id —— 其余字段（parent_size / index / is_table…）
           是给 LLM 看的，不是用来筛的，建了只浪费空间。

        ⚠️【嵌入式模式下它其实不生效】——
           Qdrant 自己会警告：
             "Payload indexes have no effect in the local Qdrant ...
              Please use server Qdrant if you need payload indexes."
           嵌入式模式下 filter 一律是后置过滤（搜完再筛）。
           这里照样建 —— 一是 server 模式下立刻生效，
           二是它是【正确性无关】的加速器，不建也不影响结果。

        📊 实测（2793 点 / 1024 维，本机）：
             嵌入式：无 filter 11.0ms / filter 1 篇 28.4ms  ← 后置过滤
             server：无 filter 13.7ms / filter 1 篇 14.3ms  ← pre-filter 生效
           → 多跳检索（图扩散 / 二轮 RAG）快 2~3 倍；简单检索慢约 24%（多一跳 HTTP）。
        """
        import warnings

        try:
            info = self._client.get_collection(self.collection)
            schema = info.payload_schema or {}
            if "doc_id" not in schema:
                with warnings.catch_warnings():
                    # 本地模式那句警告每次启动都刷屏，压掉它（不影响功能）
                    warnings.filterwarnings("ignore", message=".*Payload indexes.*")
                    self._client.create_payload_index(
                        collection_name=self.collection,
                        field_name="doc_id",
                        field_schema="keyword",
                    )
        except Exception as exc:  # noqa: BLE001
            # 建索引失败不影响正确性（只是慢一点），别让整个启动挂掉
            print(f"⚠️ 建 doc_id payload 索引失败（不影响功能）：{exc}")

    def upsert_children(self, children: list) -> int:
        """把子块写进向量库。返回写入条数。

        ┌─────────────────────────────────────────────────────────────┐
        │ Qdrant 的一个 point = 三样东西：                            │
        │   id      —— 唯一标识（Qdrant 只会按 id 覆盖/删除）          │
        │   vector  —— 一个或多个向量（这里是 dense + sparse 两路）    │
        │   payload —— 【除向量以外的一切】，任意 JSON                │
        └─────────────────────────────────────────────────────────────┘

        payload 必须**自包含**：检索时只查向量库，不会去读 parent_store，
        所以检索结果要能直接展示/给 LLM/做引用校验，所需的字段都得在这里。
        """
        from qdrant_client.models import PointStruct, SparseVector

        if not children:
            return 0

        texts = [c.text for c in children]
        dense = self.embedder.embed_documents(texts)
        sparse = self.embedder.embed_sparse(texts)

        points = []
        for i, child in enumerate(children):
            # ── payload：这个子块的"身份证 + 溯源信息" ──
            payload = {
                # 【子块的唯一 id】格式 = f"{doc_id}_p{父块序号}_c{子块序号}"
                #   例：d_265c2344_p0_c2
                #   用途：① 幂等 upsert（同一 child_id 覆盖而不是重复插入）
                #        ② 引用校验时逐条核对
                "child_id": child.child_id,

                # 【父块的 id】格式 = f"{doc_id}_p{父块序号}"
                #   ★ 这是 small-to-big 的【连接点】：
                #     检索命中的是子块（小、精准），但喂给 LLM 的是父块（大、完整）。
                #     命中子块 → 用 parent_id 去 parent_store/{doc_id}/{parent_id}.json
                #     取父块全文 → LLM 看到的是完整的段落，而不是 500 字的碎片。
                "parent_id": child.parent_id,

                # 【文档 id】= "d_" + uuid4 前 8 位
                #   ★ 这是【图搜索路径】的节点 id：
                #     图上的节点是"文档"（不是父块），四种建边机制全在文档之间连边。
                #     RAG 路径用 parent_id，图搜索路径用 doc_id —— 两条路径唯一的交点。
                "doc_id": child.doc_id,

                # 【源文件名】例："CLIP.pdf" / "革命的动力学.txt"
                #   用途：引用溯源要显示"这句话出自哪个文件"
                "source": child.source,

                # 【子块正文】—— 就是被向量化的那段文本
                #   为什么要再存一份：检索命中后可以【直接】取用（给 LLM / 展示给用户），
                #   不用再回查 parent_store；引用校验时也能核对"引用的原文是不是这段"。
                "text": child.text,

                # 【子块在父块内的序号】从 0 开始
                #   用途：把父块里的子块按原顺序还原（引用多处时排序用）
                "index": child.index,

                # 【章节路径列表】例：["3.2 实验设置"] 或 ["p.3"] 或 ["革命的动力学"]
                #   · md   → 标题祖先链（"A > B"）
                #   · pdf  → 页号（"p.3"）
                #   · txt  → 文件名（整篇是一个 section）
                #   ★ 引用溯源的核心：用户看到的是"《某书》 > 3.2 实验设置"，
                #     而不是"chunk #17"。是【列表】不是字符串，因为一个父块可能
                #     合并了多个小节。
                "section_paths": child.section_paths,

                # 【这个子块是否整体是一张表格】
                #   表格是被特殊保护过的（不拦腰截断），所以它的语义和普通文本块不同：
                #   - 表格的"列"才是最小单位，不能按字符切
                #   - 引用表格时要整张给，不能只给半张
                "is_table": child.is_table,

                # 【父块共有几个子块】
                #   ★ 这是给 LLM 的判断依据：检索命中子块时，LLM 看到
                #     「父块共 5 段，这是第 3 段」就能推断自己拿到的是**片段**，
                #     从而决定要不要拉父块全文。没有它，LLM 只能盲判。
                "parent_size": child.parent_size,
            }

            vector: dict = {"": dense[i]}  # "" = 未命名的 dense 向量
            if sparse:
                indices, values = sparse[i]
                if indices:
                    vector["sparse"] = SparseVector(indices=indices, values=values)

            # ⚠️ point id 必须【跨进程确定】：Qdrant 按 id 覆盖，id 不稳定就会
            #    重复插入而不是覆盖。
            #    ❌ abs(hash(child_id)) —— Python 字符串哈希每个进程带随机盐
            #       （同一字符串三个进程三个值）→ 重跑一次就多一份全量副本
            #    ✅ sha1 取前 15 位十六进制 = 60 位，落在 Qdrant 的 uint64 范围内
            point_id = int(hashlib.sha1(child.child_id.encode("utf-8")).hexdigest()[:15], 16)
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        self._client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def count(self) -> int:
        try:
            return self._client.count(collection_name=self.collection).count
        except Exception:  # noqa: BLE001
            return 0

    # ── 按 doc_id 取子块（图搜索用）──────────────────────
    def search_by_doc_ids(
        self,
        query: str,
        doc_ids: list[str],
        limit: int = 20,
    ) -> list[dict]:
        """在【指定的文档】内部检索子块。

        图搜索的用途：PPR 扩散到一篇新文档后，要从那篇文档里取内容。
        这时不能再全库召回（会把原文档又召回来），必须限定 doc_id。

        ⚠️ 只走 dense 路 —— 限定在少数文档里时，字面匹配（BM42）的信号
           太弱，而 dense 的语义信号正是我们要的。
        """
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        if not doc_ids:
            return []

        query_filter = Filter(
            must=[
                FieldCondition(
                    key="doc_id",
                    match=MatchAny(any=list(doc_ids)),
                )
            ]
        )

        points = self._client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_query(query),
            using="",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ).points

        return [
            {"id": p.id, "score": p.score, "payload": p.payload}
            for p in points
        ]

    def delete_by_doc_id(self, doc_id: str) -> int:
        """删掉一篇文档的全部子块（删除文档时调用）。返回删掉的条数。"""
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        try:
            self._client.delete(
                collection_name=self.collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="doc_id",
                                match=MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
            )
            return 1
        except Exception:  # noqa: BLE001 —— 删不干净不该让整个删除流程崩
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
        sparse: bool = True,
    ) -> list[dict]:
        """混合检索：dense + sparse 两路各自检索，用 RRF 融合。

        alpha 是 dense 的权重（0 = 纯 BM25，1 = 纯向量）。

        sparse=False 时【完全跳过稀疏路】—— 用来做"纯 dense"的对照实验。
        ⚠️ 不能靠 alpha=1.0 来实现纯 dense：sparse 路的权重虽然变成 0，
           但它的 hits 仍然会进 fused dict，在 limit 边界上挤掉 dense 的结果。

        为什么不直接用 qdrant 的 prefetch 混合：那个 API 的版本差异大，
        自己融合更可控，也能把两路的原始排名记下来（评测要看）。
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
        if sparse:
            sparse_vec = self.embedder.embed_sparse([query])
            if sparse_vec and sparse_vec[0][0]:
                sparse_hits = self._client.query_points(
                    collection_name=self.collection,
                    query=SparseVector(
                        indices=sparse_vec[0][0], values=sparse_vec[0][1]
                    ),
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
