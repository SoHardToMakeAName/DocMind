"""语义建边 —— 用 tag 当检索种子，决定哪些文档之间有边。

【核心思路】
    主人原本的设计是"同 tag 就建边"。实测发现这样会【成团】：
    16 篇书评都打「书评」→ 团里 120 条边 → PPR 分数全部相等，
    top-k 切分变成任意的，而且"都是书评"这个信息只有 1 bit。

    现在改成：
        tag → 当作 query 进向量库检索 → rerank 打分
            → Otsu 找阈值（哪些 chunk 真的相关）
            → 每个 doc 取【阈值之上】的 chunk 求平均 → doc 分
            → 组内 doc ↔ 高分组外 doc 建边

    关键变化：
        【边由语义决定，不由标签决定】
        tag 只是"从哪儿开始找"的方向，最终连不连得上由内容说了算。

    好处（实测）：
        · 不会成团 —— 只有真正相关的 doc 才进候选
        · 能发现作者没标注的关联
          （例：tag=政治哲学 召回了「资本主义的文化渊源」（韦伯），
            它自己打的是 资本主义/经济史，没有 政治哲学）
        · 组内 doc 的分数不再退化（每个 doc 的分是多个 chunk 的均值，
          不是被单个走运 chunk 抬起来的 max）

【实测数据（主人家真实语料，32 篇 / 14 个 tag 组）】
    方法              保留chunk  保留doc  组内(留)  组外(留)
    otsu                    7.6       3.4     1.8      1.6   ← 组内/组外比最高
    gmm                    27.1       8.7     2.4      6.3
    elbow                  11.5       5.2     2.2      3.0
    first_gap              25.6       6.6     2.1      4.5
    relative                6.0       2.5     1.5      1.0
    fixed                   4.2       1.2     0.9      0.3

    选 Otsu（大津法）：唯一做到"该留的留下、不该留的不留"的方法。
    GMM 输在 rerank 分数是"一根尖峰 + 一条长尾"，EM 把长尾当成了第二个峰，
    阈值被拉到尾部，几乎全留。
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import config
from retrieval.threshold import Cut, otsu

RECALL_K = 50
"""每个 tag 召回多少 chunk（rerank 之前）。"""

MIN_TAG_SCORE = 0.3
"""tag 最高分低于这个值 → 跳过这个 tag。

⚠️ 这是一道【门槛】，不是排序规则：
   有些 tag 太抽象（例："权力" 最高分只有 0.064），
   rerank 根本匹配不上 —— 这种 tag 建出来的边全是噪声。
   具体概念的 tag（多模态 0.943 / 极权主义 0.961）才建得出好边。
"""

MIN_TAG_MEMBERS = 2
"""至少几篇文档打了这个 tag 才建边（一个文档的 tag 建不出边）。"""

DOC_SCORE_THRESHOLD = 0.1
"""doc 分低于这个值 → 不建边。

doc 分 = 该 doc 在【阈值之上】的 chunk 的平均分。
所以它天然低于 chunk 分 —— 一个 doc 只有一个 0.2 的 chunk 过线，
doc 分就是 0.2；一个 doc 有 5 个 0.05 的 chunk 过线，doc 分是 0.05。
"""

_HEADING_ONLY = re.compile(r"^#{1,6}\s*\S.*$")
"""整块只有一行 markdown 标题（如 "## 5 Experiments"）。"""


def is_noise_chunk(text: str) -> bool:
    """这个 chunk 是不是建边时的噪声（现在退化成一道【安全网】）。

    ⚠️ 【根因已经修好了】——
       纯标题块（"## 5 Experiments"）的根因是【切分 bug】：
       RecursiveCharacterTextSplitter 会在标题后断开（markdown 标题后有空行）。
       现在在切分层就合并掉了（见 retrieval/chunker.py 的 merge_heading_only），
       实测 2813 个 chunk 里【纯标题块 = 0】。

    ⚠️ 为什么还留着这道过滤：
       建边是整个系统里唯一"按分数取阈值"的地方，
       一旦索引里又冒出短块，rerank 给它们的分数会虚高
       （实测 "## 5 Experiments" 对 tag=测试 得 0.3498，比真正的测试文档还高），
       阈值会被它们拉偏。
       —— 这道过滤现在是【零成本、不该触发、但一旦触发就救命】的兜底。

    ⚠️ 只影响建边，不影响 RAG：检索侧保留原样（引用溯源还要用章节路径）。
    """
    stripped = text.strip()
    if not stripped:
        return True
    return bool(_HEADING_ONLY.match(stripped))


class TagEdgeBuilder:
    """用 tag 作为检索种子建边。"""

    def __init__(
        self,
        registry,
        graph,
        store=None,
        reranker=None,
        recall_k: int = RECALL_K,
        min_tag_score: float = MIN_TAG_SCORE,
        min_tag_members: int = MIN_TAG_MEMBERS,
        doc_score_threshold: float = DOC_SCORE_THRESHOLD,
    ):
        self.registry = registry
        self.graph = graph
        self._store = store
        self._reranker = reranker
        self.recall_k = recall_k
        self.min_tag_score = min_tag_score
        self.min_tag_members = min_tag_members
        self.doc_score_threshold = doc_score_threshold

    # ── 懒加载（省得没用图的时候也加载模型）──────────────
    @property
    def store(self):
        if self._store is None:
            from retrieval.backend import get_store

            self._store = get_store()
        return self._store

    @property
    def reranker(self):
        if self._reranker is None:
            from retrieval.rerank import get_reranker

            self._reranker = get_reranker()
        return self._reranker

    # ── 主流程 ────────────────────────────────────────────
    def build(self, verbose: bool = True) -> dict:
        """重建【tag 语义边】。返回统计。

        ⚠️ 只清 kind='sem' 的边 —— 显式链接边和 qa 边不动。
        """
        docs = self.registry.list_all()
        titles = {d["doc_id"]: d["title"] for d in docs}
        tags_of = {
            d["doc_id"]: json.loads(d.get("tags_json") or "[]") for d in docs
        }

        # tag → 打了这个 tag 的 doc
        tag_map: dict[str, list[str]] = defaultdict(list)
        for d in docs:
            for t in tags_of[d["doc_id"]]:
                tag_map[t].append(d["doc_id"])

        self.graph.clear_kind(KIND_SEM)

        stats = {
            "tags_total": len(tag_map),
            "tags_skipped_score": 0,
            "tags_skipped_members": 0,
            "tags_used": 0,
            "edges": 0,
            "edges_outside": 0,
            "cross_group_edges": 0,
        }
        details = []

        for tag, member_ids in sorted(tag_map.items(), key=lambda kv: -len(kv[1])):
            if len(member_ids) < self.min_tag_members:
                stats["tags_skipped_members"] += 1
                continue

            result = self._build_for_tag(tag, member_ids, titles)
            if result is None:
                stats["tags_skipped_score"] += 1
                continue

            stats["tags_used"] += 1
            stats["edges"] += result["n_edges"]
            stats["edges_outside"] += result["n_outside"]
            stats["cross_group_edges"] += result["n_cross"]
            details.append(result)

            if verbose:
                print(
                    f"  tag={tag:<14} 组内{len(member_ids):>2}篇 "
                    f"保留chunk{result['n_chunks']:>3} doc{result['n_docs']:>2} "
                    f"(组外{result['n_outside']:>2}) 边{result['n_edges']:>3}"
                )
                for t in result["top_outside"][:3]:
                    print(f"      ★组外 {t['title'][:24]:<26} doc分 {t['score']:.3f}")

        if verbose:
            print(
                f"  tag语义边：{stats['edges']} 条"
                f"（其中组外 {stats['edges_outside']} 条，跨组 {stats['cross_group_edges']} 条）"
            )
        return {"stats": stats, "details": details}

    # ── 单个 tag ──────────────────────────────────────────
    # ── ⭐ 增量建边：只给一篇新文档连边 ──────────────────
    def build_for_doc(
        self, doc_id: str, tags: list[str], titles: dict | None = None
    ) -> dict:
        """只给【一篇文档】建边 —— 新上传文档时用。

        做法：拿这篇文档的每一个 tag 当检索种子，算出候选集，
              然后这篇文档 ↔ 候选集里的每一篇连边。

        ⚠️ 为什么可以这么做（这是"加一篇文档不用重建全图"的前提）：
           sem 边的语义是"这两篇在某个 tag 的语义空间里挨着"，
           而这个判断只依赖【那一个 tag 的检索结果】，
           不依赖"全库所有 tag 的检索结果"。
           所以新来一篇，跑它自己那几个 tag 就够了。

        ⚠️ 代价：新文档连上了它检索到的文档，
           但老文档之间的边不会因为新文档的加入而重算
           （那是全量重建的活，由主人手动触发或 10% 阈值触发）。
        """
        titles = titles or {}
        n_edges = 0
        n_tags = 0
        neighbors: list[dict] = []

        for tag in tags:
            cand = self._candidates(tag)
            if not cand:
                continue
            n_tags += 1
            scores = cand["doc_scores"]
            for other, score in sorted(scores.items(), key=lambda kv: -kv[1]):
                if other == doc_id:
                    continue
                if self.graph.add_edge(doc_id, other, KIND_SEM):
                    n_edges += 1
                    neighbors.append(
                        {
                            "tag": tag,
                            "doc_id": other,
                            "title": titles.get(other, other),
                            "score": score,
                        }
                    )

        return {
            "doc_id": doc_id,
            "tags": list(tags),
            "tags_used": n_tags,
            "edges": n_edges,
            "neighbors": neighbors,
        }

    # ── 单个 tag ──────────────────────────────────────────
    def _candidates(self, tag: str) -> dict | None:
        """算出一个 tag 的【候选文档集合】：{doc_id: doc 分}。

        ⚠️ 这一步是【只算不连边】—— 全量重建和增量建边共用它。
           返回 None = 这个 tag 建不出边（太抽象 / 检索不到）。
        """
        # ── 1. 检索（只用 dense，避开 BM42 的字面噪声）──
        #    ⚠️ BM42 会把参考文献里的词、示例里的词当命中
        #       （实测 CLIP 被 tag=影评 召回，命中的是 "ZERO-SHOT CLIP"）
        hits = self.store.search(
            tag, limit=self.recall_k, alpha=1.0, sparse=False
        )
        if not hits:
            return None

        # ── 2. rerank 打分（0~1 的真相关性，能按阈值用）──
        texts = [h["payload"].get("text", "") for h in hits]
        scores = self.reranker.score(tag, texts)

        order = sorted(range(len(hits)), key=lambda i: -scores[i])
        sorted_scores = [scores[i] for i in order]
        sorted_doc_ids = [hits[i]["payload"].get("doc_id") for i in order]
        sorted_texts = [texts[i] for i in order]

        # ── 3. 门槛：最高分太低 → 这个 tag 建不出好边 ──
        if sorted_scores[0] < self.min_tag_score:
            return None

        # ── 4. 滤掉噪声块（纯标题的孤儿块）──
        #    ⚠️ 在【打分之后】过滤 —— 先算分，才能用 Otsu 找阈值。
        #       但它们【不参与】doc 分的计算。
        #       （实测：llava 在 4 个 tag 里误召回，全是 "## 5 Experiments" 这类）
        clean = [
            (s, d, t)
            for s, d, t in zip(sorted_scores, sorted_doc_ids, sorted_texts)
            if not is_noise_chunk(t)
        ]
        if not clean:
            return None
        sorted_scores = [c[0] for c in clean]
        sorted_doc_ids = [c[1] for c in clean]

        # ── 5. Otsu 阈值（哪些 chunk 算相关）──
        cut = otsu(sorted_scores)

        # ── 6. doc 分 = 该 doc 在阈值之上的 chunk 的平均分 ──
        per_doc: dict[str, list[float]] = defaultdict(list)
        for i in range(min(cut.index, len(sorted_scores))):
            did = sorted_doc_ids[i]
            if did:
                per_doc[did].append(sorted_scores[i])

        doc_scores = {
            d: sum(v) / len(v) for d, v in per_doc.items() if v
        }
        # 过线但 doc 分太低的丢掉
        doc_scores = {
            d: s for d, s in doc_scores.items() if s >= self.doc_score_threshold
        }

        if not doc_scores:
            return None

        return {
            "doc_scores": doc_scores,
            "n_chunks": cut.index,
            "threshold": cut.threshold,
        }

    def _build_for_tag(self, tag: str, member_ids: list[str], titles: dict):
        """处理一个 tag：检索 → rerank → Otsu → doc 分 → 建边。"""
        cand = self._candidates(tag)
        if not cand:
            return None

        doc_scores = cand["doc_scores"]
        members = set(member_ids)
        inside = {d for d in doc_scores if d in members}
        outside = {d for d in doc_scores if d not in members}

        # ── 7. 建边 ──
        #    组内 doc 之间连边（它们本来就同 tag）
        #    组内 doc ↔ 组外 doc 连边（这是语义发现的"意外关联"）
        n_edges = 0
        n_outside = 0
        n_cross = 0
        inside_list = sorted(inside)
        outside_list = sorted(outside, key=lambda d: -doc_scores[d])

        for i in range(len(inside_list)):
            for j in range(i + 1, len(inside_list)):
                if self.graph.add_edge(inside_list[i], inside_list[j], KIND_SEM):
                    n_edges += 1
            for d in outside_list:
                if self.graph.add_edge(inside_list[i], d, KIND_SEM):
                    n_edges += 1
                    n_outside += 1
                    n_cross += 1

        return {
            "tag": tag,
            "n_members": len(member_ids),
            "n_chunks": cand["n_chunks"],
            "threshold": cand["threshold"],
            "n_docs": len(doc_scores),
            "n_outside": len(outside),
            "n_edges": n_edges,
            "n_cross": n_cross,
            "top_outside": [
                {"doc_id": d, "title": titles.get(d, d), "score": doc_scores[d]}
                for d in outside_list[:5]
            ],
        }


# 边的类型（和 doc_graph.py 里的 KIND_* 对应，这里独立定义避免循环导入）
KIND_SEM = "sem"
"""tag 语义边 —— 由检索+rerank 决定，不是标签直接连的。"""
