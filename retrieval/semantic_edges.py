"""语义建边 —— 用 tag 当检索种子，决定哪些文档之间有边。

【核心思路】
    tag 不是"分组标签"，而是【检索方向】：
        tag → 当作 query 进向量库检索 → rerank 打分
            → Otsu 找阈值（哪些 chunk 真的相关）
            → 每个 doc 取【阈值之上】的 chunk 求平均 → doc 分
            → 组内 doc ↔ 高分组外 doc 建边

    【边由语义决定，不由标签决定】
    tag 只说"从哪儿开始找"，最终连不连得上由内容说了算。
    这样就不会成团（16 篇都打「书评」时，成团会让 120 条边的
    PPR 分数全部相等，top-k 切分变成任意的，而"都是书评"只有 1 bit 信息）。

    收益：
        · 不会成团 —— 只有真正相关的 doc 才进候选
        · 能发现作者没标注的关联
          （例：tag=政治哲学 召回了「资本主义的文化渊源」（韦伯），
            它自己打的是 资本主义/经济史，没有 政治哲学）
        · 组内 doc 的分数不再退化（每个 doc 的分是多个 chunk 的均值，
          不是被单个走运 chunk 抬起来的 max）

【阈值方法对比（实测：本地语料 32 篇 / 14 个 tag 组）】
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

TAG_QUERY_TEMPLATE = "关于{tag}的论述"
"""tag → rerank 用的 query 句式。

⚠️ 为什么不能直接把裸 tag 当 query：
   bge-reranker-v2-m3 判的是"这段文字【回答了】这个 query 吗"，
   裸主题词是它的【分布外输入】—— 同一段谈"权力"的原文：
       query="权力"                        → 0.064
       query="权力体系"                     → 0.742
       query="权力越过了江湖庙堂的界限伸进了黑山岛" → 0.937
   也就是说：分数高低取决于【query 的句式】，不是"内容像不像"。
   而 tag 恰恰是裸主题词 —— 于是"明明该连的文档"被判成不相关。

   换成自然语句之后，两边第一次分开了：
       真实 tag「权力」  0.064 → 0.127
       真实 tag「科技」  0.094 → 0.224
       无意义 tag「饺子做法」 0.320 → 0.022  ← 裸 tag 时它反而拿高分！

   ⚠️ 不是所有句子都行（实测 12 种句式）：
       「这个文段是关于X这一主题的吗？」→ 平均 top1 只有 0.156，
       科技/AI/人文主义/影评 全部塌到地板下 —— 是/否问句把模型判成了
       "这段话提到过 X 吗"。
       「关于X的论述」→ 平均 top1 0.445，是最优解。
"""

MIN_TAG_SCORE = 0.05
"""tag 最高分低于这个值 → 这个 tag 建不出边。

⚠️ 这是一道【地板】，不是【刻度】—— 两者的区别很重要：
   · 地板（绝对值）：挡"这个 tag 在整个语料里压根不存在"，
     所以它必须【低】，只要能挡住整片长尾就行。
   · 刻度（相对值）：决定"哪些 doc 算邻居"，
     绝对值在这里是有害的（见 DOC_SCORE_RATIO）。

   实测：真实 tag 最低 0.058（科技），
   无意义 tag 最高 0.022（饺子做法）→ 0.05 这条线正好把两者分开。
"""

MIN_TAG_MEMBERS = 1
"""tag 至少几篇文档打了它，才用这个 tag 建语义边。

⚠️ 门槛取 1（而不是 2），因为 tag 的语义是【检索方向】不是【分组】：
   单例 tag 没有同类可连，恰恰【只能往外找】——
   那正是"发现作者没标注的关联"最有价值的场景。
   实测语料里 41 个 tag 有 60% 只挂 1 篇文档，
   门槛取 2 会把它们全跳过。

   ⚠️ 单例 tag 建出来的边一定是"组外边"（没有同类可连），
      正是这套设计想要的：不靠标签，靠内容。
"""

DOC_SCORE_RATIO = 0.4
"""doc 分低于【本 tag 最高 chunk 分】的这个比例 → 不建边。

⚠️ 为什么用【相对】阈值而不是绝对值：
   绝对阈值假设了"不同 tag 的分数可以互相比较"——【这个假设不成立】：
   同一句式下，「权力」最高分 0.127、「资本主义」0.912，差 7 倍。
   绝对阈值会把权力/科技/人文主义 全判死（实测：0 篇边）。

   相对阈值把每个 tag 拉回【自己的刻度】上：
   权力 → 0.127×0.4 = 0.051，5 篇邻居（全是真在谈权力的）
   资本主义 → 0.912×0.4 = 0.365，1 篇邻居（韦伯那篇）

   doc 分 = 该 doc 在【阈值之上】的 chunk 的平均分，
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
        doc_score_ratio: float = DOC_SCORE_RATIO,
    ):
        self.registry = registry
        self.graph = graph
        self._store = store
        self._reranker = reranker
        self.recall_k = recall_k
        self.min_tag_score = min_tag_score
        self.min_tag_members = min_tag_members
        self.doc_score_ratio = doc_score_ratio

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
            # ⚠️ 排除自己 —— 它自己的片段会占掉召回头名，
            #    把阈值算歪（实测：新传的那篇自己得 0.809，别的全被切掉）
            cand = self._candidates(tag, exclude_doc_id=doc_id)
            if not cand:
                continue
            n_tags += 1
            scores = dict(cand["doc_scores"])

            for other, score in sorted(scores.items(), key=lambda kv: -kv[1]):
                if other == doc_id:
                    continue
                # ⚠️ 无论边是不是【新建的】，都要记进 neighbors ——
                #    两个 tag 找到同一篇文档时，第二次 add_edge 会返回 False，
                #    但那依然是有效发现（实测：科技和经济增长都找到"长周期"，
                #    结果只有"科技"那次被记下来）。
                added = self.graph.add_edge(doc_id, other, KIND_SEM)
                if added:
                    n_edges += 1
                neighbors.append(
                    {
                        "tag": tag,
                        "doc_id": other,
                        "title": titles.get(other, other),
                        "score": score,
                        "new_edge": added,
                    }
                )

        return {
            "doc_id": doc_id,
            "tags": list(tags),
            "tags_used": n_tags,
            "edges": n_edges,
            "neighbors": neighbors,
        }

    def _candidates(self, tag: str, exclude_doc_id: str | None = None) -> dict | None:
        """算出一个 tag 的【候选文档集合】：{doc_id: doc 分}。

        ⚠️ 这一步是【只算不连边】—— 全量重建和增量建边共用它。
           返回 None = 这个 tag 建不出边（太抽象 / 检索不到）。

        ⚠️ exclude_doc_id：算【某篇文档】的邻居时要把它自己排除。
           否则它自己的片段占掉召回头名，把阈值算歪
           （自指污染，见 _derive 的说明）。
        """
        hits, scores = self._score_hits(tag)
        if not hits:
            return None
        return self._derive(tag, hits, scores, exclude_doc_id)

    # ── 从"已打分的召回结果"算出候选集（【纯计算】，不碰模型）────
    def _derive(
        self,
        tag: str,
        hits: list[dict],
        scores: list[float],
        exclude_doc_id: str | None = None,
    ) -> dict | None:
        """把打分结果变成 {doc_id: doc 分}。返回 None = 这个 tag 建不出边。

        ⚠️【为什么要拆成这一步】—— 自指污染：
           阈值是"相对本 tag 最高分"的，如果最高分来自【文档自己】，
           阈值就被自己抬到天上，其他文档全被切掉。
           实测：主人那篇《AI、依附性增长与人文主义的危机》通篇在谈"权力"，
           全量重建时它的 chunk 霸占榜首（0.9），
           阈值 0.4×0.9=0.36 → 谈权力的其他文档（0.108/0.086/0.070）全被切
           → 一条边都没有。

           所以：召回 + rerank 每个 tag 只做一次（贵），
           但【断点和阈值】要按"排除某个成员"逐个算（便宜，纯 Python）。
           ⇒ 全量重建和增量建边的判断逻辑完全一致，
              不会出现"上传时有边、一重建就没"（那正是老 bug 的根因）。
        """
        pairs = [
            (s, h)
            for s, h in zip(scores, hits)
            if exclude_doc_id is None
            or h["payload"].get("doc_id") != exclude_doc_id
        ]
        if not pairs:
            return None
        pairs.sort(key=lambda x: -x[0])

        # ── 地板：最高分太低 → 这个 tag 在语料里压根不存在 ──
        #    ⚠️ 这只是地板，真正的"谁算邻居"由下面的【相对阈值】决定。
        if pairs[0][0] < self.min_tag_score:
            return None

        # ── 滤掉噪声块（纯标题的孤儿块）──
        #    ⚠️ 在【打分之后】过滤 —— 先算分，才能用 Otsu 找阈值。
        #       但它们【不参与】doc 分的计算。
        #       （实测：llava 在 4 个 tag 里误召回，全是 "## 5 Experiments" 这类）
        clean = [
            (s, h)
            for s, h in pairs
            if not is_noise_chunk(h["payload"].get("text", ""))
        ]
        if not clean:
            return None

        sorted_scores = [c[0] for c in clean]
        sorted_doc_ids = [c[1]["payload"].get("doc_id") for c in clean]

        # ── Otsu 阈值（哪些 chunk 算相关）──
        cut = otsu(sorted_scores)

        # ── doc 分 = 该 doc 在阈值之上的 chunk 的平均分 ──
        per_doc: dict[str, list[float]] = defaultdict(list)
        for i in range(min(cut.index, len(sorted_scores))):
            did = sorted_doc_ids[i]
            if did:
                per_doc[did].append(sorted_scores[i])

        doc_scores = {
            d: sum(v) / len(v) for d, v in per_doc.items() if v
        }

        # ── 相对阈值：谁算邻居 ──
        #    ⚠️ 阈值是【本 tag 最高 chunk 分】的比例，不是绝对值。
        #       不同 tag 的绝对分差 7 倍（权力 0.127 / 资本主义 0.912），
        #       绝对阈值会把低刻度的 tag 全判死。
        tag_max = sorted_scores[0]
        doc_threshold = self.doc_score_ratio * tag_max
        doc_scores = {
            d: s for d, s in doc_scores.items() if s >= doc_threshold
        }

        if not doc_scores:
            return None

        return {
            "tag": tag,
            "doc_scores": doc_scores,
            "n_chunks": cut.index,
            "threshold": cut.threshold,
            "tag_max": tag_max,
            "doc_threshold": doc_threshold,
        }

    def _score_hits(self, tag: str) -> tuple[list[dict], list[float]]:
        """召回 + rerank（【贵】的一步，每个 tag 只做一次）。"""
        hits = self.store.search(
            tag, limit=self.recall_k, alpha=1.0, sparse=False
        )
        if not hits:
            return [], []
        texts = [h["payload"].get("text", "") for h in hits]
        scores = self.reranker.score(
            TAG_QUERY_TEMPLATE.format(tag=tag), texts
        )
        return hits, scores

    def _build_for_tag(self, tag: str, member_ids: list[str], titles: dict):
        """处理一个 tag：检索 → rerank → 逐成员定断点 → 建边。

        ⚠️ 关键：断点和阈值按【排除某个成员】逐个算（见 _derive 的自指污染说明）。
           每个成员看到的"最高分"都是【别人的】最高分，
           所以"最贴题的文档"不会把自己的邻居全切掉。
        """
        hits, scores = self._score_hits(tag)
        if not hits:
            return None

        members = list(member_ids)
        member_set = set(members)

        n_edges = 0
        n_outside = 0
        n_cross = 0
        all_docs: set[str] = set()
        outside_scores: dict[str, float] = {}
        total_chunks = 0
        last_threshold = 0.0
        used_members = 0

        for member in members:
            # ⚠️ 排除自己 —— 否则它自己的片段占掉召回头名，
            #    把阈值算歪（自指污染，见 _derive）。
            cand = self._derive(tag, hits, scores, exclude_doc_id=member)
            if not cand:
                continue
            used_members += 1
            total_chunks += cand["n_chunks"]
            last_threshold = cand["threshold"]
            doc_scores = cand["doc_scores"]

            for other, score in doc_scores.items():
                if other == member:
                    continue
                all_docs.add(other)
                if other not in member_set:
                    outside_scores[other] = max(outside_scores.get(other, 0.0), score)
                if self.graph.add_edge(member, other, KIND_SEM):
                    n_edges += 1
                    if other not in member_set:
                        n_outside += 1
                        n_cross += 1

        if used_members == 0:
            return None

        outside_list = sorted(outside_scores, key=lambda d: -outside_scores[d])
        return {
            "tag": tag,
            "n_members": len(members),
            "n_chunks": total_chunks,
            "threshold": last_threshold,
            "n_docs": len(all_docs),
            "n_outside": len(outside_list),
            "n_edges": n_edges,
            "n_cross": n_cross,
            "top_outside": [
                {"doc_id": d, "title": titles.get(d, d), "score": outside_scores[d]}
                for d in outside_list[:5]
            ],
        }


# 边的类型（和 doc_graph.py 里的 KIND_* 对应，这里独立定义避免循环导入）
KIND_SEM = "sem"
"""tag 语义边 —— 由检索+rerank 决定，不是标签直接连的。"""
