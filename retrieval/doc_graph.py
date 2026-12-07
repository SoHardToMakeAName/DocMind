"""文档关系图 —— 建边 + PPR 扩散。

【一张图，节点是文档】
    三种建边方式（全部【无权】【无向】）：
      ① 显式引用  —— 文档正文里的 [[name]] 指向另一篇
      ② 相同 tag  —— 两篇文档打了同一个 tag
      ③ qa 关联   —— 某个 qa 文档和它那轮问答里检索到的原始文档

    为什么"无权"：三种边的语义完全不同（引用 = 强关联，tag = 弱关联，
    qa = 使用痕迹），加权就得定权重，而权重会变成一个需要调的魔法数字。
    无权 + PPR 反而更稳：让【边的数量】自然表达强度（连得多的就是 hub）。

【PPR（Personalized PageRank）】
    普通 PageRank 给出的是【全局唯一】的静态排名，跟本次检索无关，没法做扩散。
    PPR 把 RAG 打出来的 anchor 分数当【重启向量】，随机游走从 anchor 出发，
    每一步以 α 的概率跳回 anchor —— 这才是"从 anchor 扩散"。

    在一个 10 节点的玩具图上：
        anchor=c    → c(0.275) f(0.250) b(0.158) a(0.158) d(0.062)
        anchor=h(孤岛) → h(0.150) 其余全 0（干净地什么都不扩散）
        1 跳/2 跳对比 → 2 跳会把 anchor 的邻居的邻居全拉进来，孤岛反而安全
                       PPR 给了【带分数的排序】，能和 RAG 分融合

【⚠️ hub 陷阱】
    度数高的节点天然拿高分（更多路径可达）—— hub 的 PPR 分只比 anchor 低一点。
    缓解：PPR 分只当【先验】，最终由 rerank 裁决 —— 这是两轮 rerank 的意义。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path

import config

# [[name]] —— Obsidian 风格的双链
LINK_RE = re.compile(r"\[\[([^\]\n]{1,120})\]\]")

PPR_ALPHA = 0.85
"""重启概率。0.85 = PageRank 常用值，保守 —— 我们的 anchor 质量高，值得信任。

调大的效果：更贴近 anchor（扩散少）；调小：更远（扩散多但噪声大）。
"""

PPR_MAX_DOCS = 10
"""PPR 最多返回几篇文档。防止一次喂太多给后面的 LLM。"""

PPR_MIN_SCORE = 1e-4
"""低于这个分数的文档直接丢弃（浮点噪声级别）。"""


# ═══════════════════════════════════════════════════════════
# 存储
# ═══════════════════════════════════════════════════════════
_SCHEMA = """
CREATE TABLE IF NOT EXISTS edges (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    src     TEXT NOT NULL,
    dst     TEXT NOT NULL,
    kind    TEXT NOT NULL,
    created REAL NOT NULL,
    UNIQUE(src, dst, kind)
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

KIND_LINK = "link"
"""机制① 显式引用"""
KIND_TAG = "tag"
"""机制② 相同 tag（人工标签直接连的边）。

⚠️ 【已弃用】—— 同 tag 两两建边会成团（16 篇同 tag → 120 条边
   → PPR 组内分数完全相等 → top-k 切分变成任意的）。
   现在 tag 只当【检索种子】，边由语义决定（见 KIND_SEM）。
   这个常量保留，是为了将来做对照实验。
"""
KIND_QA = "qa"
"""机制③ qa 关联"""
KIND_SEM = "sem"
"""机制④ tag 语义边 —— tag 只当检索种子，连不连得上由内容决定。

⚠️ 和 KIND_TAG 的区别：
    KIND_TAG 是"都打了这个标签"（1 bit 信息，会成团）
    KIND_SEM 是"检索+rerank 判定确实相关"（有区分度）
"""


class DocGraph:
    """文档关系图（边表 + PPR）。

    ⚠️ 无权无向 —— 存的时候只存一条 (src<dst)，读的时候当无向图处理。
       这样同一对文档不会因为 tag 和 link 同时命中而存两行。
       （但 kind 不同还是分开存 —— 将来要按机制做诊断时用得上）
    """

    def __init__(self, db_path: str | Path | None = None):
        self.path = Path(db_path or config.GRAPH_DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ── 写 ─────────────────────────────────────────────────
    def add_edge(self, src: str, dst: str, kind: str) -> bool:
        """加一条边（无向，自动排序）。返回是否真的新增了。"""
        if not src or not dst or src == dst:
            return False
        a, b = sorted((src, dst))
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO edges (src, dst, kind, created) VALUES (?, ?, ?, ?)",
                (a, b, kind, time.time()),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def clear(self, kind: str | None = None) -> int:
        """清空边。kind=None 清全部（重建图时用）。"""
        with self._lock:
            if kind is None:
                cur = self._conn.execute("DELETE FROM edges")
            else:
                cur = self._conn.execute("DELETE FROM edges WHERE kind = ?", (kind,))
            self._conn.commit()
            return cur.rowcount

    def clear_kind(self, kind: str) -> int:
        """只清某一种边（重建语义边时用，不影响显式链接和 qa 边）。"""
        return self.clear(kind)

    def remove_doc(self, doc_id: str) -> int:
        """删掉一篇文档的所有边（删除文档时调用）。"""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM edges WHERE src = ? OR dst = ?", (doc_id, doc_id)
            )
            self._conn.commit()
            return cur.rowcount

    def remove_doc_kind(self, doc_id: str, kind: str) -> int:
        """删掉一篇文档的某一种边（改了 tag 后重建语义边时用）。

        ⚠️ 为什么需要：入库时是按【文件自带的 tag】建的语义边，
           主人在界面上改了 tag 之后，那些旧边就是错的 ——
           得先清掉这一篇的，再用新 tag 重建。
           （只删这一篇的，不动别人的边。）
        """
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM edges WHERE (src = ? OR dst = ?) AND kind = ?",
                (doc_id, doc_id, kind),
            )
            self._conn.commit()
            return cur.rowcount

    # ── 读 ─────────────────────────────────────────────────
    def edges(self, kind: str | None = None) -> list[tuple[str, str, str]]:
        """全部边 [(src, dst, kind)]。"""
        if kind is None:
            cur = self._conn.execute("SELECT src, dst, kind FROM edges")
        else:
            cur = self._conn.execute(
                "SELECT src, dst, kind FROM edges WHERE kind = ?", (kind,)
            )
        return [(r["src"], r["dst"], r["kind"]) for r in cur.fetchall()]

    def neighbors(self, doc_id: str) -> list[str]:
        """一篇文档的所有邻居（无向）。"""
        cur = self._conn.execute(
            "SELECT src, dst FROM edges WHERE src = ? OR dst = ?", (doc_id, doc_id)
        )
        out = []
        for r in cur.fetchall():
            other = r["dst"] if r["src"] == doc_id else r["src"]
            if other != doc_id:
                out.append(other)
        return out

    def neighbors_by_kind(self, doc_id: str, kind: str) -> list[str]:
        """一篇文档的【某一种边】的邻居。

        ⚠️ 为什么要按 kind 分：qa 边是【无向】的（src<dst 存一条），
           所以从"原始文档"看过去，qa 邻居是那些 QA 文档；
           从"QA 文档"看过去，qa 邻居才是它当初引用的原始文档。
           ⇒ 判断"谁是谁"得靠 kind + 调用方的身份，不能只看边。
        """
        cur = self._conn.execute(
            "SELECT src, dst FROM edges WHERE kind = ? AND (src = ? OR dst = ?)",
            (kind, doc_id, doc_id),
        )
        out = []
        for r in cur.fetchall():
            other = r["dst"] if r["src"] == doc_id else r["src"]
            if other != doc_id:
                out.append(other)
        return out

    def count(self, kind: str | None = None) -> int:
        if kind is None:
            cur = self._conn.execute("SELECT COUNT(*) FROM edges")
        else:
            cur = self._conn.execute(
                "SELECT COUNT(*) FROM edges WHERE kind = ?", (kind,)
            )
        return cur.fetchone()[0]

    def degree(self) -> dict[str, int]:
        """每个节点的度（无向图，两条边各算一次）。"""
        deg: dict[str, int] = {}
        for src, dst, _ in self.edges():
            deg[src] = deg.get(src, 0) + 1
            deg[dst] = deg.get(dst, 0) + 1
        return deg

    def close(self) -> None:
        """关掉数据库连接。

        ⚠️ Windows 上不关连接就删 .sqlite 文件会报
           "另一个程序正在使用此文件"（WinError 32）。
        """
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass

    # ── 图的元信息（上次全量重建时的文档数等）──────────────
    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value))
            )
            self._conn.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        cur = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,))
        row = cur.fetchone()
        return row[0] if row else default


# ═══════════════════════════════════════════════════════════
# 建边
# ═══════════════════════════════════════════════════════════
def build_edges(
    registry,
    graph: DocGraph,
    documents_dir: Path | None = None,
    semantic: bool = True,
    store=None,
) -> dict:
    """重建图。返回统计。

    ⚠️ 这是【全量重建】：先清空再重算。
       理由 —— 边都依赖全局（显式链接要按文件名匹配、
       语义边要看所有 tag 的检索结果），
       增量维护的 bug 面积远大于重建的成本（32 篇文档 = 毫秒级）。

    ⚠️ 机制① 只扫 md / txt。PDF 是二进制，正则扫 [[ ]] 会匹配到二进制垃圾
       （10 篇 PDF 全部误命中）。PDF 之间要建边得走别的路子。

    ⚠️ 机制②（tag）不再是"同 tag 直接连边"——
       那样会成团（16 篇同 tag → 120 条边 → PPR 分数全相等，
       top-k 切分变成任意的）。
       现在 tag 只当【检索种子】，连不连得上由内容决定（见 semantic_edges.py）。
    """
    documents_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    docs = registry.list_all()

    # ── ⚠️ 先把【这次重算不出来】的边【捞出来】——下面 graph.clear() 会清空全表 ──
    #    ① qa 边：不是从文档内容能推出来的（是"用户当时查了哪些文档"的历史），
    #       清掉就再也回不来了 —— 主人存的每一条 QA 都会失去它的来源链接。
    #    ② 语义边（只在 semantic=False 时）：语义边要【检索+rerank】才能算，
    #       没加载向量模型就算不了 —— 这种情况下绝不能清掉它们，
    #       否则 `ingest.py --no-vectors` 会把主人辛苦建的语义边全抹了。
    keep_edges = [(a, b, k) for a, b, k in graph.edges(KIND_QA)]
    if not semantic:
        keep_edges += [(a, b, k) for a, b, k in graph.edges(KIND_SEM)]

    graph.clear()

    # ── 建索引：文件名 stem 和标题都能当 [[name]] 的目标 ──
    by_stem = {Path(d["path"]).stem: d["doc_id"] for d in docs}
    by_title = {d["title"]: d["doc_id"] for d in docs}
    # 标题去掉扩展名（Obsidian 里 [[笔记A]] 指向 "笔记A.md"）
    by_title_noext = {
        d["title"].removesuffix(Path(d["path"]).suffix): d["doc_id"] for d in docs
    }

    stats = {"link": 0, "sem": 0, "qa": 0}

    # ── 机制① 显式引用 ──
    for d in docs:
        if d["format"] == "pdf":
            continue  # ⚠️ PDF 是二进制，不能正则扫
        p = documents_dir / d["path"]
        if not p.exists():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for raw in LINK_RE.findall(text):
            name = raw.strip()
            target = (
                by_stem.get(name)
                or by_title.get(name)
                or by_title_noext.get(name)
            )
            if target and graph.add_edge(d["doc_id"], target, KIND_LINK):
                stats["link"] += 1

    # ── 机制② tag 语义边（tag 只当检索种子）──
    if semantic:
        from retrieval.semantic_edges import TagEdgeBuilder

        # ⚠️ store 一定要【复用外面那个】：
        #    Qdrant 的本地模式同一时刻只允许一个 client 打开存储目录，
        #    自己 new 一个会报 "already accessed by another instance"。
        result = TagEdgeBuilder(registry, graph, store=store).build(verbose=False)
        stats["sem"] = result["stats"]["edges"]

    # ── 机制③ qa 关联 + ② 语义边（算不了的那部分）──
    #    qa 文档是"用户把一段问答存成文档"产生的，它和那轮问答检索到的
    #    原始文档连边。这些边在 qa 文档入库时单独写入（见 add_qa_edges），
    #    重建时【保留】——它们不是从文档内容能推出来的。
    for a, b, k in keep_edges:
        graph.add_edge(a, b, k)

    # 统计用【最终边数】，不是"这次新建了几条"——
    # 这样"语义边被保留"和"语义边被重算"两种情况的数字都对得上。
    stats["qa"] = graph.count(KIND_QA)
    stats["sem"] = graph.count(KIND_SEM)

    # ── 记下"刚重建过"—— 增量建边时用它判断什么时候该再重建一次 ──
    mark_rebuilt(graph, len(docs))

    # ── 全量重建过了 → 所有文档的"新增"标记清零，下次从 0 开始数 ──
    registry.mark_all_old()

    return stats


# ═══════════════════════════════════════════════════════════
# 增量建边 —— 新上传一篇文档时用
# ═══════════════════════════════════════════════════════════

META_LAST_REBUILD = "last_rebuild_n_docs"
"""meta 表里的键：上次【全量重建】时的文档数。

⚠️ 用来判断"该不该全量重建了"—— 见 should_full_rebuild。
"""


def build_edges_for_doc(
    registry,
    graph: DocGraph,
    doc_id: str,
    documents_dir: Path | None = None,
    semantic: bool = True,
    store=None,
    verbose: bool = False,
) -> dict:
    """⭐ 只给【一篇新文档】建边 —— 不重建全图。

    做什么：
      · link 边：扫这篇文档自己的 `[[name]]` → 解析成 doc_id → 连边
      · sem 边：拿这篇文档的【每一个 tag】当检索种子 → 算出候选集 →
                这篇文档 ↔ 候选集里的每一篇连边

    ⚠️ 为什么可以只做这一篇：
       sem 边的判断（"这两篇在某 tag 的语义空间里挨着"）
       只依赖【那一个 tag 的检索结果】，不依赖全库所有 tag 的检索结果。
       所以新来一篇文档，跑它自己那几个 tag 就够了。

    ⚠️ 代价（明说）：
       · 老文档之间的边不会因为新文档的加入而重算
       · 别的文档的 `[[新文档]]` 引用不会立刻被认出来
         （那需要扫全库 → 等下次全量重建）
       这两条都是【用"边会慢慢变旧"换"不重建全图"】，是刻意的取舍。
    """
    documents_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    doc = registry.get(doc_id)
    if not doc:
        return {"link": 0, "sem": 0, "error": "文档不在注册表里"}

    stats = {"link": 0, "sem": 0, "tags_used": 0, "neighbors": []}

    # ── 机制① 显式引用（只扫这一篇）──
    if doc.get("format") != "pdf":  # ⚠️ PDF 是二进制，正则扫会匹配到垃圾
        p = documents_dir / doc["path"]
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        if text:
            by_stem = {
                Path(d["path"]).stem: d["doc_id"] for d in registry.list_all()
            }
            by_title = {d["title"]: d["doc_id"] for d in registry.list_all()}
            for raw in LINK_RE.findall(text):
                name = raw.strip()
                target = (
                    by_stem.get(name)
                    or by_title.get(name)
                    or by_title.get(name.removesuffix(Path(doc["path"]).suffix))
                )
                if target and target != doc_id:
                    if graph.add_edge(doc_id, target, KIND_LINK):
                        stats["link"] += 1

    # ── 机制② tag 语义边（用这篇文档自己的 tag）──
    if semantic:
        import json as _json

        from retrieval.semantic_edges import TagEdgeBuilder

        tags = _json.loads(doc.get("tags_json") or "[]")
        if tags:
            builder = TagEdgeBuilder(registry, graph, store=store)
            result = builder.build_for_doc(
                doc_id, tags, {d["doc_id"]: d["title"] for d in registry.list_all()}
            )
            stats["sem"] = result["edges"]
            stats["tags_used"] = result["tags_used"]
            stats["neighbors"] = result["neighbors"]
            if verbose:
                print(
                    f"  增量建边：{doc.get('title', '')[:24]} "
                    f"tag {result['tags_used']} 个 → 新增 {result['edges']} 条边"
                )

    return stats


def should_full_rebuild(registry, graph: DocGraph, growth: float | None = None) -> bool:
    """该不该做一次全量重建？

    规则：库里【新增文档】数达到当前文档总数的【10%】就重建。

    ⚠️ 为什么要有这条：
       增量建边只处理新文档自己的 tag，
       所以"老文档之间的边"会随着文档变多越来越旧。
       定期全量重建一次，把这些陈旧的边刷新掉。

    ⚠️ 为什么用 is_new 字段，而不是"当前总数 − 上次重建时的总数"：
       差值法有个盲区 ——【删一批又加一批】净增 0，就永远不重建，
       但实际有一批新文档的边是"增量算出来的、没看过全局"。
       is_new 是每篇文档自己的状态，删掉旧文档不会把新文档的标记带走。

    ⚠️ 图从没全量重建过（没有基线）→ 返回 True，先建一次。
    """
    growth = config.GRAPH_REBUILD_GROWTH if growth is None else growth

    last = graph.get_meta(META_LAST_REBUILD)
    if last is None:
        return True

    n_new = registry.count_new()
    if n_new <= 0:
        return False

    n_total = registry.count()
    need = max(1, int(n_total * growth + 0.999))
    return n_new >= need


def mark_rebuilt(graph: DocGraph, n_docs: int) -> None:
    """记下"刚刚全量重建过，当时有 n_docs 篇文档"。"""
    graph.set_meta(META_LAST_REBUILD, str(n_docs))


def add_qa_edges(graph: DocGraph, qa_doc_id: str, source_doc_ids: list[str]) -> int:
    """机制③：qa 文档 ↔ 它那轮问答检索到的原始文档。

    返回新增的边数。
    """
    n = 0
    for src in source_doc_ids:
        if graph.add_edge(qa_doc_id, src, KIND_QA):
            n += 1
    return n


# ═══════════════════════════════════════════════════════════
# 进程内单例
# ═══════════════════════════════════════════════════════════
_graph: DocGraph | None = None
_graph_lock = threading.Lock()


def get_graph() -> DocGraph:
    """图单例（懒加载）。"""
    global _graph
    if _graph is None:
        with _graph_lock:
            if _graph is None:
                _graph = DocGraph()
    return _graph


# ═══════════════════════════════════════════════════════════
# PPR
# ═══════════════════════════════════════════════════════════
def personalized_pagerank(
    graph: DocGraph,
    seeds: dict[str, float],
    alpha: float = PPR_ALPHA,
    max_docs: int = PPR_MAX_DOCS,
    min_score: float = PPR_MIN_SCORE,
) -> list[tuple[str, float]]:
    """从 seeds 出发的个性化 PageRank。返回 [(doc_id, 分数)]，按分数降序。

    seeds = {doc_id: 权重}，通常是 RAG 命中的文档及其 rerank 分数。
    权重会归一化 —— PPR 只看【相对】分布，不看绝对值。

    ⚠️ 没有 numpy 也能跑（纯 Python 幂迭代），但文档上千以后会慢。
       现在 32 篇，微秒级，不值得引入依赖。
    """
    if not seeds:
        return []

    # 收集图上的所有节点（seeds 里的孤立节点也要算进去）
    nodes = set(seeds.keys())
    for src, dst, _ in graph.edges():
        nodes.add(src)
        nodes.add(dst)
    if not nodes:
        return []

    node_list = sorted(nodes)
    idx = {n: i for i, n in enumerate(node_list)}
    n = len(node_list)

    # ── 邻接表 ──
    adj: list[list[int]] = [[] for _ in range(n)]
    for src, dst, _ in graph.edges():
        i, j = idx[src], idx[dst]
        adj[i].append(j)
        adj[j].append(i)

    # ── 重启向量（ Personalized 的"个性化"就在这里）──
    total = sum(seeds.values())
    if total <= 0:
        return []
    restart = [0.0] * n
    for doc, w in seeds.items():
        restart[idx[doc]] = w / total

    # ── 幂迭代 ──
    #    π_{t+1} = α · M^T · π_t + (1-α) · restart
    #    M 是行归一化的转移矩阵（从 i 沿边走到 j 的概率 = 1/deg(i)）
    pi = list(restart)
    for _ in range(100):
        new = [0.0] * n
        for i in range(n):
            if not adj[i]:
                continue
            share = pi[i] / len(adj[i])
            if share == 0:
                continue
            for j in adj[i]:
                new[j] += share
        for i in range(n):
            new[i] = alpha * new[i] + (1 - alpha) * restart[i]
        delta = sum(abs(new[i] - pi[i]) for i in range(n))
        pi = new
        if delta < 1e-10:
            break

    scored = [(node_list[i], pi[i]) for i in range(n) if pi[i] > min_score]
    scored.sort(key=lambda kv: -kv[1])
    return scored[:max_docs]
