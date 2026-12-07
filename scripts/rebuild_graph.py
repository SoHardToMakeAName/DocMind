"""重建文档关系图（不改索引，只重算边）。

用法：
    .venv/Scripts/python.exe scripts/rebuild_graph.py

什么时候用：
    · 改了 tag（scripts/apply_tags.py 之后）
    · 加了新文档（scripts/ingest.py 之后会自动重建，但可以手动重来）
    · 调了建边参数（config.SEM_*）

⚠️ 要加载嵌入模型 + rerank 模型（语义边要用检索来判相关性）。
"""
import io
import sys
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
for _s in (sys.stderr,):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from retrieval.doc_graph import DocGraph, build_edges  # noqa: E402
from retrieval.registry import DocRegistry  # noqa: E402


def main() -> int:
    t0 = time.time()
    registry = DocRegistry()
    graph = DocGraph()

    print("=" * 62)
    print("重建文档关系图")
    print("=" * 62)

    stats = build_edges(registry, graph)
    print(f"  显式引用 {stats['link']} · tag语义边 {stats['sem']} · qa关联 {stats['qa']}")

    deg = graph.degree()
    n_docs = registry.count()
    print(f"\n  总边 {graph.count()}  有边文档 {len(deg)}/{n_docs}  "
          f"孤岛 {n_docs - len(deg)}")

    print("\n  度最高的 8 个文档：")
    titles = {d["doc_id"]: d["title"] for d in registry.list_all()}
    for doc_id, d in sorted(deg.items(), key=lambda kv: -kv[1])[:8]:
        print(f"    度 {d:>2}  {titles.get(doc_id, doc_id)[:34]}")

    print(f"\n  耗时 {time.time() - t0:.1f}s")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
