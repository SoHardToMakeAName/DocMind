"""清理【幽灵向量】：向量库里还在、但注册表里已经没有的文档。

⚠️ 什么是幽灵向量：
   嵌入式 Qdrant 同一时刻只能被【一个进程】打开，
   所以在另一个 DocMind 进程正开着的时候删文档，
   "删向量"这一步会失败（"already accessed by another instance"）——
   而老版本的 delete_document 照样把注册表删了。
   结果：向量留在索引里、注册表里没这篇文档了。
   ⇒ 检索会召回它（标题显示成一个光秃秃的 doc_id），
      建边也会把它当成一个文档连上（实测主人踩过：5 个 chunk 的幽灵）。

跑法：
    .venv/Scripts/python.exe scripts/clean_ghost_vectors.py            # 只看，不删
    .venv/Scripts/python.exe scripts/clean_ghost_vectors.py --clean    # 真删

⚠️ 要删的话，【先关掉所有正在跑的 DocMind（GUI/CLI）】——
   否则 Qdrant 锁冲突，删不掉。
"""
from __future__ import annotations

import io
import shutil
import sys
from collections import Counter
from pathlib import Path

if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLEAN = "--clean" in sys.argv


def main() -> int:
    import config
    from retrieval.backend import get_store
    from retrieval.registry import DocRegistry

    registry = DocRegistry()
    known = {d["doc_id"] for d in registry.list_all()}
    store = get_store()

    counts: Counter = Counter()
    try:
        points, _ = store._client.scroll(
            collection_name=store.collection,
            limit=100000,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            counts[p.payload.get("doc_id")] += 1
    except Exception as exc:  # noqa: BLE001
        print(f"❌ 读向量库失败：{type(exc).__name__}: {exc}")
        print("   （嵌入式 Qdrant 同一时刻只能被一个进程打开——"
              "请关掉其它 DocMind 进程再试）")
        return 1

    ghosts = {d: n for d, n in counts.items() if d not in known}
    print(f"注册表 {len(known)} 篇 · 向量库 {len(counts)} 个 doc_id")
    if not ghosts:
        print("✅ 没有幽灵向量")
        return 0

    print(f"\n⚠️ 发现 {len(ghosts)} 个幽灵 doc_id：")
    for doc_id, n in sorted(ghosts.items(), key=lambda kv: -kv[1]):
        print(f"   {doc_id}   {n} 个 chunk")

    if not CLEAN:
        print("\n（这只是查看。要真删：加 --clean）")
        return 0

    from retrieval.doc_graph import get_graph

    graph = get_graph()
    for doc_id in ghosts:
        removed = store.delete_by_doc_id(doc_id)
        # 父块目录
        doc_dir = config.PARENT_STORE_DIR / doc_id
        if doc_dir.exists():
            shutil.rmtree(doc_dir, ignore_errors=True)
        # 图上的边（幽灵也可能有边）
        edges = graph.remove_doc(doc_id)
        print(f"   已清：{doc_id}  向量={'✓' if removed else '✗'} 边={edges}")

    print("\n✅ 清理完成。重新建一次图让边一致：/rebuild")
    return 0


if __name__ == "__main__":
    sys.exit(main())
