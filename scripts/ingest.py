"""入库 CLI：把 documents/ 里**还没入库**的文档切分入库。

用法：
    .venv/Scripts/python.exe scripts/ingest.py                 # 增量入库 + 向量化
    .venv/Scripts/python.exe scripts/ingest.py --no-vectors    # 只切分落盘（不加载模型，快）
    .venv/Scripts/python.exe scripts/ingest.py --force         # 全部重建（改了切分参数后用）
    .venv/Scripts/python.exe scripts/ingest.py --dir D:/某目录   # 指定目录
"""
import argparse
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from retrieval.chunker import DocumentChunker  # noqa: E402
from retrieval.ingest import ingest_directory  # noqa: E402
from retrieval.registry import DocRegistry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(config.DOCUMENTS_DIR), help="文档目录")
    ap.add_argument("--no-vectors", action="store_true", help="跳过向量化（不加载嵌入模型）")
    ap.add_argument("--force", action="store_true", help="全部重建（无视注册表，已入库的也重切）")
    ap.add_argument(
        "--full-rebuild",
        action="store_true",
        help="连文档关系图一起全量重建（平时不用，增量建边就够了）",
    )
    args = ap.parse_args()

    t0 = time.time()
    registry = DocRegistry()
    chunker = DocumentChunker()

    store = None
    if not args.no_vectors:
        from retrieval.vector_db import Embedder, VectorStore

        print("加载嵌入模型…")
        embedder = Embedder()
        store = VectorStore(embedder)
        print(f"  dense dim={embedder.dim}  collection={store.collection}")

    results = ingest_directory(
        documents_dir=Path(args.dir),
        registry=registry,
        chunker=chunker,
        store=store,
        force=args.force,
        full_rebuild=args.full_rebuild,
    )

    ok = [r for r in results if not r.error and not r.skipped]
    skipped = [r for r in results if r.skipped]
    bad = [r for r in results if r.error]
    print("\n" + "=" * 62)
    print(
        f"新入库 {len(ok)} / 跳过 {len(skipped)} / 失败 {len(bad)}   "
        f"耗时 {time.time() - t0:.1f}s"
    )
    print(
        f"文档 {len(ok)} 篇 → 父块 {sum(r.n_parents for r in ok)} "
        f"→ 子块 {sum(r.n_children for r in ok)}"
    )
    print(f"注册表：{registry.count()} 篇文档")
    if store is not None:
        print(f"向量库：{store.count()} 个子块")
    if bad:
        print("\n失败：")
        for r in bad:
            print(f"  ✗ {r.path}: {r.error}")
    print("=" * 62)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
