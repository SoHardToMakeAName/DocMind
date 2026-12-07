"""把嵌入式 Qdrant 的数据迁到 Qdrant server。

【为什么需要】
    嵌入式模式同一时刻只能被一个进程打开（独占目录锁），
    而且 payload index 不生效（带 filter 的查询是后置过滤，慢 2~3 倍）。
    切到 server 模式两个问题一起解决 —— 但数据得搬过去。

【搬什么】
    只搬 QDRANT_COLLECTION（默认 child_chunks）。
    ⚠️ data/qdrant 里那个 doc_summaries 是老版本遗留，全项目零引用，不迁。

【安全性】
    · 只读本地嵌入式，【只写 server】—— 本地数据一个字节都不动
    · 迁完本地目录还在 → unset QDRANT_URL 就能回滚

【用法】
    # 先确认 server 起着、.env 里 QDRANT_URL / QDRANT_API_KEY 配好了
    .venv/Scripts/python.exe scripts/migrate_qdrant_server.py --dry-run
    .venv/Scripts/python.exe scripts/migrate_qdrant_server.py
    .venv/Scripts/python.exe scripts/migrate_qdrant_server.py --verify

【实测耗时】2793 点 / 1024 维 ≈ 1.2 秒
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402

BATCH = 256


def _vectors_of(point) -> dict:
    """把 scroll 读出来的 vector 规范成 upsert 要的 dict。

    ⚠️ 嵌入模式返回的 vector 可能是 dict（dense 未命名 + sparse 命名）
       也可能是裸 list（只有一路）。两种都要能写进 server。
    """
    v = point.vector
    if not isinstance(v, dict):
        return {"": v}

    out: dict = {}
    # dense 未命名向量：scroll 回来可能叫 "" 也可能叫 "__default__"
    dense = v.get("", v.get("__default__"))
    if dense is not None:
        out[""] = dense
    sparse = v.get("sparse")
    if sparse is not None:
        out["sparse"] = models.SparseVector(
            indices=list(sparse.indices), values=list(sparse.values)
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="嵌入式 Qdrant → Qdrant server 迁移")
    ap.add_argument("--dry-run", action="store_true", help="只报告要迁多少，不写")
    ap.add_argument("--verify", action="store_true", help="只对比两边，不迁")
    ap.add_argument("--collection", default=config.QDRANT_COLLECTION)
    args = ap.parse_args()

    if not config.QDRANT_URL:
        print("❌ QDRANT_URL 没配 —— 现在是嵌入式模式，没东西要迁。")
        print("   先在 .env 里加 QDRANT_URL / QDRANT_API_KEY。")
        return 2

    coll = args.collection
    print(f"本地（只读）：{config.QDRANT_PATH}")
    print(f"server（写）  ：{config.QDRANT_URL}")
    print(f"collection    ：{coll}\n")

    local = QdrantClient(path=str(config.QDRANT_PATH))
    server = QdrantClient(
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY or None,
        timeout=config.QDRANT_TIMEOUT,
    )

    try:
        # ── 本地有多少 ──
        local_colls = {c.name for c in local.get_collections().collections}
        if coll not in local_colls:
            print(f"❌ 本地没有 collection {coll}（有：{sorted(local_colls)}）")
            return 2
        n_local = local.count(collection_name=coll).count
        print(f"本地 {coll}: {n_local} points")

        src = local.get_collection(coll)
        print(f"  dense : {src.config.params.vectors}")
        print(f"  sparse: {src.config.params.sparse_vectors}")

        if args.verify:
            return verify(local, server, coll)

        if args.dry_run:
            print(f"\n[dry-run] 会迁 {n_local} points（本地数据不动）")
            return 0

        # ── 建 collection（配置和本地一模一样）──
        server_colls = {c.name for c in server.get_collections().collections}
        if coll not in server_colls:
            t0 = time.perf_counter()
            server.create_collection(
                collection_name=coll,
                vectors_config=src.config.params.vectors,
                sparse_vectors_config=src.config.params.sparse_vectors,
            )
            print(f"\n建 collection：{time.perf_counter() - t0:.3f}s")
        else:
            print(f"\nserver 上已有 {coll} —— 走 upsert 覆盖（point id 是确定的，会覆盖不会重复）")

        # ── 搬 ──
        t0 = time.perf_counter()
        offset = None
        n = 0
        while True:
            pts, offset = local.scroll(
                collection_name=coll, limit=BATCH, offset=offset,
                with_payload=True, with_vectors=True,
            )
            if not pts:
                break
            batch = [
                models.PointStruct(id=p.id, vector=_vectors_of(p), payload=p.payload or {})
                for p in pts
            ]
            # ⚠️ wait=True —— 迁完立刻 count 才准
            server.upsert(collection_name=coll, points=batch, wait=True)
            n += len(batch)
            if offset is None:
                break
        dur = time.perf_counter() - t0
        n_server = server.count(collection_name=coll).count
        print(f"迁移 {n} points：{dur:.2f}s（{n / max(dur, 1e-9):.0f} points/s）")
        print(f"server 现在有 {n_server} points")

        # ── 建 payload index（server 模式下它才真正生效）──
        try:
            server.create_payload_index(
                collection_name=coll, field_name="doc_id",
                field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
            )
            print("doc_id payload index 已建（pre-filter 生效）")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ 建 payload index 失败（不影响正确性，只是慢）：{exc}")

        if n != n_local:
            print(f"\n⚠️ 数量对不上：本地 {n_local} / 迁了 {n} —— 请人工查一下")
            return 1
        print("\n✅ 迁移完成。本地 data/qdrant 原样保留 —— unset QDRANT_URL 即可回滚。")
        return 0
    finally:
        for c in (local, server):
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass


def verify(local: QdrantClient, server: QdrantClient, coll: str) -> int:
    """对比两边：数量 + 随机向量的 top-10 序列。

    ⚠️ 为什么比 top-10 序列而不只是数量：
       数量对上不代表内容对上。top-10 的 (point id, doc_id) 序列一致
       才说明【检索结果不变】—— 这比重跑整套评测便宜得多。
    """
    import random

    print("\n=== 核对 ===")
    n_l = local.count(collection_name=coll).count
    n_s = server.count(collection_name=coll).count
    print(f"数量：local {n_l} / server {n_s}")
    if n_l != n_s:
        print("❌ 数量不一致")
        return 1

    src = local.get_collection(coll)
    dim = src.config.params.vectors.size
    random.seed(42)
    queries = [[random.gauss(0, 1) for _ in range(dim)] for _ in range(20)]
    same = 0
    for i, q in enumerate(queries):
        a = local.query_points(collection_name=coll, query=q, using="", limit=10,
                               with_payload=True).points
        b = server.query_points(collection_name=coll, query=q, using="", limit=10,
                                with_payload=True).points
        ia = [(p.id, (p.payload or {}).get("doc_id")) for p in a]
        ib = [(p.id, (p.payload or {}).get("doc_id")) for p in b]
        if ia == ib:
            same += 1
        elif i < 3:
            print(f"  查询{i} 不一致：local {[x[1] for x in ia[:5]]} "
                  f"vs server {[x[1] for x in ib[:5]]}")
    print(f"top-10 完全一致：{same}/{len(queries)}")
    if same != len(queries):
        print("⚠️ 有漂移 —— 建议再跑一遍 test_scripts/eval_v3_suite.py --cached-only 确认")
        return 1
    print("✅ 两边检索结果一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
