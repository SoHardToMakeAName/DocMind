"""一键灌入【示例语料】—— 让新 clone 的人第一次跑就能看到效果。

⚠️ 为什么需要这个：
   data/ 被 .gitignore 挡住了（主人家 35 篇私人文档绝对不能进仓库），
   所以新 clone 的人拿到的是【空的文档库】——
   检索没东西可搜，问什么都是"没找到"。

   这个脚本把仓库里的 samples/ 复制进 data/documents/，
   走【和普通文档完全一样】的入库流水线（切分 → 向量 → tag → 建边）。

⚠️ samples/ 里的 5 篇是【等价替换】开发期的合成测试样本 ——
   每一篇都对应一个必须被测到的能力：

   ┌────────────────────┬──────────────────────────────────────────┐
   │ 旧（已删）          │ 新（在 samples/）                          │
   ├────────────────────┼──────────────────────────────────────────┤
   │ test_links_a/b.md  │ demo-notes-a/b.md（互引 → 测显式引用建边）│
   │ test_mid.md        │ demo-coffee.txt（长文 → 测父子块切分）     │
   │ test_table.md      │ demo-coffee-table.md（表格 → 测表格保护）  │
   │ test_tiny.md       │ demo-tiny.txt（极短 → 测极短文档）        │
   │ 中档技术文档        │ （由上面几篇覆盖：中等长度 + 带 tag）      │
   └────────────────────┴──────────────────────────────────────────┘

   ⚠️ 旧的那 5 篇是【故意塞满关键词】来抢检索位的（"韦伯的三种正当性"直接写在正文里），
      会污染检索评测 —— 所以是"换掉"，不是"删掉"。

用法：
    .venv/Scripts/python.exe scripts/seed_demo.py
    .venv/Scripts/python.exe scripts/seed_demo.py --force   # 重新入库
"""
from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def main() -> int:
    import config

    from retrieval.chunker import DocumentChunker
    from retrieval.doc_graph import build_edges, get_graph
    from retrieval.ingest import ingest_directory
    from retrieval.registry import DocRegistry

    force = "--force" in sys.argv
    docs_dir = Path(config.DOCUMENTS_DIR)
    docs_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 复制样例 ──
    copied = []
    for src in sorted(SAMPLES.glob("*")):
        if not src.is_file():
            continue
        dst = docs_dir / src.name
        shutil.copy2(src, dst)
        copied.append(src.name)
    print(f"① 复制 {len(copied)} 个样例文件到 {docs_dir}")
    for n in copied:
        print(f"     {n}")

    # ── 2. 入库（和普通文档完全同一条流水线）──
    print("\n② 入库（切分 → 向量化）…")
    registry = DocRegistry()
    from retrieval.backend import get_store
    from retrieval.ingest import ingest_file

    # ⚠️⚠️ 必须逐篇 ingest_file(force=True)，不能只调 ingest_directory ——
    #    ① ingest_directory 不会对"已入库但没有向量"的文档补向量
    #       （它按注册表判断"已入库就跳过"）→ 改了 tag 或换了文件都补不回来；
    #    ② 它默认 store=None → 【一个向量都不会写】——
    #       喵第一版 seed 就是这么写的，结果注册表里有文档、向量库里是空的，
    #       检索完全查不到（被评测集当场抓出来）。
    #    force=True 保证"这些文件一定重新切分、重新向量化"。
    store = get_store()
    ok = failed = 0
    for src in sorted(SAMPLES.glob("*")):
        if not src.is_file() or src.name == "tags.txt":
            continue
        dst = docs_dir / src.name
        res = ingest_file(
            dst,
            documents_dir=docs_dir,
            registry=registry,
            chunker=DocumentChunker(),
            store=store,
            force=True,
            build_graph=False,   # 建边统一在第 4 步做
        )
        if res.error:
            failed += 1
            print(f"     ⚠️ {res.path}: {res.error}")
        else:
            ok += 1
            print(f"     {res.title[:26]:<28} {res.doc_id} "
                  f"父{res.n_parents}/子{res.n_children}")
    print(f"   入库完成：成功 {ok} 篇，失败 {failed} 篇")

    # ── 3. 打 tag（tags.txt → 注册表）──
    sys.path.insert(0, str(SAMPLES.parent / "scripts"))
    from apply_tags import parse_tags_file  # noqa: E402

    tags_file = docs_dir / "tags.txt"
    if tags_file.exists():
        parsed = parse_tags_file(tags_file.read_text(encoding="utf-8"))
        n = 0
        for name, tags in parsed.items():
            for doc in registry.list_all():
                if Path(doc.get("path", "")).name == name:
                    registry.update_tags(doc["doc_id"], tags)
                    n += 1
                    break
        print(f"\n③ tags.txt 给 {n} 篇文档打了 tag")

    # ── 4. 建图 ──
    print("\n④ 建文档关系图…")
    stats = build_edges(registry, get_graph(), docs_dir, semantic=True)
    print(f"   显式引用边 {stats.get('link')} · 语义边 {stats.get('sem')} · "
          f"qa 边 {stats.get('qa')}")

    # ── 5. 现状 ──
    docs = registry.list_all()
    print(f"\n✅ 语料里现在有 {len(docs)} 篇文档。可以开始问了：")
    print("   .venv\\Scripts\\python.exe gui.py        # 图形界面")
    print("   .venv\\Scripts\\python.exe cli.py        # 命令行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
