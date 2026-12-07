"""把语料里误入的【合成测试文件】清出去（注册表 + 向量 + 父块 + 边）。

⚠️ 为什么需要：
   开发时在 data/documents/_synthetic/ 放了测试样本，
   老的 list_documents() 没跳过这个目录 → 它们被当成正式文档入库，
   于是【参与检索、抢走真实文档的位置】：
   实测 test_links_b.md 对"韦伯说的三种正当性"拿 0.998 分霸占 top1，
   答案就去引用一篇叫"测试笔记 B"的合成文件。

   现在 ingest.list_documents() 已经会跳过 "_" 开头的目录，
   这个脚本负责把【已经入库的】那些清掉。

跑法： .venv/Scripts/python.exe scripts/purge_test_docs.py
      （默认只查；加 --clean 真删）
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLEAN = "--clean" in sys.argv


def main() -> int:
    import config
    from retrieval.registry import DocRegistry

    registry = DocRegistry()
    docs = registry.list_all()

    # 路径里任意一段以 "_" 开头 → 测试样本
    junk = [
        d for d in docs
        if any(part.startswith("_") for part in Path(d.get("path", "")).parts)
    ]
    print(f"语料 {len(docs)} 篇，其中测试样本 {len(junk)} 篇：")
    for d in junk:
        print(f"   {d['doc_id']}  {d['title'][:26]:<28} {d.get('path')}")

    if not junk:
        print("✅ 语料是干净的")
        return 0

    if not CLEAN:
        print("\n（这只是查看。要真删：加 --clean）")
        print("⚠️ 真删需要【关掉所有正在跑的 DocMind 进程】（嵌入式 Qdrant 只能一个进程开）")
        return 0

    from retrieval.backend import delete_document

    for d in junk:
        res = delete_document(d["doc_id"])
        ok = "✅" if res.get("ok") else "❌"
        print(f"   {ok} {d['title'][:24]:<26} {res.get('removed')} {res.get('error') or ''}")

    print("\n清理完成。建议再跑一次 /rebuild 让图上的边一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
