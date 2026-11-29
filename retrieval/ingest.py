"""入库流水线：解析 → 切分 → 落盘 → 向量化 → 注册。

【两条路径在这里汇合】
  · RAG 路径：父块 → parent_store/{doc_id}/{parent_id}.json；子块 → Qdrant
  · 图搜索路径：文档 → registry.sqlite（等 Day 3 接建边器）

【ingest 是增量操作】
已经入库的文档**不会再切一次** —— 按路径跳过。
文档是不可变的：用户要改内容 = 删掉原文档，重新上传一份新的（新的 doc_id）。
所以这里不处理"内容变了"的情况，也不做改名识别。
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import config
from retrieval.chunker import DocumentChunker
from retrieval.parser import ParsedDoc, parse_file
from retrieval.registry import DocRegistry

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}

RESERVED_NAMES = {"tags.txt"}
"""主人的 tag 清单文件，不是文档。

⚠️ 它就在 documents 目录下，会被当成 .txt 文档入库 ——
   实测踩过：注册表里多出一篇叫 "tags.txt" 的"文档"。
"""


@dataclass
class IngestResult:
    """一篇文档的入库结果。"""

    path: str
    doc_id: str
    title: str
    fmt: str
    char_len: int
    n_sections: int
    n_parents: int
    n_children: int
    skipped: bool = False
    """True = 已经入库过，本次跳过（没有重新切分）"""
    error: str | None = None


def new_doc_id() -> str:
    import uuid

    return "d_" + uuid.uuid4().hex[:8]


def list_documents(documents_dir: Path) -> list[Path]:
    """递归列出所有可入库的文件（跳过 README、隐藏文件、主人的 tags.txt）。"""
    files = []
    for path in sorted(documents_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.startswith(("README", ".")):
            continue
        if path.name.lower() in RESERVED_NAMES:
            continue
        files.append(path)
    return files


def ingest_directory(
    documents_dir: Path | None = None,
    registry: DocRegistry | None = None,
    chunker: DocumentChunker | None = None,
    store=None,
    force: bool = False,
    verbose: bool = True,
    build_graph: bool = True,
) -> list[IngestResult]:
    """把目录里**还没入库**的文档入库。

    force=True 时无视注册表，全部重新处理（改了切分参数后重建索引时用）。

    build_graph=True 时最后【重建文档关系图】——
    三种边都依赖全局（tag 边要看所有文档、显式链接要按文件名匹配），
    增量维护的 bug 面积远大于重建的成本。
    """
    documents_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    registry = registry or DocRegistry()
    chunker = chunker or DocumentChunker()

    results: list[IngestResult] = []
    files = list_documents(documents_dir)
    if verbose:
        print(f"发现 {len(files)} 篇文档（{documents_dir}）")

    for i, path in enumerate(files, start=1):
        result = _ingest_one(path, documents_dir, registry, chunker, store, force)
        results.append(result)
        if verbose:
            if result.skipped:
                status = "· 已入库，跳过"
            elif result.error:
                status = "✗ " + result.error
            else:
                status = (
                    f"✓ {result.n_sections}节 → {result.n_parents}父 → {result.n_children}子"
                )
            print(f"  [{i:>2}/{len(files)}] {path.name[:44]:<46} {status}")

    # ── 重建图 ──
    #    ⚠️ 放在最后 —— 建边要读注册表和文件，得等文档都入库完
    if build_graph:
        try:
            from retrieval.doc_graph import build_edges, get_graph

            # ⚠️ 语义边要【检索】才能建（tag 当 query 检索 + rerank），
            #    所以没加载向量模型时建不了 —— 只建显式链接边。
            semantic = store is not None
            stats = build_edges(
                registry, get_graph(), documents_dir, semantic=semantic, store=store
            )
            if verbose:
                print(
                    f"  图：显式引用 {stats['link']} · tag语义边 {stats['sem']} · "
                    f"qa关联 {stats['qa']}"
                )
                if not semantic:
                    print("    （未加载向量模型，语义边跳过）")
        except Exception as exc:  # noqa: BLE001 —— 建边失败不该让入库失败
            if verbose:
                print(f"  ⚠️ 建边失败：{exc}")

    return results


def _ingest_one(
    path: Path,
    documents_dir: Path,
    registry: DocRegistry,
    chunker: DocumentChunker,
    store,
    force: bool = False,
) -> IngestResult:
    rel_path = str(path.relative_to(documents_dir)).replace("\\", "/")

    # ── 已入库？直接跳过，不重新切分 ──
    existing = registry.find_by_path(rel_path)
    if existing and not force:
        row = registry.get(existing) or {}
        return IngestResult(
            path=rel_path,
            doc_id=existing,
            title=row.get("title", path.stem),
            fmt=row.get("format", path.suffix.lstrip(".")),
            char_len=row.get("char_len", 0),
            n_sections=0,
            n_parents=row.get("n_parents", 0),
            n_children=row.get("n_children", 0),
            skipped=True,
        )

    try:
        parsed = parse_file(path)
    except Exception as exc:  # noqa: BLE001 —— 一个文件坏掉不该中断整批
        return IngestResult(
            path=rel_path,
            doc_id="",
            title=path.stem,
            fmt=path.suffix.lstrip("."),
            char_len=0,
            n_sections=0,
            n_parents=0,
            n_children=0,
            error=f"{type(exc).__name__}: {exc}"[:200],
        )

    doc_id = existing or new_doc_id()

    # ⚠️ tag 的来源有两个：文件 frontmatter（自动）和 tags.txt（主人手工打）。
    #    重新入库时 frontmatter 可能没有 tag —— 这时候要【保住手工打的 tag】，
    #    否则 force 重建一次索引，主人辛辛苦苦打的 tag 全没了（实测踩过）。
    file_tags = list(parsed.frontmatter.get("tags") or [])
    if file_tags:
        tags = file_tags
    elif existing:
        row = registry.get(existing) or {}
        tags = json.loads(row.get("tags_json") or "[]")
    else:
        tags = []

    parents, children = chunker.create_chunks(parsed, doc_id)

    _write_parents(doc_id, parents)
    if store is not None:
        # ⚠️ 重新切分时子块数量会变（这次 2914 → 2813）——
        #    旧向量必须先清掉，否则上一轮多出来的子块变成"幽灵块"留在索引里，
        #    检索时会被召回，但父块里根本没有对应内容。
        store.delete_by_doc_id(doc_id)
        if children:
            store.upsert_children(children)

    registry.upsert(
        doc_id=doc_id,
        path=rel_path,
        title=parsed.title,
        fmt=parsed.fmt,
        char_len=parsed.char_len,
        tags=list(tags),
        summary=parsed.frontmatter.get("summary"),
        n_parents=len(parents),
        n_children=len(children),
    )

    return IngestResult(
        path=rel_path,
        doc_id=doc_id,
        title=parsed.title,
        fmt=parsed.fmt,
        char_len=parsed.char_len,
        n_sections=len(parsed.sections),
        n_parents=len(parents),
        n_children=len(children),
    )


def doc_full_text(doc_id: str, documents_dir: Path | None = None) -> str:
    """取一篇文档的全文（从 parent_store 拼）。

    ⚠️ 用 parent_store 而不是重新解析文件：
       父块已经切好了，顺序也是对的（p0, p1, p2...），
       拼起来就是原文（表格可能因为 trim_table 被截断，但摘要不需要表格细节）。

    ⚠️ PDF 的父块可能只覆盖部分内容 —— 因为 MAX_PARENT_SIZE 把长文切了，
       但每一块都在，所以拼起来是完整的。
    """
    documents_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    doc_dir = config.PARENT_STORE_DIR / doc_id
    if not doc_dir.exists():
        return ""

    parts = []
    for path in sorted(doc_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        content = data.get("page_content", "")
        if content:
            parts.append(content)
    return "\n\n".join(parts)


def _write_parents(doc_id: str, parents: list) -> None:
    """父块落盘。格式沿用参考实现的 ParentStoreManager。

    参考实现是平铺 `{parent_id}.json`；这里多一层 doc_id 目录，
    避免几千个子目录挤在一个目录里。
    """
    doc_dir = config.PARENT_STORE_DIR / doc_id
    if doc_dir.exists():
        shutil.rmtree(doc_dir)  # 清掉上一轮的父块（本文档重新入库）
    doc_dir.mkdir(parents=True, exist_ok=True)

    for parent in parents:
        payload = {
            "page_content": parent.text,
            "metadata": {
                "source": parent.source,
                "doc_id": parent.doc_id,
                "parent_id": parent.parent_id,
                "section_paths": parent.section_paths,
                "page_no": parent.page_no,
                "has_table": parent.has_table,
                "char_len": parent.char_len,
            },
        }
        (doc_dir / f"{parent.parent_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
