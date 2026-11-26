"""入库流水线：解析 → 切分 → 落盘 → 向量化 → 注册。

【两条路径在这里汇合】
  · RAG 路径：父块 → parent_store/{doc_id}/{parent_id}.json；子块 → Qdrant
  · 图搜索路径：文档 → registry.sqlite（等 Day 3 接建边器）

【doc_id 的三向匹配】（重新入库时如何认出"还是那个文档"）
  1. 路径命中        → 同一份文档（改了内容）→ 沿用 doc_id
  2. 内容哈希命中    → **改名了但内容没变** → 沿用 doc_id（图的边不会丢）
  3. 都不命中        → 新文档 → 新 doc_id
"""
from __future__ import annotations

import hashlib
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
    reused: bool = False
    """True = 沿用了已有的 doc_id（重新入库或改名）"""
    error: str | None = None


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def new_doc_id() -> str:
    import uuid

    return "d_" + uuid.uuid4().hex[:8]


def list_documents(documents_dir: Path) -> list[Path]:
    """递归列出所有可入库的文件（跳过 README 和隐藏文件）。"""
    files = []
    for path in sorted(documents_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.startswith(("README", ".")):
            continue
        files.append(path)
    return files


def ingest_directory(
    documents_dir: Path | None = None,
    registry: DocRegistry | None = None,
    chunker: DocumentChunker | None = None,
    store=None,
    verbose: bool = True,
) -> list[IngestResult]:
    """把一个目录里的所有文档入库。"""
    documents_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    registry = registry or DocRegistry()
    chunker = chunker or DocumentChunker()

    results: list[IngestResult] = []
    files = list_documents(documents_dir)
    if verbose:
        print(f"发现 {len(files)} 篇文档（{documents_dir}）")

    for i, path in enumerate(files, start=1):
        result = _ingest_one(path, documents_dir, registry, chunker, store)
        results.append(result)
        if verbose:
            status = "✗ " + result.error if result.error else (
                f"✓ {result.n_sections}节 → {result.n_parents}父 → {result.n_children}子"
            )
            print(f"  [{i:>2}/{len(files)}] {path.name[:44]:<46} {status}")

    return results


def _ingest_one(
    path: Path,
    documents_dir: Path,
    registry: DocRegistry,
    chunker: DocumentChunker,
    store,
) -> IngestResult:
    rel_path = str(path.relative_to(documents_dir)).replace("\\", "/")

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

    doc_hash = content_hash("\n".join(s.text for s in parsed.sections))

    # ── doc_id 三向匹配 ──
    doc_id = registry.find_by_path(rel_path)
    reused = doc_id is not None
    if doc_id is None:
        doc_id = registry.find_by_content_hash(doc_hash)  # 改名识别
        reused = doc_id is not None
    if doc_id is None:
        doc_id = new_doc_id()

    parents, children = chunker.create_chunks(parsed, doc_id)

    _write_parents(doc_id, parents)
    if store is not None and children:
        store.upsert_children(children)

    registry.upsert(
        doc_id=doc_id,
        path=rel_path,
        content_hash=doc_hash,
        title=parsed.title,
        fmt=parsed.fmt,
        char_len=parsed.char_len,
        tags=list(parsed.frontmatter.get("tags") or []),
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
        reused=reused,
    )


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
