"""从文件夹批量建库 —— add_folder 的核心逻辑（MCP / GUI / CLI 共用）。

【为什么放在 retrieval/ 而不是某个前端里】
    MCP 工具、GUI 按钮、CLI 命令要做的完全是同一件事：
    扫文件夹 → 扁平复制进 documents/ → 入库 → 生成 tags.md。
    三份实现必然漂移（"MCP 能导 GUI 不能"）。

【流程】
    scan_folder()      扫出要复制的文件（跳过 _ 开头目录 / README / 隐藏 / 保留名 /
                       不支持的格式 / 密钥与 VCS 路径）
    preview_import()   只报告"会复制什么"，不动任何东西 —— 给用户确认用
    import_folder()    真复制 + 入库（不建边，tag 还空着）+ 生成/补全 tags.md

【为什么不建边】
    语义边是拿 tag 当检索种子建的。add_folder 之后 tag 还是空的
    （除非文档自带 frontmatter），建边等于白跑一遍检索。
    等用户填完 tags.md，apply_tags 再统一建。
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import config

_DENY_PART = re.compile(
    r"(\A\.env)|(\.(key|pem|pfx|p12|keystore|jks)\Z)|(\Aid_rsa)|(\A\.git\Z)|(\A\.ssh\Z)",
    re.IGNORECASE,
)
"""拒绝入库的路径片段 —— 密钥 / 私钥 / VCS 目录。

⚠️ 这一条【不能靠用户确认绕过】：用户确认的是"要不要把这个文件加进知识库"，
   不是"要不要把你的 API key 送进向量库、然后在检索里被喂给 LLM"。
"""


def denied_part(path: Path) -> str | None:
    """路径里有没有该拒绝的片段。有就返回那个片段。"""
    for part in path.parts:
        if _DENY_PART.match(part):
            return part
    return None


def place_in_library(src: Path, docs_dir: Path) -> tuple[Path, bool]:
    """把库外文件复制进 documents/（扁平）。返回 (目标路径, 是否真复制了)。

    ⚠️ 同名不同内容 → 加 `-2` / `-3` 后缀，【不覆盖】用户已有的文件。
    """
    docs_dir.mkdir(parents=True, exist_ok=True)
    target = docs_dir / src.name
    if not target.exists():
        shutil.copy2(src, target)
        return target, True
    if target.read_bytes() == src.read_bytes():
        return target, False  # 内容一样，复用

    n = 2
    while True:
        cand = docs_dir / f"{src.stem}-{n}{src.suffix}"
        if not cand.exists():
            shutil.copy2(src, cand)
            return cand, True
        if cand.read_bytes() == src.read_bytes():
            return cand, False
        n += 1


def scan_folder(src: Path) -> list[Path]:
    """扫出要复制的文件。

    跳过规则和 retrieval.ingest.list_documents 保持一致：
      · 相对路径里任意一段以 "_" 开头的目录（_synthetic 测试样本）
      · README / 隐藏文件 / 保留名（tags.txt、tags.md）
      · 不支持的格式（只收 .md / .txt / .pdf）
      · 密钥与 VCS 路径
    """
    from retrieval.ingest import RESERVED_NAMES, SUPPORTED_SUFFIXES

    out: list[Path] = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if any(part.startswith("_") for part in rel.parts[:-1]):
            continue
        if p.name.startswith(("README", ".")):
            continue
        if p.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if p.name.lower() in RESERVED_NAMES:
            continue
        if denied_part(p):
            continue
        out.append(p)
    return out


def preview_import(src: Path | str) -> dict:
    """只报告"会复制什么"，不动任何东西。

    返回 {"ok": True, source, target, file_count, total_bytes, files, ...}
    或 {"ok": False, "error": ...}
    """
    src = Path(src).expanduser()
    if not src.is_absolute():
        src = Path.cwd() / src
    try:
        src = src.resolve()
    except OSError as exc:
        return {"ok": False, "error": f"Cannot resolve path {src}: {exc}"}

    if not src.is_dir():
        return {"ok": False, "error": f"Not a directory: {src}"}

    docs_dir = config.DOCUMENTS_DIR.resolve()
    if src == docs_dir or docs_dir in src.parents:
        return {
            "ok": False,
            "error": f"{src} is already inside the library's document folder "
            f"({docs_dir}) — nothing to copy.",
        }

    hit = denied_part(src)
    if hit:
        return {
            "ok": False,
            "error": f"Refused: {hit!r} looks like a secret or VCS internal.",
        }

    files = scan_folder(src)
    if not files:
        return {
            "ok": False,
            "error": f"No supported files (.md / .txt / .pdf) found under {src}.",
        }

    return {
        "ok": True,
        "source": str(src),
        "target": str(docs_dir),
        "file_count": len(files),
        "total_bytes": sum(f.stat().st_size for f in files),
        "files": [str(f.relative_to(src)) for f in files],
    }


def import_folder(src: Path | str, registry=None, store=None) -> dict:
    """真复制 + 入库 + 生成/补全 tags.md。

    ⚠️ 不建边（tag 还空着）—— 等 apply_tags。
    """
    from retrieval.ingest import ingest_directory
    from retrieval.registry import DocRegistry
    from retrieval.tags_manifest import sync_manifest

    prev = preview_import(src)
    if not prev.get("ok"):
        return prev

    src_path = Path(prev["source"])
    docs_dir = Path(prev["target"])
    files = scan_folder(src_path)

    copied: list[str] = []
    for f in files:
        target, did_copy = place_in_library(f, docs_dir)
        if did_copy:
            copied.append(target.name)

    registry = registry or DocRegistry()
    results = ingest_directory(
        documents_dir=docs_dir, registry=registry, store=store,
        force=False, build_graph=False, verbose=False,
    )
    errors = [{"path": r.path, "error": r.error} for r in results if r.error]

    manifest = sync_manifest(docs_dir, registry)

    return {
        "ok": True,
        "source": prev["source"],
        "target": prev["target"],
        "copied": copied,
        "copied_count": len(copied),
        "scanned_count": prev["file_count"],
        "ingest_errors": errors,
        "documents": registry.count(),
        "manifest": manifest["path"],
        "manifest_new_entries": manifest["added"],
    }
