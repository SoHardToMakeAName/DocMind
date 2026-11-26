"""文档解析层 —— 把三种格式统一成「一串 section」。

【为什么先切 section 再切父块】
section 是**身份单元**（引用路径、图上的归属），父块是**上下文单元**（喂给 LLM）。
两者分开，才能同时拿到"引用路径干净"和"上下文不碎"。

【三种格式的 section 边界】
  md  : 按 H1/H2/H3 切 → section_path = "A > B"（祖先链）
  pdf : 按页标记切   → section_path = "p.3"，page_no = 3
  txt : 不切         → section_path = 文件名

⚠️ pdf 的页标记确切格式是 `--- end of page.page_number=N ---`
   （f-string 的 `=` 说明符会把表达式原文一起打印，所以中间多一个 `page.`）
   写成 `page_number=N` 会一页都切不出来。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import config

# ── 页标记 ────────────────────────────────────────────────
PAGE_MARKER_RE = re.compile(
    r"^---\s*end of page\.page_number=(\d+)\s*---[ \t]*$", re.MULTILINE
)
"""PDF → markdown 的页分隔标记。⚠️ 注意 `page.page_number=` 中间那个 `page.`"""

# ── frontmatter ───────────────────────────────────────────
FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*\n", re.DOTALL)


@dataclass
class Section:
    """一个逻辑章节。"""

    path: str
    """section 路径。md = "A > B"；pdf = "p.3"；txt = 文件名"""

    text: str
    page_no: int | None = None


@dataclass
class ParsedDoc:
    """解析结果。"""

    path: Path
    title: str
    fmt: str
    char_len: int
    sections: list[Section] = field(default_factory=list)
    frontmatter: dict = field(default_factory=dict)
    """YAML frontmatter（title/tags/created…）。给图搜索路径用（机制②建 tag 边）。"""


# ═══════════════════════════════════════════════════════════
# 对外入口
# ═══════════════════════════════════════════════════════════
def parse_file(path: Path) -> ParsedDoc:
    """按扩展名解析。"""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".md":
        return _parse_md(path)
    if suffix == ".txt":
        return _parse_txt(path)
    raise ValueError(f"不支持的格式：{suffix}（支持 .md / .txt / .pdf）")


def parse_text(path: Path, text: str) -> ParsedDoc:
    """解析已经拿到文本的 md（切分阶段复用）。"""
    return _parse_md(path, text)


# ═══════════════════════════════════════════════════════════
# 各格式实现
# ═══════════════════════════════════════════════════════════
def _parse_md(path: Path, text: str | None = None) -> ParsedDoc:
    """md：剥 frontmatter → 按 H1/H2/H3 切 section。"""
    if text is None:
        text = path.read_text(encoding="utf-8", errors="replace")

    frontmatter, body = _split_frontmatter(text)

    # 照抄参考实现：只切 H1/H2/H3，strip_headers=False（标题行保留在正文里）
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=list(config.HEADERS_TO_SPLIT_ON), strip_headers=False
    )
    docs = splitter.split_text(body)

    sections: list[Section] = []
    for doc in docs:
        content = (doc.page_content or "").strip()
        if not content:
            continue
        sections.append(Section(path=_section_path(doc.metadata, path.stem), text=content))

    if not sections:
        stripped = body.strip()
        if stripped:
            sections.append(Section(path=path.stem, text=stripped))

    return ParsedDoc(
        path=path,
        title=str(frontmatter.get("title") or path.stem),
        fmt="md",
        char_len=len(body),
        sections=sections,
        frontmatter=frontmatter,
    )


def _parse_txt(path: Path) -> ParsedDoc:
    """txt：不切，整个文件是一个 section。"""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    sections = [Section(path=path.stem, text=text)] if text else []
    return ParsedDoc(
        path=path,
        title=path.stem,
        fmt="txt",
        char_len=len(text),
        sections=sections,
    )


def _parse_pdf(path: Path) -> ParsedDoc:
    """pdf：pymupdf4llm 转 markdown → 按页标记切 section。

    section 边界 = **页**（转换后的 markdown 里没有标题可用）。
    但如果 PDF 自带目录（TOC），会给每一页额外标注它属于哪个章节 ——
    这样引用就能写成 `《CLIP.pdf》 > 3 Method > 3.2 Training (p.7)` 而不是
    光秃秃的 `p.7`。

    ⚠️ TOC 只做【标注】，不改变切分边界（页仍然是父块的切分单位）。
    """
    md = _pdf_to_markdown(path)
    page_paths = _pdf_page_paths(path) if config.PDF_USE_TOC else {}

    # 用带捕获组的 split：得到 [页1内容, "1", 页2内容, "2", …, 尾部空串]
    parts = PAGE_MARKER_RE.split(md)
    sections: list[Section] = []
    for i in range(0, len(parts) - 1, 2):
        page_no = int(parts[i + 1])
        content = parts[i].strip()
        if not content:
            continue  # 末尾那个空段（最后一页标记之后）直接丢掉
        # 有 TOC 用章节链，没有就退回 "p.N"
        section_path = page_paths.get(page_no) or f"p.{page_no}"
        sections.append(Section(path=section_path, text=content, page_no=page_no))

    return ParsedDoc(
        path=path,
        title=path.stem,
        fmt="pdf",
        char_len=len(md),
        sections=sections,
    )


# ═══════════════════════════════════════════════════════════
# PDF 目录（TOC）→ 每页的章节路径
# ═══════════════════════════════════════════════════════════
def _pdf_page_paths(path: Path) -> dict[int, str]:
    """读 PDF 内嵌目录，算出每一页属于哪个章节。

    返回 {页码: 章节祖先链}，比如 {7: "3 Method > 3.2 Training"}。
    没有目录的 PDF 返回空 dict（调用方退回 "p.N"）。

    ⚠️ 归属规则：**起始页 ≤ 该页 的最后一条 TOC 条目**说了算。
       同一页有多个小节开始时（LaTeX 常见），后开始的那个"接管"这一页 ——
       这是页级标注的固有精度损失（真要精确到半页，得按 TOC 的坐标切文本，
       复杂度上一个台阶，暂不做）。
    """
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            toc = doc.get_toc()  # [(level, title, page), …]
    except Exception:  # noqa: BLE001 —— 读不到目录就退回按页
        return {}

    if not toc:
        return {}

    # 给每条 TOC 算出它的祖先链（用栈处理层级）
    chains: list[tuple[int, str]] = []
    stack: list[tuple[int, str]] = []
    for level, title, page in toc:
        title = (title or "").strip()
        if not title or not page:
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        chains.append((page, " > ".join(t for _, t in stack)))

    if not chains:
        return {}

    # 按 (起始页, 原始顺序) 排好，然后每页取"最后一条起始页 ≤ 它"的
    chains.sort(key=lambda item: item[0])
    page_paths: dict[int, str] = {}
    idx = 0
    last_page = max(p for p, _ in chains)
    for page in range(1, last_page + 1):
        while idx < len(chains) and chains[idx][0] <= page:
            idx += 1
        if idx > 0:
            # 最后一条 TOC 之后的页也归它（idx-1 指向当前生效的那条）
            page_paths[page] = chains[idx - 1][1]
    return page_paths


# ═══════════════════════════════════════════════════════════
# 内部工具
# ═══════════════════════════════════════════════════════════
def _pdf_to_markdown(path: Path) -> str:
    """PDF → markdown，并缓存到 config.DOCUMENTS_MD_DIR（避免重复转换）。"""
    cache_dir = config.DOCUMENTS_MD_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (path.stem + ".md")
    if cache_path.exists() and cache_path.stat().st_mtime >= path.stat().st_mtime:
        return cache_path.read_text(encoding="utf-8", errors="replace")

    import pymupdf4llm

    md = pymupdf4llm.to_markdown(str(path), page_separators=True)
    # PDF 里可能有非法字节，不清洗的话后续 json 序列化会炸（surrogates not allowed）
    md = md.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="ignore")
    cache_path.write_text(md, encoding="utf-8")
    return md


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """剥掉 YAML frontmatter。"""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    body = text[match.end():]
    try:
        import yaml

        meta = yaml.safe_load(match.group(1)) or {}
        if not isinstance(meta, dict):
            meta = {}
    except Exception:  # noqa: BLE001 —— frontmatter 坏了不该让整篇解析失败
        meta = {}
    return meta, body


def _section_path(metadata: dict, fallback: str) -> str:
    """从 header metadata 拼 section 路径。

    参考实现的 `__merge_metadata` 会把**同名字段**用 " -> " 拼起来（那是给
    "合并后的父块"用的）。这里要的是**祖先链**，所以按 H1→H2→H3 顺序拼。
    """
    parts = []
    for _, level in config.HEADERS_TO_SPLIT_ON:
        value = metadata.get(level)
        if value:
            parts.append(str(value))
    return " > ".join(parts) if parts else fallback
