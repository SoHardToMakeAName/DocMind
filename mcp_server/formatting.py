"""把 DocMind 的内部结构翻译成「给 MCP 客户端看的」结构。

⚠️ 【为什么要单独一层】
MCP 客户端（Claude Code）看到的就是最终产物，所以这里的字段命名、
长度上限、冗余剔除都要站在「客户端的上下文预算」上考虑：
  · 太长 → 撑爆客户端的上下文窗口
  · 太杂 → Claude 分不清哪个是结论哪个是原始材料

【边界】纯函数，不 import agent / retrieval，不碰状态。
"""

from __future__ import annotations

MAX_HIT_CHARS = 1200
"""检索片段的正文上限。

⚠️ 父块全文本身就有上限（config.PARENT_FULL_CHARS = 800），
   但「命中的子块片段」（text_is_full=False）也可能很长 —— 统一截一下。
"""

MAX_SNIPPET_CHARS = 300
"""命中片段（引用依据）的上限。"""

MAX_TITLE_CHARS = 200
"""标题上限（有些文档标题是一整行正文）。"""


def _clip(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit]


def hit_to_dict(hit: dict) -> dict:
    """retrieval.backend.retrieve_local 的命中 → MCP 返回结构。

    字段：
      doc_id / title / section_path / page_no / score
      parent_id      ← 拿去调 get_document(doc_id) 或定位父块
      text           ← 材料正文（可能被截断，text_is_full 说的是"本来是不是全文"）
      snippet        ← 命中的那个子块（引用的具体依据）
    """
    text = hit.get("text") or ""
    return {
        "doc_id": hit.get("doc_id") or "",
        "title": _clip(hit.get("doc_title") or "", MAX_TITLE_CHARS),
        "section_path": hit.get("section_path") or "",
        "page_no": hit.get("page_no"),
        "score": round(float(hit.get("score") or 0.0), 4),
        "parent_id": hit.get("parent_id") or "",
        "text": _clip(text, MAX_HIT_CHARS),
        "text_is_full": bool(hit.get("text_is_full")),
        "text_truncated": len(text) > MAX_HIT_CHARS,
        "snippet": _clip(hit.get("snippet") or "", MAX_SNIPPET_CHARS),
        "n_matched": hit.get("n_matched") or 1,
    }


def web_hit_to_dict(hit: dict) -> dict:
    """retrieval.backend.search_web_tavily 的命中 → MCP 返回结构。"""
    text = hit.get("text") or hit.get("snippet") or ""
    return {
        "title": _clip(hit.get("doc_title") or "", MAX_TITLE_CHARS),
        "url": hit.get("url") or hit.get("section_path") or "",
        "score": round(float(hit.get("score") or 0.0), 4),
        "text": _clip(text, MAX_HIT_CHARS),
        "text_truncated": len(text) > MAX_HIT_CHARS,
    }


def trim_sources(items: list[dict]) -> list[dict]:
    """chat_core._fmt_sources 的产物 → 适合给客户端的来源清单。

    ⚠️ 为什么要再裁一层：
      · _fmt_sources 在评测模式下会带上 "text"（父块全文）——
        那可能几万字，直接塞给客户端会撑爆上下文
      · 客户端需要的是「哪个 S 号 → 哪篇文档」这个映射，正文自己会去取
    """
    out = []
    for it in items or []:
        row = {
            "id": it.get("id", ""),
            "doc_id": it.get("doc_id", ""),
            "title": _clip(it.get("title") or "", MAX_TITLE_CHARS),
            "kind": it.get("kind", ""),
            "path": it.get("path") or "",
            "page": it.get("page"),
            "snippet": _clip(it.get("snippet") or "", MAX_SNIPPET_CHARS),
        }
        out.append(row)
    return out


def doc_meta(meta: dict) -> dict:
    """DocRegistry.get 的行 → 干净的元信息。"""
    return {
        "doc_id": meta.get("doc_id", ""),
        "title": _clip(meta.get("title") or "", MAX_TITLE_CHARS),
        "path": meta.get("path") or "",
        "format": meta.get("format") or "",
        "char_len": meta.get("char_len", 0),
        "n_parents": meta.get("n_parents", 0),
        "n_children": meta.get("n_children", 0),
        "tags": meta.get("tags") or [],
        "ingested_at": meta.get("ingested_at", 0),
    }
