"""写工具（add_document / add_tags / save_qa / rebuild_graph / delete_document）。

⚠️ 【硬约束】和只读工具一样：不重写检索/建边逻辑。
   全部走 retrieval 已暴露的入口：
     · retrieval.ingest.ingest_file()      → 入库（切分 + 向量化 + 注册表）
     · retrieval.ingest._update_graph()    → 建边（增量 or 按 10% 阈值全量）
     · retrieval.registry.DocRegistry      → 改 tag / 查 path
     · retrieval.backend.delete_document() → 删文档（四处痕迹）
     · retrieval.qa_docs.*                 → 存问答
     · retrieval.doc_graph.build_edges()   → 全量重建

⚠️ 【顺序是硬约束 —— 错了会静默丢语义边】
   语义边是 build_edges_for_doc 拿【每个 tag 当检索种子】建的。
   所以必须：先入库（不建边）→ 再写 tag → 最后建边。
   反过来（先建边再写 tag）的话，建边时 tag 还是空的 → 0 条语义边，
   而返回值看起来一切正常。

⚠️ docstring 是给模型看的（英文）；注释是给开发者看的（中文）。
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import config
from mcp_server import sessions
from mcp_server.concurrency import AGENT_LOCK

# ── 路径白名单 ────────────────────────────────────────────
_DENY_PART = re.compile(
    r"(\A\.env)|(\.(key|pem|pfx|p12|keystore|jks)\Z)|(\Aid_rsa)|(\A\.git\Z)|(\A\.ssh\Z)",
    re.IGNORECASE,
)
"""拒绝入库的路径片段 —— 密钥 / 私钥 / VCS 目录。

⚠️ 这一条【不能靠 user_confirmed 绕过】：用户确认的是"要不要把这个文件加进
   知识库"，不是"要不要把你的 API key 送进向量库然后在检索里被喂给 LLM"。
"""


def _doc_roots() -> list[Path]:
    """允许直接入库的根目录。

    默认只有 DOCUMENTS_DIR（当前知识库的文档目录）；
    想多放几个目录用 MCP_DOC_ROOTS（os.pathsep 分隔）。
    """
    roots = [config.DOCUMENTS_DIR.resolve()]
    for p in (os.getenv("MCP_DOC_ROOTS") or "").split(os.pathsep):
        p = p.strip()
        if p:
            roots.append(Path(p).expanduser().resolve())
    return roots


def _denied(path: Path) -> str | None:
    for part in path.parts:
        if _DENY_PART.match(part):
            return part
    return None


def _under(path: Path, roots: list[Path]) -> bool:
    try:
        rp = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            rp.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _place_in_library(src: Path, docs_dir: Path) -> tuple[Path, bool]:
    """把库外文件复制进 DOCUMENTS_DIR。返回 (目标路径, 是否复制了)。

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


def _to_rel(path: str) -> str:
    """把用户给的路径归一化成注册表里的形式（相对 DOCUMENTS_DIR，正斜杠）。"""
    p = Path(path).expanduser()
    docs_dir = config.DOCUMENTS_DIR.resolve()
    if p.is_absolute():
        try:
            return str(p.resolve().relative_to(docs_dir)).replace("\\", "/")
        except ValueError:
            return str(p).replace("\\", "/")
    return str(p).replace("\\", "/")


def _candidates(registry, needle: str) -> list[dict]:
    """给"没精确匹配上"时的人肉确认用 —— 只给候选，【不自动选】。"""
    if not needle:
        return []
    name = Path(needle).name.lower()
    stem = Path(needle).stem.lower()
    out: list[dict] = []
    for d in registry.list_all():
        p = Path(d["path"]).name.lower()
        t = (d.get("title") or "").lower()
        if name in p or (stem and (stem in p or stem in t)):
            out.append(
                {
                    "doc_id": d["doc_id"],
                    "title": d.get("title", ""),
                    "path": d["path"],
                    "tags": d.get("tags") or [],
                }
            )
        if len(out) >= 5:
            break
    return out


# ══════════════════════════════════════════════════════════
# 工具 1：add_document
# ══════════════════════════════════════════════════════════
def add_document(
    path: str,
    tags: list[str] | None = None,
    user_confirmed: bool = False,
) -> dict:
    """Add a file to the user's document library and give it tags.

    The file is chunked, embedded and indexed; its tags are then used as retrieval
    seeds to build its edges in the document graph.

    Path handling
    - A file already inside the library's document folder is indexed in place.
    - A file anywhere else is COPIED into the document folder first. Because that
      writes into the user's folder, it requires explicit approval: the first call
      returns status="needs_confirmation" and does nothing. Tell the user the
      resolved path, and only call again with user_confirmed=True after they
      agree. Do not set user_confirmed=True on their behalf.
    - Files that look like secrets or VCS internals (.env, *.key, *.pem, id_rsa,
      .git/, .ssh/) are refused outright and cannot be confirmed past.

    Already in the library
    - If the file is already indexed, this returns status="already_exists" and
      changes NOTHING. To change its tags, call add_tags instead.

    Args:
        path: Absolute path to the file. Supported formats: .md, .txt, .pdf.
        tags: Tags to attach, merged with any tags in the file's frontmatter.
            Tags are the only input to semantic edge building — an untagged
            document ends up isolated in the graph.
        user_confirmed: Set True ONLY after the user has explicitly approved
            copying a file that lies outside the document folder.

    Returns:
        dict: {status, ...}. status is one of "added" / "already_exists" /
            "needs_confirmation" / "error".
    """
    with AGENT_LOCK:
        return _add_document(path, tags, user_confirmed)


def _add_document(path: str, tags, user_confirmed: bool) -> dict:
    from retrieval.backend import get_store
    from retrieval.ingest import RESERVED_NAMES, SUPPORTED_SUFFIXES, _update_graph, ingest_file
    from retrieval.registry import DocRegistry

    src = Path(path).expanduser()
    if not src.is_absolute():
        src = Path.cwd() / src
    try:
        src = src.resolve()
    except OSError as exc:
        return {"status": "error", "error": f"Cannot resolve path {path!r}: {exc}"}

    if not src.is_file():
        return {"status": "error", "error": f"Not a file: {src}"}

    hit = _denied(src)
    if hit:
        return {
            "status": "error",
            "error": (
                f"Refused: {hit!r} looks like a secret or VCS internal. "
                "This cannot be overridden with user_confirmed."
            ),
        }
    if src.suffix.lower() not in SUPPORTED_SUFFIXES:
        return {
            "status": "error",
            "error": f"Unsupported format {src.suffix!r}. Supported: "
            + ", ".join(sorted(SUPPORTED_SUFFIXES)),
        }
    if src.name.lower() in RESERVED_NAMES:
        return {"status": "error", "error": f"{src.name} is reserved by DocMind."}

    docs_dir = config.DOCUMENTS_DIR.resolve()
    roots = _doc_roots()
    if not _under(src, roots) and not user_confirmed:
        return {
            "status": "needs_confirmation",
            "path": str(src),
            "allowed_roots": [str(r) for r in roots],
            "reason": (
                "The file is outside the library's document folder. Adding it "
                "would COPY it into that folder."
            ),
            "next_step": (
                "Show the user this path and ask whether to add it. Only after "
                "they agree, call add_document again with user_confirmed=True."
            ),
        }

    # ── 落位：已在 DOCUMENTS_DIR 里就原地入库，否则复制进来 ──
    copied = False
    if _under(src, [docs_dir]):
        target = src
    else:
        target, copied = _place_in_library(src, docs_dir)
    rel = str(target.relative_to(docs_dir)).replace("\\", "/")

    registry = DocRegistry()
    existing = registry.find_by_path(rel)
    if existing:
        row = registry.get(existing) or {}
        return {
            "status": "already_exists",
            "doc_id": existing,
            "title": row.get("title", ""),
            "path": rel,
            "tags": row.get("tags") or [],
            "next_step": (
                "Nothing was changed. To change its tags, call add_tags with "
                "this doc_id."
            ),
        }

    store = get_store()
    # ⚠️ build_graph=False —— 先不建边，等 tag 写完再建（顺序错了会静默丢边）
    result = ingest_file(
        target, documents_dir=docs_dir, registry=registry, store=store,
        force=False, build_graph=False,
    )
    if result.error:
        return {"status": "error", "error": result.error, "path": rel}
    if result.skipped or not result.doc_id:
        return {"status": "already_exists", "path": rel,
                "next_step": "Nothing was changed. Use add_tags to change tags."}

    doc_id = result.doc_id
    row = registry.get(doc_id) or {}
    before = list(row.get("tags") or [])
    wanted = [t.strip() for t in (tags or []) if t and t.strip()]
    merged = list(dict.fromkeys(before + wanted))
    if merged != before:
        registry.update_tags(doc_id, merged)

    # ── 最后建边：走和 GUI 同一条 _update_graph（增量 or 按 10% 阈值全量）──
    stats = _update_graph(
        registry, [doc_id], documents_dir=docs_dir, store=store, verbose=False
    )

    return {
        "status": "added",
        "doc_id": doc_id,
        "title": result.title,
        "path": rel,
        "copied_into_library": copied,
        "tags": merged,
        "tags_added": [t for t in wanted if t not in before],
        "n_parents": result.n_parents,
        "n_children": result.n_children,
        "edges": {
            "link": stats.get("link", 0),
            "sem": stats.get("sem", 0),
            "mode": stats.get("mode"),
        },
        "library": {
            "documents": registry.count(),
            "new_since_last_full_rebuild": registry.count_new(),
        },
    }


# ══════════════════════════════════════════════════════════
# 工具 2：add_tags
# ══════════════════════════════════════════════════════════
def add_tags(
    tags: list[str],
    doc_id: str | None = None,
    path: str | None = None,
) -> dict:
    """Append tags to a document already in the library, then rebuild its edges.

    Tags are APPENDED, never replaced: existing tags are kept and duplicates are
    dropped. The new tags are immediately used as retrieval seeds to rebuild that
    document's semantic edges, so the graph reflects the change right away.

    Identifying the document
    - Pass doc_id (from list_documents / search_documents) whenever you have it.
    - Otherwise pass path. It must match the document's path in the library
      EXACTLY. If it does not, this returns status="not_found" with a few
      candidates and changes nothing — show the candidates to the user, ask which
      document they mean, then call again with that doc_id. Do not guess.

    Args:
        tags: Tags to append. Must be non-empty.
        doc_id: The document's id. Preferred over path.
        path: The document's path in the library. Used only when doc_id is absent.

    Returns:
        dict: {status, ...}. status is one of "updated" / "no_change" /
            "not_found" / "error".
    """
    with AGENT_LOCK:
        return _add_tags(tags, doc_id, path)


def _add_tags(tags, doc_id, path) -> dict:
    from retrieval.backend import get_store
    from retrieval.ingest import _update_graph
    from retrieval.registry import DocRegistry

    wanted = [t.strip() for t in (tags or []) if t and t.strip()]
    if not wanted:
        return {"status": "error", "error": "tags is empty — nothing to add."}

    registry = DocRegistry()
    target_id = None
    matched_by = None
    if doc_id:
        if registry.get(doc_id):
            target_id, matched_by = doc_id, "doc_id"
    if target_id is None and path:
        found = registry.find_by_path(_to_rel(path))
        if found:
            target_id, matched_by = found, "path"

    if target_id is None:
        return {
            "status": "not_found",
            "reason": "No document matched exactly.",
            "doc_id": doc_id,
            "path": path,
            "candidates": _candidates(registry, path or doc_id or ""),
            "next_step": (
                "Do not guess. Show the candidates to the user, ask which document "
                "they mean, then call add_tags again with its doc_id."
            ),
        }

    row = registry.get(target_id) or {}
    before = list(row.get("tags") or [])
    added = [t for t in wanted if t not in before]
    if not added:
        return {
            "status": "no_change",
            "doc_id": target_id,
            "title": row.get("title", ""),
            "tags": before,
            "reason": "Every requested tag is already present.",
        }

    merged = list(dict.fromkeys(before + added))
    registry.update_tags(target_id, merged)

    # ⚠️ 改完 tag 必须重建这篇的语义边 —— 否则新 tag 不产生任何边。
    #    注意【不标 is_new】：图结构已经就地更新了，不该再去触发全量重建。
    stats = _update_graph(
        registry, [target_id], documents_dir=config.DOCUMENTS_DIR,
        store=get_store(), verbose=False,
    )

    return {
        "status": "updated",
        "doc_id": target_id,
        "title": row.get("title", ""),
        "matched_by": matched_by,
        "tags_before": before,
        "tags_added": added,
        "tags": merged,
        "edges": {
            "link": stats.get("link", 0),
            "sem": stats.get("sem", 0),
            "mode": stats.get("mode"),
        },
    }


# ══════════════════════════════════════════════════════════
# 工具 3：save_qa
# ══════════════════════════════════════════════════════════
def save_qa(session_id: str, title: str | None = None) -> dict:
    """Save a conversation as a QA document in the library.

    The conversation is rewritten into a structured document and indexed like any
    other document, so later questions can retrieve the answer directly instead of
    re-deriving it from the source material. QA documents carry no tags; they are
    linked to the source documents the answer actually cited.

    Use it when the user asks to keep this exchange ("save this", "remember this
    answer"). The session must already contain at least one exchange — call ask
    first; it returns the session_id.

    This is NOT idempotent: calling it twice for the same session saves two QA
    documents. Check whether the user really wants another copy.

    Args:
        session_id: The id returned by ask.
        title: Optional title. Defaults to the first user message, truncated.

    Returns:
        dict: {status, doc_id, title, path, qa_edges, cited_doc_ids, ...}.
            status is "saved" or "error".
    """
    with AGENT_LOCK:
        return _save_qa(session_id, title)


def _thread_messages(thread_id: str) -> list[tuple[str, str]]:
    """从 checkpointer 读出这条线程的消息链 —— [(role, content), ...]。

    ⚠️ 补一处：老数据里 agent 的追问不在 messages 通道（interrupt 丢掉了），
       它在 channel_values['clarification_question'] 里 —— 补进来，
       否则存下来的 QA 会缺"agent 问过什么"。
    """
    import chat_core

    try:
        graph = chat_core.get_graph()
        state = graph.get_state({"configurable": {"thread_id": thread_id}})
    except Exception:  # noqa: BLE001
        return []
    vals = getattr(state, "values", None) or {}

    out: list[tuple[str, str]] = []
    for m in vals.get("messages") or []:
        role = "user" if type(m).__name__ == "HumanMessage" else "assistant"
        content = str(getattr(m, "content", "") or "")
        if content.strip():
            out.append((role, content))

    q = str(vals.get("clarification_question") or "").strip()
    if q and not any(r == "assistant" and q[:40] in c for r, c in out):
        at = 0
        for i, (r, _) in enumerate(out):
            if r == "user":
                at = i + 1
        out.insert(at, ("assistant", q))
    return out


def _save_qa(session_id: str, title: str | None) -> dict:
    from llm import build_model
    from retrieval.qa_docs import ChatMessage, save_qa_doc, source_doc_ids, summarize_chat

    row = sessions.get(session_id)
    if not row:
        return {
            "status": "error",
            "error": f"Unknown session_id {session_id!r}. Call ask first — it "
            "returns a session_id.",
        }
    thread_id = row["thread_id"]

    msgs = _thread_messages(thread_id)
    if not msgs:
        return {
            "status": "error",
            "error": "This session has no messages to save yet.",
        }

    chat = [
        ChatMessage(index=i, role=r, content=c, preview=c.replace("\n", " ")[:60])
        for i, (r, c) in enumerate(msgs)
    ]
    body = summarize_chat(chat, build_model())

    # ⚠️ 优先用【这一轮真正引用过的】doc_id（ask 存下来的）；
    #    没有才退回"轨迹 + 正文反查"的兜底路径（召回级，有噪声）。
    cited = sessions.get_last_sources(session_id)
    notes: list[str] = []
    if not cited:
        cited, notes = source_doc_ids(
            thread_id, [c for r, c in msgs if r == "user"], body
        )

    t = (title or "").strip()
    if not t:
        for r, c in msgs:
            if r == "user":
                t = c.replace("\n", " ").strip()[:30]
                break
    t = t or "Saved conversation"

    result = save_qa_doc(
        title=t, body=body, tags=[], thread_id=thread_id, source_doc_ids=cited
    )
    if not result.get("ok"):
        return {"status": "error", "error": result.get("error", "save failed")}

    return {
        "status": "saved",
        "doc_id": result.get("doc_id"),
        "title": result.get("title"),
        "path": result.get("path"),
        "qa_edges": result.get("edges"),
        "cited_doc_ids": cited,
        "citation_source": "ask" if not notes else "fallback",
        "notes": notes,
        "warning": "Not idempotent — calling again saves another QA document.",
    }


# ══════════════════════════════════════════════════════════
# 工具 4：rebuild_graph
# ══════════════════════════════════════════════════════════
def rebuild_graph() -> dict:
    """Rebuild the whole document graph from scratch.

    Normally you do NOT need this: adding a document already rebuilds that
    document's edges, and DocMind triggers a full rebuild on its own once newly
    added documents reach 10% of the library. Call this only when the user
    explicitly asks to refresh / rebuild the document graph, or right after a
    bulk import outside DocMind.

    It recomputes explicit-link and semantic edges for every document. QA edges
    are preserved. Cost grows with the number of tags; on a large library it can
    take minutes.

    Returns:
        dict: {status: "rebuilt", documents, edges: {link, sem, qa}}.
    """
    with AGENT_LOCK:
        from retrieval.backend import get_store
        from retrieval.doc_graph import build_edges, get_graph
        from retrieval.registry import DocRegistry

        registry = DocRegistry()
        stats = build_edges(
            registry, get_graph(), config.DOCUMENTS_DIR,
            semantic=True, store=get_store(),
        )
        return {
            "status": "rebuilt",
            "documents": registry.count(),
            "edges": {
                "link": stats.get("link", 0),
                "sem": stats.get("sem", 0),
                "qa": stats.get("qa", 0),
            },
        }


# ══════════════════════════════════════════════════════════
# 工具 5：delete_document
# ══════════════════════════════════════════════════════════
def delete_document(
    doc_id: str | None = None,
    title: str | None = None,
    user_confirmed: bool = False,
) -> dict:
    """Delete one document from the library.

    Removes the registry row, the parent chunks, the vectors and the graph edges.
    The source file on disk is NOT removed — mention this to the user, because a
    later import run would index it again.

    Identifying the document
    - Pass doc_id when you have it (from list_documents or search_documents).
    - Otherwise pass title. It must match a document title exactly (the file name
      with or without its extension also works). The result is one of:
        · exactly one match  -> that document
        · no match           -> status="not_found" with candidates; nothing changes
        · several matches    -> status="ambiguous" listing them; nothing changes
      In the last two cases, show the candidates to the user, ask which document
      they mean, and call again with that doc_id. Do not guess.

    Confirmation
    - Deletion is irreversible, so the first call returns
      status="needs_confirmation" with the document's details and deletes
      nothing. Show those details to the user and call again with
      user_confirmed=True only after they agree. Do not set it on their behalf.

    Args:
        doc_id: The document's id. Takes precedence over title.
        title: The document's title, used when doc_id is absent.
        user_confirmed: Set True ONLY after the user has approved this deletion.

    Returns:
        dict: {status, ...}. status is one of "deleted" / "needs_confirmation" /
            "not_found" / "ambiguous" / "error".
    """
    with AGENT_LOCK:
        return _delete_document(doc_id, title, user_confirmed)


def _match_by_title(registry, title: str) -> list[dict]:
    """按标题找【所有】精确匹配。

    ⚠️ 不用 registry.find_by_title() —— 它的 SQL 是 `WHERE title = ? LIMIT 1`，
       重名时静默挑第一个。删文档不能这样：必须把重名的全列出来让人选。
    """
    from pathlib import Path as _P

    t = title.strip()
    out = []
    for d in registry.list_all():
        if t in (d.get("title"), d.get("path"), _P(d["path"]).stem):
            out.append(d)
    return out


def _brief(d: dict) -> dict:
    """给用户看的确认信息。"""
    return {
        "doc_id": d.get("doc_id"),
        "title": d.get("title", ""),
        "path": d.get("path", ""),
        "format": d.get("format", ""),
        "char_len": d.get("char_len", 0),
        "n_parents": d.get("n_parents", 0),
        "n_children": d.get("n_children", 0),
        "tags": d.get("tags") or [],
    }


def _delete_document(doc_id, title, user_confirmed: bool) -> dict:
    from retrieval.backend import delete_document as _delete
    from retrieval.registry import DocRegistry

    if not doc_id and not title:
        return {
            "status": "error",
            "error": "Provide doc_id or title — nothing to identify the document.",
        }

    registry = DocRegistry()

    # ── 定位 ──
    if doc_id:
        row = registry.get(doc_id)
        if not row:
            return {
                "status": "not_found",
                "reason": f"No document with doc_id {doc_id!r}.",
                "candidates": _candidates(registry, doc_id),
                "next_step": "Show the candidates to the user and ask which one.",
            }
        matched_by = "doc_id"
    else:
        hits = _match_by_title(registry, title)
        if not hits:
            return {
                "status": "not_found",
                "reason": f"No document titled {title!r}.",
                "title": title,
                "candidates": _candidates(registry, title),
                "next_step": (
                    "Do not guess. Show the candidates to the user, ask which "
                    "document they mean, then call again with its doc_id."
                ),
            }
        if len(hits) > 1:
            return {
                "status": "ambiguous",
                "reason": f"{len(hits)} documents match {title!r} exactly.",
                "title": title,
                "matches": [_brief(d) for d in hits],
                "next_step": (
                    "Show these to the user, ask which one to delete, then call "
                    "again with its doc_id."
                ),
            }
        row = hits[0]
        doc_id = row["doc_id"]
        matched_by = "title"

    # ── 确认 ──
    if not user_confirmed:
        return {
            "status": "needs_confirmation",
            "matched_by": matched_by,
            "document": _brief(row),
            "will_remove": ["registry row", "parent chunks", "vectors", "graph edges"],
            "will_not_remove": [
                "the source file on disk — a later import run would index it again"
            ],
            "next_step": (
                "Show the user this document and ask whether to delete it. Only "
                "after they agree, call delete_document again with the same "
                "doc_id and user_confirmed=True."
            ),
        }

    # ── 真删 ──
    res = _delete(doc_id)
    if not res.get("ok"):
        return {"status": "error", **res}
    return {
        "status": "deleted",
        "matched_by": matched_by,
        "document": _brief(row),
        "removed": res.get("removed", {}),
        "note": "The source file on disk was NOT deleted.",
    }


# ══════════════════════════════════════════════════════════
# 工具 6：add_folder —— 从零建库
# ══════════════════════════════════════════════════════════
def add_folder(path: str, user_confirmed: bool = False) -> dict:
    """Build a knowledge base from a folder: copy its documents in and index them.

    This is the fast way to start a library. It does three things:
      1. copies every supported file (.md / .txt / .pdf) from `path` into the
         library's document folder, FLAT (no subdirectories) — so documents are
         never scattered across folders;
      2. indexes them (chunk + embed + registry);
      3. writes a `tags.md` manifest in the document folder listing every file
         with its tags left blank (pre-filled when the document already has tags).

    It does NOT build graph edges — tags are the only input to semantic edge
    building, and they are still blank.

    Because it copies files into the user's library, the first call returns
    status="needs_confirmation" with the file list and does nothing. Show the
    list to the user, and call again with user_confirmed=True only after they
    agree. Do not set it on their behalf.

    Next step for the user: fill in the tags in tags.md, then call apply_tags.
    Tell them the manifest path returned here.

    Args:
        path: Path to the folder to import. Absolute, or relative to the server's
            working directory.
        user_confirmed: Set True ONLY after the user has approved the copy.

    Returns:
        dict: {status, ...}. status is "added" / "needs_confirmation" / "error".
    """
    with AGENT_LOCK:
        return _add_folder(path, user_confirmed)


def _add_folder(path: str, user_confirmed: bool) -> dict:
    from retrieval.backend import get_store
    from retrieval.folder_import import import_folder, preview_import

    prev = preview_import(path)
    if not prev.get("ok"):
        return {"status": "error", "error": prev["error"]}

    if not user_confirmed:
        files = prev["files"]
        return {
            "status": "needs_confirmation",
            "source": prev["source"],
            "target": prev["target"],
            "file_count": prev["file_count"],
            "total_bytes": prev["total_bytes"],
            "files": files[:20],
            "files_truncated": len(files) > 20,
            "reason": (
                "These files will be COPIED into the library's document folder "
                "(flat, no subdirectories)."
            ),
            "next_step": (
                "Show the user the source, target and file list, and ask whether "
                "to import. Only after they agree, call add_folder again with "
                "user_confirmed=True."
            ),
        }

    res = import_folder(path, store=get_store())
    if not res.get("ok"):
        return {"status": "error", "error": res["error"]}

    return {
        "status": "added",
        "source": res["source"],
        "target": res["target"],
        "copied": res["copied"],
        "copied_count": res["copied_count"],
        "ingest_errors": res["ingest_errors"],
        "documents": res["documents"],
        "manifest": res["manifest"],
        "manifest_new_entries": res["manifest_new_entries"],
        "next_step": (
            "Tags are still blank, so no graph edges were built. Ask the user to "
            f"fill in the tags in {res['manifest']}, then call apply_tags."
        ),
    }


# ══════════════════════════════════════════════════════════
# 工具 7：apply_tags —— 按 tags.md 批量打 tag
# ══════════════════════════════════════════════════════════
def apply_tags() -> dict:
    """Apply the tags the user filled into tags.md, then rebuild the affected edges.

    Reads `tags.md` in the library's document folder (written by add_folder) and,
    for every file whose tag list is not blank, REPLACES that document's tags with
    exactly what the manifest says. Files left blank are skipped, so an unfinished
    manifest never wipes existing tags.

    For the documents whose tags changed, their old semantic edges are dropped and
    rebuilt from the new tags — the same thing the GUI's /tag command does.

    Call it after the user says they have filled in tags.md. If the manifest does
    not exist, run add_folder first.

    Returns:
        dict: {status, updated, unchanged, blank, unresolved, ambiguous,
            unparsed, edges}. `unresolved` lists manifest entries with no matching
            document, and `unparsed` lists lines that could not be parsed — report
            both to the user instead of guessing.
    """
    with AGENT_LOCK:
        from retrieval.backend import get_store
        from retrieval.doc_graph import get_graph
        from retrieval.registry import DocRegistry
        from retrieval.tags_manifest import apply_manifest, manifest_path

        path = manifest_path()
        if not path.exists():
            return {
                "status": "error",
                "error": f"No manifest at {path}. Call add_folder first — it "
                "writes tags.md.",
            }

        try:
            res = apply_manifest(
                registry=DocRegistry(), graph=get_graph(), store=get_store()
            )
        except FileNotFoundError as exc:
            return {"status": "error", "error": str(exc)}

        return {
            "status": "applied",
            "updated_count": len(res["updated"]),
            "updated": res["updated"],
            "unchanged": res["unchanged"],
            "blank": res["blank"],
            "unresolved": res["unresolved"],
            "ambiguous": res["ambiguous"],
            "unparsed": res["unparsed"],
            "edges": res["edges"],
            "next_step": (
                "If unresolved or unparsed is non-empty, show those entries to the "
                "user and ask how to fix them — do not guess."
            ),
        }


# ── 注册 ──────────────────────────────────────────────────
def register_write_tools(mcp) -> None:
    """把写工具注册到 MCP server 上。

    ⚠️ annotations 是给【客户端】看的元数据（不是给模型的 prompt）：
       客户端可以据此决定要不要在执行前弹确认。
       ⚠️ 字段是 snake_case（read_only_hint / destructive_hint / idempotent_hint）。
    """
    from mcp.types import ToolAnnotations

    mcp.add_tool(
        add_document,
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True
        ),
    )
    mcp.add_tool(
        add_tags,
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True
        ),
    )
    mcp.add_tool(
        save_qa,
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=False
        ),
    )
    # ⚠️ rebuild_graph 会先清空边表再重算 —— 中途失败会丢边，所以标 destructive
    mcp.add_tool(
        rebuild_graph,
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, idempotent_hint=True
        ),
    )
    mcp.add_tool(
        delete_document,
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, idempotent_hint=True
        ),
    )
    # ⚠️ add_folder 复制文件进库（不删东西）→ 不标 destructive
    mcp.add_tool(
        add_folder,
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True
        ),
    )
    mcp.add_tool(
        apply_tags,
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True
        ),
    )
