"""A 组 · 只读工具（ask / search_documents / list_documents / get_document / search_web）。

⚠️ 【硬约束】本模块【一行检索逻辑都不重写】。
   全部走 DocMind 已经暴露的入口：
     · chat_core.stream()                    → 完整问答流水线
     · retrieval.backend.retrieve_local()    → 本地混合检索（召回+精排+父块回溯）
     · retrieval.backend.list_documents()    → 文档清单
     · retrieval.backend.search_web_tavily() → Tavily 联网
     · retrieval.ingest.doc_full_text()      → 文档全文（从父块拼）
     · retrieval.registry.DocRegistry        → 文档元信息
   为什么：评测（100 条用例 / 200 次试验）测的正是这些入口，
   在这里重写一遍 = 线上跑的和评测测的不是一套，等于白测。

⚠️ 【docstring 是给模型看的，不是注释】
   SDK 会把 docstring 抽成 tools[].description 原样喂给宿主模型，
   和 agent/ 里的 prompt / Field(description=...) 是同一类东西。
   所以：docstring 和返回值里的说明用【英文】（项目约定），
   注释用中文（给开发者看）。
   参数含义必须写在 docstring 的 Args: 里 —— input_schema 里只有类型，
   没有说明（title 是 SDK 从变量名自动生成的）。
"""

from __future__ import annotations

from mcp_server import formatting, sessions
from mcp_server.concurrency import AGENT_LOCK

# ⚠️ 并发安全见 mcp_server/concurrency.py —— 读写工具共用 AGENT_LOCK。

_MAX_TOP_K = 20
_MAX_WEB_TOP_K = 10


# ── 工具 1：ask ───────────────────────────────────────────
def ask(question: str, session_id: str | None = None) -> dict:
    """Ask the user's personal document library — runs DocMind's full agent pipeline.

    Behind this tool is an agent that decides for itself whether to search the
    local documents, whether to search the web, and whether it must first ask the
    user a clarifying question. It then synthesises the retrieved material into an
    answer with citations.

    `status` has three possible values:
      - "answered": `answer` holds the answer text (with [[S1]]-style citation
        markers) and `sources` maps each marker to the document it came from.
        `sources` lists only the documents the answer actually cited, not
        everything that was retrieved.
      - "need_clarification": the agent needs information only the user has.
        `question` holds its question. Relay `question` to the user verbatim,
        then call ask again with the user's reply and the SAME session_id.
      - "error": `message` holds the reason.

    Which tool to use:
      - Use ask for anything that needs synthesis, reasoning, multi-hop lookup, or
        a conclusion drawn from the documents.
      - Use search_documents when you only want raw passages to read yourself.
      - When in doubt, prefer ask — clarification, web search and citation
        numbering are already handled inside it.

    Args:
        question: The question, in whatever language the user is writing in. Do
            not translate it into another language — retrieval runs against the
            documents as they were written.
        session_id: Conversation id. Do NOT pass it on the first call; the result
            returns one. Pass that same value on every later call so multi-turn
            context is preserved. After a need_clarification result, reuse the
            same session_id to continue.

    Returns:
        dict: {status, session_id, answer?, sources?, question?, message?, log?,
            duration_s?}
    """
    sid, thread_id = sessions.resolve(session_id)

    with AGENT_LOCK:
        try:
            events = list(_stream(question, thread_id))
        except Exception as exc:  # noqa: BLE001 —— 工具不能把异常甩给客户端
            return {
                "status": "error",
                "session_id": sid,
                "message": f"{type(exc).__name__}: {exc}",
            }

    answer = ""
    sources: list[dict] = []
    used = False
    log = ""
    duration = None

    for ev in events:
        kind = ev.get("kind")
        if kind == "error":
            return {
                "status": "error",
                "session_id": sid,
                "message": ev.get("content", ""),
            }
        if kind == "answer":
            # ⚠️ 追问和答案走【同一个 kind】，靠 clarify 标志区分
            #    （chat_core.py:248）—— 这里分流。
            if ev.get("clarify"):
                return {
                    "status": "need_clarification",
                    "session_id": sid,
                    "question": ev.get("content", ""),
                }
            answer = ev.get("content", "") or ""
        elif kind == "sources":
            sources = formatting.trim_sources(ev.get("items") or [])
            # ⚠️ used=False = 模型没给"用到的资料"清单，items 是检索到的全量，
            #    不能当"引用"用 —— save_qa 会退回兜底路径。
            used = bool(ev.get("used"))
        elif kind == "metadata":
            log = ev.get("log", "") or ""
            duration = ev.get("duration")

    if not answer:
        return {
            "status": "no_answer",
            "session_id": sid,
            "message": "The agent produced no answer for this turn.",
            "log": log,
        }

    # ⚠️ 记下【这一轮真正引用过的】doc_id —— save_qa 拿它建 qa 边
    #    （比"从轨迹/正文反查"的兜底路径准，GUI / CLI 也是这么做的）。
    #    清单缺失时写空列表而不是跳过 —— 否则上一轮残留的值会被这一轮的 save_qa 误用。
    sessions.set_last_sources(
        sid, [s.get("doc_id", "") for s in sources] if used else []
    )

    return {
        "status": "answered",
        "session_id": sid,
        "answer": answer,
        "sources": sources,
        "log": log,
        "duration_s": duration,
    }


def _stream(question: str, thread_id: str):
    """调 chat_core.stream —— 单独一层是为了把 import 延迟到真正需要时。

    ⚠️ chat_core.stream 已经把异常兜住并 yield 成 {"kind": "error"}，
       外面这层 try 只是防「get_graph() 建图失败」这种发生在 try 之前的错。
    """
    import chat_core

    return chat_core.stream(question, thread_id)


# ── 工具 2：search_documents ──────────────────────────────
def search_documents(query: str, top_k: int = 8) -> list[dict]:
    """Hybrid semantic + keyword search over the user's personal document library.

    Returns passages (parent-chunk level), not whole documents. Each hit carries a
    parent_id; call get_document when you need the full text.

    Which tool to use:
      - Use this when you want raw passages to read and reason over yourself.
      - Use ask when the question needs synthesis, reasoning, multi-hop lookup, or
        the conclusion the documents draw — ask decides what to search, how many
        rounds, whether to use the web, and whether to ask the user first.
      - When in doubt, prefer ask.

    Args:
        query: The search query. Use terms that actually appear in the documents
            and keep them in the documents' own language — do not translate.
        top_k: Maximum number of passages to return. Default 8, max 20. The result
            may contain FEWER than top_k: DocMind cuts the result set at a
            relevance cliff, by design, not by accident.

    Returns:
        list[dict]: Each hit has doc_id / title / score / parent_id / text /
            snippet and a few metadata fields.
    """
    from retrieval.backend import retrieve_local

    top_k = max(1, min(int(top_k or 8), _MAX_TOP_K))
    hits = retrieve_local(query, recall_k=max(20, top_k * 3), max_k=top_k)
    return [formatting.hit_to_dict(h) for h in hits]


# ── 工具 3：list_documents ────────────────────────────────
def list_documents(include_neighbors: bool = True) -> list[dict]:
    """List every document currently in the user's library.

    Use it for questions like "what documents do I have?", "is there anything
    about X in my library?" or "which notes are related to this one?". Each entry
    carries doc_id, title, format, length, parent/child chunk counts, tags, its
    degree in the document graph (degree = the number of distinct documents it is
    linked to, so it always equals len(neighbors); high-degree documents tend to
    be the user's core notes), and its one-hop neighbours.

    `neighbors` lists every document directly linked to this one, each with the
    kinds of link that connect them:
      - "link"  an explicit [[wiki-style]] reference in the text
      - "sem"   a semantic edge: the two documents are close in the retrieval
                space of one of this document's tags
      - "qa"    this document is a saved QA that cited the other one
    Neighbours are undirected, and one pair can be linked in several ways.

    This tool does NOT touch the vector store, so it keeps working while another
    DocMind process holds the Qdrant lock (search_documents does not).

    Args:
        include_neighbors: Include each document's `neighbors` list. Default True.
            Set False when you only need the inventory — on a large library the
            neighbour lists dominate the response.

    Returns:
        list[dict]: Each entry has doc_id / title / path / format / char_len /
            n_parents / n_children / tags / degree / neighbors / ingested_at.
    """
    from retrieval.backend import list_documents as _list_documents

    docs = _list_documents()
    if not include_neighbors:
        for d in docs:
            d.pop("neighbors", None)
    return docs


# ── 工具 4：get_document ──────────────────────────────────
def get_document(doc_id: str, max_chars: int = 4000, offset: int = 0) -> dict:
    """Fetch the full text and metadata of one document.

    Granularity is the difference from search_documents: search returns only the
    passages that matched, get_document returns the whole document.

    Use it when:
      - the user asks for a complete conclusion, the full text, or "what does this
        article actually say";
      - you need surrounding context that a matched passage alone does not give;
      - you want to quote or edit the document as a whole.

    Long documents can overflow your context, so the text is paginated: when
    has_more is true, call again with offset += returned_chars.

    Args:
        doc_id: Document id, taken from list_documents or search_documents results.
        max_chars: Maximum characters to return in this call. Default 4000, max 20000.
        offset: Character offset to start reading from. Default 0.

    Returns:
        dict: {ok, doc_id, title, tags, ..., text, total_chars, returned_chars,
            has_more, offset}. ok is False with an `error` when doc_id is unknown.
    """
    from retrieval.ingest import doc_full_text
    from retrieval.registry import DocRegistry

    doc_id = (doc_id or "").strip()
    if not doc_id:
        return {"ok": False, "error": "doc_id is empty"}

    meta = DocRegistry().get(doc_id)
    if not meta:
        return {"ok": False, "error": f"No such document: {doc_id}"}

    text = doc_full_text(doc_id)
    max_chars = max(200, min(int(max_chars or 4000), 20000))
    offset = max(0, int(offset or 0))
    chunk = text[offset : offset + max_chars]

    out = {"ok": True}
    out.update(formatting.doc_meta(meta))
    out.update(
        {
            "offset": offset,
            "returned_chars": len(chunk),
            "total_chars": len(text),
            "has_more": (offset + len(chunk)) < len(text),
            "text": chunk,
        }
    )
    return out


# ── 工具 5：search_web ────────────────────────────────────
def search_web(query: str, top_k: int = 5) -> list[dict]:
    """Search the public web (Tavily) for information outside the user's documents.

    Which tool to use:
      - Use this when the answer is NOT in the documents — recent events, official
        documentation, general public knowledge. Combine it with search_documents
        when you want to compare the web against the user's own notes.
      - Do NOT use it for "what do my notes say about X" — use ask or
        search_documents.
      - When in doubt, prefer ask — the agent decides for itself whether to search
        the web.

    Args:
        query: Search terms. Web search covers many languages; English usually
            returns more results.
        top_k: Number of results to return. Default 5, max 10.

    Returns:
        list[dict]: Each result has title / url / score / text.
    """
    from retrieval.backend import search_web_tavily

    top_k = max(1, min(int(top_k or 5), _MAX_WEB_TOP_K))
    hits = search_web_tavily(query, max_results=top_k)
    return [formatting.web_hit_to_dict(h) for h in hits]


# ── 注册 ──────────────────────────────────────────────────
def register_read_tools(mcp) -> None:
    """把 A 组工具注册到 MCP server 上。

    ⚠️ 用 add_tool 而不是装饰器 —— 因为装饰器要写在模块顶层、
    拿不到 server 实例；add_tool 让【工具函数保持独立可测】（能直接 python 调）。
    """
    mcp.add_tool(ask)
    mcp.add_tool(search_documents)
    mcp.add_tool(list_documents)
    mcp.add_tool(get_document)
    mcp.add_tool(search_web)
