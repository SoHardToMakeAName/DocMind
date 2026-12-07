"""A 组 · 只读工具（ask / search_documents / list_documents / get_document / search_web）。

⚠️ 【硬约束】本模块【一行检索逻辑都不重写】。
   全部走 DocMind 已经暴露的入口：
     · chat_core.stream()                    → 完整 agent 流水线
     · retrieval.backend.retrieve_local()    → 本地混合检索（召回+精排+父块回溯）
     · retrieval.backend.list_documents()    → 文档清单
     · retrieval.backend.search_web_tavily() → Tavily 联网
     · retrieval.ingest.doc_full_text()      → 文档全文（从父块拼）
     · retrieval.registry.DocRegistry        → 文档元信息
   为什么：评测（100 条用例 / 200 次试验）测的正是这些入口，
   在这里重写一遍 = 线上跑的和评测测的不是一套，等于白测。

【工具描述就是给 LLM 看的说明书】
每个 docstring 都写清楚「什么时候用它 / 什么时候用别的 / 参数什么意思 /
返回长什么样」—— 这是 MCP 最常见的失败原因（工具描述含糊 → Claude 用错工具）。
"""

from __future__ import annotations

import threading

from mcp_server import formatting, sessions

# ── 并发安全 ──────────────────────────────────────────────
#
# ⚠️ 为什么需要这把锁：
#   MCP SDK 把【同步工具】丢到 worker 线程执行
#   （mcp/server/mcpserver/utilities/func_metadata.py 用 anyio.to_thread.run_sync），
#   好处是事件循环不阻塞，但代价是【多个客户端可以并发调同一个工具】。
#
#   而 chat_core.get_graph() 的模块级全局（_GRAPH / _SAVER）**没有锁**，
#   并发首调可能重复建图（白花一次 LLM 客户端 + 两个子图的构造开销）。
#
#   顺带还解决了：两个 ask 同时要 reranker 推理 → GPU 争抢；
#   以及 SqliteSaver 的 checkpoint 写入竞争。
#
#   代价：ask 变成串行。对个人工具来说完全够用。
_ASK_LOCK = threading.Lock()

_MAX_TOP_K = 20
_MAX_WEB_TOP_K = 10


# ── 工具 1：ask ───────────────────────────────────────────
def ask(question: str, session_id: str | None = None) -> dict:
    """问用户的私人文档库 —— 走 DocMind 的完整 agent 流水线。

    这个工具背后是一个会自己决策的 agent：它判断该不该检索本地文档、
    要不要联网、要不要先反问用户澄清，然后综合材料给出带引用的答案。

    返回的 status 有三种：
      · "answered"            —— status 里还有 answer（答案正文，含 [[S1]] 形式的引用）
                                 和 sources（来源清单：哪个 S 号对应哪篇文档）
      · "need_clarification"  —— agent 需要你补充信息，question 里是它的问题
                                 ⚠️ 必须把 question 原样转达给用户，然后拿到回答后
                                 用【同一个 session_id】再调一次 ask
      · "error"               —— message 里是错误原因

    ⚠️ 什么时候用 ask、什么时候用 search_documents：
      · 需要【综合、推理、多跳、或者拿文档里的结论】→ 用 ask
        （例：「我对极权主义的看法散落在好几篇笔记里，帮我理一理」）
      · 只想【拿到原始片段自己看】→ 用 search_documents
        （例：「原文里是怎么描述那个模型的？」）
      · 两个都能用时，优先 ask —— 它已经内建了澄清、联网、引用编号。

    Args:
        question: 用中文问就行，别自己翻译成英文（检索的是中文语料）。
        session_id: 会话 id。第一次调用【不要传】，返回值里会给你一个；
            之后每次调用都要带上同一个值，多轮对话才能接上。
            收到 need_clarification 时，用同一个 session_id 再调一次即可续上。

    Returns:
        dict: {status, session_id, answer?, sources?, question?, message?, log?, duration_s?}
    """
    sid, thread_id = sessions.resolve(session_id)

    with _ASK_LOCK:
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
        elif kind == "metadata":
            log = ev.get("log", "") or ""
            duration = ev.get("duration")

    if not answer:
        return {
            "status": "no_answer",
            "session_id": sid,
            "message": "这一轮没产出答案。",
            "log": log,
        }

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
    """在用户的私人文档库里做语义 + 关键词混合检索。

    返回的是【片段】（父块级），不是整篇文档。每条带 parent_id，
    需要整篇原文时用 get_document 取。

    ⚠️ 什么时候用这个、什么时候用 ask：
      · 只想拿原始片段自己读、自己写答案 → 用这个
      · 需要综合、推理、多跳、或者要的是文档里的【结论】 → 用 ask
        （ask 内部会自己决定检索什么、检索几轮、要不要联网、要不要追问）
      · 不确定时优先 ask。

    Args:
        query: 检索式。⚠️ 用文档里【实际出现的词】，中文就写中文，
            别自己翻译成英文 —— 语料是中文的，翻译过去会召不回。
        top_k: 返回几个片段，默认 8，最多 20。
            ⚠️ 实际返回数可能少于 top_k —— DocMind 的检索按【分数断层】切，
            相关性断崖处就停（这是它刻意的设计，不是 bug）。

    Returns:
        list[dict]: 每条含 doc_id / title / score / parent_id / text / snippet 等
    """
    from retrieval.backend import retrieve_local

    top_k = max(1, min(int(top_k or 8), _MAX_TOP_K))
    hits = retrieve_local(query, recall_k=max(20, top_k * 3), max_k=top_k)
    return [formatting.hit_to_dict(h) for h in hits]


# ── 工具 3：list_documents ────────────────────────────────
def list_documents() -> list[dict]:
    """列出用户已经入库的所有文档。

    用来回答「我有哪些文档」「知识库里有没有关于 X 的东西」这类问题。
    每条带 doc_id、标题、格式、字数、父子块数、tags、还有在文档关系图上的度数
    （度数 = 和几篇文档有语义/引用关系 —— 度数高的多半是核心笔记）。

    ⚠️ 这个工具【不碰向量库】，所以在别的 DocMind 进程占着 Qdrant 锁时
       它照样能用（search_documents 不行）。

    Returns:
        list[dict]: 每条含 doc_id / title / path / format / char_len /
            n_parents / n_children / tags / degree / ingested_at
    """
    from retrieval.backend import list_documents as _list_documents

    return _list_documents()


# ── 工具 4：get_document ──────────────────────────────────
def get_document(doc_id: str, max_chars: int = 4000, offset: int = 0) -> dict:
    """取一篇文档的【全文】和元信息。

    和 search_documents 的区别是粒度：search 给的是片段（只有命中的那几段），
    get_document 给的是整篇。

    什么时候需要：
      · 用户问的是「完整结论」「全文」「这篇文章到底说了什么」
      · 想看某篇文档的上下文（检索只命中了一段，前后文不在结果里）
      · 想改 / 引用某篇文档的全文

    ⚠️ 长文档会撑爆上下文 —— 所以正文是【分页】的：
      返回的 has_more 为 true 时，用 offset += returned_chars 再调一次。

    Args:
        doc_id: 文档 id（从 list_documents 或 search_documents 的结果里拿）。
        max_chars: 这次最多返回多少字符，默认 4000，最多 20000。
        offset: 从第几个字符开始读，默认 0。

    Returns:
        dict: {ok, doc_id, title, tags, ..., text, total_chars, returned_chars,
            has_more, offset}；文档不存在时 ok=False 且带 error。
    """
    from retrieval.ingest import doc_full_text
    from retrieval.registry import DocRegistry

    doc_id = (doc_id or "").strip()
    if not doc_id:
        return {"ok": False, "error": "doc_id 是空的"}

    meta = DocRegistry().get(doc_id)
    if not meta:
        return {"ok": False, "error": f"文档不存在：{doc_id}"}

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
    """联网搜索（Tavily），拿外部的最新信息。

    ⚠️ 什么时候用、什么时候不用：
      · 用户问的是【文档之外】的东西（最新消息、某个概念的定义、今天发生了什么）
        → 先 search_web，必要时再 search_documents 对照用户的笔记
      · 用户问的是「我笔记里怎么说的」→ **不要**用这个，用 ask 或 search_documents
      · 不确定时优先 ask —— agent 自己会判断该不该联网

    Args:
        query: 搜索词。联网检索支持中英文，英文的结果通常更多。
        top_k: 返回几条，默认 5，最多 10。

    Returns:
        list[dict]: 每条含 title / url / score / text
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
