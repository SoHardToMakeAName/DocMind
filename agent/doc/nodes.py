"""本地检索子 agent 的节点。

四个节点：
  router       LLM 判断 query 够不够明确（不明确 → 直接收工）
  rag_search   程序：混合召回 + rerank + 断层 + 父块回溯
  graph_search 程序：PPR 扩散到相关文档，再从那几篇里检索
  answer       LLM 判断够不够 + 写三段式报告

和 agent/web/ 同构：LLM 决策 → 程序执行。
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent.doc.prompts import ANSWER_PROMPT, ROUTER_PROMPT
from agent.doc.state import DocState
from agent.doc.tools import DOC_TOOLS, read_parent as read_parent_tool
from evolution.signals import record
from retrieval.backend import read_parent, retrieve_by_doc_ids, retrieve_local
from retrieval.doc_graph import personalized_pagerank


# ═══════════════════════════════════════════════════════════
# router —— 唯一的入口判断
# ═══════════════════════════════════════════════════════════
def router(state: DocState, llm: Any) -> dict:
    """判断 query 是否够明确。

    ⚠️ 只有【程序要分支】的地方才用结构化 —— 这里正是那种地方
       （clear / unclear 要走两条完全不同的路）。
    """
    from agent.main.schemas import DocRouterDecision

    decision: DocRouterDecision = llm.with_structured_output(
        DocRouterDecision, method="function_calling"
    ).invoke(
        [
            SystemMessage(content=ROUTER_PROMPT),
            HumanMessage(content=state.get("query", "")),
        ]
    )

    record(
        state.get("turn_id", ""),
        "doc",
        "route",
        clear=decision.clear,
        question=decision.question,
        reason=decision.reason,
    )

    return {
        "query_clear": decision.clear,
        "clarify_question": decision.question,
    }


# ═══════════════════════════════════════════════════════════
# rag_search —— 常规向量检索
# ═══════════════════════════════════════════════════════════
def rag_search(state: DocState) -> dict:
    """混合召回 → rerank → 断层 → 父块回溯。

    返回 hits + 编好号的 sources。
    """
    query = state.get("query", "")
    source_offset = state.get("source_offset", 0)
    hits = retrieve_local(query)

    sources: list[dict] = []
    for i, hit in enumerate(hits):
        sources.append(
            {
                "source_id": f"S{source_offset + i + 1}",
                "kind": "document",
                # ⚠️ doc_id 必须带上 —— 机制③（qa 建边）要知道
                #    "这篇问答引用了哪几篇原始文档"（靠 S 号 → doc_id 反查）
                "doc_id": hit.get("doc_id", ""),
                "doc_title": hit.get("doc_title", ""),
                "section_path": hit.get("section_path", ""),
                "page_no": hit.get("page_no"),
                "snippet": hit.get("snippet", ""),
                "score": hit.get("score"),
            }
        )

    record(
        state.get("turn_id", ""),
        "doc",
        "rag_search",
        query=query,
        hits=len(hits),
        best_score=max((h.get("score") or 0.0 for h in hits), default=0.0),
        # ⚠️ doc_ids 必须记下来 —— 机制③（qa 建边）要知道"这轮问答
        #    涉及了哪些原始文档"，事后没法从 state 反推（state 跨轮会重置）。
        # ⚠️ 保留召回顺序（不要 sorted）—— 排序会丢掉相关性排序，
        #    而"兜底建边"要按相关性取前几篇
        doc_ids=list(dict.fromkeys(h.get("doc_id", "") for h in hits if h.get("doc_id"))),
    )

    return {"hits": hits, "doc_sources": sources}


# ═══════════════════════════════════════════════════════════
# graph_search —— PPR 扩散
# ═══════════════════════════════════════════════════════════
def graph_search(
    state: DocState,
    max_docs: int = 10,
    max_hits: int = 5,
) -> dict:
    """用 RAG 命中的文档当 anchor，在文档关系图上做 PPR 扩散。

    流程：
      1. RAG 命中的 doc_id → anchor（权重 = 该 doc 的最高 rerank 分）
      2. PPR 扩散 → 找出相关的其他文档
      3. 在这些文档【内部】再检索一次（限定 doc_id）→ rerank → 父块回溯

    ⚠️ 第 3 步不能省：PPR 只告诉你"哪些文档相关"，
       不告诉你"哪一段相关" —— 还得进那篇文档里检索。

    ⚠️ 图上没边（孤岛）时，PPR 只返回 anchor 自己 → 这一步等于空转。
       这不是 bug，是图的真实状态（实测 88% 孤岛率）。
    """
    hits = state.get("hits", [])
    source_offset = state.get("source_offset", 0)
    existing_offset = source_offset + len(state.get("doc_sources", []))

    # ── 1. anchor = RAG 命中的文档 ──
    #    同一篇文档可能有多个父块命中 → 取最高分当权重
    seeds: dict[str, float] = {}
    for hit in hits:
        doc_id = hit.get("doc_id")
        if not doc_id:
            continue
        score = hit.get("score") or 0.0
        if score > seeds.get(doc_id, 0.0):
            seeds[doc_id] = score

    if not seeds:
        record(
            state.get("turn_id", ""),
            "doc",
            "graph_search",
            anchors=0,
            docs=0,
            hits=0,
            note="no anchors",
        )
        return {"graph_hits": []}

    # ── 2. PPR 扩散 ──
    try:
        from retrieval.doc_graph import get_graph

        graph = get_graph()
        ranked = personalized_pagerank(graph, seeds, max_docs=max_docs)
    except Exception:  # noqa: BLE001 —— 图坏了不该让整个检索失败
        record(
            state.get("turn_id", ""),
            "doc",
            "graph_search",
            anchors=len(seeds),
            docs=0,
            hits=0,
            note="graph unavailable",
        )
        return {"graph_hits": []}

    # 只保留【没被 RAG 直接命中】的文档 —— 已经读过的重复一遍没意义
    anchor_ids = set(seeds.keys())
    new_docs = [doc_id for doc_id, _ in ranked if doc_id not in anchor_ids]
    if not new_docs:
        record(
            state.get("turn_id", ""),
            "doc",
            "graph_search",
            anchors=len(seeds),
            docs=0,
            hits=0,
            note="no new docs",
        )
        return {"graph_hits": []}

    # ── 3. 在新文档内部检索 ──
    graph_hits = retrieve_by_doc_ids(
        state.get("query", ""),
        new_docs,
        max_hits=max_hits,
    )

    sources: list[dict] = []
    for i, hit in enumerate(graph_hits):
        sources.append(
            {
                "source_id": f"S{existing_offset + i + 1}",
                "kind": "document",
                "doc_id": hit.get("doc_id", ""),
                "doc_title": hit.get("doc_title", ""),
                "section_path": hit.get("section_path", ""),
                "page_no": hit.get("page_no"),
                "snippet": hit.get("snippet", ""),
                "score": hit.get("score"),
            }
        )

    record(
        state.get("turn_id", ""),
        "doc",
        "graph_search",
        anchors=len(seeds),
        docs=len(new_docs),
        hits=len(graph_hits),
        top_docs=new_docs[:3],
        # ⚠️ 同上：图搜索命中的文档也要记下来（qa 建边要用）
        doc_ids=sorted({h.get("doc_id", "") for h in graph_hits if h.get("doc_id")}),
    )

    return {
        "graph_hits": graph_hits,
        "doc_sources": state.get("doc_sources", []) + sources,
    }


# ═══════════════════════════════════════════════════════════
# answer —— 判断够不够 + 写报告
# ═══════════════════════════════════════════════════════════
def answer(
    state: DocState,
    llm: Any,
    max_evidence: int = 5,
    max_read_rounds: int = 2,
) -> dict:
    """根据检索到的材料写三段式报告。

    ⚠️ query 不明确时（router 判 false），这里【不检索、不作答】，
       只写一份"需要向用户澄清"的报告 —— 父 agent 读到【缺口】段
       就会去追问用户。

    【read_parent 工具循环】
    长父块（> PARENT_FULL_CHARS）检索时只给了片段。
    LLM 如果发现片段不够（比如定义的前提、论证的结论、表格的下半部分），
    就调 read_parent 拉全文 —— 这一步由 LLM 决定，不固定展开。

    ⚠️ 循环有上限（max_read_rounds）：防死循环。
       每轮可能拉多个父块，但轮数封顶。
    """
    query = state.get("query", "")

    # ── 分支一：query 不够明确 ──
    if not state.get("query_clear", True):
        question = state.get("clarify_question", "") or (
            "这个问题还需要更明确的指向才能检索，请补充具体是哪份文档、哪个主题。"
        )
        report = (
            "【结论】\n"
            "这个问题目前还不足以在本地文档里检索："
            f"{question}\n\n"
            "【依据】\n无\n\n"
            "【缺口】\n"
            f"需要向用户确认：{question}"
        )
        record(
            state.get("turn_id", ""),
            "doc",
            "answer",
            clear=False,
            question=question,
        )
        return {"report": report}

    # ── 分支二：正常作答（带 read_parent 工具循环）──
    context = _format_context(state)
    messages: list[Any] = [
        SystemMessage(content=ANSWER_PROMPT.format(max_evidence=max_evidence)),
        HumanMessage(content=f"问题：{query}\n\n检索到的材料：\n\n{context}"),
    ]

    expanded: list[str] = []
    ai_msg = None

    llm_with_tools = llm.bind_tools(DOC_TOOLS)
    for round_no in range(max_read_rounds):
        ai_msg = llm_with_tools.invoke(messages)

        calls = getattr(ai_msg, "tool_calls", None) or []
        if not calls:
            break

        messages.append(ai_msg)
        for call in calls:
            parent_id = (call.get("args") or {}).get("parent_id", "")
            # ⚠️ StructuredTool 用 .invoke()，没有 .fn 属性
            text = read_parent_tool.invoke({"parent_id": parent_id})
            expanded.append(parent_id)
            messages.append(
                ToolMessage(
                    content=text,
                    tool_call_id=call["id"],
                    name=call.get("name", "read_parent"),
                )
            )

        record(
            state.get("turn_id", ""),
            "doc",
            "read_parent",
            round=round_no + 1,
            parents=expanded,
        )

    # ── 兜底：轮数用完了还没收工 → 强制出报告 ──
    if ai_msg is None:
        report = "【结论】\n检索没有返回可用材料。\n\n【依据】\n无\n\n【缺口】\n本地文档库中没有相关内容。"
    else:
        content = ai_msg.content
        report = content if isinstance(content, str) else str(content)

        # ⚠️ 最后一轮还在调工具 → 说明模型没写报告。补一条 ToolMessage
        #    让 tool_call 不悬空，然后强制它收工。
        pending = getattr(ai_msg, "tool_calls", None) or []
        if pending:
            answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
            for call in pending:
                if call["id"] not in answered:
                    messages.append(
                        ToolMessage(
                            content="已达到读取父块的次数上限，请用现有材料作答。",
                            tool_call_id=call["id"],
                            name=call.get("name", "read_parent"),
                        )
                    )
            final = llm.invoke(messages)
            content = final.content
            report = content if isinstance(content, str) else str(content)

    record(
        state.get("turn_id", ""),
        "doc",
        "answer",
        clear=True,
        hits=len(state.get("hits", [])) + len(state.get("graph_hits", [])),
        sources=len(state.get("doc_sources", [])),
        parents_expanded=len(expanded),
    )

    return {"report": report}


# ═══════════════════════════════════════════════════════════
# 内部工具函数
# ═══════════════════════════════════════════════════════════
def _format_context(state: DocState) -> str:
    """把父块材料整理成给模型看的文本（带 S 号）。

    ⚠️ 片段（长父块）要标出来，让模型知道"这只是片段，
       要全文可以调 read_parent"。
    """
    sources = state.get("doc_sources", [])
    hits = list(state.get("hits", [])) + list(state.get("graph_hits", []))

    if not sources or not hits:
        return "(no material retrieved)"

    chunks = []
    for i, hit in enumerate(hits):
        if i >= len(sources):
            break
        src = sources[i]
        header = f"--- {src.get('source_id')} --- {src.get('doc_title', '')}"
        path = src.get("section_path", "")
        if path:
            header += f" > {path}"
        # parent_id 要给模型 —— 它调 read_parent 时要用
        if hit.get("parent_id"):
            header += f"  [parent_id={hit['parent_id']}]"

        text = hit.get("text", "")
        if not hit.get("text_is_full", True):
            n = hit.get("parent_char_len", 0)
            text = (
                f"{text}\n\n"
                f"（以上是命中片段，完整父块约 {n} 字。"
                f"若上下文不足，调用 read_parent('{hit.get('parent_id', '')}') 取全文。）"
            )
        chunks.append(f"{header}\n{text}")

    return "\n\n".join(chunks)
