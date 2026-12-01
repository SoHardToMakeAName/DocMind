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

import config
from agent.doc.prompts import ANSWER_PROMPT, ROUTER_PROMPT
from agent.doc.state import DocState
from agent.doc.tools import DOC_TOOLS, read_parent as read_parent_tool
from agent.message_guard import effective_tool_calls, ensure_tool_calls_answered
from evolution.signals import record
from retrieval.backend import (
    expand_qa_hits,
    qa_doc_ids_of,
    read_parent,
    retrieve_by_doc_ids,
    retrieve_local,
)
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

    # ⚠️ 二轮 RAG：命中 QA 文档 → 顺着它的 qa 边找到当初引用的原始文档
    #    → 用【当前 query】在那几篇里重新检索。
    #    理由见 retrieval/backend.expand_qa_hits 的说明：
    #    QA 是"过去的问答摘要"，和 query 同构 → 检索上天然占优，
    #    文档一多就会被大量引用 → 答案变成二手的。
    #    借它的"文档范围"，不用它的"答案"。
    expanded = expand_qa_hits(query, hits)
    if expanded:
        # ⚠️ 展开的原始文档排在【前面】——
        #    S 号是按 hits 顺序编的，前面的先被模型看到；
        #    把一手材料放在前面，模型自然优先引用它们。
        hits = expanded + hits
    # ⚠️ 再统一把 QA 挪到最后（结构层保险，见 _qa_last 的说明）
    hits = _qa_last(hits)

    sources: list[dict] = []
    qa_ids = set(qa_doc_ids_of(hits))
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
                # ⚠️ 材料原文（父块全文）—— 只有评测要核对"模型当时看到哪段"时才存
                **({"text": hit.get("text", "")} if config.RECORD_SOURCE_TEXT else {}),
                "score": hit.get("score"),
                # ⚠️ 这条是不是【历史问答记录】——
                #    模型靠它判断"优先引用原始文档"（见 ANSWER_PROMPT）。
                "is_qa": hit.get("doc_id", "") in qa_ids,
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
       这不是 bug，是图的真实状态（孤岛率很高）。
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

    # ⚠️ 二轮 RAG（图搜索侧）：
    #    图上 QA 文档通过 qa 边连着它引用的原始文档 → 它自己是"中间节点"，
    #    命中它不能停在那儿（那等于扩散到一篇二手总结），
    #    得顺着 qa 边再走一步到原始文档。
    if graph_hits:
        expanded = expand_qa_hits(state.get("query", ""), graph_hits)
        if expanded:
            graph_hits = expanded + graph_hits
        graph_hits = _qa_last(graph_hits)

    sources: list[dict] = []
    graph_qa_ids = set(qa_doc_ids_of(graph_hits))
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
                # ⚠️ 材料原文（父块全文）—— 只有评测要核对"模型当时看到哪段"时才存
                **({"text": hit.get("text", "")} if config.RECORD_SOURCE_TEXT else {}),
                "score": hit.get("score"),
                # ⚠️ 同 rag_search —— 历史问答记录要标出来
                "is_qa": hit.get("doc_id", "") in graph_qa_ids,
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
        # ⚠️ 发给 API 之前过一遍守卫：历史里只要有一条 tool_call 没人应答，
        #    DeepSeek 直接 400（"insufficient tool messages following
        #    tool_calls message"）。守卫替漏掉的那条补上兜底应答。
        ai_msg = llm_with_tools.invoke(ensure_tool_calls_answered(messages))

        # ⚠️ 用 effective_tool_calls（解析后的 + 原始的）——
        #    模型参数不合 schema 时解析结果是空的，
        #    但原始调用还在 additional_kwargs 里 —— 那次调用也得应答，
        #    不然它悬空 → API 400。
        calls = effective_tool_calls(ai_msg)
        if not calls:
            break

        messages.append(ai_msg)
        for call in calls:
            parent_id = (call.get("args") or {}).get("parent_id", "")
            # ⚠️ 模型偶尔会把 parent_id 传成别的类型（列表/数字），
            #    一律转成字符串再调工具，免得整个节点抛异常。
            if not isinstance(parent_id, str):
                parent_id = str(parent_id)
            # ⚠️ StructuredTool 用 .invoke()，没有 .fn 属性
            try:
                text = read_parent_tool.invoke({"parent_id": parent_id})
            except Exception as exc:  # noqa: BLE001
                # ⚠️ 工具执行失败【必须】回一条 ToolMessage，
                #    否则这条 tool_call 悬空 → 下一次 API 调用 400。
                text = f"读取父块失败：{type(exc).__name__}: {exc}"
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
        pending = effective_tool_calls(ai_msg)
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
def _qa_last(hits: list[dict]) -> list[dict]:
    """把 QA 文档（历史问答记录）挪到【最后】。

    ⚠️ 为什么要有这一步（不能只靠 prompt 里的规则）：
       S 号是按 hits 顺序编的 —— 排在前面的先被模型看到。
       QA 文档是二手的（LLM 对一手材料的总结），所以一手材料要排在前面。
       prompt 里那条"优先引用原始文档"是【语义层】的引导；
       这里是把【结构层】也钉死 —— 两道保险。

    ⚠️ QA 不会被丢掉，只是排后面 ——
       问"我们上次聊过什么"的时候，它就是唯一有答案的地方。
    """
    qa_ids = set(qa_doc_ids_of(hits))
    if not qa_ids:
        return hits
    normal = [h for h in hits if h.get("doc_id", "") not in qa_ids]
    qa = [h for h in hits if h.get("doc_id", "") in qa_ids]
    return normal + qa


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
        # ⚠️ QA 文档要标出来 ——
        #    它是"用户保存过的问答摘要"，是二手的（LLM 的总结）。
        #    模型得能一眼看出哪个来源是原始材料、哪个是历史摘要，
        #    才能按 prompt 里的规则"优先引用原始文档"。
        if src.get("is_qa"):
            header += "  [历史问答记录]"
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
