"""主图的五个节点。

节点契约：
  · 签名 (state) -> dict，返回的是【要更新到 state 的部分】，不是完整 state
  · 外部依赖（llm）由 graph.py 用 functools.partial 注入，不碰全局变量

图拓扑（见 graph.py）：
    START → orchestrator ─┬─(action=search_document)→ search_document ─┐
                           ├─(action=search_web)────→ search_web ───────┤
                           ├─(action=clarify)───────→ human_feedback ───┤
                           └─(action=answer)────────→ model → END        │
                                                                          │
                                        ┌─────────────────────────────────┘
                                        └──→ orchestrator（回到循环）
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

import config
from agent.main.prompts import CONTEXT_BLOCK_TEMPLATE, MODEL_PROMPT, ORCHESTRATOR_PROMPT
from agent.main.schemas import OrchestratorDecision
from agent.main.state import RESET, RESET_FLAG, DocMindState
from evolution.signals import get_store, new_turn_id, record


# ═══════════════════════════════════════════════════════════
# prepare_turn —— 每一轮开始时重置跨轮累积的状态
# ═══════════════════════════════════════════════════════════
def prepare_turn(state: DocMindState, config: RunnableConfig) -> dict:
    """新一轮用户提问 → 清空上一轮的检索结果和计数，并开一个【信号采集窗口】。

    为什么需要它：State 会被 checkpointer 持久化，同一 thread_id 跨轮延续。
    不重置的话：
      · search_count 一直累加 → 第 N 轮之后永久触发上限
      · clarify_count 一直累加 → 之后每一轮都不能再追问
      · results / sources 一直累加 → model 看到上一轮的检索内容

    怎么判断"新一轮"：最后一条消息是 HumanMessage —— 用户刚发来的、
    还没被任何节点回应过。（human_feedback 也会写 HumanMessage，
    但它写在恢复之后，且不会重跑本节点，所以不影响。）

    返回：四个重置哨兵 + 新一轮的 turn_id
    """
    messages = state.get("messages", [])
    if messages and isinstance(messages[-1], HumanMessage):
        turn_id = new_turn_id()
        thread_id = (config or {}).get("configurable", {}).get("thread_id", "")
        user_input = messages[-1].content if isinstance(messages[-1].content, str) else ""

        # 🚨 必须在线埋点：轨迹事后补不上
        get_store().start_turn(turn_id, thread_id, user_input)

        return {
            "turn_id": turn_id,
            "search_count": RESET,
            "clarify_count": RESET,
            "results": [RESET_FLAG],
            "sources": [RESET_FLAG],
        }
    return {}


# ═══════════════════════════════════════════════════════════
# compress —— 上下文太长时压成摘要
# ═══════════════════════════════════════════════════════════
def compress(state: DocMindState, llm: Any) -> dict:
    """对话太长 → 老消息压成摘要，最近几条保留原文。

    照 claude-code-main 的 compact 做法：
      1. 估算 token 数
      2. 超阈值 → LLM 写结构化摘要
      3. 摘要替换老消息，最近 N 条保留原文
      4. 摘要以一条 HumanMessage 注入

    ⚠️ 放在 prepare_turn 【之后】：
       prepare_turn 靠"最后一条是 HumanMessage"判断新一轮，
       先压会打乱这个判断（摘要本身也是 HumanMessage）。

    ⚠️ 压不动就不压 —— 压缩是优化手段，不该把对话搞坏。
    """
    from langchain_core.messages import RemoveMessage
    from langgraph.graph.message import REMOVE_ALL_MESSAGES

    from agent.main.compress import compress_messages, should_compress

    messages = list(state.get("messages", []))
    summary = state.get("context_summary", "") or ""

    if not should_compress(
        messages,
        summary,
        max_tokens=config.CONTEXT_MAX_TOKENS,
        keep_recent=config.CONTEXT_KEEP_RECENT,
    ):
        return {}

    new_messages, new_summary = compress_messages(
        messages,
        llm,
        keep_recent=config.CONTEXT_KEEP_RECENT,
        previous_summary=summary,
    )

    if new_summary == summary:
        return {}  # 压失败 → 保持原样

    record(
        state.get("turn_id", ""),
        "main",
        "compress",
        before=len(messages),
        after=len(new_messages),
        summary_chars=len(new_summary),
    )

    return {
        # 先删光，再放摘要 + 保留的原文
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *new_messages],
        "context_summary": new_summary,
    }


# ═══════════════════════════════════════════════════════════
# orchestrator —— 决定下一步
# ═══════════════════════════════════════════════════════════
def orchestrator(state: DocMindState, llm: Any) -> dict:
    """决定下一步：搜本地 / 搜网页 / 问用户 / 直接作答。

    返回：action / search_query / clarification_question

    用 structured output 而不是 tool_call —— 让路由变成【受约束的决策】，
    这样"路由正确率"就是个可量化的指标，而不是自由发挥。
    """
    context = _format_context(state)

    # ⚠️ method 必须显式指定，原因有三：
    #  1. 默认的 "json_schema" 走 response_format={"type":"json_schema"}，
    #     部分 OpenAI 兼容服务（如 DeepSeek）不支持 → 400
    #     "This response_format type is unavailable now"
    #  2. "json_mode" 虽然这些服务都支持，但它【不会把 schema 注入 prompt】——
    #     模型看不到字段名，只能靠 prompt 文字去猜，格式错了就
    #     OutputParserException
    #  3. "function_calling" 把 schema 变成一个工具定义传给模型，
    #     模型看得见完整 JSON Schema，而且 tool_choice 是【强制】的
    #     （langchain_openai/chat_models/base.py:2878），
    #     模型必须返回结构化决策，不会有自由发挥。
    decision: OrchestratorDecision = llm.with_structured_output(
        OrchestratorDecision, method="function_calling"
    ).invoke(
        [
            SystemMessage(content=ORCHESTRATOR_PROMPT.format(context=context)),
            *state["messages"],
        ]
    )

    update: dict[str, Any] = {"action": decision.action}

    if decision.action in ("search_document", "search_web"):
        update["search_query"] = decision.query
    elif decision.action == "clarify":
        update["clarification_question"] = decision.question

    # 🚨 在线埋点：orchestrator 每次的决策都要留痕
    #    （用它判断"哪种路由决策的成功率高"）
    record(
        state.get("turn_id", ""),
        "main",
        "decision",
        action=decision.action,
        query=decision.query,
        question=decision.question,
        had_results=bool(state.get("results")),
    )

    return update


# ═══════════════════════════════════════════════════════════
# search_document —— 本地文档检索
# ═══════════════════════════════════════════════════════════
def search_document(state: DocMindState, doc_graph: Any) -> dict:
    """调用本地检索子 agent（agent/doc/）。

    父 agent 只做三件事：
      1. 给出【自包含】的 query（指代已消解过，子 agent 不需要看对话）
      2. 接收它的报告，塞进 state 的 results / sources
      3. 记录信号

    为什么用【命令式调用】而不是把子图挂成主图的节点：
      · 子 agent 的内部消息不会污染父的 messages
        （子图的消息通道叫 msgs，和父的 messages 不同名 → 不共享）
      · source 的 S 号由父节点算好 offset 传进去，两边编号必然对得上
      · 父的 state schema 不用被子 agent 的内部字段污染

    返回结构与 search_web 完全一致 —— 下游（orchestrator / model）不用区分来源类型。
    """
    query = state.get("search_query", "")
    offset = len(state.get("sources", []))

    out = doc_graph.invoke(
        {
            "query": query,
            "source_offset": offset,
            "turn_id": state.get("turn_id", ""),
        }
    )

    report = out.get("report", "")
    sources = out.get("doc_sources", [])
    hits = list(out.get("hits", [])) + list(out.get("graph_hits", []))

    record(
        state.get("turn_id", ""),
        "main",
        "search",
        source="document",
        query=query,
        hits=len(hits),
        sources=len(sources),
        graph_hits=len(out.get("graph_hits", [])),
        clear=out.get("query_clear", True),
    )

    return {
        "results": [
            {
                "kind": "document",
                "query": query,
                # text = 子 agent 的三段式报告（结论/依据/缺口）
                "text": report,
                "best_score": max((h.get("score") or 0.0 for h in hits), default=0.0),
                "hit_count": len(hits),
            }
        ],
        "sources": sources,
        "search_count": 1,
    }


# ═══════════════════════════════════════════════════════════
# search_web —— 联网搜索
# ═══════════════════════════════════════════════════════════
def search_web(state: DocMindState, web_graph: Any) -> dict:
    """调用联网子 agent（agent/web/）。

    父 agent 只做两件事：
      1. 给出【自包含】的 query（指代已消解过，子 agent 不需要看对话）
      2. 接收它的报告，塞进 state 的 results / sources

    为什么用【命令式调用】而不是把子图挂成主图的节点：
      · 子 agent 内部的 tool_call / ToolMessage 不会污染父的 messages
        （子图的消息通道叫 msgs，和父的 messages 不同名 → 不共享）
      · source 的 S 号由父节点算好 offset 传进去，两边编号必然对得上
      · 父的 state schema 不用被子 agent 的内部字段污染

    返回结构与 search_document 完全一致 —— 下游（model / 引用校验）
    不用区分来源类型。
    """
    query = state.get("search_query", "")
    offset = len(state.get("sources", []))

    out = web_graph.invoke(
        {
            "query": query,
            "source_offset": offset,
            "turn_id": state.get("turn_id", ""),
        }
    )

    report = out.get("report", "")
    sources = out.get("web_sources", [])
    hits = out.get("hits", [])

    # 🚨 在线埋点：子 agent 这一轮干了什么
    record(
        state.get("turn_id", ""),
        "main",
        "search",
        source="web",
        query=query,
        hits=len(hits),
        sources=len(sources),
        rounds=out.get("round"),
        queries=out.get("queries", []),
        has_gap="【缺口】" in (report or "") and "无" not in report.split("【缺口】")[-1][:6],
    )

    return {
        "results": [
            {
                "kind": "web",
                "query": query,
                # text = 子 agent 的三段式报告（结论 / 依据 / 缺口）
                "text": report,
                "best_score": max((h.get("score") or 0.0 for h in hits), default=0.0),
                "hit_count": len(hits),
            }
        ],
        "sources": sources,
        "search_count": 1,
    }


# ═══════════════════════════════════════════════════════════
# clarify_ask —— 把追问写进对话历史
# ═══════════════════════════════════════════════════════════
def clarify_ask(state: DocMindState) -> dict:
    """把 agent 要问的那句话【先写进对话历史】，然后才去 interrupt 等回答。

    ⚠️ 为什么要有这个单独的节点（2026-12-04 加）：
        原来追问和等待回答在同一个节点里 ——

            question = ...
            answer = interrupt({"question": question})   # ← 首次执行到这里抛异常
            return {"messages": [AIMessage(question), HumanMessage(answer)]}

        LangGraph 的规则是：节点在 interrupt() 处抛异常时，
        它【本来要 return 的 state 更新会全部丢掉】
        （langgraph/pregel/_runner.py 的 commit()：只存 INTERRUPT 那一条）。
        → 结果就是：**用户一直没回答时，对话历史里只有用户那句提问，
          agent 问了什么根本没记下来**。会话重载、翻历史都看不到它问过什么。

        拆成两个节点就解决了：
          orchestrator → clarify_ask（写 AIMessage）→ human_feedback（interrupt）
        clarify_ask 在【上一个 super-step】里就写完了，历史里立刻有这条；
        human_feedback 恢复时只需要补上用户的回答那一条。

    ⚠️ 消息顺序仍然是 [用户提问, AI提问, 用户回答]：
        clarify_ask 只写 AI 那条，human_feedback 恢复后只写用户那条。
    """
    question = state.get("clarification_question", "")
    return {"messages": [AIMessage(content=question)]}


# ═══════════════════════════════════════════════════════════
# human_feedback —— 向用户澄清
# ═══════════════════════════════════════════════════════════
def human_feedback(state: DocMindState) -> dict:
    """等用户回答澄清问题，拿到回答后继续。

    用 interrupt() 而不是 interrupt_before：
      · interrupt() 在节点【内部】暂停，resume 时节点重跑，
        interrupt() 直接返回用户的回答
      · 这个节点不调 LLM，重跑没有浪费

    ⚠️ 2026-12-04 改动：追问那句话由**上一个节点** clarify_ask 写进历史了，
       这里恢复后只补【用户的回答】那一条 —— 不要再写 AI 那条，否则会重复。
       原因见 clarify_ask 的 docstring。

    恢复方式：graph.invoke(Command(resume=用户回答), config)
    """
    question = state.get("clarification_question", "")

    # 首次执行到这里会抛 GraphInterrupt；恢复时这里直接返回用户的回答
    answer = interrupt({"question": question})

    # 🚨 在线埋点：追问是"多余追问"的高发区，靠它收紧 prompt
    record(
        state.get("turn_id", ""),
        "main",
        "clarify",
        question=question,
        answer=str(answer)[:500],
    )

    return {
        # ⚠️ 只补【用户的回答】那条 —— AI 追问那条已由 clarify_ask 写过了
        "messages": [
            HumanMessage(content=str(answer)),
        ],
        # 本轮已追问次数 +1（edges.py 用它做上限兜底，防连环追问）
        "clarify_count": 1,
    }


# ═══════════════════════════════════════════════════════════
# model —— 基于检索内容写答案
# ═══════════════════════════════════════════════════════════
def model(state: DocMindState, llm: Any) -> dict:
    """把检索内容拼进上下文，调 LLM 写出最终答案。

    返回：messages（追加 AIMessage）
    """
    context = _format_context(state)

    ai_msg = llm.invoke(
        [
            SystemMessage(content=MODEL_PROMPT.format(context=context)),
            *state["messages"],
        ]
    )

    # 🚨 在线埋点：答案 + 这一轮的完整统计
    answer = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
    record(
        state.get("turn_id", ""),
        "main",
        "answer",
        answer=answer,
        cited=sorted(
            {s["source_id"] for s in state.get("sources", []) if s.get("source_id") in answer}
        ),
        search_count=state.get("search_count"),
        clarify_count=state.get("clarify_count"),
    )
    get_store().end_turn(
        state.get("turn_id", ""),
        "answer",
        search_count=state.get("search_count"),
        clarify_count=state.get("clarify_count"),
        sources=len(state.get("sources", [])),
    )

    # ── 提醒主人"可以把这轮存成文档" ──
    #    ⚠️ 这句话是【模型自己加】的（见 MODEL_PROMPT）——
    #       它判断"这轮对话是不是告一段落了"，比程序判断准。
    #       程序只知道"这轮有没有引用"，不知道"用户是不是要换话题了"。

    return {"messages": [ai_msg]}


# ═══════════════════════════════════════════════════════════
# 内部工具函数
# ═══════════════════════════════════════════════════════════
def _format_context(state: DocMindState) -> str:
    """把历次检索结果格式化成一段给 LLM 看的文本。"""
    blocks = state.get("results", [])
    if not blocks:
        return "(nothing retrieved yet)"

    parts = []
    for i, block in enumerate(blocks, start=1):
        parts.append(
            CONTEXT_BLOCK_TEMPLATE.format(
                index=i,
                kind=block.get("kind", "unknown"),
                query=block.get("query", ""),
                score=block.get("best_score", 0.0),
                hits=block.get("hit_count", 0),
                text=block.get("text", ""),
            )
        )

    # ── 来源清单 ──
    #    ⚠️ 为什么父 agent 也需要它：
    #    父 agent 看到的只是子 agent 的【报告】，报告里带 [[S1]] 但不带标题；
    #    没有这份清单，它分不清哪个 S 号是原始文档、哪个是历史问答记录
    #    → prompt 里那条"优先用原始文档"的规则就没法执行。
    sources = state.get("sources", [])
    if sources:
        lines = ["", "来源清单（source id → 文档）："]
        for s in sources:
            mark = "  [历史问答记录]" if s.get("is_qa") else ""
            title = s.get("doc_title") or s.get("source_title") or "?"
            lines.append(f"{s.get('source_id')}  {title}{mark}")
        parts.append("\n".join(lines))

    return "\n".join(parts)


def _build_sources(
    hits: list[dict], kind: str, state: DocMindState
) -> tuple[str, list[dict]]:
    """把检索命中转成 (可读文本, 结构化来源列表)。

    source_id 全局唯一：偏移量取当前已有的 sources 数量。

    ⚠️ snippet 用 hit["snippet"]（命中依据），text 用 hit["text"]（材料）：
       本地检索里 text 可能是【父块全文】也可能是【命中的子块片段】
       （长父块是片段，LLM 需要时会自己调 read_parent 拉全文）——
       两者不是一回事，引用要指准出处，给 LLM 的材料要够用。
    """
    offset = len(state.get("sources", []))
    sources: list[dict] = []
    chunks: list[str] = []

    for i, hit in enumerate(hits):
        source_id = f"S{offset + i + 1}"
        snippet = hit.get("snippet") or hit.get("text", "")
        material = hit.get("text", "")
        sources.append(
            {
                "source_id": source_id,
                "kind": kind,
                "doc_id": hit.get("doc_id", ""),
                "doc_title": hit.get("doc_title", ""),
                "section_path": hit.get("section_path", ""),
                "page_no": hit.get("page_no"),
                "snippet": snippet,
                "score": hit.get("score"),
            }
        )
        chunks.append(f"--- {source_id} ---\n{material}")

    return "\n\n".join(chunks), sources
