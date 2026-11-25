"""联网子 agent 的节点。

三个节点：
  plan     决策（唯一的 LLM 决策点）：调 search 还是 finish
  tools    执行工具调用（纯程序，无 LLM）
  finalize 预算耗尽时强制收尾（LLM）

和父 agent 同构：LLM 决策 → 程序执行 → 回到 LLM。
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent.web.prompts import FINALIZE_PROMPT, PLAN_PROMPT
from agent.web.state import WebState
from agent.web.tools import WEB_TOOLS, run_search


# ═══════════════════════════════════════════════════════════
# plan —— 唯一的决策点
# ═══════════════════════════════════════════════════════════
def plan(state: WebState, llm: Any, max_rounds: int, max_evidence: int) -> dict:
    """决定：搜什么（search）还是收工（finish）。

    一次 LLM 调用同时完成"制定计划"和"判断够不够"——它们本来就是一件事：
    看手上的材料，产出下一步动作。所以不拆成 rewrite / analyze 两个节点。

    ⚠️ 上下文完整：msgs 里是这个子 agent 自己的完整历史
       （问题 + 自己的 tool_call + 工具返回的结果）。
       每次调用都带全部历史，所以第二轮它知道自己已经试过什么。
    """
    system = PLAN_PROMPT.format(max_rounds=max_rounds, max_evidence=max_evidence)

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=state.get("query", "")),
        *state.get("msgs", []),
    ]

    ai_msg = llm.bind_tools(WEB_TOOLS).invoke(messages)
    return {"msgs": [ai_msg]}


# ═══════════════════════════════════════════════════════════
# tools —— 执行工具调用
# ═══════════════════════════════════════════════════════════
def run_tools(
    state: WebState,
    max_queries: int,
    max_results: int,
    max_hits: int,
    content_chars: int,
    timeout: int,
    search_depth: str,
) -> dict:
    """执行模型发出的工具调用。

    为什么自己写而不用 prebuilt 的 ToolNode：
      · search 需要 state 里的 source_offset（编全局 S 号）和预算 —— 这些
        不能出现在给模型看的 tool 签名里
      · 编号要跨轮连续（第 2 轮的 S 号接着第 1 轮的排）
    """
    msgs = state.get("msgs", [])
    last = msgs[-1] if msgs else None
    calls = getattr(last, "tool_calls", None) or []

    out: list[Any] = []
    updates: dict[str, Any] = {}

    for call in calls:
        name = call.get("name")
        args = call.get("args") or {}

        if name == "search":
            queries = args.get("queries") or []
            # ⚠️ 编号要跨轮连续：本轮的起点 = 起始 offset + 已积累的来源数
            offset = state.get("source_offset", 0) + len(state.get("web_sources", []))
            text, hits, sources = run_search(
                queries,
                source_offset=offset,
                max_queries=max_queries,
                max_results=max_results,
                max_hits=max_hits,
                content_chars=content_chars,
                timeout=timeout,
                search_depth=search_depth,
            )
            out.append(ToolMessage(content=text, tool_call_id=call["id"], name="search"))
            updates["hits"] = state.get("hits", []) + hits
            updates["web_sources"] = state.get("web_sources", []) + sources
            updates["queries"] = queries
            updates["round"] = state.get("round", 0) + 1

        elif name == "finish":
            updates["report"] = args.get("report") or ""
            out.append(
                ToolMessage(content="已收工，报告已提交。", tool_call_id=call["id"], name="finish")
            )

    return {"msgs": out, **updates}


# ═══════════════════════════════════════════════════════════
# finalize —— 预算耗尽，强制收尾
# ═══════════════════════════════════════════════════════════
def finalize(state: WebState, llm: Any, max_evidence: int) -> dict:
    """预算用完了，用手上已有的材料写最终报告。

    ⚠️ 关键细节：如果上一个 AIMessage 里有【没被应答的 tool_call】
       （比如模型想再搜一次，但预算没了），必须先补一条 ToolMessage。
       否则这条 AIMessage 带着悬空的 tool_call 发回 API 会直接报错。
    """
    msgs = list(state.get("msgs", []))
    extra: list[Any] = []

    last = msgs[-1] if msgs else None
    pending = getattr(last, "tool_calls", None) or []
    if pending:
        answered = {m.tool_call_id for m in msgs if isinstance(m, ToolMessage)}
        for call in pending:
            if call["id"] not in answered:
                extra.append(
                    ToolMessage(
                        content="搜索预算已用尽，无法继续检索。请用现有材料收尾。",
                        tool_call_id=call["id"],
                        name=call.get("name", "search"),
                    )
                )

    context = _format_context(state)

    ai_msg = llm.invoke(
        [
            SystemMessage(content=FINALIZE_PROMPT.format(context=context)),
            *msgs,
            *extra,
        ]
    )

    return {"msgs": extra + [ai_msg], "report": ai_msg.content}


# ═══════════════════════════════════════════════════════════
# 内部工具函数
# ═══════════════════════════════════════════════════════════
def _format_context(state: WebState) -> str:
    """把已经拿到的材料整理成给模型看的文本。"""
    sources = state.get("web_sources", [])
    if not sources:
        return "(no material retrieved)"

    chunks = []
    for src in sources:
        chunks.append(f"--- {src.get('source_id')} ---\n{src.get('snippet', '')}")
    return "\n\n".join(chunks)
