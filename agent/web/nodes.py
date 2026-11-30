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

from agent.message_guard import effective_tool_calls, ensure_tool_calls_answered
from agent.web.prompts import FINALIZE_PROMPT, PLAN_PROMPT
from agent.web.state import WebState
from agent.web.tools import WEB_TOOLS, run_search
from evolution.signals import record
from retrieval.backend import _hit_key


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

    # 发给 API 之前过一遍守卫：历史里只要有一条 tool_call 没人应答，
    # API 就会拒收（"insufficient tool messages following tool_calls message"）。
    messages = ensure_tool_calls_answered(messages)

    ai_msg = llm.bind_tools(WEB_TOOLS).invoke(messages)

    # 🚨 在线埋点：plan 的每一次决策（打算搜什么 / 打算收工）
    #    用 effective_tool_calls：参数不合规范时解析结果是空的，
    #    但那次调用依然存在 —— 也算一次决策。
    calls = effective_tool_calls(ai_msg)
    record(
        state.get("turn_id", ""),
        "web",
        "plan",
        round=state.get("round"),
        calls=[
            {"name": c.get("name"), "args": c.get("args", {})} for c in calls
        ],
        content=(ai_msg.content if isinstance(ai_msg.content, str) else "")[:500],
    )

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

    ⚠️ 两个必须处理的细节：
      1. 模型可能在【一轮里发多个 search 调用】。所以本轮的检索式是
         【总预算 max_queries】，不是每个调用各给 max_queries ——
         否则模型一轮就能烧掉 3×3 个 Tavily 额度。
      2. 多个调用的结果必须【累加】，不能互相覆盖（覆盖会丢数据）。
    """
    msgs = state.get("msgs", [])
    last = msgs[-1] if msgs else None
    # ⚠️ 用 effective_tool_calls（解析后的 + 原始的）——
    #    模型传的参数不合 schema 时，LangChain 解析不出来，
    #    但原始调用还在 additional_kwargs 里 —— 那次调用照样要执行/应答，
    #    不然它就悬空了（→ API 400）。
    calls = effective_tool_calls(last) if last is not None else []

    out: list[Any] = []
    new_hits: list[dict] = []
    new_sources: list[dict] = []
    queries_used: list[str] = []
    query_budget = max_queries  # 本轮总共允许的检索式数
    report: str | None = None
    searched = False  # 本轮是否真的执行过检索（哪怕结果全被去重）

    # 跨轮去重用的 key 集合
    seen_keys = {
        (s.get("section_path") or "").strip().rstrip("/").lower()
        for s in state.get("web_sources", [])
    }

    for call in calls:
        name = call.get("name")
        args = call.get("args") or {}

        if name == "search":
            # ⚠️ 参数不是合法 JSON（LangChain 解析失败的那类调用）——
            #    别硬跑（跑出来也是垃圾），直接告诉模型格式不对，让它改。
            if call.get("invalid") or "__raw__" in (args or {}):
                out.append(
                    ToolMessage(
                        content=(
                            "这次 search 的参数格式不对（不是合法的 JSON 数组），"
                            "请改成 {\"queries\": [\"检索式1\", \"检索式2\"]} 再调用。"
                        ),
                        tool_call_id=call["id"],
                        name="search",
                    )
                )
                continue

            if query_budget <= 0:
                # ⚠️ 必须给每个 tool_call 都回一条 ToolMessage，
                #    否则会有悬空的 tool_call，下一次 API 调用直接报错
                out.append(
                    ToolMessage(
                        content="本轮的检索式额度已用完。请先用现有材料判断够不够。",
                        tool_call_id=call["id"],
                        name="search",
                    )
                )
                continue

            # ⚠️ 模型可能把 queries 传成【字符串】而不是数组。
            #    直接迭代字符串会变成逐【字】检索（查"卡""彭""铁"），
            #    拿回一堆不相关的网页。
            #    这里统一成数组：一个字符串就当一个检索式
            #    （不按空格切 —— 中文按空格切出来的碎片没有检索价值）。
            raw = args.get("queries")
            if isinstance(raw, str):
                raw_queries = [raw.strip()] if raw.strip() else []
            elif isinstance(raw, (list, tuple)):
                raw_queries = [q.strip() for q in raw if isinstance(q, str) and q.strip()]
            else:
                raw_queries = []

            queries = raw_queries[:query_budget]
            query_budget -= len(queries)

            # 编号要跨轮连续：本轮的起点 = 起始 offset + 已积累的来源数
            offset = state.get("source_offset", 0) + len(state.get("web_sources", [])) + len(new_sources)

            text, hits, sources = run_search(
                queries,
                source_offset=offset,
                max_queries=len(queries),
                max_results=max_results,
                max_hits=max_hits,
                content_chars=content_chars,
                timeout=timeout,
                search_depth=search_depth,
                seen_keys=seen_keys,
            )
            for h in hits:
                seen_keys.add(_hit_key(h))

            out.append(ToolMessage(content=text, tool_call_id=call["id"], name="search"))
            searched = True
            new_hits += hits

            record(
                state.get("turn_id", ""),
                "web",
                "search",
                queries=queries,
                hits=len(hits),
                new_sources=len(sources),
                round=(state.get("round") or 0) + 1,
            )
            new_sources += sources
            queries_used += queries

        elif name == "finish":
            report = (call.get("args") or {}).get("report") or ""
            out.append(
                ToolMessage(content="已收工，报告已提交。", tool_call_id=call["id"], name="finish")
            )

        else:
            # 未知工具名也必须回一条 ToolMessage，否则这次调用悬空，
            #    下一次请求会被 API 拒收。
            out.append(
                ToolMessage(
                    content=f"没有名为 {name!r} 的工具，请只用 search 或 finish。",
                    tool_call_id=call["id"],
                    name=name or "unknown",
                )
            )

    updates: dict[str, Any] = {}
    if searched:
        updates["web_sources"] = state.get("web_sources", []) + new_sources
        updates["hits"] = state.get("hits", []) + new_hits
        updates["queries"] = queries_used
        # 一轮 = 一次 plan 里做的检索（不管发了几个 search 调用）
        # ⚠️ 即使这轮全被去重了（新来源为 0）也要计数 —— 否则模型可以
        #    反复搜同样的词刷轮次，绕开预算上限
        updates["round"] = (state.get("round") or 0) + 1
    if report is not None:
        updates["report"] = report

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
    pending = effective_tool_calls(last) if last is not None else []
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

    # 再过一遍守卫：extra 只补了"最后一条"的应答，
    #    历史里更早的悬空调用由守卫统一处理
    final_messages = ensure_tool_calls_answered(
        [
            SystemMessage(content=FINALIZE_PROMPT.format(context=context)),
            *msgs,
            *extra,
        ]
    )

    ai_msg = llm.invoke(final_messages)

    # 🚨 在线埋点：预算耗尽强制收尾 —— 这是"搜得太多"的信号
    record(
        state.get("turn_id", ""),
        "web",
        "finalize",
        round=state.get("round"),
        sources=len(state.get("web_sources", [])),
        dangling_calls=len(pending),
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
