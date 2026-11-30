"""消息卫生 —— 保证发给 API 的消息链【合法】。

OpenAI 兼容协议有一条硬规则（DeepSeek 也会校验）：

    凡是带 tool_calls 的 assistant 消息，后面必须【紧跟】对应数量的
    tool 消息（tool_call_id 一个对一个）。少一条就直接 400：
      "An assistant message with 'tool_calls' must be followed by tool
       messages responding to each 'tool_call_id'."

这里把它变成一条不变式：凡是准备把 messages 交给 LLM，
先过一遍 ensure_tool_calls_answered()，漏掉谁答应的它就替谁补上。
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

ANSWER_MISSING = "（这次工具调用没有结果，请用现有材料作答。）"
"""兜底 ToolMessage 的内容 —— 要说清楚这是兜底，不是真结果。"""

ANSWER_BAD_ARGS = "这次工具调用的参数格式不对，没法执行。请按工具说明重新调用。"
"""参数不合规范时的应答内容。"""


def effective_tool_calls(msg: Any) -> list[dict]:
    """拿到这条消息【真正会被 API 看到的】工具调用。

    ⚠️ 不能只看 msg.tool_calls —— 工具调用的参数不合规范时
    （比如该传数组却传了字符串、或者 arguments 不是合法 JSON），
    LangChain 解析不成功，解析后的 tool_calls 是空的，
    但这次调用会以别的形式留在消息里，而发回 API 时用的就是它 →
    API 看到"assistant 有 tool_calls、后面却没有 tool 消息" → 直接 400。

    三个来源都要认：
      ① msg.tool_calls —— 解析成功的
      ② msg.additional_kwargs["tool_calls"] —— 原始的
      ③ msg.invalid_tool_calls —— 参数不合法、解析失败的（最容易被漏掉）

    返回的每项：{"id", "name", "args"}（args 尽量是 dict；
    解析不出来时是 {"__raw__": 原始文本}）。
    """
    calls: list[dict] = []
    seen: set[Any] = set()

    for c in getattr(msg, "tool_calls", None) or []:
        calls.append(c)
        seen.add(c.get("id"))

    raw = (getattr(msg, "additional_kwargs", None) or {}).get("tool_calls") or []
    for c in raw:
        cid = c.get("id")
        if cid in seen:
            continue
        seen.add(cid)
        fn = c.get("function") or {}
        args = c.get("args")
        if args is None:
            args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (TypeError, ValueError):
                args = {"__raw__": args}
        calls.append({"id": cid, "name": fn.get("name") or c.get("name"), "args": args or {}})

    for c in getattr(msg, "invalid_tool_calls", None) or []:
        cid = c.get("id")
        if cid in seen:
            continue
        seen.add(cid)
        args = c.get("args")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (TypeError, ValueError):
                args = {"__raw__": args}
        calls.append({
            "id": cid,
            "name": c.get("name") or "unknown",
            "args": args if isinstance(args, dict) else {"__raw__": args},
            "invalid": True,
        })

    return calls


def ensure_tool_calls_answered(messages: list[Any]) -> list[Any]:
    """返回一份【每个 tool_call 都有应答】的消息链。

    规则：
      · assistant 消息带 tool_calls → 紧跟的 tool 消息要覆盖每一个 tool_call_id
      · 缺哪个就在【紧跟的位置】补一条 ToolMessage
        （追加到链尾不行 —— 中间隔着别的消息，API 一样不认）
      · 已经答过的原样保留

    实现上把"assistant 后面紧跟的那段 tool 消息"重排成
    【和 tool_calls 一一对应、顺序一致】的形式。
    """
    out: list[Any] = []
    i = 0
    n = len(messages)

    while i < n:
        msg = messages[i]
        calls = effective_tool_calls(msg) if isinstance(msg, AIMessage) else []
        if not calls:
            out.append(msg)
            i += 1
            continue

        out.append(msg)

        j = i + 1
        segment: list[ToolMessage] = []
        while j < n and isinstance(messages[j], ToolMessage):
            segment.append(messages[j])
            j += 1

        by_id = {m.tool_call_id: m for m in segment}
        for call in calls:
            cid = call.get("id")
            answered = by_id.get(cid)
            if answered is None:
                bad = call.get("invalid") or "__raw__" in (call.get("args") or {})
                answered = ToolMessage(
                    content=ANSWER_BAD_ARGS if bad else ANSWER_MISSING,
                    tool_call_id=cid,
                    name=call.get("name") or "unknown",
                )
            out.append(answered)

        # 段里多出来的、没对应任何 tool_call 的 tool 消息：留着
        matched = {c.get("id") for c in calls}
        out.extend(m for m in segment if m.tool_call_id not in matched)

        i = j

    return out


def count_dangling(messages: list[Any]) -> int:
    """数一共有几个 tool_call 没人应答（给测试和埋点用）。"""
    n = 0
    for i, msg in enumerate(messages):
        calls = effective_tool_calls(msg) if isinstance(msg, AIMessage) else []
        if not calls:
            continue
        answered = {
            m.tool_call_id
            for m in messages[i + 1:]
            if isinstance(m, ToolMessage)
        }
        n += sum(1 for c in calls if c.get("id") not in answered)
    return n
