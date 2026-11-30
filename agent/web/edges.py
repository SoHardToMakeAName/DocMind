"""联网子 agent 的条件边。

和父 agent 同样的分工：
  · 模型决定（tool 调用）→ 体现在 msgs 里的 tool_calls
  · 程序决定（路由）      → 体现在这里的路由函数

唯一由程序兜底的是【检索预算】——它防的是"模型在搜索上死循环"，
不是替模型判断"够不够"。
"""
from __future__ import annotations

from typing import Literal

from agent.message_guard import effective_tool_calls
from agent.web.state import WebState

Route = Literal["tools", "plan", "finalize", "end"]


def route_after_plan(state: WebState, max_rounds: int) -> Route:
    """plan 之后：执行工具，还是收工。

    三种情况：
      · 模型没调工具            → finalize（它大概是直接说了答案，
                                   强制它整理成报告格式）
      · 想搜，但预算已用尽      → finalize
      · 其他（search / finish） → tools
    """
    msgs = state.get("msgs", [])
    last = msgs[-1] if msgs else None
    # 必须用 effective_tool_calls（解析成功的 + 原始的）：
    #    参数不合规范时 LangChain 解析不出来，那次调用仍在消息里。
    #    这里要是看不见它，就会误判成"模型没调工具"→ 走 finalize，
    #    而那次调用会被一起发回 API → 被拒收。
    calls = effective_tool_calls(last) if last is not None else []

    if not calls:
        return "finalize"

    names = {c.get("name") for c in calls}
    if "search" in names and (state.get("round") or 0) >= max_rounds:
        return "finalize"

    return "tools"


def route_after_tools(state: WebState) -> Route:
    """工具执行之后：收工了还是继续下一轮。

    ⚠️ 用 `is not None` 判断 report —— 模型可能交了一份空报告，
       那是"收工了"，不是"没交"。
    """
    if state.get("report") is not None:
        return "end"
    return "plan"
