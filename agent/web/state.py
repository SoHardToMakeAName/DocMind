"""联网子 agent 的状态。

⚠️ 关键设计：消息通道叫 `msgs`，**不叫 `messages`**。
   LangGraph 里父子图同名 key 会共享 —— 如果子图也叫 messages，
   子 agent 的 tool_call / ToolMessage 会灌进父 agent 的对话历史，
   污染父的上下文（而且未配对的 tool_call 会让 API 直接报错）。
   改个名字就彻底隔离。
"""
from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class WebState(TypedDict):
    """联网搜索子 agent 的内部状态。

    ⚠️ 全部是【子 agent 私有】的，父 agent 只收最终的 report + web_sources。
    """

    msgs: Annotated[list[AnyMessage], add_messages]
    """子 agent 自己的对话历史（System + 用户问题 + 自己的 tool_call + 工具结果）。

    每次调用子 agent 都是全新的任务 —— 父 agent 每次给一个自包含的 query，
    所以子 agent 不需要跨轮记住什么。
    """

    query: str
    """父 agent 给的自包含 query。"""

    turn_id: str
    """父 agent 这一轮的 id —— 信号采集器用它把子 agent 的动作挂到同一轮上。"""

    source_offset: int
    """父 agent 已有多少条 source —— 本次命中的 S 号从 offset+1 开始编。"""

    queries: list[str]
    """本轮实际发出的检索式（截断到 max_queries 之后的结果）。"""

    hits: list[dict]
    """历次命中的原始结果（累加）。"""

    web_sources: list[dict]
    """本次新增的结构化来源（已编好全局 S 号），出子图时交给父 agent 追加。"""

    round: int
    """已检索轮数。"""

    report: str
    """最终报告（三段式散文）。"""
