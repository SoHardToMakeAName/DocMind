"""上下文压缩 —— 对话太长时把老消息压成摘要。

【照着 claude-code-main 的做法】
    claude-code 的 compact：
      1. 估算 token 数（roughTokenCountEstimation: len/4）
      2. 超过阈值 → 让 LLM 写一份结构化摘要
      3. 摘要**替换**老消息，但**保留最近几条原文**
      4. 摘要以一条 HumanMessage 注入（"This session is being continued..."）

    我们照搬这个结构，只做必要的简化：
      · claude-code 压缩整个前缀；我们压缩"老消息"（保留最近 N 条原文）
      · claude-code 保留完整 transcript 路径；我们不存 transcript

【为什么用【保留最近 N 条原文】而不是全压成摘要】
    全压成摘要会丢掉最近几轮的原文 —— 用户的措辞、指代、刚说过的
    "改成 XX" 这类细节会丢。保留最近 4~6 条原文能保住"当前话题"的精度。

【token 估算】
    不用 tiktoken 精算 —— DeepSeek 的 tokenizer 和 tiktoken 不一样，
    精算出来的数也是错的。用字符数估算就够（阈值本来就有 buffer）。
    中文按 1 字 ≈ 1 token 估（DeepSeek 中文大约 1~1.5 字一个 token），
    英文按 4 字符 ≈ 1 token。
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

CJK_RE = re.compile(r"[一-鿿　-〿＀-￯]")

COMPRESS_PROMPT = """\
Your task is to create a detailed summary of the conversation so far, so that
work can continue without losing context.

This summary must preserve:
1. The user's explicit requests and intent (what they asked for, in their terms)
2. Key decisions that were made and WHY they were made
3. Facts retrieved from the user's documents (file names, section paths, exact
   figures, terminology) — these are needed to answer later questions
4. Unresolved questions and pending tasks
5. Any constraint or preference the user stated ("简单就是好", "不要写代码",
   "优先用成熟产品", …) — these are instructions that still apply

Do NOT include:
- Tool-call mechanics, ids, internal identifiers, or message ordering
- Your own reasoning process
- Anything the user said that was later retracted

Write the summary in the user's language if they wrote in Chinese, otherwise
in English. Keep it under 600 words. Prefer concrete facts over narration.
"""


def estimate_tokens(messages: list[BaseMessage]) -> int:
    """估算一组消息的 token 数。

    中文 1 字 ≈ 1 token，其他字符 4 个 ≈ 1 token。
    （DeepSeek 的真实比例大致如此；tiktoken 对中文不准，反而误导）
    """
    total = 0
    for msg in messages:
        content = msg.content
        if not isinstance(content, str):
            content = str(content)
        cjk = len(CJK_RE.findall(content))
        other = len(content) - cjk
        total += cjk + other // 4
    return total


def should_compress(
    messages: list[BaseMessage],
    summary: str,
    max_tokens: int,
    keep_recent: int,
) -> bool:
    """要不要压缩。

    ⚠️ 老消息不足 keep_recent 条时【不压】—— 压了也没省什么，
       反而把仅有的上下文弄丢了。
    """
    if len(messages) <= keep_recent:
        return False
    current = estimate_tokens(messages)
    if summary:
        current += estimate_tokens([HumanMessage(content=summary)])
    return current > max_tokens


def compress_messages(
    messages: list[BaseMessage],
    llm: Any,
    keep_recent: int = 4,
    previous_summary: str = "",
) -> tuple[list[BaseMessage], str]:
    """把老消息压成摘要，返回 (新消息列表, 新摘要)。

    新消息列表 = [摘要 HumanMessage] + 最近 keep_recent 条原文。

    ⚠️ 失败时【不丢上下文】：LLM 报错就原样返回原消息 + 原摘要。
       压缩是优化手段，不该让它把对话搞坏。
    """
    if len(messages) <= keep_recent:
        return messages, previous_summary

    old = messages[:-keep_recent]
    recent = messages[-keep_recent:]

    transcript_parts: list[str] = []
    if previous_summary:
        transcript_parts.append(
            f"[EARLIER SUMMARY — already compressed once]\n{previous_summary}\n"
        )
    for msg in old:
        role = "USER" if isinstance(msg, HumanMessage) else "ASSISTANT"
        content = msg.content
        if not isinstance(content, str):
            content = str(content)
        if content:
            transcript_parts.append(f"[{role}]\n{content}\n")

    try:
        response = llm.invoke(
            [
                SystemMessage(content=COMPRESS_PROMPT),
                HumanMessage(content="\n\n".join(transcript_parts)),
            ]
        )
        summary = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
    except Exception:  # noqa: BLE001 —— 压不动就不压，别把对话弄坏
        return messages, previous_summary

    if not summary.strip():
        return messages, previous_summary

    header = (
        "This session is being continued from an earlier part of the "
        "conversation. The summary below covers the earlier portion.\n\n"
        f"Summary:\n{summary.strip()}\n\n"
        "Recent messages are preserved verbatim below."
    )

    return [HumanMessage(content=header), *recent], summary
