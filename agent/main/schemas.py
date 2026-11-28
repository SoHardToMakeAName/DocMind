"""结构化输出的 schema。

参考：agentic-rag-for-dummies-main/project/rag_agent/schemas.py
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OrchestratorDecision(BaseModel):
    """orchestrator 节点的结构化输出：决定下一步做什么。"""

    action: Literal["search_document", "search_web", "clarify", "answer"] = Field(
        description=(
            "Next action to take. "
            "'search_document' = search the user's uploaded local files (personal "
            "notes, technical docs, papers, industry reports). "
            "'search_web' = search the public web. "
            "'clarify' = ask the user one clarifying question. "
            "'answer' = write the answer from the material already retrieved."
        )
    )

    query: str = Field(
        default="",
        description=(
            "Focused search query with concrete keywords, used when action is "
            "'search_document' or 'search_web'. Empty otherwise."
        ),
    )

    question: str = Field(
        default="",
        description=(
            "The single clarifying question to ask the user, used when action is "
            "'clarify'. Empty otherwise."
        ),
    )


class DocRouterDecision(BaseModel):
    """本地检索子 agent 的 router 判断：query 够不够明确。

    ⚠️ 这里用结构化是必要的 —— 程序要【分支】（clear / unclear 走两条完全
       不同的路）。报告内容本身仍然是散文（见 agent/doc/prompts.py）。
    """

    clear: bool = Field(
        description=(
            "True if the question can be answered by searching the user's files. "
            "A vague-but-actionable question is still clear — only an unresolved "
            "reference or information that only the user has makes it unclear. "
            "False only if the question itself needs the user's input before "
            "any search is worth doing."
        ),
    )

    question: str = Field(
        default="",
        description=(
            "The single question to ask the user, used when clear is False. "
            "Empty otherwise."
        ),
    )

    reason: str = Field(
        default="",
        description=(
            "One sentence explaining the decision. Especially for clear=False, "
            "say what exactly is missing."
        ),
    )
