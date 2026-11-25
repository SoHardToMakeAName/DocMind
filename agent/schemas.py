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
