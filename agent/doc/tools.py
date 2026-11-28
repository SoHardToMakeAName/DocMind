"""本地检索子 agent 的工具。

【为什么只有一个工具】
    small-to-big 的【混合策略】：
      · 短父块（≤ config.PARENT_FULL_CHARS）→ 检索时就直接给全文
      · 长父块 → 先给命中的子块片段，LLM 觉得不够时调 read_parent 拉全文

    所以 LLM 唯一需要能做的事就是"我要看完整的父块"。

⚠️ 职责划分（和 agent/web/tools.py 同构）：
  · 这里定义 tool 对象 —— 负责【给模型看 schema + 说明】
  · 真正的【执行】在 nodes.py 里 —— 因为要动 state（把父块全文塞进材料）
"""
from __future__ import annotations

from langchain_core.tools import tool


@tool
def read_parent(parent_id: str) -> str:
    """Read the full text of one parent chunk.

    Use this ONLY when a retrieved excerpt is not enough to answer the question
    and the excerpt came from a long parent chunk. The excerpt shows the exact
    sentences that matched, but the surrounding context is missing — a
    definition's premises, an argument's conclusion, a table's rows below.

    Do NOT call this for every hit. If the excerpt already contains the answer,
    use it. Reading a parent you do not need costs context for nothing.

    Args:
        parent_id: The parent chunk id, e.g. "d_a1b2c3d4_p7". It appears in
            the material you were given, right after the source id.
    """
    from retrieval.backend import read_parent as _read_parent

    parent = _read_parent(parent_id)
    if not parent:
        return f"NOT_FOUND: {parent_id}"

    meta = parent.get("metadata", {})
    header = f"--- {parent_id} | {meta.get('source', '')} ---"
    if meta.get("section_paths"):
        header += " > " + " > ".join(meta["section_paths"])
    return f"{header}\n{parent.get('text', '')}"


# ── 导出给 nodes 用 ───────────────────────────────────────
DOC_TOOLS = [read_parent]
