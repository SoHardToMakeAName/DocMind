"""联网子 agent 的工具。

⚠️ 职责划分：
  · 这里定义 tool 对象 —— 负责【给模型看 schema + 说明】
  · 真正的【执行】在 nodes.run_tools 里 —— 因为执行时要知道 state 里的
    source_offset（编全局 S 号）和本轮预算，而 tool 的签名是给模型看的，
    不能把这些内部参数暴露给模型。

检索的底层实现只有一份，在 retrieval/backend.py。
"""
from __future__ import annotations

from langchain_core.tools import tool

from retrieval.backend import _hit_key, search_web_tavily_multi


# ── 工具实现（真身）───────────────────────────────────────
def run_search(
    queries: list[str],
    source_offset: int,
    max_queries: int,
    max_results: int,
    max_hits: int,
    content_chars: int,
    timeout: int,
    search_depth: str,
    seen_keys: set[str] | None = None,
) -> tuple[str, list[dict], list[dict]]:
    """执行一轮检索。

    返回 (给模型看的文本, 命中的 hit, 编好号的 sources)。

    ⚠️ seen_keys：跨轮去重。不同轮次往往会搜到同一批网页，
       不去重的话父 agent 的来源列表会出现大量重复条目。
    """
    queries = [q.strip() for q in (queries or []) if q and q.strip()][:max_queries]
    if not queries:
        return "NO_RESULTS", [], []

    hits = search_web_tavily_multi(
        queries,
        max_results=max_results,
        timeout=timeout,
        search_depth=search_depth,
    )

    # 跨轮去重
    if seen_keys:
        hits = [h for h in hits if _hit_key(h) not in seen_keys]

    hits = hits[:max_hits]

    sources: list[dict] = []
    chunks: list[str] = []
    for i, hit in enumerate(hits):
        source_id = f"S{source_offset + i + 1}"
        body = (hit.get("text") or "")[:content_chars]
        hit = {**hit, "text": body}
        sources.append(
            {
                "source_id": source_id,
                "kind": "web",
                "doc_title": hit.get("doc_title", ""),
                "section_path": hit.get("section_path", ""),
                "page_no": None,
                "snippet": body,
                "score": hit.get("score"),
            }
        )
        header = f"--- {source_id} --- {hit.get('doc_title', '')}"
        url = hit.get("url") or ""
        if url:
            header += f"\n{url}"
        chunks.append(f"{header}\n{body}")

    text = "\n\n".join(chunks) if chunks else "NO_RESULTS"
    return text, hits, sources


# ── 给模型看的 tool 定义 ──────────────────────────────────
@tool
def search(queries: list[str]) -> str:
    """Search the public web.

    Use this for anything that is NOT in the user's own files: recent events,
    official documentation, public knowledge, academic sources, company or product
    information.

    Args:
        queries: 2-3 search queries, each one a separate string in the array.
            Example: ["Marquez Nobel Prize speech 1982", "Carpentier Kingdom of this World prologue"]
            - One query PER ARRAY ELEMENT. Do NOT join several queries into one
              string ("foo bar baz" as a single element searches badly).
            - Short keyword queries, not full questions.
            - Add the English name when a Chinese topic has one.
            - Cover a different angle each round instead of repeating the last one.
    """
    # 真正执行在 nodes.run_tools 里（那里才知道 source_offset 和预算）。
    # 这里的函数体只在被独立绑定时兜底用。
    return run_search(
        queries,
        source_offset=0,
        max_queries=3,
        max_results=5,
        max_hits=10,
        content_chars=2000,
        timeout=30,
        search_depth="basic",
    )[0]


@tool
def finish(report: str) -> str:
    """Finish the search and report back to the parent agent.

    Call this when the material you have is enough to answer the question, or when
    you have searched as much as the budget allows and want to report what you have.

    Args:
        report: The final report, with exactly three sections:

            【结论】 2-4 sentences: what you found, or plainly what you could not find.
            【依据】 one line per supporting fact, prefixed with the source id it
                    came from, like "- [[S1]] ...". Use ids exactly as they appear
                    in the results, at most 5 lines.
            【缺口】 what is still missing and why you could not get it by searching,
                    or "无" if nothing is missing.

            Only put something in 【缺口】 when the missing information CANNOT be
            obtained by searching — the user's own files, an unresolved reference.
            A search that returned nothing belongs in 【结论】, not in 【缺口】.
    """
    return "已收工，报告已提交给父 agent。"


# ── 导出给 nodes 用 ───────────────────────────────────────
WEB_TOOLS = [search, finish]
