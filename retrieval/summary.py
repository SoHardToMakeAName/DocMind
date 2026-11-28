"""文档摘要生成 —— 每篇文档一个摘要，LLM 生成。

【为什么需要摘要】
    主人的书评之间【没有显式引用关系】，只有内容上的隐式联系。
    要挖出这种联系，图的边只能来自【内容本身】——
    而内容的最强表示就是"这篇文档在讲什么" = 摘要。

    所以摘要不是可选的锦上添花，它是【建边的原料】：
        文档全文 → LLM 摘要 → embedding → 两两相似度 → 建边

【摘要存哪】
    registry.summary（已有字段，Day 2 就留好了）。
    摘要还要单独 embedding 存进向量库（见 doc_summary_store.py），
    因为建边时需要的是【向量】而不是文本。

【摘要 vs 平均 chunk 向量 —— 完全不同，不能互相代替】
    · 平均 chunk 向量 = 全文所有片段的"重心"，长文档会被稀释，
      而且它【没有说这篇文档在讲什么】，只是主题的模糊平均
    · 摘要 = LLM 读完全文后的一句话概括，是【语义浓缩】

    实测上：平均向量会让两篇都提到"电影"但讲不同导演的笔记变得很像；
    摘要能区分"这篇讲戈达尔"和"这篇讲李沧东"。

【成本】
    全篇发 LLM（主人的个人笔记 → 接受整篇进 API）。
    32 篇文档 × 一次调用。
"""
from __future__ import annotations

import time
from pathlib import Path

import config

SUMMARY_PROMPT = """\
请为下面这篇文档写一段摘要，用中文，不超过 150 字。

要求：
1. 概括这篇文档【在讲什么】，而不是复述它怎么写的
2. 如果是读书笔记/论文，说清【讨论的对象】和【核心观点】
3. 如果是技术文档，说清【解决什么问题】和【用了什么方法】
4. 不要评价、不要总结全文结构、不要写"本文分为三部分"这类废话
5. 如果文档本身就是短笔记，直接写出它的内容要点

只输出摘要正文，不要任何前缀或解释。

文档标题：{title}

文档内容：
{content}
"""


def build_summary_prompt(title: str, content: str) -> str:
    return SUMMARY_PROMPT.format(title=title, content=content)


def truncate_content(text: str, max_chars: int = 12000) -> str:
    """截断过长内容。

    ⚠️ 12000 字 ≈ 8~10k token，在 DeepSeek 的上下文里没问题，
       而且主人的笔记最长也就 2400 字（pdf 论文另说）。
       论文类（22MB / 11 万字）会被截断 —— 这是可接受的：
       摘要只需要覆盖主题和主要论点，不需要覆盖每个实验细节。
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[内容已截断]"


def generate_summary(llm, title: str, content: str) -> str:
    """调 LLM 生成摘要。失败抛异常（调用方决定要不要重试）。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    resp = llm.invoke(
        [
            SystemMessage(content="你是一个擅长精炼概括的助手。"),
            HumanMessage(
                content=build_summary_prompt(title, truncate_content(content))
            ),
        ]
    )
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    return text.strip()


def generate_summaries(
    registry,
    llm,
    documents_dir: Path | None = None,
    force: bool = False,
    verbose: bool = True,
) -> list[dict]:
    """给所有【还没有摘要】的文档生成摘要。

    ⚠️ 增量：已有摘要的跳过（除非 force=True）。
       重新生成要花 API 额度，没理由重复花。

    返回 [{"doc_id", "title", "summary", "error"}]
    """
    from retrieval.ingest import doc_full_text

    documents_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    docs = registry.list_all()

    targets = [d for d in docs if force or not (d.get("summary") or "").strip()]
    if verbose:
        print(f"共 {len(docs)} 篇，需要生成摘要 {len(targets)} 篇")

    results = []
    for i, doc in enumerate(targets, start=1):
        title = doc.get("title", "")
        doc_id = doc["doc_id"]
        try:
            content = doc_full_text(doc_id, documents_dir)
            summary = generate_summary(llm, title, content)
            if summary:
                registry.update_summary(doc_id, summary)
            results.append(
                {"doc_id": doc_id, "title": title, "summary": summary, "error": None}
            )
            if verbose:
                preview = summary[:52] if summary else "（空）"
                print(f"  [{i:>2}/{len(targets)}] {title[:26]:<28} {preview}")
        except Exception as exc:  # noqa: BLE001 —— 一篇失败不该中断整批
            results.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "summary": "",
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                }
            )
            if verbose:
                print(f"  [{i:>2}/{len(targets)}] {title[:26]:<28} ✗ {exc}")

        # 限速：别把 API 打爆
        if i < len(targets):
            time.sleep(0.3)

    if verbose:
        ok = sum(1 for r in results if not r["error"])
        print(f"\n成功 {ok} / {len(results)}")
    return results
