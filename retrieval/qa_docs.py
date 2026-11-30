"""QA 文档 —— 把一段聊天记录总结成一篇【可检索的文档】，并和原始文档建边。

【为什么要有这个】
    用户的提问方式本身就是最好的检索式 ——
    "帮我查一下某某论文里怎么做的对比学习"，
    比"对比学习"这种干巴巴的关键词命中率高得多，
    因为它带着上下文、口语化的说法、和主人真正关心的切面。

    但这些提问【只存在于对话记录里】，agent 下次就找不到了。
    把问答存成文档 = 把"主人的检索式"沉淀成可召回的知识。

    另一层价值：问答文档天然记录了"哪些文档能回答什么问题"——
    这就是 qa 边的语义（见下）。

【三步】
    1. 读历史   —— 从 checkpointer（对话记录）里取出消息
    2. 总结     —— LLM 把问答整理成自包含的 markdown
    3. 落盘+入库 —— 写成 .md 放进 documents/qa/，走【普通文档的流水线】
                    （注册表 + 父块 + 向量）→ 于是它能被 RAG 检索、被引用、
                    能被 /deldoc 删掉，和别的文档没有任何区别。

【qa 边连谁？—— 连"那轮问答实际检索到的原始文档"】
    ⚠️ 这不是从文档内容能推出来的（文档里没写"我回答这个问题时查了谁"），
       所以必须【在线埋点】：子 agent 每次检索都把 doc_ids 记进 signals 表
       （见 agent/doc/nodes.py 的 rag_search / graph_search 信号）。
       事后再也拿不到 —— state 跨轮会重置，只有轨迹表留得住。

    兜底：总结文本里出现的文档标题（《…》）→ 注册表反查 doc_id。
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config

# ═══════════════════════════════════════════════════════════
# 1. 读历史
# ═══════════════════════════════════════════════════════════


@dataclass
class ChatMessage:
    """一条【可见】的对话消息。"""

    index: int
    """在可见消息列表里的序号（GUI 用它做区间选择）。"""

    role: str
    """user | assistant"""

    content: str
    preview: str
    """前 60 字，给 GUI 当下拉选项的标签。"""


def _checkpoint_db_path() -> Path:
    from agent.main.graph import CHECKPOINT_DB_PATH

    return CHECKPOINT_DB_PATH


def list_threads() -> list[dict]:
    """列出所有有对话记录的会话（新的在前）。

    ⚠️ 直接查 sqlite 拿 thread_id —— 比把 100 多个 checkpoint 全反序列化快得多。
       checkpoint_id 是 uuid6（时间有序），所以 MAX() 就是"最新的那个"。
    """
    db = _checkpoint_db_path()
    if not db.exists():
        return []

    try:
        conn = sqlite3.connect(str(db))
        rows = conn.execute(
            "SELECT thread_id, MAX(checkpoint_id) AS last FROM checkpoints "
            "GROUP BY thread_id ORDER BY last DESC"
        ).fetchall()
        conn.close()
    except sqlite3.Error:
        return []

    out = []
    for thread_id, _ in rows:
        msgs = load_messages(thread_id)
        if not msgs:
            continue
        first_user = next((m for m in msgs if m.role == "user"), None)
        out.append(
            {
                "thread_id": thread_id,
                "n_messages": len(msgs),
                "preview": (first_user.preview if first_user else "(没有用户消息)"),
            }
        )
    return out


def load_messages(thread_id: str) -> list[ChatMessage]:
    """取某个会话的消息（过滤掉 tool 消息和带 tool_call 的 AI 消息）。

    ⚠️ 只要"人能看到的"对话：用户问的 + 助手答的。
       工具调用、检索报告、思考过程都不该进 QA 文档 ——
       它们是过程，不是知识。
    """
    from agent.main.graph import get_checkpointer

    try:
        with get_checkpointer() as saver:
            tup = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    except Exception:  # noqa: BLE001 —— 历史读不出来不该让整个 GUI 崩
        return []

    if tup is None:
        return []

    raw = (tup.checkpoint or {}).get("channel_values", {}).get("messages", []) or []

    out: list[ChatMessage] = []
    for msg in raw:
        role = getattr(msg, "type", "") or ""
        content = getattr(msg, "content", "") or ""
        if not isinstance(content, str):
            content = str(content)
        content = content.strip()

        if role == "human":
            pass
        elif role == "ai":
            # 带 tool_call 的 AI 消息是"过程"，不是回答
            if getattr(msg, "tool_calls", None):
                continue
        else:
            continue  # tool / system / 其他

        if not content:
            continue

        preview = content.replace("\n", " ")[:60]
        out.append(
            ChatMessage(
                index=len(out),
                role="user" if role == "human" else "assistant",
                content=content,
                preview=preview,
            )
        )
    return out


def messages_to_text(messages: list[ChatMessage]) -> str:
    """把消息列表转成给 LLM 看的纯文本。"""
    parts = []
    for m in messages:
        who = "用户" if m.role == "user" else "助手"
        parts.append(f"{who}：{m.content}")
    return "\n\n".join(parts)


def trim_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    """太长就截断（保留最新的）。"""
    if len(messages) <= config.QA_MAX_MESSAGES:
        return messages
    return messages[-config.QA_MAX_MESSAGES :]


# ═══════════════════════════════════════════════════════════
# 2. 总结
# ═══════════════════════════════════════════════════════════

SUMMARIZE_PROMPT = """你是一个知识整理员。把下面这段问答对话整理成一篇【自包含的 markdown 文档】。

要求：
1. 只保留有实质内容的问答。寒暄、闲聊、"我没找到资料"这类无效回答一律丢掉。
2. 每个问答写成这样的结构（不要写"用户问""助手答"这类对话痕迹）：

   ## Q: <把问题概括成一句清楚的话>
   <答案要点。展开写清楚，保留原文的关键信息、数据、结论。>

3. 答案必须【自包含】：不许出现"上面说的那个""如前所述"这种指代 ——
   读者只看到这篇文档，看不到原对话。
4. 如果答案里引用了具体的文档（原文出现书名号《》或明确的文档名），
   在最后加一节：

   ## 来源文档
   - 《文档标题》

5. ⚠️ 不要编造对话里没有的内容。没有把握的细节就别写。
6. 文档标题我已经给好了，你只输出正文（不要 frontmatter，不要一级标题）。

对话内容：
{chat}
"""


def summarize_chat(messages: list[ChatMessage], llm: Any) -> str:
    """把一段对话总结成 markdown 正文（不含 frontmatter）。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    msgs = trim_messages(messages)
    text = messages_to_text(msgs)
    if len(text) > config.QA_MAX_CHARS:
        text = text[-config.QA_MAX_CHARS :]

    resp = llm.invoke(
        [
            SystemMessage(content=SUMMARIZE_PROMPT.format(chat=text)),
            HumanMessage(content="请输出整理后的 markdown 正文。"),
        ]
    )
    content = resp.content if isinstance(resp.content, str) else str(resp.content)
    return content.strip()


# ═══════════════════════════════════════════════════════════
# 3. 落盘 + 入库 + 建边
# ═══════════════════════════════════════════════════════════

_UNSAFE = re.compile(r'[\\/:*?"<>|\r\n\t]+')
"""Windows 文件名里不能用的字符（+ 换行/制表符）。"""


def _safe_filename(title: str) -> str:
    name = _UNSAFE.sub("_", title).strip().strip(".")
    name = re.sub(r"\s+", "_", name)
    return name[:80] or "qa"


def _auto_summary(body: str) -> str:
    """从正文里抽一句话当摘要。

    ⚠️ 不要直接拿正文开头 —— 正文是 markdown，
       "## Q: xxx" 这种行在 YAML 里会被当成注释（# 开头），
       而且标题里可能有冒号（会破坏 YAML）。
       所以摘要单独抽，且最后交给 yaml 去转义。
    """
    m = re.search(r"^##\s*Q[:：]\s*(.+)$", body, re.M)
    if m:
        return m.group(1).strip()[:100]
    flat = re.sub(r"[#*`>\[\]（）()]", " ", body)
    return " ".join(flat.split())[:100]


def _frontmatter(title: str, tags: list[str], summary: str, thread_id: str) -> str:
    """生成 YAML frontmatter。

    ⚠️ 必须用 yaml.safe_dump 转义，不能手拼字符串：
       标题里可能有冒号（"Q: 验证"），摘要里可能有 '#'（会被当注释）——
       手拼出来的 YAML 解析失败时，parser 会【静默丢掉整个 frontmatter】，
       于是这篇 QA 文档既没有标题也没有 tag。
    """
    import datetime

    import yaml

    meta = {
        "title": title,
        "tags": tags,
        "summary": summary,
        "date": datetime.date.today().isoformat(),
        "source_thread": thread_id,
    }
    dumped = yaml.safe_dump(
        meta, allow_unicode=True, sort_keys=False, default_flow_style=False
    ).strip()
    return f"---\n{dumped}\n---\n\n"


def source_doc_ids(
    thread_id: str, user_inputs: list[str], body: str = ""
) -> tuple[list[str], list[str]]:
    """找出"这段问答涉及的原始文档"（兜底路径）。

    返回 (doc_ids, 说明文字)。

    ⚠️ 【这是兜底，不是首选】——
       首选是"答案里真正引用过的那几篇"（GUI 用 S 号 → doc_id 精确拿到）。
       这里的两个来源都偏【召回级】：
         ① 轨迹：这几轮检索命中了哪些文档（signals 的 doc_ids，按召回顺序）
         ② 正文里的标题：《…》出现过的文档名 → 注册表反查

    ⚠️ ① 只取前 5 篇：
       一次检索能召回二三十篇，全连上就成 hub 了 ——
       PPR 扩散会把这篇 QA 带到一堆没关系的文档上，
       正是我们一直在治的"噪声边"问题。
    """
    from evolution.signals import get_store
    from retrieval.registry import DocRegistry

    doc_ids: list[str] = []
    notes: list[str] = []

    # ── ① 轨迹（按召回顺序，最多 5 篇）──
    store = get_store()
    wanted = {u.strip() for u in user_inputs if u.strip()}
    for turn in store.turns_of_thread(thread_id):
        if wanted and (turn.get("user_input") or "").strip() not in wanted:
            continue
        for sig in store.signals_of(turn["turn_id"]):
            if sig.get("kind") not in ("rag_search", "graph_search"):
                continue
            try:
                payload = json.loads(sig.get("payload") or "{}")
            except (TypeError, ValueError):
                continue
            for d in payload.get("doc_ids") or []:
                if d and d not in doc_ids:
                    doc_ids.append(d)

    if doc_ids:
        notes.append(f"轨迹命中 {len(doc_ids)} 篇原始文档")
        doc_ids = doc_ids[:5]

    # ── ② 正文里的文档标题 ──
    registry = DocRegistry()
    for title in re.findall(r"《([^》]{2,80})》", body or ""):
        doc_id = registry.find_by_title(title)
        if doc_id and doc_id not in doc_ids:
            doc_ids.append(doc_id)

    return doc_ids, notes


def save_qa_doc(
    title: str,
    body: str,
    tags: list[str] | None = None,
    thread_id: str = "",
    source_doc_ids: list[str] | None = None,
    summary: str = "",
) -> dict:
    """把 QA 文档写盘 + 入库 + 建边。

    返回 {"ok", "doc_id", "path", "edges", "error"}
    """
    from retrieval.doc_graph import add_qa_edges, get_graph

    title = (title or "").strip() or "未命名问答"
    body = (body or "").strip()
    if not body:
        return {"ok": False, "error": "正文是空的"}

    # ⚠️ QA 文档【一律不打 tag】——
    #    主人的决定：QA 是"指针"（指向当初被引用的原始文档），不是"内容"。
    #    tag 的作用是给内容分类、用它做语义建边的检索方向 ——
    #    给 QA 打 tag 就会让它参与 tag 组建边（那一组全是 QA → 团）。
    #    而且"这是不是 QA"也不靠 tag 判断，靠路径（documents/qa/）。
    #
    #    所以这里【忽略调用方传的 tags】—— 哪怕传了也不写进 frontmatter，
    #    QA 文档的 tag 永远是空的，落库后只有【引用建边】（qa 边）。
    tags = []

    # ── 1. 写文件 ──
    qa_dir = config.QA_DIR
    qa_dir.mkdir(parents=True, exist_ok=True)
    fname = _safe_filename(title)
    path = qa_dir / f"{fname}.md"
    n = 2
    while path.exists():
        path = qa_dir / f"{fname}-{n}.md"
        n += 1

    if not summary:
        summary = _auto_summary(body)

    path.write_text(
        _frontmatter(title, tags, summary, thread_id) + body + "\n",
        encoding="utf-8",
    )

    # ── 2. 入库（走普通文档的流水线）──
    try:
        doc_id = _ingest_one_file(path)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "path": str(path)}

    if not doc_id:
        return {"ok": False, "error": "入库失败：拿不到 doc_id", "path": str(path)}

    # ── 3. 建边 ──
    #    ① qa 边（机制③）：这篇问答 ↔ 那轮问答检索到的原始文档
    n_edges = 0
    if source_doc_ids:
        try:
            n_edges = add_qa_edges(get_graph(), doc_id, list(source_doc_ids))
        except Exception:  # noqa: BLE001 —— 建边失败不该让文档入库白费
            n_edges = 0

    #    ② 语义边（机制②）：用这篇 QA 的 tag 去检索，
    #       找到语义上挨着的文档 —— 和普通文档入库时走同一条路（增量）
    n_sem = 0
    try:
        from retrieval.backend import get_store
        from retrieval.doc_graph import build_edges_for_doc
        from retrieval.registry import DocRegistry

        s = build_edges_for_doc(
            DocRegistry(),
            get_graph(),
            doc_id,
            semantic=True,
            store=get_store(),
        )
        n_sem = s.get("sem", 0)
    except Exception:  # noqa: BLE001
        n_sem = 0

    return {
        "ok": True,
        "doc_id": doc_id,
        "path": str(path),
        "edges": n_edges,
        "sem_edges": n_sem,
        "title": title,
    }


def _ingest_one_file(path: Path) -> str | None:
    """把一个文件入库，返回 doc_id。

    ⚠️ 复用 ingest_file（而不是自己重写一遍入库）——
       这样 QA 文档和普通文档【走的是同一条路】，
       将来入库逻辑改了，QA 文档自动跟着改。
    """
    from retrieval.backend import get_store
    from retrieval.chunker import DocumentChunker
    from retrieval.ingest import ingest_file
    from retrieval.registry import DocRegistry

    registry = DocRegistry()
    chunker = DocumentChunker()
    store = get_store()

    result = ingest_file(
        path,
        documents_dir=config.DOCUMENTS_DIR,
        registry=registry,
        chunker=chunker,
        store=store,
        force=False,
    )
    if result.error:
        raise RuntimeError(result.error)

    # ⚠️ 注册表里存的是"相对 documents 的路径"。
    #    万一 QA 目录不在 documents 下（改了 QA_DIR 环境变量），
    #    relative_to 会抛 ValueError —— 退化成只记文件名，别让整条链路崩。
    try:
        rel = str(path.relative_to(config.DOCUMENTS_DIR)).replace("\\", "/")
    except ValueError:
        rel = path.name
    return registry.find_by_path(rel)
