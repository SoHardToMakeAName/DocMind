"""DocMind 的图形界面。

用法：
    .venv/Scripts/python.exe gui.py          # http://127.0.0.1:7860

三个面板：
    💬 对话    —— 主界面。答案带【决策痕迹折叠块】和【引用来源块】
    📁 文档    —— 上传入库 / 列表 / 删除
    📚 QA 文档 —— 把一段聊天记录存成可检索的文档（机制③）

⚠️ 对话逻辑在 chat_core.py（纯 generator），这里只是薄适配器 ——
   CLI 和 GUI 走的是同一条路，不会出现"GUI 里能问、CLI 里不行"。

⚠️ 会上传到外面的是什么：
    · 对话内容 → DeepSeek（编排 + 回答）
    · 检索到的文档片段 → DeepSeek（回答的依据）
    · 只有「上传入库」和「生成 QA 草稿」这两步是纯本地的。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

import gradio as gr  # noqa: E402

import chat_core  # noqa: E402
import config  # noqa: E402
from retrieval.qa_docs import (  # noqa: E402
    ChatMessage,
    list_threads,
    load_messages,
    save_qa_doc,
    source_doc_ids,
    summarize_chat,
)

# ═══════════════════════════════════════════════════════════
# 状态
# ═══════════════════════════════════════════════════════════
_QA_STATE: dict = {"messages": [], "thread_id": ""}
"""QA 面板的"当前选中"（跟文本编辑器一个道理，不是全局状态污染）。"""


# ═══════════════════════════════════════════════════════════
# 💬 对话
# ═══════════════════════════════════════════════════════════
def _sources_block(items: list[dict]) -> str:
    """把来源拼成一个 markdown 块。"""
    if not items:
        return ""
    lines = ["**📎 引用来源**"]
    for s in items:
        head = f"- `{s['id']}` **{s['title']}**"
        if s.get("path"):
            head += f" · `{s['path']}`"
        if s.get("page"):
            head += f" · p.{s['page']}"
        lines.append(head)
        if s.get("snippet"):
            snippet = s["snippet"].replace("\n", " ")[:100]
            lines.append(f"  > {snippet}…")
    return "\n".join(lines)


def respond(text, history, thread_id):
    """对话主函数（生成器 —— Gradio 会边收边显示）。

    ⚠️ 每 yield 一次就把【完整的 history】给回去 ——
       Gradio 的 Chatbot 不接受"追加"，只接受"整个列表"。

    ⚠️ yield 4 个值：chat / msg / history / thread_id
       （chat 和 history 是同一份数据：前者给组件，后者给 State）
    """
    if not text or not text.strip():
        yield history, "", history, thread_id
        return

    if not thread_id:
        thread_id = chat_core.new_thread_id()

    history = list(history or [])
    history.append({"role": "user", "content": text})
    yield history, "", history, thread_id  # 先把用户消息显示出来

    for ev in chat_core.stream(text, thread_id):
        kind = ev.get("kind")
        if kind == "user":
            continue  # GUI 自己已经加过了
        if kind == "answer":
            history.append({"role": "assistant", "content": ev.get("content", "")})
        elif kind == "metadata":
            history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "metadata": {
                        "title": ev.get("title", "细节"),
                        "duration": ev.get("duration"),
                    },
                }
            )
        elif kind == "sources":
            block = _sources_block(ev.get("items", []))
            if block:
                history.append({"role": "assistant", "content": block})
        elif kind == "error":
            history.append(
                {"role": "assistant", "content": f"❌ 出错了：{ev.get('content')}"}
            )
        yield history, "", history, thread_id

    yield history, "", history, thread_id


def reset_chat(history, thread_id):
    """新会话。"""
    return [], chat_core.new_thread_id()


# ═══════════════════════════════════════════════════════════
# 📁 文档
# ═══════════════════════════════════════════════════════════
def _doc_table_md() -> str:
    """文档列表（markdown 表格）。"""
    from retrieval.backend import list_documents

    docs = list_documents()
    if not docs:
        return "（还没有文档）"

    lines = [
        "| doc_id | 标题 | 格式 | 字数 | 子块 | 度 | tag |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in docs:
        tags = ", ".join(d.get("tags") or []) or "-"
        lines.append(
            f"| `{d['doc_id']}` | {d['title'][:24]} | {d['format']} | "
            f"{d['char_len']} | {d['n_children']} | {d.get('degree', 0)} | {tags} |"
        )
    lines.append(f"\n共 {len(docs)} 篇")
    return "\n".join(lines)


def refresh_docs():
    return _doc_table_md()


def do_upload(file_obj, doc_id_dd):
    """上传 → 入库 → 建边。

    ⚠️ 走的是【普通文档的流水线】，所以上传完就能被检索到。
       建边是【增量】的（只给这一篇建），不会重建全图。
    """
    if not file_obj:
        return "（没选文件）", _doc_table_md()

    src = Path(file_obj)
    if not src.exists():
        return f"❌ 文件不存在：{src}", _doc_table_md()

    # 复制进文档库（保持原文件名 → 引用能回溯到主人自己的文件）
    dest_dir = config.DOCUMENTS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if dest.resolve() != src.resolve():
        # 同名就覆盖 —— "重新上传同名文件 = 替换内容"，
        # 而入库那一步会先删掉这篇文档的旧向量，不会留下幽灵块。
        shutil.copy2(src, dest)

    try:
        from retrieval.backend import get_store
        from retrieval.chunker import DocumentChunker
        from retrieval.ingest import ingest_file
        from retrieval.registry import DocRegistry

        registry = DocRegistry()
        result = ingest_file(
            dest,
            documents_dir=config.DOCUMENTS_DIR,
            registry=registry,
            chunker=DocumentChunker(),
            store=get_store(),
        )
    except Exception as exc:  # noqa: BLE001
        return f"❌ 入库失败：{type(exc).__name__}: {exc}", _doc_table_md()

    if result.error:
        return f"❌ {result.error}", _doc_table_md()

    return (
        f"✅ 已入库：{result.title}\n\n"
        f"- doc_id：`{result.doc_id}`\n"
        f"- {result.n_sections} 节 → {result.n_parents} 父块 → {result.n_children} 子块\n"
        f"- 已按它的 tag 建边（增量）",
        _doc_table_md(),
    )


def do_delete(doc_id: str, confirm: str):
    """删除一篇文档。"""
    if not doc_id:
        return "（先选一篇文档）", _doc_table_md()
    if (confirm or "").strip().lower() not in ("y", "yes", "是"):
        return "（没确认，什么都没删 —— 在确认框里输入 y）", _doc_table_md()

    from retrieval.backend import delete_document

    res = delete_document(doc_id)
    if not res.get("ok"):
        return f"❌ 删除失败：{res.get('error')}", _doc_table_md()
    removed = res["removed"]
    return (
        f"✅ 已删除 `{doc_id}`\n\n"
        f"- 注册表 {'✓' if removed['registry'] else '✗'}\n"
        f"- 父块 {'✓' if removed['parent_store'] else '✗'}\n"
        f"- 向量 {'✓' if removed['vectors'] else '✗'}\n"
        f"- 图上的边 {removed['edges']} 条",
        _doc_table_md(),
    )


def _doc_choices():
    from retrieval.backend import list_documents

    return [
        (f"{d['doc_id']}  {d['title'][:30]}", d["doc_id"])
        for d in list_documents()
    ]


# ═══════════════════════════════════════════════════════════
# 📚 QA 文档
# ═══════════════════════════════════════════════════════════
def _label(msg: ChatMessage) -> str:
    who = "用户" if msg.role == "user" else "助手"
    return f"#{msg.index} {who}：{msg.preview}"


def qa_refresh_threads():
    threads = list_threads()
    if not threads:
        return gr.update(choices=[], value=None), "（没有找到任何对话记录）"
    choices = [
        (f"{t['thread_id']}  ·  {t['n_messages']} 条  ·  {t['preview']}", t["thread_id"])
        for t in threads
    ]
    return gr.update(choices=choices, value=choices[0][1]), f"找到 {len(threads)} 个会话"


def qa_on_thread(thread_id: str):
    if not thread_id:
        _QA_STATE["messages"] = []
        _QA_STATE["thread_id"] = ""
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            gr.update(value=""),
            "",
        )

    msgs = load_messages(thread_id)
    _QA_STATE["messages"] = msgs
    _QA_STATE["thread_id"] = thread_id

    choices = [(_label(m), m.index) for m in msgs]
    if not choices:
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            gr.update(value=""),
            f"会话 {thread_id} 里没有可用的消息",
        )

    return (
        gr.update(choices=choices, value=choices[0][1]),
        gr.update(choices=choices, value=choices[-1][1]),
        gr.update(value=_suggest_title(msgs)),
        f"会话 {thread_id}：{len(msgs)} 条消息",
    )


def _suggest_title(msgs: list[ChatMessage]) -> str:
    for m in msgs:
        if m.role == "user":
            return m.content.replace("\n", " ").strip()[:40]
    return ""


def qa_on_draft(thread_id, start, end, title, tags):
    msgs = _QA_STATE.get("messages") or []
    if not msgs:
        return "（先选一个会话）", ""
    if start is None or end is None:
        return "（先选起止消息）", ""
    start, end = int(start), int(end)
    if start > end:
        start, end = end, start

    selected = [m for m in msgs if start <= m.index <= end]
    if not selected:
        return "（这个区间里没有消息）", ""

    from llm import build_model

    body = summarize_chat(selected, build_model())

    user_inputs = [m.content for m in selected if m.role == "user"]
    doc_ids, notes = source_doc_ids(thread_id, user_inputs, body)
    hint = (
        f"选中 {len(selected)} 条消息（{start}~{end}）。"
        + ("；".join(notes) if notes else "（没找到原始文档 —— 这段对话可能没查过库）")
    )
    return body, hint


def qa_on_save(thread_id, title, tags, body, hint):
    if not body or not body.strip():
        return "（草稿是空的，先生成草稿）"

    tag_list = [t.strip() for t in (tags or "").replace("，", ",").split(",") if t.strip()]

    msgs = _QA_STATE.get("messages") or []
    user_inputs = [m.content for m in msgs if m.role == "user"]

    doc_ids, _ = source_doc_ids(thread_id, user_inputs, body)

    result = save_qa_doc(
        title=title,
        body=body,
        tags=tag_list,
        thread_id=thread_id,
        source_doc_ids=doc_ids,
    )
    if not result.get("ok"):
        return f"❌ 失败：{result.get('error')}"

    return (
        f"✅ 已保存：{result['title']}\n\n"
        f"- doc_id：`{result['doc_id']}`\n"
        f"- 文件：`{result['path']}`\n"
        f"- qa 边：{result['edges']} 条（连向 {len(doc_ids)} 篇原始文档）\n"
        f"- 语义边：{result.get('sem_edges', 0)} 条\n\n"
        "它现在就是一篇普通文档了 —— 能被检索、被引用。"
    )


# ═══════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════
def build_ui():
    with gr.Blocks(title="DocMind · 个人文档助手") as demo:
        history = gr.State([])
        thread_id = gr.State("")

        gr.Markdown(
            "# DocMind · 个人文档助手\n"
            "本地文档检索 + 联网搜索 + 文档关系图。回答带**决策痕迹**和**引用来源**。"
        )

        with gr.Tabs():
            # ── 💬 对话 ──
            with gr.Tab("💬 对话"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chat = gr.Chatbot(
                            height=520,
                            label="对话",
                            placeholder="问点你文档里的东西吧……（比如「韦伯的三种正当性」）",
                        )
                        with gr.Row():
                            msg = gr.Textbox(
                                label="",
                                placeholder="输入问题，回车发送",
                                scale=5,
                                lines=1,
                            )
                            send = gr.Button("发送", variant="primary", scale=1)
                            newbtn = gr.Button("新会话", scale=1)

                    with gr.Column(scale=1):
                        gr.Markdown("### 📁 文档")
                        upload = gr.File(
                            label="上传文档",
                            file_types=[".md", ".txt", ".pdf"],
                            type="filepath",
                        )
                        up_btn = gr.Button("入库", variant="primary")
                        up_log = gr.Markdown()

                        docs_md = gr.Markdown(refresh_docs())
                        refresh_btn = gr.Button("🔄 刷新列表")

                        gr.Markdown("### 🗑 删除")
                        doc_dd = gr.Dropdown(
                            label="选一篇", choices=_doc_choices(), value=None
                        )
                        confirm_tb = gr.Textbox(
                            label="确认（输入 y）", placeholder="y"
                        )
                        del_btn = gr.Button("删除", variant="stop")
                        del_log = gr.Markdown()

            # ── 📚 QA 文档 ──
            with gr.Tab("📚 QA 文档"):
                gr.Markdown(
                    "把一段聊天记录存成**可检索的文档** —— "
                    "主人的提问方式本身就是最好的检索式，存下来就成了可召回的知识。\n\n"
                    "① 选会话 → ② 选起止消息 → ③ 生成草稿 → ④ 保存入库（并和原始文档建边）"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        thread_dd = gr.Dropdown(
                            label="① 会话", choices=[], value=None
                        )
                        refresh_t_btn = gr.Button("🔄 刷新会话列表", size="sm")
                        qa_status = gr.Markdown("")
                        start_dd = gr.Dropdown(label="② 起始消息", choices=[], value=None)
                        end_dd = gr.Dropdown(label="③ 结束消息", choices=[], value=None)
                        title_tb = gr.Textbox(label="④ 标题", placeholder="给这篇问答起个名字")
                        tags_tb = gr.Textbox(
                            label="主题标签（逗号分隔）", placeholder="例：agent, 检索"
                        )
                    with gr.Column(scale=2):
                        draft_btn = gr.Button("✨ 生成草稿（调 LLM 总结）", variant="primary")
                        hint_md = gr.Markdown("")
                        body_tb = gr.Textbox(
                            label="草稿（可以直接改）", lines=16
                        )
                        save_btn = gr.Button("💾 保存入库并建边", variant="primary")
                        qa_result = gr.Markdown("")

        # ── 事件 ──
        send.click(respond, inputs=[msg, history, thread_id], outputs=[chat, msg, history, thread_id])
        msg.submit(respond, inputs=[msg, history, thread_id], outputs=[chat, msg, history, thread_id])
        newbtn.click(reset_chat, inputs=[history, thread_id], outputs=[chat, history, thread_id])

        up_btn.click(do_upload, inputs=[upload, doc_dd], outputs=[up_log, docs_md])
        refresh_btn.click(refresh_docs, outputs=[docs_md])
        del_btn.click(do_delete, inputs=[doc_dd, confirm_tb], outputs=[del_log, docs_md])

        refresh_t_btn.click(qa_refresh_threads, outputs=[thread_dd, qa_status])
        thread_dd.change(
            qa_on_thread,
            inputs=[thread_dd],
            outputs=[start_dd, end_dd, title_tb, qa_status],
        )
        draft_btn.click(
            qa_on_draft,
            inputs=[thread_dd, start_dd, end_dd, title_tb, tags_tb],
            outputs=[body_tb, hint_md],
        )
        save_btn.click(
            qa_on_save,
            inputs=[thread_dd, title_tb, tags_tb, body_tb, hint_md],
            outputs=[qa_result],
        )

        demo.load(lambda: chat_core.new_thread_id(), outputs=[thread_id])

    return demo


def main() -> int:
    print(f"文档目录：{config.DOCUMENTS_DIR}")
    print(f"QA 目录  ：{config.QA_DIR}")
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860)
    return 0


if __name__ == "__main__":
    sys.exit(main())
