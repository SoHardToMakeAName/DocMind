"""DocMind 的图形界面。

用法（cmd 里注意用反斜杠）：
    .venv\\Scripts\\python.exe gui.py        # http://127.0.0.1:7860

界面就三件事：
    💬 对话      —— 一个对话框 + 一个发送按钮
    📎 上传文件  —— 选了文件就自动入库（走普通文档的流水线）
    💾 保存对话记录 —— 勾选要保留的对话记录 → 存成一篇可检索的文档

其他功能（列文档 / 删文档 / 重建图 / 新会话）都在【对话框里用命令】，
和 CLI 完全一致（命令实现在 commands.py，两边共用）。

⚠️ 会上传到外面的是什么：
    · 对话内容 + 检索到的文档片段 → DeepSeek（编排 + 回答 + QA 总结）
    · "上传文件"和"保存对话记录"这两步的【写盘】是纯本地的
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
import commands  # noqa: E402
import config  # noqa: E402
from retrieval.qa_docs import (  # noqa: E402
    ChatMessage,
    save_qa_doc,
    source_doc_ids,
    summarize_chat,
)


# ═══════════════════════════════════════════════════════════
# 对话
# ═══════════════════════════════════════════════════════════
def _pick_choices(history: list[dict]) -> list[tuple[str, int]]:
    """给"要保留哪些记录"的多选框生成选项。

    ⚠️ 像微信的"多选聊天信息"：每条消息一行，勾几个就留几个。
    """
    out = []
    for i, m in enumerate(history or []):
        role = "用户" if m.get("role") == "user" else "助手"
        text = (m.get("content") or "").replace("\n", " ")
        if m.get("metadata"):
            text = f"（{m['metadata'].get('title', '细节')}）"
        out.append((f"#{i} {role}：{text[:48]}", i))
    return out


def respond(text, history, thread_id, selected):
    """对话主函数（生成器 —— Gradio 边收边显示）。

    ⚠️ 每次 yield 都把【完整的 history】给回去 ——
       Gradio 的 Chatbot 不接受"追加"，只接受"整个列表"。
    """
    history = list(history or [])

    if not text or not text.strip():
        yield history, "", history, thread_id, gr.update(choices=_pick_choices(history))
        return

    if not thread_id:
        thread_id = chat_core.new_thread_id()

    # ── 命令？──
    if text.strip().startswith("/"):
        out = commands.run(
            text.strip(),
            graph=chat_core.get_graph(),
            cfg={"configurable": {"thread_id": thread_id}},
        )
        if out == "__NEW_SESSION__":
            thread_id = chat_core.new_thread_id()
            history = []
            yield (
                history,
                "",
                history,
                thread_id,
                gr.update(choices=[], value=[]),
            )
            return
        history.append({"role": "assistant", "content": out or "（命令没有输出）"})
        yield history, "", history, thread_id, gr.update(choices=_pick_choices(history))
        return

    history.append({"role": "user", "content": text})
    yield history, "", history, thread_id, gr.update(choices=_pick_choices(history))

    for ev in chat_core.stream(text, thread_id):
        kind = ev.get("kind")
        if kind == "user":
            continue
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
        yield history, "", history, thread_id, gr.update(choices=_pick_choices(history))

    yield history, "", history, thread_id, gr.update(choices=_pick_choices(history))


def _sources_block(items: list[dict]) -> str:
    """把来源拼成一个 markdown 块。"""
    if not items:
        return ""
    lines = ["**📎 引用来源**"]
    for s in items:
        head = f"- `{s['id']}` **{s['title']}**"
        if s.get("path"):
            head += f" · `{s['path']}`"
        lines.append(head)
        if s.get("snippet"):
            lines.append(f"  > {s['snippet'].replace(chr(10), ' ')[:100]}…")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
# 📎 上传文件
# ═══════════════════════════════════════════════════════════
def do_upload(file_obj):
    """选了文件就入库（走普通文档的流水线 + 增量建边）。"""
    if not file_obj:
        return ""

    src = Path(file_obj)
    if not src.exists():
        return f"❌ 文件不存在：{src}"

    # 复制进文档库（保持原文件名 → 引用能回溯到主人自己的文件）
    config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.DOCUMENTS_DIR / src.name
    if dest.resolve() != src.resolve():
        shutil.copy2(src, dest)

    try:
        from retrieval.backend import get_store
        from retrieval.chunker import DocumentChunker
        from retrieval.ingest import ingest_file
        from retrieval.registry import DocRegistry

        result = ingest_file(
            dest,
            documents_dir=config.DOCUMENTS_DIR,
            registry=DocRegistry(),
            chunker=DocumentChunker(),
            store=get_store(),
        )
    except Exception as exc:  # noqa: BLE001
        return f"❌ 入库失败：{type(exc).__name__}: {exc}"

    if result.error:
        return f"❌ {result.error}"

    return (
        f"✅ 已入库 **{result.title}**（`{result.doc_id}`）\n\n"
        f"{result.n_sections} 节 → {result.n_parents} 父块 → {result.n_children} 子块，"
        f"已按它的 tag 建边。现在就能问了。"
    )


# ═══════════════════════════════════════════════════════════
# 💾 保存对话记录
# ═══════════════════════════════════════════════════════════
def do_save_records(history, thread_id, selected, title_in):
    """把勾选的对话记录存成一篇文档（并和它引用的原始文档建边）。"""
    history = list(history or [])
    selected = [int(i) for i in (selected or [])]

    if not selected:
        return "❌ 先在上面勾选要保留的对话记录（可以多选）", ""
    selected.sort()

    picked = [history[i] for i in selected if 0 <= i < len(history)]
    if not picked:
        return "❌ 选中的记录不存在了", ""

    # 转成 summarize_chat 要的格式
    msgs = [
        ChatMessage(
            index=k,
            role="user" if m.get("role") == "user" else "assistant",
            content=m.get("content") or "",
            preview=(m.get("content") or "").replace("\n", " ")[:60],
        )
        for k, m in enumerate(picked)
    ]

    title = (title_in or "").strip()
    if not title:
        # 从第一条用户消息里取标题
        for m in msgs:
            if m.role == "user":
                title = m.content.replace("\n", " ").strip()[:30]
                break
        title = title or "对话记录"

    from llm import build_model

    body = summarize_chat(msgs, build_model())

    # 这段对话涉及的原始文档（轨迹 + 正文里的《…》）
    user_inputs = [m.content for m in msgs if m.role == "user"]
    doc_ids, notes = source_doc_ids(thread_id, user_inputs, body)

    result = save_qa_doc(
        title=title,
        body=body,
        tags=[],
        thread_id=thread_id,
        source_doc_ids=doc_ids,
    )
    if not result.get("ok"):
        return f"❌ 保存失败：{result.get('error')}", ""

    report = (
        f"✅ 已保存 **{result['title']}**（`{result['doc_id']}`）\n\n"
        f"- 文件：`{result['path']}`\n"
        f"- qa 边：{result['edges']} 条"
        + (f"（连向 {len(doc_ids)} 篇原始文档）" if doc_ids else "（没找到原始文档）")
        + "\n\n它现在就是一篇普通文档了 —— 能被检索、被引用。"
    )
    return report, ""


# ═══════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════
def build_ui():
    with gr.Blocks(title="DocMind") as demo:
        history = gr.State([])
        thread_id = gr.State("")

        chat = gr.Chatbot(
            height=520,
            label="对话",
            placeholder="问点你文档里的东西吧……（命令：/listdoc /deldoc /rebuild /state /new）",
        )

        # ── 勾选要保留的对话记录（微信式多选）──
        picker = gr.CheckboxGroup(
            label="勾选要保留的对话记录（可多选）",
            choices=[],
            value=[],
            interactive=True,
        )

        with gr.Row():
            upload = gr.File(
                label="📎 上传文件",
                file_types=[".md", ".txt", ".pdf"],
                type="filepath",
                scale=1,
            )
            with gr.Column(scale=4):
                msg = gr.Textbox(
                    label="",
                    placeholder="输入问题，回车发送（/listdoc 列文档，/new 开新会话）",
                    scale=5,
                    lines=1,
                )
            send = gr.Button("发送", variant="primary", scale=1)

        with gr.Row():
            title_tb = gr.Textbox(
                label="💾 保存对话记录时的标题（留空就自动取）",
                placeholder="留空 = 自动取第一条用户消息",
                scale=3,
            )
            save_btn = gr.Button("💾 保存对话记录", variant="primary", scale=1)

        status = gr.Markdown("")

        # ── 事件 ──
        send.click(
            respond,
            inputs=[msg, history, thread_id, picker],
            outputs=[chat, msg, history, thread_id, picker],
        )
        msg.submit(
            respond,
            inputs=[msg, history, thread_id, picker],
            outputs=[chat, msg, history, thread_id, picker],
        )
        upload.change(do_upload, inputs=[upload], outputs=[status])
        save_btn.click(
            do_save_records,
            inputs=[history, thread_id, picker, title_tb],
            outputs=[status, title_tb],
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
