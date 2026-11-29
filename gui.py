"""QA 文档的图形界面 —— 把一段聊天记录存成可检索的文档。

用法：
    .venv/Scripts/python.exe gui.py          # 启动（默认 http://127.0.0.1:7860）

流程：
    ① 选一个会话（thread）
    ② 选这段会话里的【起止消息】
    ③ 填标题（可以自动生成）→ 点「生成草稿」→ LLM 总结成 markdown
    ④ 看一眼草稿，改也行 → 点「保存入库」
       → 写成 data/documents/qa/<标题>.md
       → 走普通文档的入库流水线（注册表 + 父块 + 向量）
       → 建 qa 边：QA 文档 ↔ 那轮问答检索到的原始文档

⚠️ 为什么 QA 文档要放进 documents/ 而不是另存一份：
   放进 documents/，它就是一篇【普通文档】——
   能被 RAG 检索、能被引用、能被 /listdoc 看见、能被 /deldoc 删掉。
   另存一份的话，它就成了检索不到的影子文档，等于白存。

⚠️ 这里【不发任何东西到外面】：只有"生成草稿"那一步会调 LLM，
   发出去的是主人自己选的那段对话。
"""
from __future__ import annotations

import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

import gradio as gr  # noqa: E402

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
_STATE: dict = {"messages": [], "thread_id": ""}
"""GUI 的"当前选中"。

⚠️ Gradio 的事件函数是无状态的（每次调用都可能重放），
   所以选中的消息列表要放在模块级变量里 —— 这不是"全局状态污染"，
   这是"当前打开的文件"（和文本编辑器一个道理）。
"""


def _label(msg: ChatMessage) -> str:
    who = "用户" if msg.role == "user" else "助手"
    return f"#{msg.index} {who}：{msg.preview}"


def refresh_threads():
    """列出所有会话。"""
    threads = list_threads()
    if not threads:
        return gr.update(choices=[], value=None), "（没有找到任何对话记录）"
    choices = [
        (f"{t['thread_id']}  ·  {t['n_messages']} 条  ·  {t['preview']}", t["thread_id"])
        for t in threads
    ]
    return gr.update(choices=choices, value=choices[0][1]), f"找到 {len(threads)} 个会话"


def on_thread_change(thread_id: str):
    """切换会话 → 把消息列出来，起止默认选中整段。"""
    if not thread_id:
        _STATE["messages"] = []
        _STATE["thread_id"] = ""
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            gr.update(value=""),
            "",
        )

    msgs = load_messages(thread_id)
    _STATE["messages"] = msgs
    _STATE["thread_id"] = thread_id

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
    """用第一个用户问题当标题的种子。"""
    for m in msgs:
        if m.role == "user":
            return m.content.replace("\n", " ").strip()[:40]
    return ""


def on_draft(
    thread_id: str,
    start: int | None,
    end: int | None,
    title: str,
    tags: str,
):
    """生成草稿（调 LLM 总结）。"""
    msgs = _STATE.get("messages") or []
    if not msgs:
        return "（先选一个会话）", ""

    if start is None or end is None:
        return "（先选起止消息）", ""
    start = int(start)
    end = int(end)
    if start > end:
        start, end = end, start

    selected = [m for m in msgs if start <= m.index <= end]
    if not selected:
        return "（这个区间里没有消息）", ""

    from llm import build_model

    body = summarize_chat(selected, build_model())

    # ── 顺手把涉及的原始文档查出来（给用户看）──
    user_inputs = [m.content for m in selected if m.role == "user"]
    doc_ids, notes = source_doc_ids(thread_id, user_inputs, body)
    hint = (
        f"选中 {len(selected)} 条消息（{start}~{end}）。"
        + ("；".join(notes) if notes else "（没找到原始文档 —— 这段对话可能没查过库）")
    )
    return body, hint


def on_save(thread_id: str, title: str, tags: str, body: str, hint: str):
    """保存入库 + 建边。"""
    if not body or not body.strip():
        return "（草稿是空的，先生成草稿）"

    tag_list = [t.strip() for t in (tags or "").replace("，", ",").split(",") if t.strip()]

    msgs = _STATE.get("messages") or []
    user_inputs = []
    if msgs:
        # 用【整个会话】的用户输入去查轨迹（草稿可能只覆盖一段）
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

    lines = [
        f"✅ 已保存：{result['title']}",
        f"   doc_id : {result['doc_id']}",
        f"   文件   : {result['path']}",
        f"   qa 边  : {result['edges']} 条（连向 {len(doc_ids)} 篇原始文档）",
        "",
        "现在它就是一篇普通文档了 —— 可以被检索、被引用。",
        "试试在命令行里问它相关的问题。",
    ]
    return "\n".join(lines)


def build_ui():
    with gr.Blocks(title="DocMind · QA 文档") as demo:
        gr.Markdown(
            "# 把一段聊天记录存成文档\n"
            "选会话 → 选起止消息 → 生成草稿 → 保存入库。"
            "存进去的 QA 文档会和它当时引用的原始文档建边（机制③）。"
        )

        with gr.Row():
            with gr.Column(scale=1):
                thread_dd = gr.Dropdown(
                    label="① 会话", choices=[], value=None,
                    info="有对话记录的会话",
                )
                refresh_btn = gr.Button("🔄 刷新会话列表", size="sm")
                status = gr.Markdown("")

                start_dd = gr.Dropdown(
                    label="② 起始消息", choices=[], value=None,
                )
                end_dd = gr.Dropdown(label="③ 结束消息", choices=[], value=None)
                title_tb = gr.Textbox(label="④ 标题", placeholder="给这篇问答起个名字")
                tags_tb = gr.Textbox(
                    label="主题标签（逗号分隔）",
                    placeholder="例：agent, 检索, 对比学习",
                )

            with gr.Column(scale=2):
                draft_btn = gr.Button("✨ 生成草稿（调 LLM 总结）", variant="primary")
                hint_md = gr.Markdown("")
                body_tb = gr.Textbox(
                    label="草稿（可以直接改）",
                    lines=18,
                    placeholder="点「生成草稿」之后这里会出现整理好的 markdown…",
                )
                save_btn = gr.Button("💾 保存入库并建边", variant="primary")
                result_md = gr.Markdown("")

        refresh_btn.click(refresh_threads, outputs=[thread_dd, status])
        thread_dd.change(
            on_thread_change,
            inputs=[thread_dd],
            outputs=[start_dd, end_dd, title_tb, status],
        )
        draft_btn.click(
            on_draft,
            inputs=[thread_dd, start_dd, end_dd, title_tb, tags_tb],
            outputs=[body_tb, hint_md],
        )
        save_btn.click(
            on_save,
            inputs=[thread_dd, title_tb, tags_tb, body_tb, hint_md],
            outputs=[result_md],
        )

        demo.load(refresh_threads, outputs=[thread_dd, status])

    return demo


def main() -> int:
    print(f"QA 文档目录：{config.QA_DIR}")
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860)
    return 0


if __name__ == "__main__":
    sys.exit(main())
