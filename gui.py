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

import os
import shutil
import subprocess
import sys
import time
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
import ui_theme  # noqa: E402
from retrieval.qa_docs import (  # noqa: E402
    ChatMessage,
    save_qa_doc,
    source_doc_ids,
    summarize_chat,
)


# ═══════════════════════════════════════════════════════════
# 对话
# ═══════════════════════════════════════════════════════════
def _decorate(messages: list[dict], selected: list[int]) -> list[dict]:
    """把"这条被选中了"标出来 —— 选中的消息前面加一个 ✅。

    ⚠️ 为什么【不用】Gradio 的 message options 做逐条勾选：
       options 的设计意图是"最后一条消息的建议回复"，
       不是"每条消息的勾选框"——
       Gradio 6 的前端只取【最后一条】消息的 options：

           je = n(() => {
               let e = C(Q)[C(Q).length - 1];   // ← 只看最后一条
               if (e[0].role === 'assistant')
                   return e[e.length - 1].options;
           });

       所以在 Chatbot 里放 options，界面上只会出现【一个】⭐ 按钮
       （挂在最后一条消息下面），前面的消息一个都没有 ——
       根本没法"一条一条地选"。

    ⚠️ 逐条勾选改用 chat.select 事件（点消息气泡本身）：
       前端把消息在数组里的位置放进 index：

           {role: e.role, content: {type:`text`, index: r, ...}}

       而 select 事件带的就是这个 index
       （te(e,t){ s.onselect?.({index: t.index, value: t.content}) }）
       —— 正好就是"点第几条"。

    ⚠️ 决策痕迹那种折叠消息（带 metadata 的）不给勾选 ——
       那是过程，不是对话内容，存进文档没意义。
    """
    out = []
    sel = set(selected or [])
    for i, m in enumerate(messages or []):
        m = dict(m)
        if i in sel and not m.get("metadata"):
            content = m.get("content") or ""
            if content.strip():
                m["content"] = "✅ " + content
        out.append(m)
    return out


def respond(text, history, thread_id, selected, cited):
    """对话主函数（生成器 —— Gradio 边收边显示）。

    ⚠️ 每次 yield 都把【完整的 history】给回去 ——
       Gradio 的 Chatbot 不接受"追加"，只接受"整个列表"。
    """
    history = list(history or [])
    selected = list(selected or [])
    cited = list(cited or [])

    if not text or not text.strip():
        yield _decorate(history, selected), "", history, thread_id, selected, cited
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
            selected = []
            cited = []
            yield _decorate(history, selected), "", history, thread_id, selected, cited
            return
        history.append({"role": "assistant", "content": out or "（命令没有输出）"})
        yield _decorate(history, selected), "", history, thread_id, selected, cited
        return

    history.append({"role": "user", "content": text})
    yield _decorate(history, selected), "", history, thread_id, selected, cited

    last_answer = ""
    for ev in chat_core.stream(text, thread_id):
        kind = ev.get("kind")
        if kind == "user":
            continue
        if kind == "answer":
            full = ev.get("content", "")
            last_answer = full  # 完整答案（解析"用到的资料"清单用）
            # 展示时把清单去掉 —— 它单独渲染成来源块
            history.append(
                {"role": "assistant", "content": _strip_used_section(full)}
            )
        elif kind == "metadata":
            history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "metadata": {
                        "title": ev.get("title", "细节"),
                        # ⚠️ log 才是折叠块里【显示出来的那行字】——
                        #    没有它，折叠块只有标题，看起来就是"空的"。
                        "log": ev.get("log", ""),
                        "duration": ev.get("duration"),
                        "status": "done",
                    },
                }
            )
        elif kind == "sources":
            items = ev.get("items", [])
            # ⚠️ 记下"这次回答真正引用了哪几篇"（S 号 → doc_id）——
            #    存 QA 文档时按这个建边（9 篇就建 9 条边，不是 30 条）
            cited = _cited_doc_ids(items, last_answer)
            block = _sources_block(items, last_answer, total=ev.get("total"))
            if block:
                history.append({"role": "assistant", "content": block})
        elif kind == "error":
            history.append(
                {"role": "assistant", "content": f"❌ 出错了：{ev.get('content')}"}
            )
        yield _decorate(history, selected), "", history, thread_id, selected, cited

    yield _decorate(history, selected), "", history, thread_id, selected, cited


def _cited_doc_ids(items: list[dict], answer: str) -> list[str]:
    """这次回答【真正引用了】哪几篇原始文档（返回 doc_id）。

    ⚠️ 为什么不用"检索到几篇就建几条边"：
       一次检索会召回二三十篇，但答案通常只用九篇。
       把三十篇都连上 → 这篇 QA 在图上就是个" hubs "，
       PPR 扩散会把它带到一堆没关系的文档上 ——
       正是我们一直在治的"噪声边"问题。
    """
    used = _parse_used_sources(answer)
    if not used:
        return []
    by_id = {s.get("id"): s for s in items}
    out = []
    for sid in used:
        s = by_id.get(sid)
        if s and s.get("doc_id") and s["doc_id"] not in out:
            out.append(s["doc_id"])
    return out


def toggle_select(sel: gr.SelectData, history, selected):
    """点消息气泡 → 选中 / 取消选中这条记录。

    ⚠️ 【sel 必须标 gr.SelectData】——
       Gradio 只有在参数【带类型标注】时才把事件数据注入进来
       （gradio/helpers.py: `issubclass(type_hint, EventData)`），
       没标注的话 sel 拿到的是"输入列表"（聊天记录），点一下就崩。

    ⚠️ sel.index 就是【消息在数组里的位置】——
       前端渲染每条消息时给它带上 index（见 _decorate 的说明），
       而我给 Chatbot 的数组和 history 是【一一对应】的
       （_decorate 只加前缀，不增删消息）→ 下标可以直接用。

    ⚠️ 决策痕迹（带 metadata 的）是"过程"，不给选。
    """
    try:
        idx = int(sel.index)
    except (AttributeError, TypeError, ValueError):
        idx = -1

    history = list(history or [])
    selected = list(selected or [])

    if 0 <= idx < len(history):
        if history[idx].get("metadata"):
            # 决策痕迹 —— 过程，不给选
            pass
        elif idx in selected:
            selected.remove(idx)
        else:
            selected.append(idx)
        selected = sorted(selected)

    return _decorate(history, selected), history, selected


USED_SECTION = chat_core.USED_SECTION
"""答案里"引用清单"小节的标题（契约在 chat_core 里，格式由 prompt 定）。"""

_parse_used_sources = chat_core._parse_used_sources


def _strip_used_section(answer: str) -> str:
    """从【展示用】的答案里去掉"用到的资料"清单。

    ⚠️ 清单单独渲染成来源块（带标题、路径、片段），
       留在正文里就是重复一遍。
       只删清单那几行，别的（结尾那句提醒）都留着。
    """
    if USED_SECTION not in answer:
        return answer
    head, tail = answer.split(USED_SECTION, 1)
    kept = [
        ln
        for ln in tail.splitlines()
        if ln.strip() and not ln.strip().startswith("-")
    ]
    out = head.rstrip()
    if kept:
        out += "\n\n" + "\n".join(kept).strip()
    return out


def update_picked(history, selected) -> str:
    """状态条：现在选中了哪几条。

    ⚠️ 用 selected.change 事件驱动（而不是每次 respond 都塞一遍）——
       这样不管选中状态是谁改的（点气泡 / 清空 / 开新会话），它都会跟着更新。
    """
    history = list(history or [])
    selected = [int(i) for i in (selected or [])]
    if not selected:
        return "<span style='color:#94a3b8;font-size:12.5px'>（还没选。点消息气泡就能勾选它，再点取消）</span>"

    bits = []
    for k, i in enumerate(selected[:4]):
        if not (0 <= i < len(history)):
            continue
        m = history[i]
        who = "你" if m.get("role") == "user" else "它"
        preview = (m.get("content") or "").replace("\n", " ").strip()[:26]
        bits.append(f"{who}：{preview}")
    more = "" if len(selected) <= 4 else f" …等 {len(selected)} 条"
    return (
        f"<span style='color:#4f46e5;font-size:12.5px'>"
        f"✅ 已选 {len(selected)} 条　{'　·　'.join(bits)}{more}"
        f"</span>"
    )


def _sources_block(items: list[dict], answer: str = "", total: int | None = None) -> str:
    """把来源拼成【纯文本】块。

    ⚠️ 为什么不用 markdown：
       markdown 的标题/加粗/列表有自己的字号，
       夹在正文里字号不一致，看着像"另一个字体"（主人的原话）。
       所以这里输出纯文本，行尾加两个空格（markdown 的硬换行），
       字号就和正文完全一样。

    ⚠️ items 已经被 chat_core 筛成"答案真正引用过的那几篇"了
       （过滤在共享层，CLI / MCP 拿到的也是筛过的）；
       total = 这一轮检索到的材料总数，用来显示"检索到 N 篇，其中 M 篇被引用"。
    """
    if not items:
        return ""

    used_ids = _parse_used_sources(answer)
    by_id = {s.get("id"): s for s in items}

    if used_ids:
        used = [by_id[i] for i in used_ids if i in by_id]
        lines = ["📎 用到的资料"]
        for s in used:
            head = f"{s['id']}　{s['title']}"
            if s.get("path"):
                head += f"　{s['path']}"
            lines.append(head)
            if s.get("snippet"):
                # ⚠️ 摘录 = 【命中的那个子块】的原文（不是父块全文）。
                #    给 160 字：100 字常常刚截到块首（标题/目录行），
                #    看着像不相关；160 字基本能看到命中的那句。
                snip = s["snippet"].replace(chr(10), " ").strip()
                lines.append(f"　　{snip[:160]}" + ("…" if len(snip) > 160 else ""))
        rest = (total if total is not None else len(items)) - len(used)
        if rest > 0:
            lines.append(f"（本次检索到 {len(items)} 篇材料，其中 {len(used)} 篇被引用）")
        return "  \n".join(lines)

    # ── 兜底：模型没给清单 ──
    #    诚实一点：标成"检索到的材料"，不声称是引用
    lines = [f"📚 本次检索到的材料（{len(items)} 篇）"]
    for s in items[:10]:
        head = f"{s['id']}　{s['title']}"
        if s.get("path"):
            head += f"　{s['path']}"
        lines.append(head)
    if len(items) > 10:
        lines.append(f"…还有 {len(items) - 10} 篇")
    lines.append("（答案里没有「用到的资料」清单，所以只列检索结果，不声称被引用）")
    return "  \n".join(lines)


# ═══════════════════════════════════════════════════════════
# 📎 上传文件
# ═══════════════════════════════════════════════════════════
def parse_tags(text: str) -> list[str]:
    """把"电影, 影评；存在主义"这种输入拆成 tag 列表。

    ⚠️ 分隔符认全角和半角（主人手打的时候两种都会用）。
    """
    if not text:
        return []
    raw = text.replace("，", ",").replace("、", ",").replace("；", ",").replace(";", ",")
    out = []
    for t in raw.split(","):
        t = t.strip().strip("`").strip()
        if t and t not in out:
            out.append(t)
    return out


def do_upload(file_obj, tags_text: str = ""):
    """选了文件就入库（走普通文档的流水线 + 增量建边）。

    ⚠️ tag 是【语义建边的唯一入口】——
       不打 tag 的文档在图上就是个孤岛（检索不到邻居，图搜索对它无效）。
       所以上传时可以顺手打 tag：入库后会用这些 tag 重新建它的边。

    ⚠️ 返回 gr.update(visible=...) —— 空的时候整块隐藏，
       不然页面上会留一个空盒子（还有个小蓝点）。
    """
    if not file_obj:
        return gr.update(value="", visible=False)

    src = Path(file_obj)
    if not src.exists():
        return gr.update(value=f"❌ 文件不存在：{src}", visible=True)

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

        registry = DocRegistry()
        result = ingest_file(
            dest,
            documents_dir=config.DOCUMENTS_DIR,
            registry=registry,
            chunker=DocumentChunker(),
            store=get_store(),
        )
    except Exception as exc:  # noqa: BLE001
        return gr.update(value=f"❌ 入库失败：{type(exc).__name__}: {exc}", visible=True)

    if result.error:
        return gr.update(value=f"❌ {result.error}", visible=True)

    # ── 打 tag + 按新 tag 重新建边 ──
    tags = parse_tags(tags_text)
    tag_note = ""
    if tags:
        try:
            from retrieval.doc_graph import build_edges_for_doc, get_graph

            registry.update_tags(result.doc_id, tags)
            # ⚠️ 清掉它原来的语义边再重建 ——
            #    入库时是按【文件自带的 tag】建的，现在 tag 变了。
            get_graph().remove_doc_kind(result.doc_id, "sem")
            s = build_edges_for_doc(
                registry,
                get_graph(),
                result.doc_id,
                semantic=True,
                store=get_store(),
            )
            tag_note = (
                f"\n- tag：{'、'.join(tags)}"
                f"（按这些 tag 建了 {s.get('sem', 0)} 条语义边）"
            )
        except Exception as exc:  # noqa: BLE001
            tag_note = f"\n- ⚠️ tag 打上了，但建边失败：{type(exc).__name__}: {exc}"

    return gr.update(
        value=(
            f"✅ 已入库 **{result.title}**（`{result.doc_id}`）\n\n"
            f"{result.n_sections} 节 → {result.n_parents} 父块 → "
            f"{result.n_children} 子块，已按它的 tag 建边。现在就能问了。"
            f"{tag_note}"
        ),
        visible=True,
    )


# ═══════════════════════════════════════════════════════════
# 💾 保存对话记录
# ═══════════════════════════════════════════════════════════
def _pick_folder() -> str | None:
    """弹系统原生的"选择文件夹"对话框。

    返回：选中的路径；用户取消 = ""；对话框打不开 = None。

    ⚠️ 为什么用子进程跑 tkinter：
       Gradio 的事件处理跑在 worker 线程里，而 tkinter 只能在主线程用 ——
       开个子进程就没有这个限制（GUI 是本机应用，对话框开在 server 这台机器上）。
    """
    code = (
        "import tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        f"p = filedialog.askdirectory(title='选择要导入的文件夹', initialdir={os.getcwd()!r}); "
        "r.destroy(); print(p or '', end='')"
    )
    try:
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except Exception:  # noqa: BLE001 —— 起不来子进程 / 超时
        return None
    if out.returncode != 0:
        return None
    return (out.stdout or "").strip()


def do_start_folder_import():
    """点「📁 从文件夹批量建库」：弹对话框选文件夹 → 立刻出预览（不动任何东西）。

    返回 (状态区, 确认按钮, 记住的路径)。路径存 gr.State，界面上没有输入框。
    """
    picked = _pick_folder()
    if picked is None:
        return (
            gr.update(value="❌ 打不开文件对话框（这台机器没有图形环境？）", visible=True),
            gr.update(visible=False),
            "",
        )
    if not picked:
        return (
            gr.update(value="（没有选择文件夹）", visible=True),
            gr.update(visible=False),
            "",
        )
    status, confirm = do_folder_preview(picked)
    return status, confirm, picked


def do_folder_preview(path: str):
    """/add_folder 的第一步：只预览要复制什么，不动任何东西。"""
    from retrieval.folder_import import preview_import

    if not (path or "").strip():
        return gr.update(value="❌ 先点「📁 从文件夹批量建库」", visible=True), gr.update(visible=False)

    prev = preview_import(path.strip())
    if not prev.get("ok"):
        return gr.update(value=f"❌ {prev['error']}", visible=True), gr.update(visible=False)

    files = prev["files"]
    shown = "\n".join(f"  - `{f}`" for f in files[:12])
    more = f"\n  - … 另有 {len(files) - 12} 个" if len(files) > 12 else ""
    return (
        gr.update(
            value=(
                f"📁 将从 `{prev['source']}` 复制 **{prev['file_count']}** 个文件"
                f"（{prev['total_bytes'] / 1024:.1f} KB）到 `{prev['target']}`\n\n"
                f"{shown}{more}\n\n"
                "⚠️ 扁平放置（不建子目录）。确认后点「✅ 确认导入」。"
            ),
            visible=True,
        ),
        gr.update(visible=True),
    )


def do_folder_import(path: str):
    """/add_folder 的第二步：真复制 + 入库 + 生成 tags.md。"""
    from retrieval.backend import get_store
    from retrieval.folder_import import import_folder

    res = import_folder(path.strip(), store=get_store())
    if not res.get("ok"):
        return gr.update(value=f"❌ {res['error']}", visible=True), gr.update(visible=False)

    lines = [
        f"✅ 复制了 **{res['copied_count']}** 个文件，知识库现在共 "
        f"**{res['documents']}** 篇文档",
        f"📝 清单：`{res['manifest']}`",
    ]
    if res["ingest_errors"]:
        lines.append(f"\n⚠️ {len(res['ingest_errors'])} 个文件入库失败：")
        for e in res["ingest_errors"][:5]:
            lines.append(f"- `{e['path']}`：{e['error']}")
    lines.append(
        "\n下一步：在 tags.md 里给文档填 tag（留空 = 跳过），然后点「🏷 应用 tags.md」"
    )
    return gr.update(value="\n".join(lines), visible=True), gr.update(visible=False)


def do_apply_tags():
    """/apply_tags —— 按 documents/tags.md 批量打 tag + 重建边。"""
    from retrieval.backend import get_store
    from retrieval.doc_graph import get_graph
    from retrieval.registry import DocRegistry
    from retrieval.tags_manifest import apply_manifest, manifest_path

    path = manifest_path()
    if not path.exists():
        return gr.update(
            value=f"❌ 找不到 `{path}`\n\n先用「📁 预览导入」生成它。", visible=True
        )

    try:
        res = apply_manifest(registry=DocRegistry(), graph=get_graph(), store=get_store())
    except Exception as exc:  # noqa: BLE001
        return gr.update(value=f"❌ 失败：{type(exc).__name__}: {exc}", visible=True)

    lines = [
        f"✅ 改了 **{len(res['updated'])}** 篇的 tag，"
        f"建了 {res['edges'].get('sem', 0)} 条语义边"
        f"（mode={res['edges'].get('mode')}）"
    ]
    if res["blank"]:
        lines.append(f"⏭ {len(res['blank'])} 篇 tag 留空，跳过（没覆盖）")
    if res["unchanged"]:
        lines.append(f"= {len(res['unchanged'])} 篇 tag 没变")
    if res["unresolved"]:
        lines.append(f"\n⚠️ 清单里这 {len(res['unresolved'])} 个文件在库里找不到：")
        lines += [f"- `{n}`" for n in res["unresolved"][:8]]
    if res["ambiguous"]:
        lines.append(f"\n⚠️ 同名多篇，没法确定：{res['ambiguous'][:5]}")
    if res["unparsed"]:
        lines.append(f"\n⚠️ {len(res['unparsed'])} 行没能解析（不是列表项）：")
        lines += [f"- `{u}`" for u in res["unparsed"][:5]]
    return gr.update(value="\n".join(lines), visible=True)


def do_save_records(history, thread_id, selected, title_in, cited):
    """把勾选的对话记录存成一篇文档（并和它引用的原始文档建边）。

    ⚠️ 建边只连【真正被引用过】的那几篇（cited），
       不是"检索到几篇就连几篇" ——
       见 _cited_doc_ids 的说明。
    """
    history = list(history or [])
    selected = [int(i) for i in (selected or [])]

    if not selected:
        return (
            gr.update(
                value="❌ 先在对话里点消息旁的 ⭐ 选中要保留的记录（可以多选）",
                visible=True,
            ),
            "",
        )
    selected.sort()

    picked = [history[i] for i in selected if 0 <= i < len(history)]
    if not picked:
        return gr.update(value="❌ 选中的记录不存在了", visible=True), ""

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

    # 这段对话涉及的原始文档
    # ⚠️ 优先用【这次回答真正引用过】的那几篇（cited）——
    #    没有才退回"轨迹 + 正文里的《…》"（那是召回级别的，会有噪声）。
    user_inputs = [m.content for m in msgs if m.role == "user"]
    doc_ids = list(cited or [])
    notes = []
    if not doc_ids:
        doc_ids, notes = source_doc_ids(thread_id, user_inputs, body)

    result = save_qa_doc(
        title=title,
        body=body,
        tags=[],
        thread_id=thread_id,
        source_doc_ids=doc_ids,
    )
    if not result.get("ok"):
        return gr.update(value=f"❌ 保存失败：{result.get('error')}", visible=True), ""

    report = (
        f"✅ 已保存 **{result['title']}**（`{result['doc_id']}`）\n\n"
        f"- 文件：`{result['path']}`\n"
        f"- qa 边：{result['edges']} 条"
        + (f"（连向 {len(doc_ids)} 篇原始文档）" if doc_ids else "（没找到原始文档）")
        + "\n\n它现在就是一篇普通文档了 —— 能被检索、被引用。"
    )
    return gr.update(value=report, visible=True), ""


# ═══════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════
def build_ui():
    with gr.Blocks(title="DocMind") as demo:
        history = gr.State([])
        thread_id = gr.State("")
        selected = gr.State([])
        """被勾选（要保留）的消息下标。"""
        cited = gr.State([])
        """这次回答【真正引用过】的原始文档 doc_id（存 QA 文档时按它建边）。"""

        gr.Markdown(
            """
<div id="docmind-header">
  <h1>DocMind · 个人文档助手</h1>
  <p>本地文档检索 + 联网搜索 + 文档关系图　|　点消息气泡即可勾选（再点取消），然后点「💾 保存对话记录」　|　命令：/listdoc /deldoc /rebuild /state /new</p>
</div>
""",
            elem_id="docmind-header-wrap",
        )

        chat = gr.Chatbot(
            height=540,
            label="对话",
            placeholder="问点你文档里的东西吧……（回车发送；命令用 / 开头）",
            elem_id="docmind-chat",
            # ⚠️【必须 False】Gradio 6 默认 True = 把连续的同角色消息
            #    合并进【同一个气泡】—— 主人看到的就是"所有对话记录都在一个块里"。
            #    False = 每条消息一个独立气泡（微信那样一条一条）。
            group_consecutive_messages=False,
        )

        with gr.Row():
            with gr.Column(scale=5):
                msg = gr.Textbox(
                    show_label=False,
                    placeholder="输入问题，回车发送（/listdoc 列文档，/new 开新会话）",
                    lines=1,
                )
            send = gr.Button("发送", variant="primary", scale=1, min_width=90)

        with gr.Row():
            upload = gr.File(
                label="📎 上传文件",
                file_types=[".md", ".txt", ".pdf"],
                type="filepath",
                scale=1,
                height=70,
                elem_id="docmind-upload",
                show_label=False,
            )
            with gr.Column(scale=2):
                title_tb = gr.Textbox(
                    label="💾 保存对话记录时的标题（留空就自动取）",
                    placeholder="留空 = 自动取第一条用户消息",
                    show_label=False,
                    lines=1,
                )
            save_btn = gr.Button(
                "💾 保存对话记录", variant="primary", scale=1, min_width=140
            )

        # ── 已选记录的状态条（比在聊天里塞提示更不打扰）──
        with gr.Row():
            picked = gr.Markdown(
                "<span style='color:#94a3b8;font-size:12.5px'>"
                "（还没选。点消息气泡就能勾选它，再点取消）</span>",
                scale=6,
            )
            clear_btn = gr.Button("清空选择", scale=1, min_width=90)

        # ⚠️ tag 是【语义建边的唯一入口】——
        #    不打 tag 的文档在图上就是孤岛（图搜索对它完全无效）。
        #    上传时顺手打几个 tag，入库后会按这些 tag 重新建它的边。
        with gr.Row():
            upload_tags = gr.Textbox(
                label="🏷 上传时打的 tag（逗号分隔，可留空）",
                placeholder="例：电影, 影评, 存在主义",
                scale=4,
            )
            upload_btn = gr.Button("📎 入库", variant="primary", scale=1, min_width=90)

        status = gr.Markdown("", elem_id="docmind-status", visible=False)

        # ── 从文件夹批量建库（add_folder + apply_tags）──
        #    ⚠️ 只有按钮，没有输入框：点第一个按钮弹对话框选文件夹，选完直接出预览
        #      （不动任何东西），确认后才复制进库。选中的路径记在 gr.State 里。
        with gr.Row():
            folder_state = gr.State("")  # 上一步选中的文件夹（给「确认导入」用）
            start_folder_btn = gr.Button("📁 从文件夹批量建库", scale=1, min_width=170)
            confirm_folder_btn = gr.Button(
                "✅ 确认导入", variant="primary", scale=1, min_width=110, visible=False
            )
            apply_tags_btn = gr.Button("🏷 应用 tags.md", scale=1, min_width=130)

        # ── 事件 ──
        send.click(
            respond,
            inputs=[msg, history, thread_id, selected, cited],
            outputs=[chat, msg, history, thread_id, selected, cited],
        )
        msg.submit(
            respond,
            inputs=[msg, history, thread_id, selected, cited],
            outputs=[chat, msg, history, thread_id, selected, cited],
        )
        # ⭐ 点消息气泡 → 选中/取消选中这条记录（微信式多选）
        #    ⚠️ inputs 里【不要放 chat】——
        #    Gradio 传的是"组件的值"，多放一个就多传一个参数，
        #    而事件数据是插在最前面的（SelectData 在第 0 位）。
        #    这里只需要 history（原始消息）+ selected。
        chat.select(
            toggle_select,
            inputs=[history, selected],
            outputs=[chat, history, selected],
        )
        # "清空选择"
        clear_btn.click(
            lambda h, s: (_decorate(h, []), h, []),
            inputs=[history, selected],
            outputs=[chat, history, selected],
        )
        # 选中状态变了 → 状态条跟着变
        #    ⚠️ 用 .change 而不是每次 respond 都塞一遍 ——
        #    这样不管选中状态是谁改的（点气泡 / 清空 / 开新会话）它都会更新。
        selected.change(
            update_picked, inputs=[history, selected], outputs=[picked]
        )
        upload.change(do_upload, inputs=[upload, upload_tags], outputs=[status])
        upload_btn.click(do_upload, inputs=[upload, upload_tags], outputs=[status])
        save_btn.click(
            do_save_records,
            inputs=[history, thread_id, selected, title_tb, cited],
            outputs=[status, title_tb],
        )
        # ── 批量建库：点按钮选文件夹（出预览）→ 确认导入 → 应用 tags.md ──
        start_folder_btn.click(
            do_start_folder_import,
            outputs=[status, confirm_folder_btn, folder_state],
        )
        confirm_folder_btn.click(
            do_folder_import,
            inputs=[folder_state],
            outputs=[status, confirm_folder_btn],
        )
        apply_tags_btn.click(do_apply_tags, outputs=[status])

        demo.load(lambda: chat_core.new_thread_id(), outputs=[thread_id])

    return demo


def preload_models() -> None:
    """启动时就把本地模型加载好。

    ⚠️ 为什么要提前加载：
       嵌入模型（Qwen3-Embedding-0.6B）和 rerank 模型是【懒加载单例】，
       第一次检索时才加载 —— 于是"用户的第一句话"要等十几秒，
       看起来像卡住了（其实是在加载模型）。
       服务启动时加载完，第一句话就是秒回。

    ⚠️ 加载失败不能挡住启动 —— 检索会退化成报错，但界面还能用。
    """
    print("预加载本地模型（嵌入 + rerank）…")
    t0 = time.time()
    try:
        from retrieval.backend import get_store
        from retrieval.rerank import get_reranker

        get_store()      # 嵌入模型 + 向量库
        get_reranker()   # 精排模型
        print(f"  ✅ 模型就绪（{time.time() - t0:.1f}s）")
    except Exception as exc:  # noqa: BLE001
        print(f"  ⚠️ 模型加载失败：{type(exc).__name__}: {exc}")


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="DocMind 图形界面")
    ap.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        help="端口（默认 7860，也可用环境变量 GRADIO_SERVER_PORT）",
    )
    ap.add_argument(
        "--host",
        default=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        help="监听地址（默认只听本机；改成 0.0.0.0 可让局域网访问）",
    )
    ap.add_argument(
        "--no-preload",
        action="store_true",
        help="不预加载本地模型（启动快，但第一句话会等模型加载）",
    )
    args = ap.parse_args()

    print(f"文档目录：{config.DOCUMENTS_DIR}")
    print(f"QA 目录  ：{config.QA_DIR}")

    if not args.no_preload:
        preload_models()

    demo = build_ui()
    # ⚠️ Gradio 6：theme / css 是 launch() 的参数，不是 Blocks() 的
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        theme=ui_theme.build_theme(),
        css=ui_theme.css(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
