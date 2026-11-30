"""聊天框里的命名命令 —— CLI 和 GUI 共用。

为什么单独抽一个文件：
    以前命令只在 cli.py 里，GUI 只能自己再写一遍 →
    两边行为会分叉（"CLI 里能删，GUI 里不能"）。
    现在命令是【纯函数式的】（输入文本 → 输出文本），
    两个适配器只负责"怎么显示"和"怎么确认"。

命令一览（在对话框里直接打）：
    /listdoc            列出所有已入库的文档
    /deldoc <doc_id>    删除一篇文档（要二次确认）
    /rebuild            全量重建文档关系图
    /state              打印当前状态摘要
    /new                开一个新会话
"""
from __future__ import annotations

import json
from typing import Any

HELP = """可用命令：
  /listdoc            列出所有已入库的文档
  /deldoc <doc_id>    删除一篇文档（会二次确认）
  /tag <doc_id> <标签> 给文档打标签（tag 是语义建边的入口）
  /rebuild            全量重建文档关系图
  /state              打印当前状态摘要
  /new                开一个新会话"""


def _fmt_docs(docs: list[dict]) -> str:
    """把文档列表格式化成人能看的表格。"""
    if not docs:
        return "（没有已入库的文档）"

    lines = []
    for d in docs:
        tags = ",".join(d.get("tags") or []) or "-"
        lines.append(
            f"{d['doc_id']}  {d['title'][:26]:<28} {d['format']:<4} "
            f"{d['char_len']:>7}字  父{d['n_parents']:>3}/子{d['n_children']:>4}  "
            f"度{d.get('degree', 0):>2}  tag[{tags}]"
        )
    lines.append(f"共 {len(docs)} 篇")
    return "\n".join(lines)


def cmd_listdoc() -> str:
    from retrieval.backend import list_documents

    return _fmt_docs(list_documents())


def _resolve_doc(arg: str) -> tuple[str | None, str, list[dict]]:
    """把用户给的名字解析成 doc_id。返回 (doc_id, 标题, 候选列表)。"""
    from retrieval.backend import list_documents
    from retrieval.registry import DocRegistry

    arg = (arg or "").strip()
    registry = DocRegistry()
    doc_id = registry.find_by_path(arg) or registry.find_by_title(arg)
    if doc_id:
        row = registry.get(doc_id) or {}
        return doc_id, row.get("title", "?"), []

    candidates = [
        d
        for d in list_documents()
        if arg.lower() in d["title"].lower() or arg.lower() in d["doc_id"].lower()
    ]
    if len(candidates) == 1:
        return candidates[0]["doc_id"], candidates[0]["title"], []
    if len(candidates) > 1:
        lines = [f"「{arg}」匹配到多篇，请指定 doc_id："]
        for c in candidates:
            lines.append(f"  {c['doc_id']}  {c['title']}")
        return None, "", lines
    return None, "", []


def cmd_deldoc(arg: str, confirmed: bool = False) -> str:
    """删除一篇文档。

    ⚠️ 不可逆操作，所以要【二次确认】：
       第一次调用只解析并回一句"确认吗"，第二次带 confirmed=True 才真删。
       CLI 的确认是弹 y/N，GUI 的确认是"再发一次同样的命令"——
       但逻辑是同一份。
    """
    arg = (arg or "").strip()
    # 去掉可能的 --force 标记
    forced = False
    if arg.endswith("--force"):
        forced = True
        arg = arg[: -len("--force")].strip()
    confirmed = confirmed or forced

    if not arg:
        return "用法：/deldoc <doc_id 或标题>"

    doc_id, title, candidates = _resolve_doc(arg)
    if candidates:
        return "\n".join(candidates)
    if not doc_id:
        return f"找不到「{arg}」。用 /listdoc 看现有文档。"

    if not confirmed:
        return (
            f"确认删除「{title}」({doc_id})？\n"
            f"再发一次 `/deldoc {doc_id} --force` 确认，或直接用 CLI 的交互确认。"
        )

    from retrieval.backend import delete_document

    result = delete_document(doc_id)
    if not result.get("ok"):
        return f"删除失败：{result.get('error')}"

    removed = result["removed"]
    return (
        f"已删除「{title}」({doc_id})\n"
        f"  注册表{'✓' if removed['registry'] else '✗'} "
        f"父块{'✓' if removed['parent_store'] else '✗'} "
        f"向量{'✓' if removed['vectors'] else '✗'} "
        f"边 {removed['edges']} 条"
    )


def cmd_rebuild() -> str:
    """全量重建文档关系图。

    ⚠️ 平时【不需要】做：上传文档时是增量建边的（只跑新文档自己的 tag，1~3 秒）。
       全量重建是 O(tag 数) 次「检索 + rerank」，文档多了会到几十分钟 ——
       所以只在"边旧了"或者刚改完 tag 时做。
    """
    import config
    from retrieval.doc_graph import build_edges, get_graph
    from retrieval.registry import DocRegistry

    stats = build_edges(
        DocRegistry(), get_graph(), config.DOCUMENTS_DIR, semantic=True
    )
    return (
        f"文档关系图已全量重建：显式引用 {stats['link']} · "
        f"tag语义边 {stats['sem']} · qa关联 {stats['qa']}"
    )


def cmd_tag(arg: str) -> str:
    """给一篇文档打 tag：/tag <doc_id 或标题> <tag1,tag2>

    ⚠️ tag 是【语义建边的唯一入口】——
       不打 tag 的文档在图上就是孤岛（图搜索对它完全无效）。
       打完之后会按新 tag 重建它的语义边。
    """
    parts = (arg or "").split(maxsplit=1)
    if len(parts) < 2:
        return "用法：/tag <doc_id 或标题> <tag1,tag2>"

    target, tag_text = parts[0], parts[1]
    raw = tag_text.replace("，", ",").replace("、", ",").replace("；", ",")
    tags = [t.strip().strip("`") for t in raw.split(",") if t.strip()]
    if not tags:
        return "没解析出 tag（例：/tag d_xxx 电影,影评）"

    doc_id, title, candidates = _resolve_doc(target)
    if candidates:
        return "\n".join(candidates)
    if not doc_id:
        return f"找不到「{target}」。用 /listdoc 看现有文档。"

    from retrieval.doc_graph import build_edges_for_doc, get_graph
    from retrieval.registry import DocRegistry

    registry = DocRegistry()
    old = registry.get(doc_id) or {}
    old_tags = json.loads(old.get("tags_json") or "[]")
    merged = list(old_tags)
    for t in tags:
        if t not in merged:
            merged.append(t)

    registry.update_tags(doc_id, merged)

    # 改过 tag → 旧的语义边作废，清掉重建
    graph_obj = get_graph()
    graph_obj.remove_doc_kind(doc_id, "sem")
    s = build_edges_for_doc(
        registry, graph_obj, doc_id, semantic=True, store=_get_store()
    )

    return (
        f"「{title}」({doc_id}) 的 tag：{', '.join(merged)}\n"
        f"（按这些 tag 重建了 {s.get('sem', 0)} 条语义边）"
    )


def _get_store():
    from retrieval.backend import get_store

    return get_store()


def cmd_state(graph: Any, cfg: dict) -> str:
    """当前状态摘要。"""
    state = graph.get_state(cfg)
    sources = state.values.get("sources", []) or []
    return (
        f"thread_id    : {cfg['configurable']['thread_id']}\n"
        f"挂起的节点    : {state.next or '（无）'}\n"
        f"消息条数      : {len(state.values.get('messages', []))}\n"
        f"action       : {state.values.get('action')}\n"
        f"search_count : {state.values.get('search_count')}\n"
        f"sources      : {[s.get('source_id') for s in sources]}"
    )


def run(text: str, graph: Any = None, cfg: dict | None = None) -> str | None:
    """如果 text 是命令就执行，返回输出文本。

    返回 None = 这不是命令（是普通对话）。

    ⚠️ /new 不在这里处理 —— 它要换会话 id，是【适配器的事】
       （CLI 换自己的变量，GUI 换 gr.State）。
    """
    if not text or not text.startswith("/"):
        return None

    parts = text.strip().split(maxsplit=1)
    cmd = parts[0]
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/listdoc":
        return cmd_listdoc()
    if cmd == "/deldoc":
        return cmd_deldoc(arg)
    if cmd == "/rebuild":
        return cmd_rebuild()
    if cmd == "/tag":
        return cmd_tag(arg)
    if cmd == "/state":
        if graph is None or cfg is None:
            return "/state 需要图状态（GUI 里先问一句问题）"
        return cmd_state(graph, cfg)
    if cmd == "/new":
        return "__NEW_SESSION__"  # 适配器看到它就换会话
    if cmd in ("/help", "/?"):
        return HELP
    return f"未知命令：{cmd}\n\n{HELP}"
