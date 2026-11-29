"""命令行入口 —— 最小 agent 的交互式 REPL。

用法：
    python -m agent.cli              # 默认会话 id = cli
    python -m agent.cli my-session   # 指定会话 id（换 id = 开新会话）

会话内的命令：
    /state   打印当前状态摘要
    /new     换一个会话 id（清空上下文）
    exit / quit / q   退出

参考：deep-search-pro 的 CLI/REPL 形态、emotional-companion 的 src/index.ts REPL
"""
from __future__ import annotations

import sys

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent.main.graph import build_graph, get_checkpointer

# Windows 控制台默认 GBK：
#   · stdout 用 GBK → 打印 emoji 报 UnicodeEncodeError
#   · stdin  用 GBK → 读进来的 UTF-8 中文被误解码，产生孤立代理字符 \udcae，
#     发给 API 时会报 "surrogates not allowed"
for _s in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

BANNER = """\
DocMind CLI —— 输入问题开始对话
  /state    打印当前状态摘要
  /new      换一个会话 id（清空上下文）
  /listdoc  列出所有已入库的文档
  /deldoc   删除一篇文档（/deldoc <doc_id 或标题>）
  /rebuild  全量重建文档关系图（增量之外的"刷新陈旧边"）
  exit      退出

提示：python gui.py 可以把一段聊天记录存成 QA 文档（检索得到、还能建边）"""


def _fmt_docs(docs: list[dict]) -> str:
    """把文档列表格式化成人能看的表格。"""
    if not docs:
        return "   （没有已入库的文档）"

    lines = []
    for d in docs:
        tags = ",".join(d.get("tags") or []) or "-"
        lines.append(
            f"   {d['doc_id']}  {d['title'][:26]:<28} {d['format']:<4} "
            f"{d['char_len']:>7}字  父{d['n_parents']:>3}/子{d['n_children']:>4}  "
            f"度{d['degree']:>2}  tag[{tags}]"
        )
    lines.append(f"   共 {len(docs)} 篇")
    return "\n".join(lines)


def _cmd_listdoc() -> None:
    from retrieval.backend import list_documents

    print("\n📚 已入库文档：")
    print(_fmt_docs(list_documents()))


def _cmd_deldoc(arg: str) -> None:
    """删除一篇文档。

    ⚠️ 删之前先确认 —— 这是不可逆操作。
    """
    from retrieval.backend import delete_document, list_documents
    from retrieval.registry import DocRegistry

    arg = (arg or "").strip()
    if not arg:
        print("   用法：/deldoc <doc_id 或标题>")
        return

    # doc_id 优先；找不到就按标题找
    registry = DocRegistry()
    doc_id = registry.find_by_path(arg) or registry.find_by_title(arg)
    if not doc_id:
        candidates = [
            d for d in list_documents()
            if arg.lower() in d["title"].lower() or arg.lower() in d["doc_id"].lower()
        ]
        if len(candidates) == 1:
            doc_id = candidates[0]["doc_id"]
        elif len(candidates) > 1:
            print(f"   「{arg}」匹配到多篇，请指定 doc_id：")
            for c in candidates:
                print(f"      {c['doc_id']}  {c['title']}")
            return
        else:
            print(f"   找不到「{arg}」。用 /listdoc 看现有文档。")
            return

    row = registry.get(doc_id) or {}
    title = row.get("title", "?")
    confirm = input(f"   确认删除「{title}」({doc_id})？输入 y 确认: ").strip().lower()
    if confirm not in ("y", "yes"):
        print("   已取消")
        return

    result = delete_document(doc_id)
    if result["ok"]:
        removed = result["removed"]
        print(
            f"   ✅ 已删除「{title}」"
            f"（注册表{'✓' if removed['registry'] else '✗'} "
            f"父块{'✓' if removed['parent_store'] else '✗'} "
            f"向量{'✓' if removed['vectors'] else '✗'} "
            f"边 {removed['edges']} 条）"
        )
        if result.get("error"):
            print(f"   ⚠️ {result['error']}")
    else:
        print(f"   ❌ 删除失败：{result.get('error')}")


def _cmd_rebuild() -> None:
    """全量重建文档关系图。

    ⚠️ 平时【不需要】做这件事：
       新上传文档时是增量建边的（只跑新文档自己的 tag，1~3 秒）。
       全量重建是 O(tag 数) 次「检索 + rerank」，
       文档多了会到几十分钟 —— 所以只在"边旧了"或者刚改完 tag 时做。
    """
    import config as _config
    from retrieval.doc_graph import build_edges, get_graph
    from retrieval.registry import DocRegistry

    print("   正在全量重建文档关系图（tag 语义边要检索 + rerank，要等一会儿）…")
    try:
        stats = build_edges(
            DocRegistry(), get_graph(), _config.DOCUMENTS_DIR, semantic=True
        )
    except Exception as exc:  # noqa: BLE001
        print(f"   ❌ 重建失败：{type(exc).__name__}: {exc}")
        return
    print(
        f"   ✅ 显式引用 {stats['link']} · tag语义边 {stats['sem']} · qa关联 {stats['qa']}"
    )


def _last_answer(result: dict) -> str | None:
    """取最后一条"没有 tool_call 的 AI 消息" —— 那才是给人看的答案。

    注意：human_feedback 节点也会写一条 AIMessage（澄清问题），
    所以不能简单取 messages[-1]。
    """
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            if msg.content:
                return msg.content
    return None


def _print_trace(result: dict) -> None:
    """打印本轮的决策痕迹，方便调试。"""
    action = result.get("action")
    count = result.get("search_count", 0)
    sources = result.get("sources", [])
    if action:
        print(f"   [决策] action={action}  已检索={count} 次  来源={len(sources)} 条")
    for src in sources:
        title = src.get("doc_title", "?")
        path = src.get("section_path", "")
        print(f"          {src.get('source_id')}: {title} {path}".rstrip())


def _print_state(graph, cfg) -> None:
    state = graph.get_state(cfg)
    print(f"   thread_id : {cfg['configurable']['thread_id']}")
    print(f"   挂起的节点 : {state.next or '（无）'}")
    print(f"   消息条数   : {len(state.values.get('messages', []))}")
    print(f"   action     : {state.values.get('action')}")
    print(f"   search_count: {state.values.get('search_count')}")
    print(f"   sources    : {[s.get('source_id') for s in state.values.get('sources', [])]}")


def main() -> int:
    thread_id = sys.argv[1] if len(sys.argv) > 1 else "cli"
    cfg = {"configurable": {"thread_id": thread_id}}

    print(BANNER)

    # SqliteSaver.from_conn_string 是上下文管理器，必须用 with 打开
    with get_checkpointer() as saver:
        graph = build_graph(checkpointer=saver)

        while True:
            try:
                user = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user:
                continue

            if user.lower() in ("exit", "quit", "q"):
                break

            if user == "/state":
                _print_state(graph, cfg)
                continue

            if user == "/listdoc":
                _cmd_listdoc()
                continue

            if user.startswith("/deldoc"):
                _cmd_deldoc(user[len("/deldoc"):].strip())
                continue

            if user.startswith("/rebuild"):
                _cmd_rebuild()
                continue

            if user == "/new":
                thread_id = f"cli-{thread_id.split('-')[-1]}-{int(__import__('time').time())}"
                cfg = {"configurable": {"thread_id": thread_id}}
                print(f"   已切换到新会话：{thread_id}")
                continue

            # 图正挂起（等澄清）→ 本轮输入就是对澄清问题的回答
            if graph.get_state(cfg).next:
                result = graph.invoke(Command(resume=user), config=cfg)
            else:
                result = graph.invoke(
                    {"messages": [HumanMessage(content=user)]}, config=cfg
                )

            # 又挂起了 → 打印澄清问题，继续等用户回答
            interrupts = result.get("__interrupt__", [])
            if interrupts:
                for intr in interrupts:
                    payload = intr.value if isinstance(intr.value, dict) else {"question": str(intr.value)}
                    print(f"\n🤖 {payload.get('question', '（需要你补充信息）')}")
                continue

            answer = _last_answer(result)
            if answer:
                print(f"\n🤖 {answer}")
            _print_trace(result)

    print("再见 🐾")
    return 0


if __name__ == "__main__":
    sys.exit(main())
