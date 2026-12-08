"""命令行入口 —— 最小 agent 的交互式 REPL。

用法（cmd 里注意用反斜杠）：
    .venv\\Scripts\\python.exe cli.py              # 默认会话 id = cli
    .venv\\Scripts\\python.exe cli.py my-session   # 指定会话 id

会话内的命令（在对话框里直接打，和 GUI 完全一样）：
    /listdoc   /deldoc   /rebuild   /state   /new

参考：deep-search-pro 的 CLI/REPL 形态
"""
from __future__ import annotations

import sys

import chat_core
import commands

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
  /add_folder <路径>  从文件夹批量建库（复制+入库+生成 tags.md）
  /apply_tags         按 documents/tags.md 批量打 tag + 重建边
  /save_qa            选一段对话存成 QA（↑ 选起点，回车确认）
  /listdoc  列出所有已入库的文档
  /deldoc   删除一篇文档（/deldoc <doc_id 或标题>）
  /tag      给文档打标签（/tag <doc_id> 电影,影评）
  /rebuild  全量重建文档关系图（增量之外的"刷新陈旧边"）
  /state    打印当前状态摘要
  /new      换一个会话 id（清空上下文）
  exit      退出

提示：python gui.py 是同一套逻辑的图形界面"""


# ══════════════════════════════════════════════════════════
# /save_qa 的交互式选起点
# ══════════════════════════════════════════════════════════
def _read_key() -> str:
    """读一个按键（不等待回车）。返回 'up' / 'down' / 'enter' / 'esc' / 'other'。

    ⚠️ input() 读不到方向键 —— 必须读原始按键。
       Windows 用 msvcrt，POSIX 用 termios。
    """
    try:
        import msvcrt  # Windows

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):  # 功能键/方向键的前导字节
            code = msvcrt.getwch()
            return {"H": "up", "P": "down"}.get(code, "other")
        if ch in ("\r", "\n"):
            return "enter"
        if ch in ("\x1b", "q", "Q"):
            return "esc"
        return "other"
    except ImportError:
        pass

    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":  # 方向键是 ESC [ A / ESC [ B
            nxt = sys.stdin.read(2)
            return {"[A": "up", "[B": "down"}.get(nxt, "other")
        if ch in ("\r", "\n"):
            return "enter"
        if ch in ("q", "Q"):
            return "esc"
        return "other"
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _render_picker(messages: list[dict], cursor: int) -> None:
    """把可选的消息列出来，光标所在那条前面加 > 。

    只显示光标附近的一小段（消息可能很长）。
    """
    lo = max(0, cursor - 4)
    hi = min(len(messages), cursor + 3)
    print("\n  ↑ 上翻  ↓ 下翻  回车确认  q 取消")
    print("  " + "-" * 56)
    for i in range(lo, hi):
        m = messages[i]
        who = "你" if m["role"] == "user" else "🤖"
        text = m["content"].replace("\n", " ").strip()[:46]
        mark = ">" if i == cursor else " "
        print(f"  {mark} {i + 1:>3} {who} {text}")
    print("  " + "-" * 56)
    print(f"  光标在第 {cursor + 1} 条 —— 选中后保存【这一条 → 最后一条】")


def select_start_index(messages: list[dict]) -> int | None:
    """从最后一条往上翻，让用户选一段对话的【起点】。

    返回起点下标；取消返回 None。
    保存范围 = [起点, 最后一条]（含两端）。
    """
    cursor = len(messages) - 1
    while True:
        _render_picker(messages, cursor)
        key = _read_key()
        if key == "up":
            cursor = max(0, cursor - 1)
        elif key == "down":
            cursor = min(len(messages) - 1, cursor + 1)
        elif key == "enter":
            print()
            return cursor
        elif key == "esc":
            print("\n（已取消）")
            return None


def main() -> int:
    thread_id = sys.argv[1] if len(sys.argv) > 1 else "cli"
    cfg = {"configurable": {"thread_id": thread_id}}

    print(BANNER)

    # ⚠️ 本地模型是懒加载单例 —— 不预加载的话第一轮回答要等十几秒，
    #    看起来像卡住了。启动时加载完，第一句就是秒回（和 GUI 走同一个函数）。
    chat_core.preload_models()

    # ⚠️ 对话逻辑在 chat_core.stream() —— GUI 和 CLI 走的是【同一条路】。
    #    这里只是"把它打印出来"的薄适配器。
    graph = chat_core.get_graph()

    # ⚠️ /save_qa 要用：这段会话里【可见的消息】+ 每条回答真正引用过的 doc_id。
    #    checkpointer 里存的是完整消息链（含 tool_call），这里只留给人看的。
    messages: list[dict] = []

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

        # ── 命令 ──
        if user.startswith("/"):
            out = commands.run(user, graph=graph, cfg=cfg)
            if out == "__NEW_SESSION__":
                thread_id = chat_core.new_thread_id("cli")
                cfg = {"configurable": {"thread_id": thread_id}}
                messages = []
                print(f"   已切换到新会话：{thread_id}")
                continue
            if out == "__SAVE_QA__":
                if not messages:
                    print("\n（还没有对话可以保存）")
                    continue
                start = select_start_index(messages)
                if start is None:
                    continue
                picked = messages[start:]
                print(f"   保存第 {start + 1} → {len(messages)} 条（共 {len(picked)} 条）")
                print(f"\n{commands.cmd_save_qa(picked, thread_id)}")
                continue
            if out and user.startswith("/deldoc") and "确认" in out:
                # 不可逆操作 → 在终端里再确认一次
                confirm = input("   输入 y 确认: ").strip().lower()
                if confirm in ("y", "yes"):
                    arg = user[len("/deldoc"):].strip()
                    out = commands.cmd_deldoc(arg, confirmed=True)
            if out and user.startswith("/add_folder") and "确认" in out:
                # 会复制文件进库 → 同样二次确认
                confirm = input("   输入 y 确认: ").strip().lower()
                if confirm in ("y", "yes"):
                    arg = user[len("/add_folder"):].strip()
                    out = commands.cmd_add_folder(arg, confirmed=True)
                else:
                    out = "（已取消）"
            print(f"\n{out}")
            continue

        # ── 跑一轮对话 ──
        messages.append({"role": "user", "content": user, "cited": []})
        last_ai = None
        for ev in chat_core.stream(user, thread_id):
            kind = ev.get("kind")
            if kind == "user":
                continue
            if kind == "answer":
                print(f"\n🤖 {ev.get('content', '')}")
                last_ai = {"role": "assistant", "content": ev.get("content", ""),
                           "cited": []}
                messages.append(last_ai)
            elif kind == "metadata":
                print(f"   [决策] {ev.get('log', '')}")
            elif kind == "sources":
                # ⚠️ items 已经是 chat_core 筛过的【真正引用过】的那几篇；
                #    只有模型没给"用到的资料"清单时才是全量（used=False）——
                #    那时不能当引用，cited 留空，/save_qa 走兜底路径。
                items = ev.get("items", [])
                total = ev.get("total", len(items))
                if last_ai is not None and ev.get("used"):
                    for s in items:
                        did = s.get("doc_id")
                        if did and did not in last_ai["cited"]:
                            last_ai["cited"].append(did)
                if ev.get("used"):
                    print(f"   📎 用到的资料（引用 {len(items)} 篇 / 检索到 {total} 篇）")
                else:
                    print(f"   📚 本次检索到的材料（{len(items)} 篇，模型没给引用清单）")
                for s in items:
                    path = s.get("path") or ""
                    print(f"          {s.get('id')}: {s.get('title', '')} {path}".rstrip())
                    # ⚠️ 摘录 = 【命中的那个子块】的原文（不是父块全文），和 GUI 的来源块一致。
                    #    换行替成空格，否则终端里会碎成好几行。
                    snip = (s.get("snippet") or "").replace("\n", " ").strip()
                    if snip:
                        print(f"             {snip[:160]}" + ("…" if len(snip) > 160 else ""))
            elif kind == "error":
                print(f"   ❌ {ev.get('content')}")

    print("再见 🐾")
    return 0


if __name__ == "__main__":
    sys.exit(main())
