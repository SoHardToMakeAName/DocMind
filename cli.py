"""命令行入口 —— 最小 agent 的交互式 REPL。

用法（cmd 里注意用反斜杠）：
    .venv\\Scripts\\python.exe cli.py              # 默认会话 id = cli
    .venv\\Scripts\\python.exe cli.py my-session   # 指定会话 id

会话内的命令（在对话框里直接打，和 GUI 完全一样）：
    /listdoc   /deldoc   /rebuild   /state   /new

参考：deep-search-pro 的 CLI/REPL 形态、emotional-companion 的 src/index.ts REPL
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
  /listdoc  列出所有已入库的文档
  /deldoc   删除一篇文档（/deldoc <doc_id 或标题>）
  /tag      给文档打标签（/tag <doc_id> 电影,影评）
  /rebuild  全量重建文档关系图（增量之外的"刷新陈旧边"）
  /state    打印当前状态摘要
  /new      换一个会话 id（清空上下文）
  exit      退出

提示：python gui.py 是同一套逻辑的图形界面"""


def main() -> int:
    thread_id = sys.argv[1] if len(sys.argv) > 1 else "cli"
    cfg = {"configurable": {"thread_id": thread_id}}

    print(BANNER)

    # ⚠️ 对话逻辑在 chat_core.stream() —— GUI 和 CLI 走的是【同一条路】。
    #    这里只是"把它打印出来"的薄适配器（DEVELOPMENT_PLAN §7.4）。
    graph = chat_core.get_graph()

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
                print(f"   已切换到新会话：{thread_id}")
                continue
            if out and user.startswith("/deldoc") and "确认" in out:
                # 不可逆操作 → 在终端里再确认一次
                confirm = input("   输入 y 确认: ").strip().lower()
                if confirm in ("y", "yes"):
                    arg = user[len("/deldoc"):].strip()
                    out = commands.cmd_deldoc(arg, confirmed=True)
            print(f"\n{out}")
            continue

        # ── 跑一轮对话 ──
        for ev in chat_core.stream(user, thread_id):
            kind = ev.get("kind")
            if kind == "user":
                continue
            if kind == "answer":
                print(f"\n🤖 {ev.get('content', '')}")
            elif kind == "metadata":
                print(f"   [决策] {ev.get('log', '')}")
            elif kind == "sources":
                for s in ev.get("items", []):
                    path = s.get("path") or ""
                    print(f"          {s.get('id')}: {s.get('title', '')} {path}".rstrip())
            elif kind == "error":
                print(f"   ❌ {ev.get('content')}")

    print("再见 🐾")
    return 0


if __name__ == "__main__":
    sys.exit(main())
