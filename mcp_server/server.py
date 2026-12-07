"""MCP Server —— DocMind 的标准接口层。

【怎么跑】
    stdio（默认，单个客户端）：
        python -m mcp_server
    HTTP daemon（多个客户端 / 多窗口）：
        set MCP_TRANSPORT=streamable-http
        python -m mcp_server
        # 客户端连 http://127.0.0.1:8765/mcp

【为什么要有 HTTP 模式】
    stdio 模式下每个客户端 spawn 一个 server 子进程，而嵌入式 Qdrant 的
    【存储目录】同一时刻只能被一个进程打开 → 两个 Claude Code 窗口
    只有一个能检索，另一个会一直失败。
    HTTP daemon 是一个进程持锁、所有客户端连它 → 多窗口都能用。

【边界】本包不修改 agent/ 和 retrieval/ 的任何代码。
"""

from __future__ import annotations

import os
import sys

import config
from mcp.server.mcpserver import MCPServer

from mcp_server.tools_read import register_read_tools

SERVER_NAME = "docmind"
SERVER_VERSION = "0.1.0"

INSTRUCTIONS = """\
这是用户的**私人文档库**（DocMind）：几十篇本地笔记/论文/摘录，
外加一个会自己决策的检索 agent。

**怎么选工具**
- 想【问】知识库、要结论、要综合、要推理、要引用 → `ask`
- 只想【拿到原始片段】自己读 → `search_documents`
- 想知道【有哪些文档】 → `list_documents`
- 想要某篇的【全文】 → `get_document`
- 问的是【文档之外】的东西（最新消息、概念定义）→ `search_web`

**几个要记住的规矩**
- `ask` 第一次调用不要传 session_id，返回值里会给你一个；
  之后每次都要带上同一个值，多轮对话才能接上。
- `ask` 返回 `status="need_clarification"` 时，agent 在反问你 ——
  把 question 原样转达给用户，拿到回答后用**同一个 session_id** 再调一次。
- 检索式用**文档里实际出现的中文词**，不要翻译成英文。
- 答案里的 `[[S1]]` 是引用编号，对应 sources 里的 id —— 引用别人时带上。
"""


def build_server() -> MCPServer:
    """组装 MCP server（注册所有工具）。"""
    mcp = MCPServer(
        name=SERVER_NAME,
        title="DocMind · 个人文档助手",
        version=SERVER_VERSION,
        instructions=INSTRUCTIONS,
    )
    register_read_tools(mcp)
    return mcp


def preflight() -> str | None:
    """启动前体检。返回错误信息；None = 一切正常。

    ⚠️ 不加载模型 —— 嵌入模型要几秒 + 6GB 显存，体检不该干这个。

    两种模式查的东西不一样：
      · server 模式（配了 QDRANT_URL）：探 server 能不能连上
      · 嵌入式模式：探 Qdrant 目录锁有没有被别的进程占着
    """
    try:
        from qdrant_client import QdrantClient
    except ImportError:  # pragma: no cover —— 没装 qdrant-client 就跳过
        return None

    # ── server 模式：探连通性 ──
    if config.QDRANT_URL:
        try:
            client = QdrantClient(
                url=config.QDRANT_URL,
                api_key=config.QDRANT_API_KEY or None,
                timeout=5,
            )
            client.get_collections()
            client.close()
        except Exception as exc:  # noqa: BLE001
            return (
                f"❌ 连不上 Qdrant server：{config.QDRANT_URL}\n"
                f"   {type(exc).__name__}: {exc}\n\n"
                "   请先启动 Qdrant server（scripts/start_qdrant.bat），"
                "再启动本 server。\n"
                "   （server 模式下嵌入式目录不再被使用 —— "
                "unset QDRANT_URL 可以退回嵌入式模式。）"
            )
        return None

    # ── 嵌入式模式：探目录锁 ──
    try:
        client = QdrantClient(path=str(config.QDRANT_PATH))
    except Exception as exc:  # noqa: BLE001
        return (
            f"❌ Qdrant 数据目录被别的进程占着：{config.QDRANT_PATH}\n"
            f"   {type(exc).__name__}: {exc}\n\n"
            "   嵌入式 Qdrant 同一时刻只能被一个进程打开。\n"
            "   请先关掉正在运行的 DocMind GUI / CLI / 另一个 MCP server，"
            "然后重新启动本 server。\n\n"
            "   （想同时开多个客户端？两个办法："
            "① 配 QDRANT_URL 用 Qdrant server 模式；"
            "② 用 HTTP daemon 模式：一个进程持锁，所有客户端连它。）"
        )

    try:
        client.close()
    except Exception:  # noqa: BLE001 —— 关不掉也无所谓
        pass
    return None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def main() -> int:
    """入口。返回进程退出码。"""
    transport = (os.getenv("MCP_TRANSPORT") or "stdio").strip().lower()
    mcp = build_server()

    if transport == "stdio":
        # stdio 模式【不做】preflight —— 子 agent 要是连不上客户端，
        # 进程会被立刻杀掉，体检反而拖慢启动。而且 Qdrant 锁的问题
        # 会等到第一次检索才暴露，那时的报错信息已经够清楚了。
        mcp.run(transport="stdio")
        return 0

    if transport != "streamable-http":
        print(
            f"❌ 不知道的 MCP_TRANSPORT={transport!r}"
            "（可选：stdio / streamable-http）",
            file=sys.stderr,
        )
        return 2

    err = preflight()
    if err:
        print(err, file=sys.stderr)
        return 2

    host = os.getenv("MCP_HTTP_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_HTTP_PORT", "8765"))
    stateless = _env_bool("MCP_STATELESS_HTTP", False)

    print(f"DocMind MCP server → http://{host}:{port}/mcp", file=sys.stderr)
    mcp.run(
        transport="streamable-http",
        host=host,
        port=port,
        stateless_http=stateless,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
