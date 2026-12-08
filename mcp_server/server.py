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
This server exposes the user's PERSONAL DOCUMENT LIBRARY (DocMind): a collection
of local notes, papers and excerpts, plus an agent that decides how to search them.

Choosing a tool
- To ASK the library for an answer, a conclusion, synthesis or reasoning -> `ask`
- To get RAW PASSAGES to read yourself -> `search_documents`
- To see WHAT DOCUMENTS exist -> `list_documents`
- To get ONE document's full text -> `get_document`
- For information OUTSIDE the documents (recent events, definitions) -> `search_web`

Rules worth remembering
- Do not pass session_id on the first `ask` call; the result returns one. Pass that
  same value on every later call so multi-turn context is preserved.
- When `ask` returns status="need_clarification", the agent is asking the user
  something. Relay `question` verbatim, then call ask again with the user's reply
  and the SAME session_id.
- Write search queries with terms that actually appear in the documents, in the
  documents' own language. Do not translate them into another language.
- `[[S1]]` markers in an answer are citation ids; `sources` maps each id to the
  document it came from. Keep the markers when you quote or paraphrase the answer.
"""


WRITE_INSTRUCTIONS = """\

Write tools (only present when the server is started with MCP_ENABLE_WRITE=1)
- `add_folder`        build a library from a folder: copies its documents in, indexes
                      them, and writes a tags.md manifest with blank tags. Returns
                      needs_confirmation first — ask the user, then retry with
                      user_confirmed=True. Afterwards ask the user to fill in
                      tags.md, then call apply_tags.
- `apply_tags`        apply the tags the user filled into tags.md and rebuild the
                      affected edges. Blank entries are skipped.
- `add_document`      index a single file and tag it.
- `add_tags`          APPEND tags to an existing document and rebuild its edges.
- `save_qa`           save this conversation as a QA document. Not idempotent.
- `rebuild_graph`     full graph rebuild. Only when the user explicitly asks —
                      DocMind already rebuilds on its own at a 10% threshold.
- `delete_document`   irreversible; confirm with the user first.

A file that is already indexed makes `add_document` a no-op. To change its tags,
call `add_tags`.
"""


def _write_enabled() -> bool:
    """写工具默认【不注册】—— 要显式开。"""
    raw = os.getenv("MCP_ENABLE_WRITE")
    if raw is None:
        return False
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def build_server(enable_write: bool | None = None) -> MCPServer:
    """组装 MCP server（注册工具）。

    ⚠️ enable_write=None → 读环境变量 MCP_ENABLE_WRITE（默认关）。
       写工具是【能改用户文件】的，所以默认只读。
    """
    if enable_write is None:
        enable_write = _write_enabled()

    instructions = INSTRUCTIONS
    if enable_write:
        instructions = INSTRUCTIONS + WRITE_INSTRUCTIONS

    # ⚠️ instructions 只能在构造时给 —— MCPServer.instructions 是只读属性
    mcp = MCPServer(
        name=SERVER_NAME,
        title="DocMind · 个人文档助手",
        version=SERVER_VERSION,
        instructions=instructions,
    )
    register_read_tools(mcp)

    if enable_write:
        from mcp_server.tools_write import register_write_tools

        register_write_tools(mcp)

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
