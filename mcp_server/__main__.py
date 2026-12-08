"""`python -m mcp_server` 的入口。

⚠️ 这里有一件【必须在 import config 之前】做的事：
   config.py 里的路径全是【导入时求值的常量】，所以数据路径只能在这里定。

   规则（用户 2026-12-08 定）：MCP server 的数据路径 = 【当前项目文件夹下的
   docmind/data】—— 也就是 server 进程的 cwd。
   · Claude Code 在项目根目录起 server → <项目>/docmind/data
   · 不同项目 → 各有各的知识库

   已经显式设了 DOCMIND_DATA_DIR 就【不覆盖】（测试隔离、特殊部署用）。
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "DOCMIND_DATA_DIR", str((Path.cwd() / "docmind" / "data").resolve())
)

from mcp_server.server import main  # noqa: E402  —— 必须在设完环境变量之后

if __name__ == "__main__":
    raise SystemExit(main())
