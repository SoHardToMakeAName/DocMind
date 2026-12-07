"""DocMind MCP Server —— 【独立目录】。

这个包是 DocMind 的「标准接口层」：把已有的检索层和 agent 编排
包成 MCP 工具，让 Claude Code / Claude Desktop 这类外部客户端能用。

⚠️ 【硬约束】本包【不修改】agent/ 和 retrieval/ 的任何代码。
   只调用它们已经暴露的入口：
     · chat_core.stream()          → 完整问答流水线
     · retrieval.backend.*         → 检索 / 联网 / 文档清单
     · retrieval.ingest.doc_full_text() → 文档全文
     · retrieval.registry.DocRegistry    → 文档元信息
   一行检索逻辑都不在这里重写 —— 否则评测测的和线上跑的不是一套。

【边界】
   · 本包【只读】：这一轮只实现工具面 A（只读五件套）
   · 会话状态（session_id ↔ thread_id）存在本包自己的 sqlite 里
"""

from __future__ import annotations

import sys
from pathlib import Path

# 让 `python -m mcp_server` 在任意 cwd 下都能 import 到项目根的
# config / chat_core / retrieval。
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

__version__ = "0.1.0"

__all__ = ["__version__"]
