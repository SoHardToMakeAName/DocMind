"""读写工具共用的串行锁。

⚠️ 为什么需要：
    MCP SDK 把【同步工具】丢到 worker 线程执行
    （mcp/server/mcpserver/utilities/func_metadata.py 用 anyio.to_thread.run_sync），
    好处是事件循环不阻塞，但代价是【多个客户端可以并发调工具】。

    而 DocMind 这一侧全是【进程级单例 + 共享资源】：
      · chat_core.get_graph() 的模块级全局（_GRAPH / _SAVER）**没有锁**
        → 并发首调可能重复建图（白花一次 LLM 客户端 + 两个子图的构造开销）
      · 嵌入模型 / reranker 在 GPU 上 → 两个调用同时推理会争抢显存
      · SqliteSaver / registry / graph 的 sqlite 写入会竞争

    所以读写工具共用一把锁，把"碰 agent 和向量库"的操作串行化。
    代价：并发调用排队。对个人工具来说完全够用。
"""

from __future__ import annotations

import threading

AGENT_LOCK = threading.Lock()
"""所有会碰 chat_core / 向量库 / 图 / registry 的工具都要在 with 里跑。"""
