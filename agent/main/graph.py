"""图的组装 —— 主 agent。

拓扑：
    START → prepare_turn → orchestrator ─┬─(search_document)→ search_document ─┐
                                          ├─(search_web)────→ search_web ───────┤
                                          ├─(clarify)───────→ clarify_ask ──────┤
                                          │                        ↓            │
                                          │                   human_feedback ──┤
                                          └─(answer)────────→ model → END       │
                                                                                 │
                                       ┌─────────────────────────────────────────┘
                                       └──→ orchestrator（回到循环）

⚠️ clarify 走两个节点（clarify_ask → human_feedback）：
    clarify_ask 先把追问写进对话历史，human_feedback 再 interrupt 等回答。
    合成一个节点的话，用户不回答时那段 state 更新会被 LangGraph 丢掉。

模式参考：agentic-rag-for-dummies 的主图拓扑
  · partial(node_fn, llm=llm) 注入依赖   (:29-34)
  · add_conditional_edges(节点, 路由函数, {键: 节点名}) 路径映射  (:37)
  · compile(checkpointer=..., interrupt_before=[...])       (:59)
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

import config
from agent.doc.graph import build_doc_graph
from agent.main.edges import route_after_orchestrator
from agent.main.nodes import (
    clarify_ask,
    compress,
    human_feedback,
    model,
    orchestrator,
    prepare_turn,
    search_document,
    search_web,
)
from agent.main.state import DocMindState
from agent.web.graph import build_web_graph
from llm import build_model

DATA_DIR = config.DATA_DIR
"""对话历史（checkpointer）的落盘目录。

统一走 config.DATA_DIR（项目根的 data/），别在子包里另开一份，
否则数据会散落在多个目录里。
"""

CHECKPOINT_DB_PATH = config.CHECKPOINT_DB_PATH
"""对话历史数据库的完整路径。

⚠️ 真正的定义在 config.py（可用 CHECKPOINT_DB_PATH 环境变量覆盖）；
   这里只是【再导出】—— retrieval/qa_docs.py 是从这个模块 import 的，
   保持那个 import 路径不变。

⚠️ 单独暴露出来 —— GUI 要直接查它（列会话），
   不必为了列个会话就把整个 checkpointer 拉起来。
"""


def get_checkpointer():
    """持久化 checkpointer（上下文管理器，要用 with 打开）。

    为什么必须有：
      · 同一 thread_id 再 invoke 一次，会自动恢复上一轮的历史（多轮对话）
      · 配合 interrupt 实现"暂停 → 用户回答 → 恢复"
      · 不传的话每次 invoke 都是全新会话，多轮对话直接废掉

    用法：
        with get_checkpointer() as saver:
            graph = build_graph(checkpointer=saver)

    参考：agentic-rag-for-dummies 用 InMemorySaver（重启就丢），
          这里用 SqliteSaver 落盘。
    """
    # ⚠️ 建的是【数据库文件所在目录】，不是 DATA_DIR ——
    #    环境变量把库指到别处时，父目录可能还不存在。
    CHECKPOINT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver.from_conn_string(str(CHECKPOINT_DB_PATH))


def build_graph(checkpointer=None):
    """组装并编译主图。"""
    llm = build_model()

    # 子 agent：联网搜索（阈值从 config 注入）
    web_graph = build_web_graph(
        llm=llm,
        max_rounds=config.WEB_MAX_ROUNDS,
        max_queries=config.WEB_MAX_QUERIES,
        max_results=config.WEB_MAX_RESULTS,
        max_hits=config.WEB_MAX_HITS,
        content_chars=config.WEB_CONTENT_CHARS,
        timeout=config.WEB_TIMEOUT,
        search_depth=config.WEB_SEARCH_DEPTH,
        max_evidence=config.WEB_MAX_EVIDENCE,
    )

    # 子 agent：本地文档检索（父子同构，和 web 一样是命令式调用）
    doc_graph = build_doc_graph(
        llm=llm,
        max_evidence=config.DOC_MAX_EVIDENCE,
        graph_max_docs=config.GRAPH_MAX_DOCS,
        graph_max_hits=config.GRAPH_MAX_HITS,
        max_read_rounds=config.DOC_MAX_READ_ROUNDS,
    )

    g = StateGraph(DocMindState)

    # ── 节点 ──
    g.add_node("prepare_turn", prepare_turn)
    g.add_node("compress", partial(compress, llm=llm))
    g.add_node("orchestrator", partial(orchestrator, llm=llm))
    g.add_node("search_document", partial(search_document, doc_graph=doc_graph))
    g.add_node("search_web", partial(search_web, web_graph=web_graph))
    # ⚠️ clarify_ask 和 human_feedback 分成两个节点（2026-12-04）——
    #    前者把追问写进对话历史，后者负责 interrupt 等回答。
    #    合在一个节点里的坏处：interrupt 抛异常时，节点本来要 return 的
    #    state 更新会被 LangGraph 丢掉 → 用户不回答的话，
    #    历史里就只剩用户那句提问，agent 问过什么没记下来。
    g.add_node("clarify_ask", clarify_ask)
    g.add_node("human_feedback", human_feedback)
    g.add_node("model", partial(model, llm=llm))

    # ── 边 ──
    g.add_edge(START, "prepare_turn")
    # ⚠️ compress 在 prepare_turn 之后 —— prepare_turn 靠"最后一条是
    #    HumanMessage"判断新一轮，先压会打乱这个判断
    g.add_edge("prepare_turn", "compress")
    g.add_edge("compress", "orchestrator")

    g.add_conditional_edges(
        "orchestrator",
        partial(
            route_after_orchestrator,
            max_searches=config.MAX_SEARCHES,
            max_clarify=config.MAX_CLARIFY,
        ),
        {
            "search_document": "search_document",
            "search_web": "search_web",
            "clarify": "clarify_ask",
            "answer": "model",
        },
    )

    # 检索完 / 澄清完 → 回到 orchestrator 继续判断
    g.add_edge("search_document", "orchestrator")
    g.add_edge("search_web", "orchestrator")
    g.add_edge("clarify_ask", "human_feedback")
    g.add_edge("human_feedback", "orchestrator")

    # 写完答案 → 结束
    g.add_edge("model", END)

    return g.compile(checkpointer=checkpointer)
