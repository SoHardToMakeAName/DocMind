"""LLM 可按需调用的辅助工具。

⚠️ 职责划分（别搞混）：
  · 主流程的检索是【node】（nodes.py 的 search_document / search_web），
    由 orchestrator 通过 structured output 决策，不走 tool_call
  · 这里的 tool 是【骨架之外的辅助能力】——LLM 在执行中按需展开

  检索的底层实现只有一份，在 retrieval/backend.py。
  本文件的 tool 只是把同一份结果包成字符串，让 LLM 能直接读。

预留（后面几天填）：
  · read_source(source_id) —— 展开某条引用的原文，Day 3
  · recall_memory()         —— LLM 主动查长期记忆，Day 4

参考：agentic-rag-for-dummies-main/project/rag_agent/tools.py
"""
from langchain_core.tools import tool

from retrieval.backend import format_hits, retrieve_local, search_web_tavily


class ToolFactoryMain:
    def __init__(self):
        pass

    def _search_document(self, query: str) -> str:
        """Search the user's uploaded local documents (personal notes, technical docs,
        papers, industry reports) and return the matching excerpts as plain text.

        This is the DEFAULT search tool. Whenever the user's message is a question that
        could be answered from their own files, search here first. Do not search the web
        before trying this.
        """
        # TODO(Day 3): retrieval.retrieve_local 接真实检索后，这里自动就有内容了
        return format_hits(retrieve_local(query))

    def _search_web(self, query: str) -> str:
        """Search the public web and return the top results as plain text.

        Use this ONLY when the user's question needs information that the local documents
        cannot provide: recent events, official documentation, or general public
        knowledge. Do not use it for questions about the user's own files.
        """
        # TODO(Day 5): retrieval.search_web_tavily 接 Tavily 后自动有内容
        return format_hits(search_web_tavily(query))

    def create_tools(self) -> list:
        """Create and return the list of tools.

        主循环目前不挂这些工具（检索走 node）。
        Day 3 起，model 节点可以 bind_tools(TOOLS)，
        让 LLM 在写答案时按需展开某条引用的原文。
        """
        doc_search_tool = tool("search_document")(self._search_document)
        web_search_tool = tool("search_web")(self._search_web)

        return [doc_search_tool, web_search_tool]
