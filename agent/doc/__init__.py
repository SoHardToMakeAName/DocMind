"""子 agent：本地文档检索。

它和父 agent 的关系：
  · 父 agent 给它一个【自包含的 query】（指代已经消解过）
  · 它自己搜本地文档（RAG + 图搜索）、自己判断够不够，最后交一份【三段式报告】
  · 它【不追问用户】—— 缺口只写进报告的【缺口】段，由父 agent 决定要不要问

它是无状态的：每次调用都是新任务，父 agent 每次给一个全新的 query。

拓扑：START → router → rag_search → graph_search → answer → END
"""
