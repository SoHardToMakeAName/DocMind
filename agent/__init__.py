"""agent 包 —— 每个 agent 一个子包。

约定（所有 agent 通用的一套"文件模板"）：
  graph.py     组装 + compile
  nodes.py     节点实现
  edges.py     条件边（有分支才有）
  state.py     自己的 State
  prompts.py   自己的 prompt
  schemas.py   结构化输出 schema（有才有）
  tools.py     工具（有才有）

子包：
  main/   父 agent（编排者）
  web/    子 agent：联网搜索
"""
