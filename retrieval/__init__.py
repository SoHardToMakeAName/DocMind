"""检索层 —— 检索后端 + 入库管线。

Day 2 起在这里长出：
  chunker.py     父子块切分 + 表格原子化
  vector_db.py   Qdrant（hybrid：dense + BM25 sparse）
  rerank.py      bge-reranker-v2-m3 精排
  ingest.py      解析 + 入库

backend.py 是【检索后端的唯一实现】，节点和工具都调它。
"""
