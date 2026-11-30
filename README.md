# DocMind · 个人文档助手

![DocMind 界面](screenshot.png)

## 项目目标

实现一个基于个人文档的助理：把你自己的笔记、论文、书评变成一个能问、能答、能核对的私人知识库。

## 项目亮点

- **本地文档搜索 + 联网搜索**：本地问题走混合检索（稠密 + 稀疏）加重排，答案带出处；本地答不了就自动去网上搜，两边的材料合在一起给模型，每条结论都能点回原文。
- **个人文档自进化组织**：对话被存成一篇篇"问答文档"，和原始文档一起进图谱 —— 换个说法再问，之前的结论还能被召回；文档之间的关系（tag 语义边、问答边）用个性化 PageRank 在图上扩散。
- **专属个人知识库**：原文档、问答、引用、轨迹全在本地，不外传；每次决策都留痕，是后续自进化的燃料。

## 如何使用

**前置**：Python 3.12、CUDA 显卡（8GB+ 显存）、DeepSeek API key、Tavily API key（联网搜索）。

```bash
# 1. 环境
uv venv --python 3.12 .venv
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
uv pip install --python .venv -r requirements.lock.txt

# 2. 模型（放在 models/ 下，目录名 = 模型名里的 / 换成 __）
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-Embedding-0.6B', local_dir='models/Qwen__Qwen3-Embedding-0.6B')"
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('BAAI/bge-reranker-v2-m3', local_dir='models/BAAI__bge-reranker-v2-m3')"

# 3. 配置
cp .env.example .env      # 填 DEEPSEEK_API_KEY（必需）、TAVILY_API_KEY（联网搜索）

# 4. 启动
.venv/Scripts/python.exe gui.py     # 图形界面 → http://127.0.0.1:7860
.venv/Scripts/python.exe cli.py     # 命令行
```

> 国内网络：PyPI 加 `--index-url https://pypi.tuna.tsinghua.edu.cn/simple`，
> HuggingFace 设 `HF_ENDPOINT=https://hf-mirror.com`，或改用 ModelScope 下载模型。
> cmd.exe 里路径要用反斜杠（`.venv\Scripts\python.exe`）。

文档要在界面上传（📎 入库）才会切块、嵌入、建边，一篇几秒；`samples/` 里有 5 篇示例文档可以直接试手。
把满意的问答存成文档（💾 保存对话记录），它就进了下一次检索的语料。

会话内命令：`/listdoc` `/deldoc` `/tag` `/rebuild` `/state` `/new`

## 项目架构

### 三个 agent

**父 agent（`agent/main/`）—— 编排**

每轮先压缩上下文（摘要 + 保留最近几轮），再由 orchestrator 用结构化输出决定下一步：搜本地文档、搜网页、追问用户，还是直接回答。材料拿到后由 model 节点生成答案 —— 材料带编号（`S1`、`S2`…），模型只能引用编号，编号由程序统一分配，所以答案里出现的每个引用都能追回具体文档和段落。

只保留两条硬约束：搜索次数上限、追问次数上限（防死循环）。其余判断全交给模型。

**本地文档子 agent（`agent/doc/`）—— 找材料**

接父 agent 的指令去本地库里检索，必要时用文档图扩展召回，返回带编号的材料和来源。它管的是"从我的文档里能捞出什么"，不负责回答。

**联网子 agent（`agent/web/`）—— 找外部材料**

和父 agent 同构：模型决策 → 程序执行工具 → 回到模型。工具只有两个 —— `search`（一次可以给多条检索式）和 `finish`（收工出报告）。有轮次和证据条数预算，预算用完强制收尾；来源编号跨轮连续，所以网页和本地文档的引用能排在同一套编号里。

### RAG 检索链路（`retrieval/`）

- **切块**：父子块分离。父块约 2000 字，喂给模型看全貌；子块约 500 字，喂给 rerank。
- **召回**：稠密（Qwen3-Embedding）+ 稀疏（BM42）双路，用 RRF 融合。稀疏通道专门对付专有名词、缩写这类字面匹配。
- **精排**：bge-reranker-v2-m3 交叉编码器打分，分数出现断层（Otsu 阈值）就切，只保留断层之上的结果 —— 避免"第 3 名和第 2 名差不多却硬塞进来"。
- **回溯**：子块命中后回溯到父块，把完整上下文交给模型。
- **入库**：增量处理，按路径跳过已入库的文档。

### 图搜索（`retrieval/doc_graph.py`）

文档之间的关系建成图：节点是文档，边是关系 —— tag 语义边（两个文档因为同一个 tag 而相似，每条边都是一次真实检索 + 重排的结果）、问答边（问答文档连到它当时检索到的原始文档）。

检索时不止看直接命中：个性化 PageRank 从命中节点出发在图上扩散，把"邻居的邻居"也捞进来，专治"这篇笔记谈的作者是谁"这类跨文档问题。

### 记忆与留痕

- **问答文档**：一轮问答被 LLM 总结成一篇自包含的 markdown，走**普通文档的入库流水线** —— 于是它能被检索、被引用、能被 `/deldoc` 删掉，和别的文档没有区别。
- **轨迹**：`evolution/signals.py` 在线记录每一轮的决策、检索式、耗时和引用。轨迹是当时的行为记录，事后没法从状态反推，所以必须在线记。

## TODO

- **Skill 自进化**：把反复验证有效的检索式改写、追问模式固化成可复用的 skill，用评测门禁决定谁能上线（现在只有信号采集和离线评测）。
- **MCP 化**：把本地检索、文档管理、联网搜索封装成 MCP server，让 Claude Code 等外部客户端直接调用你的个人知识库。

---

License: [Apache License 2.0](LICENSE)
