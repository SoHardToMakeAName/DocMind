<p align="center">
  <h1 align="center">🗂️ DocMind</h1>
  <p align="center"><b>基于个人文档的 AI 助理 —— 本地检索 + 联网搜索 + 专属知识库</b></p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python">
    <img src="https://img.shields.io/badge/LangGraph-1.2.24-green.svg" alt="LangGraph">
    <img src="https://img.shields.io/badge/Gradio-6.32.0-orange.svg" alt="Gradio">
    <img src="https://img.shields.io/badge/本地模型-Qwen3--Embedding--0.6B-purple.svg" alt="embedding">
    <img src="https://img.shields.io/badge/许可证-Apache%202.0-brightgreen.svg" alt="License">
  </p>
</p>

---

## 🎯 这是什么

**把你的私人文档，变成一个能问、能答、能核对的专属知识库。**

读你上传的笔记、论文、书评，回答"我之前在《兹山鱼谱》那篇里怎么说的"，并且**把出处指给你看** ——
答不了就直说答不了，不硬编。文档、向量、对话历史、轨迹全在本地，不外传。

<p align="center">
  <img src="screenshot.png" alt="DocMind 界面" width="820">
</p>

## 🌟 项目亮点

| 亮点 | 怎么做的 | 代码在哪 |
|---|---|---|
| **本地 + 联网双通道** | orchestrator 决定搜本地还是搜网页，两边材料统一编号（`S1`、`S2`…） | `agent/main/` `agent/web/` |
| **可核对的引用** | 编号由程序统一分配、跨轮连续，模型只能引用编号 | `retrieval/backend.py` |
| **混合检索 + 断层精排** | 稠密 + 稀疏 RRF 融合 → 交叉编码器打分 → 分数断层处切开 | `retrieval/vector_db.py` `retrieval/rerank.py` |
| **父子块分离** | 子块（约 500 字）给精排，父块（约 2000 字）给模型 | `retrieval/chunker.py` |
| **文档图 + 图搜索** | 文档间建语义边和问答边，检索时用 PageRank 扩散 | `retrieval/doc_graph.py` |
| **问答即记忆** | 问答总结成文档，走普通文档的入库流水线 | `retrieval/qa_docs.py` |
| **在线留痕** | 每轮的决策、检索式、耗时、引用都落库 | `evolution/signals.py` |

## 🏗️ 架构一览

```
                        你的问题
                           │
                           ▼
              ┌────────────────────────────┐
              │  父 agent（编排）           │
              │  压缩上下文 → 决策 → 出答案  │
              └───┬──────────────────┬─────┘
                  │                  │
        搜本地文档 │                  │ 搜网页
                  ▼                  ▼
    ┌────────────────────┐  ┌────────────────────┐
    │ 文档子 agent        │  │ 联网子 agent        │
    │ 检索·精排·父块回溯   │  │ search / finish     │
    └─────────┬──────────┘  └─────────┬──────────┘
              │                       │
              └───────────┬───────────┘
                          ▼
             ┌──────────────────────────┐
             │  retrieval/（唯一实现）    │
             │  混合检索 · 精排 · 图搜索   │
             └────────────┬─────────────┘
                          ▼
        向量库（Qdrant） · 文档图（SQLite） · 轨迹库（SQLite）
```

### 三个 Agent 怎么分工

| Agent | 职责 | 关键设计 |
|---|---|---|
| **父 agent**<br>`agent/main/` | 编排：压缩上下文 → 决策 → 生成带引用的答案 | 结构化输出决策，路由不会跑偏；只留搜索次数、追问次数两条硬约束防死循环 |
| **文档子 agent**<br>`agent/doc/` | 从本地库捞材料 | 混合检索 + 精排 + 断层切分 + 父块回溯，必要时用文档图扩展召回 |
| **联网子 agent**<br>`agent/web/` | 从网上找外部材料 | 模型决策 → 程序执行工具 → 回到模型；工具只有 `search` 和 `finish`，有轮次和证据预算 |

### RAG 检索链路

```
文档 → 解析 → 父子块切分 → 稠密向量 + 稀疏向量（BM42）→ RRF 融合
     → 交叉编码器精排 → 分数断层切分 → 子块回溯父块 → 编号交给模型 → 答案引用编号
```

稠密负责"意思像"，稀疏负责"字面就是它"（专有名词、缩写），两者互补。

### 图搜索

节点是文档，边是关系：tag 语义边（两个文档因同一 tag 相似，每条边都是一次真实检索 + 精排）和
问答边（问答文档连到它当时检索到的原始文档）。检索时用个性化 PageRank 从命中节点往外扩散，
把跨文档的问题也接住。

## 🚀 5 分钟跑起来

### 环境要求

| 项 | 要求 |
|---|---|
| Python | 3.12 |
| GPU | NVIDIA（CUDA），6GB 显存起步 |
| API key | 任意 OpenAI 兼容的 LLM 服务、Tavily（不填则只用本地文档） |

### 第一步：装依赖

```bash
git clone <repo-url> && cd docmind

uv venv --python 3.12 .venv
# CUDA 版 torch（PyPI 上的 Windows 版是 CPU-only，要单独装）
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
uv pip install --python .venv -r requirements.lock.txt
```

### 第二步：下模型

两个模型放在项目根的 `models/` 下（目录名 = 模型名里的 `/` 换成 `__`）：

```bash
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-Embedding-0.6B', local_dir='models/Qwen__Qwen3-Embedding-0.6B')"
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('BAAI/bge-reranker-v2-m3', local_dir='models/BAAI__bge-reranker-v2-m3')"
```

稀疏通道的 BM42 模型（88MB）首次检索时自动下载，不用管。

### 第三步：配环境变量

```bash
cp .env.example .env
```

```bash
# 任何 OpenAI 兼容的服务：DeepSeek / Kimi / 通义 / 本地 vLLM / Ollama……
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=deepseek-chat

TAVILY_API_KEY=tvly-...        # 联网搜索，不填则只用本地文档
```

> 旧变量名 `DEEPSEEK_*` 仍然认 —— 没设 `LLM_*` 时自动回退。

### 第四步：启动

```bash
.venv/Scripts/python.exe gui.py     # 图形界面 → http://127.0.0.1:7860
.venv/Scripts/python.exe cli.py     # 命令行
```

界面上传文档（📎 入库，切块、嵌入、建边，一篇几秒，`samples/` 里有 5 篇示例文档），
提问后答案下方列出引用，点开就是原文。满意的问答存成文档（💾 保存对话记录），它就进了下一次
检索的语料。会话内命令：`/listdoc` `/deldoc` `/tag` `/rebuild` `/state` `/new`

> 国内网络：PyPI 加 `--index-url https://pypi.tuna.tsinghua.edu.cn/simple`，HuggingFace 设
> `HF_ENDPOINT=https://hf-mirror.com`，或改用 ModelScope 下载模型。
> cmd.exe 里路径要写反斜杠（`.venv\Scripts\python.exe`）。

## 📁 项目文件速查

```
docmind/
├── agent/
│   ├── main/          父 agent：编排、上下文压缩、路由
│   ├── doc/           文档子 agent：检索 + 引用
│   ├── web/           联网子 agent：search / finish，预算内多轮
│   └── message_guard.py  消息链守卫（tool_call 必须有应答）
├── retrieval/         检索层（唯一实现）
│   ├── parser.py      文档解析（PDF / MD / TXT）
│   ├── chunker.py     父子块切分 + 标题层级
│   ├── vector_db.py   稠密 + 稀疏（BM42）
│   ├── rerank.py      交叉编码器精排
│   ├── threshold.py   分数断层（Otsu）
│   ├── backend.py     检索编排 + 引用编号 + QA 展开
│   ├── doc_graph.py   文档图 + 个性化 PageRank
│   ├── ingest.py      入库（增量）
│   ├── registry.py    文档注册表
│   └── qa_docs.py     问答文档（记忆）
├── evolution/signals.py  在线留痕（自进化的燃料）
├── chat_core.py       对话核心（CLI / GUI 共用）
├── cli.py / gui.py    两个入口
├── config.py          全部阈值和路径
└── samples/           示例文档
```

## 🔧 技术栈

| 层级 | 技术 | 说明 |
|---|---|---|
| Agent 框架 | **LangGraph 1.2** | 三个 agent 各自成图，父 agent 调度子 agent；SQLite checkpointer 持久化对话 |
| LLM 接入 | LangChain + OpenAI 兼容协议 | 换服务只改环境变量 |
| 嵌入模型 | **Qwen3-Embedding-0.6B**（本地，fp16） | 稠密通道 |
| 稀疏检索 | **BM42**（fastembed） | 稀疏通道，中文按字面切 |
| 精排 | **bge-reranker-v2-m3**（本地，fp16） | 交叉编码器 |
| 向量库 | **Qdrant**（嵌入式本地模式） | 子块向量 + 稀疏向量 |
| 图 | SQLite + **Personalized PageRank** | 文档关系图 |
| 搜索 | **Tavily** | 联网检索 |
| 界面 | **Gradio 6.32** | 对话逻辑与 CLI 共用同一份 |
| 存储 | SQLite / 本地文件 | 对话历史、信号轨迹、文档注册表全部本地 |

## ❓ FAQ

**Q：我的文档会被上传吗？**
不会。原文、向量、对话历史、轨迹都在你自己磁盘的 `data/` 下，只有问题和检索到的片段会发给模型
API —— 这是问答本身必须的。

**Q：为什么不用现成的 RAG 框架？**
因为"可核对的引用"和"图搜索"要一起控制：引用编号必须由程序统一分配（跨轮连续），图搜索必须接在
精排之后。现成框架给不了这两个接口，而它们正是个人知识库区别于"文档搜索框"的地方。

**Q：没有 GPU 能跑吗？**
目前不行。精排器会自动降级到 CPU，但嵌入模型固定走 CUDA，必须有一张 N 卡。

## 🗺️ TODO

- **Skill 自进化** —— 把反复验证有效的检索式改写、追问模式固化成可复用的 skill，用评测门禁决定
  谁能上线（现在只有信号采集和离线评测）
- **MCP 化** —— 把本地检索、文档管理、联网搜索封装成 MCP server，让 Claude Code 等外部客户端直接
  调用你的个人知识库

## 📄 License

[Apache License 2.0](LICENSE)
