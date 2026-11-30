# DocMind

![DocMind 界面](screenshot.png)

> 基于个人文档的 AI 助理：本地文档和联网搜索一起用，每条回答都能追回原文。

把笔记、论文、书评丢进去，问它"我之前在《兹山鱼谱》那篇里怎么说的"，它会去找、去答，
并且把出处摆出来。找不到就说找不到，不硬编。

文档、向量、对话历史、轨迹都在你自己磁盘上，不外传。

## 核心特性

### 📚 本地文档和联网搜索一起用

本地库先找；本地找不到，联网子 agent 自己搜几轮再收工。两条路拿到的材料统一编号
（`S1`、`S2`……），模型只能引用编号，所以答案里每个引用都点得回原文。

### 🔗 引用不会凭空编

编号由程序统一分配、跨轮连续。模型看到的是一段段带编号的材料，答完下面会列出引用清单，
点开就是那一段原文。

### 🎯 检索不是一层向量相似度

稠密（Qwen3-Embedding-0.6B，语义）和稀疏（BM42，字面）双路召回，RRF 融合，再用
bge-reranker-v2-m3 交叉编码器精排。分数出现断层就切开，只留断层之上的那批。子块
（约 500 字）拿去精排，命中之后回溯父块（约 2000 字）给模型看全貌。

### 🕸️ 文档之间有关系

同一个 tag 的文档之间建语义边，问答文档连到它当时检索到的原始文档。检索不只看直接命中，
还会用个性化 PageRank 在图上扩散一圈，把跨文档的问题也接住。

### 💬 问答会变成记忆

一轮问答被总结成一篇自包含的 markdown，走普通文档的入库流水线——能被检索、被引用、
能被 `/deldoc` 删掉，和别的文档没区别。

## 快速开始

需要 Python 3.12、一张 CUDA 显卡（6GB 显存起步）、任意 OpenAI 兼容的 LLM 服务
（DeepSeek、Kimi、通义、本地 vLLM 都行）、Tavily key（不填就只用本地文档）。

```bash
# 1. 环境
uv venv --python 3.12 .venv
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
uv pip install --python .venv -r requirements.lock.txt

# 2. 模型（放在 models/ 下，目录名 = 模型名里的 / 换成 __）
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-Embedding-0.6B', local_dir='models/Qwen__Qwen3-Embedding-0.6B')"
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('BAAI/bge-reranker-v2-m3', local_dir='models/BAAI__bge-reranker-v2-m3')"

# 3. 配置
cp .env.example .env        # 填 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL / TAVILY_API_KEY

# 4. 启动
.venv/Scripts/python.exe gui.py     # 图形界面 → http://127.0.0.1:7860
.venv/Scripts/python.exe cli.py     # 命令行
```

国内网络：PyPI 加 `--index-url https://pypi.tuna.tsinghua.edu.cn/simple`，HuggingFace 设
`HF_ENDPOINT=https://hf-mirror.com`，或者干脆用 ModelScope 下模型。cmd.exe 里路径要写反斜杠
（`.venv\Scripts\python.exe`），Git Bash 和 PowerShell 两种都行。

## 怎么用

### 图形界面

`python gui.py` 打开后：

- 上传文档（📎 入库），切块、嵌入、建边，一篇几秒。`samples/` 里有 5 篇示例文档可以直接传
- 直接提问，答案下面有引用清单，点开看原文
- 满意的问答存成文档（💾 保存对话记录），它就进了下一次检索的语料

### 命令行

`python cli.py` 是一样的一套对话逻辑，加了几个命令：

| 命令 | 作用 |
|---|---|
| `/listdoc` | 列出已入库的文档 |
| `/deldoc <doc_id>` | 删掉一篇文档 |
| `/tag <doc_id> <标签>` | 给文档打标签，tag 是语义建边的入口 |
| `/rebuild` | 全量重建文档关系图 |
| `/state` | 打印当前状态 |
| `/new` | 换一个新会话 |

## 项目架构

```
                      你的问题
                         │
                         ▼
            ┌────────────────────────────┐
            │  父 agent（编排）           │
            │  压缩上下文 → 决策 → 出答案  │
            └──┬──────────────────┬──────┘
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

**父 agent**（`agent/main/`）每轮先把历史压成摘要、留最近几轮原文，再由 orchestrator 用
结构化输出决定下一步：搜本地、搜网页、追问用户，还是直接回答。拿到材料之后由 model 节点
写答案。只留两条硬约束——搜索次数上限、追问次数上限，防的是死循环；其余判断都交给模型。

**文档子 agent**（`agent/doc/`）负责从本地库里捞材料，必要时用文档图扩展召回。它只管捞什么，
不管怎么答。

**联网子 agent**（`agent/web/`）和父 agent 同构：模型决策 → 程序执行工具 → 回到模型。工具只有
`search`（一次可以给多条检索式）和 `finish`；有轮次和证据条数预算，用完强制收尾。

**检索链路**（`retrieval/`）：

```
解析 → 父子块切分 → 稠密向量 + 稀疏向量（BM42）→ RRF 融合
     → 交叉编码器精排 → 分数断层切分 → 子块回溯父块 → 编号交给模型
```

**图搜索**（`retrieval/doc_graph.py`）把文档关系建成图：节点是文档，边是 tag 语义边和问答边。
每条语义边都是一次真实检索加精排的结果，不是人工维护的分类。检索时用个性化 PageRank
从命中节点往外扩散，补上直接召回拿不到的跨文档关联。

**留痕**在 `evolution/signals.py`：每一轮的决策、检索式、耗时、引用都写进 signals 表。
轨迹是当时的行为记录，事后从状态反推不出来，所以只能在线记。

**消息链守卫**在 `agent/message_guard.py`：OpenAI 兼容协议要求带 `tool_calls` 的消息后面必须有
对应的应答，缺一条整轮请求就被拒收。LangChain 在工具参数解析失败时会把调用挪进
`invalid_tool_calls`，只看 `tool_calls` 会漏掉它，所以发给模型前统一兜一遍底。

## TODO

- **skill 自进化**：把反复验证有效的检索式改写、追问模式固化成可复用的 skill，用评测门禁决定
  谁能上线。现在只有信号采集和离线评测。
- **MCP 化**：把本地检索、文档管理、联网搜索封装成 MCP server，让 Claude Code 这些外部客户端
  直接调用你的个人知识库。

## License

[Apache License 2.0](LICENSE)
