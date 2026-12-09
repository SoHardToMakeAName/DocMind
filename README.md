<p align="center">
  <h1 align="center">🗂️ DocMind</h1>
  <p align="center"><b>基于个人文档的 AI 助理 —— 本地检索 + 联网搜索 + 专属知识库</b></p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python">
    <img src="https://img.shields.io/badge/LangGraph-1.2.24-green.svg" alt="LangGraph">
    <img src="https://img.shields.io/badge/许可证-Apache%202.0-brightgreen.svg" alt="License">
  </p>
</p>

[English](README.en.md) | [中文](README.md)

---

## 🎯 这是什么

**把你的私人文档，变成一个能问、能答、能核对的专属知识库。**

原文、向量、对话历史都在本地 `data/` 下，只有你的问题和检索到的片段会发给模型 —— 你的资料始终留在自己手里。模型据此回答你的问题，慢慢变成一个懂你的知识助手；你用得越多，问答和文档之间的组织就越密，知识库也跟着进化。

<p align="center">
  <img src="screenshot.png" alt="DocMind 界面" width="820">
</p>

## 🚀 5 分钟跑起来

### 环境要求

| 项 | 要求 |
|---|---|
| Python | 3.12 |
| GPU | 可选：有 NVIDIA（CUDA）就用（6GB 显存起步），没有自动降到 CPU（慢一些） |
| API key | 任意 OpenAI 兼容的 LLM 服务、Tavily（不填则只用本地文档） |

下面的命令按 Windows 写，Linux / macOS 把 `.venv/Scripts/python.exe` 换成 `.venv/bin/python`；锁文件里 Windows 专属的包带平台标记，会自动跳过。`DOCMIND_DEVICE=cpu` 可以强制用 CPU。

### 第一步：装依赖

```bash
git clone https://github.com/SoHardToMakeAName/DocMind.git && cd DocMind

uv venv --python 3.12 .venv
# CUDA 版 torch（PyPI 上的 Windows 版是 CPU-only，要单独装）
# 没有 NVIDIA 显卡：换成 CPU 源 https://download.pytorch.org/whl/cpu（macOS 用 PyPI 的即可）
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

### 第四步：启动

```bash
.venv/Scripts/python.exe gui.py     # 图形界面 → http://127.0.0.1:7860
.venv/Scripts/python.exe cli.py     # 命令行
```

界面上传文档（📎 入库，切块、嵌入、建边，一篇几秒，`samples/` 里有 5 篇示例文档），
提问后答案下方列出引用，点开就是原文。满意的问答存成文档（💾 保存对话记录），它就进了下一次
检索的语料。

### 可选：Qdrant server 模式

嵌入式 Qdrant 同一时刻只能被一个进程打开（独占目录锁），而且 payload 索引不生效（带 filter 的查询实测慢 2–3 倍）。配上 `QDRANT_URL` 就切到 server 模式，两个问题一起解决。

配置只有两处：客户端读 `docmind/.env` 里的 `QDRANT_URL` 和 `QDRANT_API_KEY`（`.env.example` 里还没有这两行，直接加到 `.env` 末尾）；server 端读 `scripts/qdrant_server_config.yaml`（端口、只绑本机、storage 路径，都已写好，不用改）。key 只写在 `.env`，`start_qdrant.bat` 启动时读出来、用环境变量 `QDRANT__SERVICE__API_KEY` 传给 server，不进任何配置文件。key 是自己设的共享口令，server 端和客户端要一致。

```bash
# 1. 官方 Windows 版 qdrant.exe 放到 data\qdrant_server\（https://github.com/qdrant/qdrant/releases）
# 2. 启动 server：数据落在 data\qdrant_server\storage\，面板 http://127.0.0.1:6333/dashboard
#    （脚本目前只有 Windows 版；其他系统用嵌入式模式，或自己起一个 Qdrant server）
scripts\start_qdrant.bat
# 3. 一次性迁移（只读本地、只写 server；本地数据留着，unset QDRANT_URL 就能回滚）
.venv/Scripts/python.exe scripts/migrate_qdrant_server.py
```

不配 `QDRANT_URL` 就还是嵌入式模式。多个知识库共用一个 server 时，collection 名按数据目录哈希派生（`child_chunks_<8 位哈希>`），不会互相召回。

## 💬 会话命令

命令行和图形界面里都能直接打：

| 命令 | 作用 | 用法 |
|---|---|---|
| `/listdoc` | 列出已入库的文档（doc_id、标题、字数、块数、tag） | `/listdoc` |
| `/deldoc` | 删除一篇文档，会二次确认 | `/deldoc <doc_id 或标题>`，确认时再发一次 `/deldoc <doc_id> --force` |
| `/tag` | 给文档打 tag，并按新 tag 重建语义边 —— tag 是语义建边的唯一入口，不打 tag 的文档在图上就是孤岛 | `/tag <doc_id 或标题> tag_1,tag_2` |
| `/rebuild` | 全量重建文档关系图（平时不用，上传文档时是增量建边） | `/rebuild` |
| `/add_folder` | 从文件夹批量建库：复制进知识库 → 入库 → 生成 `tags.md` 清单（会二次确认） | `/add_folder <文件夹路径>` |
| `/apply_tags` | 按 `documents/tags.md` 批量打 tag 并重建语义边（tag 留空的跳过） | `/apply_tags` |
| `/save_qa` | 选一段对话存成 QA 文档（↑ 选起点、回车确认） | `/save_qa` |
| `/state` | 打印当前状态摘要（会话 id、消息条数、检索次数、引用来源） | `/state` |
| `/new` | 换一个新会话，清空上下文 | `/new` |
| `/help` | 列出所有命令 | `/help` |

批量建库分两步：`/add_folder <文件夹>` 把文档复制进库并生成 `data/documents/tags.md`（`- tags:` 预填当前 tag，留空 = 跳过），编辑完再 `/apply_tags` 批量打 tag 并建边 —— 顺序不能反，tag 是建边时的检索依据。图形界面是三个按钮：`📁 从文件夹批量建库`（弹窗选文件夹并出预览）→ `✅ 确认导入` → `🏷 应用 tags.md`。

## 🔌 MCP Server

把本地检索、文档管理、联网搜索封装成 MCP server，让 Claude Code 等外部客户端直接调用你的个人知识库。

**用法**

```bash
.venv/Scripts/python.exe -m mcp_server
```

接进 Claude Code —— 在项目文件夹里放一份 `.mcp.json`：

```json
{
  "mcpServers": {
    "docmind": {
      "command": "<仓库根>/.venv/Scripts/python.exe",
      "args": ["-m", "mcp_server"],
      "env": {
        "PYTHONPATH": "<仓库根>",
        "DOCMIND_DATA_DIR": "<仓库根>/data",
        "MCP_ENABLE_WRITE": "1"
      }
    }
  }
}
```

路径建议写绝对路径：相对路径按 **Claude Code 窗口的工作目录**解析，不是按 `.mcp.json` 所在的目录（实测：`.mcp.json` 在 `docmind/`、窗口开在它的上一级时，`DOCMIND_DATA_DIR="./data"` 落到了上一级的 `data/`，得到一个空库）。`claude mcp add` 没有 `--cwd` 选项可改，指错了也不会报错 —— DocMind 直接在那里新建一个空库。

多项目 → 各自的知识库：一份代码副本就够，每个项目文件夹放一份 `.mcp.json`，只改 `DOCMIND_DATA_DIR`。模型和 `.env` 共用；文档、注册表、图、对话历史、向量都跟着数据目录走。`add_document` / `add_folder` 传相对路径时按 server 进程的工作目录解析。

同一项目开多个窗口：每个窗口各自起一个 server 进程，会抢嵌入式 Qdrant 的锁 —— 配 `QDRANT_URL` 走 server 模式即可（见上文）。注意每个进程都各自加载一份嵌入 + reranker 模型，显存是按窗口数翻倍的。

**架构**

server 是薄翻译层：每个工具都转发到 GUI / CLI 已经在用的入口，不重写检索逻辑。

| 工具 | 干什么 |
|---|---|
| `ask` | 跑完整 agent 流水线回答问题（自己决定搜本地 / 搜网页 / 先追问），答案带引用 |
| `search_documents` | 混合检索，返回父块片段 |
| `list_documents` | 文档清单：tag、度、一跳邻居（`link` / `sem` / `qa`） |
| `get_document` | 一篇文档的全文（分页） |
| `search_web` | Tavily 联网搜索 |
| `add_document` / `add_folder` | 入库一篇 / 一个文件夹 |
| `add_tags` / `apply_tags` | 打 tag（单篇 / 按 `tags.md` 批量） |
| `save_qa` | 把一段对话存成 QA 文档 |
| `rebuild_graph` / `delete_document` | 全量重建图 / 删除文档 |

前 5 个只读，默认只注册它们；后 7 个写工具要 `MCP_ENABLE_WRITE=1` 才注册。

## 🏗️ 架构一览

DocMind 是一个**多 agent 协作系统**：一个父 agent 负责编排和回答，两个子 agent 分别负责本地文档检索和联网搜索。父 agent 用结构化输出决定下一步做什么，子 agent 用 tool_call 自己决定搜什么、什么时候收工。

### 父 agent —— 编排

```
START → prepare_turn → compress → orchestrator ─┬─→ search_document ─────────────┐
                                                ├─→ search_web ──────────────────┤
                                                ├─→ clarify_ask → human_feedback ┤
                                                └─→ model → END ─────────────────│
                 ▲                                                               │
                 └───────────────────────────────────────────────────────────────┘
                    检索完 / 追问完，回到 orchestrator 继续判断
```

| 节点 | 谁做 | 干什么 |
|---|---|---|
| `prepare_turn` | 程序 | 判断是不是新一轮，重置检索和追问计数 |
| `compress` | LLM | 历史压成摘要，保留最近几轮原文 |
| `orchestrator` | LLM | 结构化输出决定下一步：搜本地 / 搜网页 / 追问 / 回答 |
| `search_document` | 程序 → 子 agent | 调文档子 agent 拿材料 |
| `search_web` | 程序 → 子 agent | 调联网子 agent 拿材料 |
| `clarify_ask` | 程序 | 把要问用户的那句话先写进对话历史 |
| `human_feedback` | 程序 | 等用户回答追问 |
| `model` | LLM | 写答案，材料带编号（`S1`、`S2`…），只能引用编号 |

### 文档子 agent —— 从本地库捞材料

```
START → router ─┬─(query 明确)→ rag_search → graph_search → answer → END
                └─(query 不明确)───────────────────────────→ answer
```

`router` 判断父 agent 给的 query 够不够明确。明确就走 `rag_search`（混合召回 → 精排 →断层切分 → 父块回溯），再走 `graph_search`（拿 RAG 命中的文档当 anchor，在文档图上用 PPR扩散，进新文档内部再检索一遍）；不明确就直接收工，在报告里告诉父 agent"该问用户什么"。

最后 `answer` 写三段式报告：【结论】/【依据】/【缺口】。父 agent 读同一套格式的两份报告，【缺口】写"需要联网搜 X"就转 `search_web`，写"需要向用户确认 X"就转 `clarify`。

### 联网子 agent —— 从网上找材料

```
START → plan ─┬─(search/finish)→ tools ─┬─(已收工)→ END
              │                          └─(继续)──→ plan
              └─(没调工具 / 预算耗尽)→ finalize → END
```

和父 agent 同构：模型决策 → 程序执行工具 → 回到模型。工具只有 `search`（一次可以给多条检索式）和 `finish`（收工出报告）。有轮次和证据条数预算，预算用完强制 `finalize`。

### RAG 检索链路

```
文档 → 解析 → 父子块切分 → 稠密向量 + 稀疏向量（BM42）→ RRF 融合
     → 交叉编码器精排 → 分数断层切分 → 子块回溯父块 → 编号交给模型 → 答案引用编号
```

### 图搜索链路

**图怎么建**：一篇文档一个节点，三种边 ——

| 边 | 怎么来的 |
|---|---|
| 显式引用 | md / txt 里的 `[[链接]]` 指到另一篇 |
| tag 语义 | 按 tag 检索出来的相似文档，每条边都是一次真实检索 + 精排的结果 |
| 问答 | 问答文档连回它当初检索到的那几篇原文 |

增量建边只处理新文档自己的 tag，所以新增文档（按每篇的 `is_new` 标记计）累计到全库 10% 时会自动全量重建一次，刷新老文档之间陈旧的边。

**用一次，长一点**：满意的问答会被总结成一篇自包含的 markdown，按普通文档入库 —— 于是它有节点、有向量、也能被引用；入库时它连回当初的原文，图的边就多了一条。下次你换个说法问同一件事，扩散能沿着这条边走到当初那篇原文。文档越多、问得越多，图上的关系越密，召回就越准。

**怎么搜**：

```
RAG 命中 → 取 anchor → PPR 扩散 → 新文档内部再检索 → 合并
```

1. **取 anchor**：RAG 命中的 chunk 按 doc_id 汇总，同一篇文档取最高 rerank 分当权重
2. **PPR 扩散**：以 anchor 为起点在图上随机游走（α = 0.85），每一轮按权重跳回 anchor，
   幂迭代到收敛，得到按分数排序的相关文档
3. **去重**：剔除 RAG 已经命中的文档 —— 读过的不重复读
4. **进新文档内部再检索**：用原 query 在这些文档里再检索一次 → rerank → 父块回溯
   （PPR 只知道"哪篇文档相关"，不知道"哪一段相关"）
5. **问答文档不停在它身上**：命中问答文档时顺着问答边再走一步到原文，原始文档排在前面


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
│   ├── registry.py    文档注册表（含 is_new 标记）
│   ├── qa_docs.py     问答文档（记忆）
│   ├── folder_import.py   文件夹批量导入（预览 / 复制 / 入库 / 生成清单）
│   └── tags_manifest.py   tags.md 清单的生成与批量应用
├── mcp_server/        MCP server（12 个工具，薄翻译层，不重写检索逻辑）
├── evolution/signals.py  在线留痕（自进化的燃料）
├── chat_core.py       对话核心（CLI / GUI 共用）
├── cli.py / gui.py    两个入口
├── config.py          全部阈值和路径
├── scripts/           运行时用得上的脚本（入库 / 迁数据 / 启动 Qdrant server）
├── test_scripts/      测试、验收、评测脚本（不入版本库）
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
| 向量库 | **Qdrant**（嵌入式本地模式 / server 模式） | 子块向量 + 稀疏向量；配 `QDRANT_URL` 切 server 模式 |
| MCP | **MCP Python SDK**（`mcp.server.mcpserver`） | 12 个工具（5 只读 + 7 写），stdio / streamable-http |
| 图 | SQLite + **Personalized PageRank** | 文档关系图 |
| 搜索 | **Tavily** | 联网检索 |
| 界面 | **Gradio 6.32** | 对话逻辑与 CLI 共用同一份 |
| 存储 | SQLite / 本地文件 | 对话历史、信号轨迹、文档注册表全部本地 |

## 🗺️ TODO

- **Skill 自进化** —— 把反复验证有效的检索式改写、追问模式固化成可复用的 skill，用评测门禁决定
  谁能上线（现在只有信号采集和离线评测）

## 🙏 致谢

本项目由 AI coding 辅助实现。

本项目借鉴了 [agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies) 和 [deep-search-pro](https://github.com/waseens/deep-search-pro) 两个开源项目，我们对它们表示感谢。

## 📄 License

[Apache License 2.0](LICENSE)
