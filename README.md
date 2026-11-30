# DocMind · 个人文档助手

> 基于 LangGraph 的个人文档助手：本地文档检索 + 联网搜索 + **可核对的引用** + 使用中自进化。
> 面向 Agent 算法工程师岗位的简历项目。

![DocMind 界面](docs/screenshot.png)

把私人笔记、论文、书评丢进去，它就能回答"我之前在《兹山鱼谱》那篇里怎么说的"，
并且**把出处指给你看** —— 答不了就直说答不了，不硬编。

---

## 四根支柱

| 支柱 | 具体做了什么 | 代码位置 |
|---|---|---|
| **检索** | 稠密 + 稀疏双路召回 → RRF 融合 → cross-encoder 重排 → 分数断层切分 → 父块回溯 → 文档图 PPR 扩展 | `retrieval/` |
| **引用** | 答案里的每条断言都能落到具体文档；该拒答的问题强制不引用 | `agent/doc/` `agent/main/` |
| **记忆** | 把一轮问答总结成一篇 QA 文档，走**普通文档的入库流水线** → 下一轮能被检索到、能被引用 | `retrieval/qa_docs.py` |
| **自进化** | 在线埋点（决策、检索式、耗时、引用）落盘 → 评测反推阈值和 prompt | `evolution/signals.py` |

## 架构

```
        CLI (cli.py)  /  GUI (gui.py)          ← 两个薄适配器，共用同一条对话逻辑
                        │
                  chat_core.py                ← 纯 generator，不依赖 UI
                        │
   ┌────────────────────▼─────────────────────────────────┐
   │  prepare_turn → compress → orchestrator → model      │
   │        上下文压缩          唯一的决策点        答案+引用  │
   └────────────────────┬─────────────────────────────────┘
                        │  orchestrator 用 structured output 决策
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
  search_document   search_web       clarify（追问）
        │               │                │
  ┌─────▼──────┐  ┌─────▼──────┐   human_feedback
  │ doc 子agent │  │ web 子agent │        │
  │ 检索/重排    │  │ search/finish│       │
  │ 父块回溯     │  │ 预算内多轮   │       │
  └────────────┘  └────────────┘        │
        └───────────────┴────────────────┘
                        │
              ┌─────────▼──────────┐
              │ retrieval/（唯一实现）│  稠密+稀疏+rerank+父块+图
              │ evolution/（埋点）    │  每一轮的决策都落盘
              └────────────────────┘
```

**为什么父 agent 用 structured output、子 agent 用 tool_call**：
父 agent 只需要在"搜本地 / 搜网页 / 追问 / 回答"里选一个，结构化输出更稳、路由不会出错；
子 agent 需要多轮自主检索（搜到什么再决定要不要继续搜），必须走 tool_call 协议。

**硬约束只留两条**：搜索次数上限、追问次数上限。剩下的判断全交给模型 ——
剩下的约束交给模型，程序就不再替模型思考。

## 快速开始

**前置**：Python 3.12、CUDA 显卡（推荐 8GB+ 显存）、DeepSeek API key、Tavily API key（联网搜索用）。

### 1. 建环境、装依赖

```bash
uv venv --python 3.12 .venv
#   不用 uv 也行：python -m venv .venv

# CUDA 版 torch（PyPI 上的 Windows 版是 CPU-only，要单独装）
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0

# 其余依赖（锁定的版本）
uv pip install --python .venv -r requirements.lock.txt
```

### 2. 下模型

两个模型，都放在项目根的 `models/` 下（目录名 = 模型名里的 `/` 换成 `__`）：

```bash
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-Embedding-0.6B', local_dir='models/Qwen__Qwen3-Embedding-0.6B')"
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('BAAI/bge-reranker-v2-m3', local_dir='models/BAAI__bge-reranker-v2-m3')"
```

稀疏通道的 BM42 模型（fastembed，88MB）首次检索时自动下载，不用管。
嵌入模型的路径可以用环境变量改：`EMBEDDING_MODEL_PATH`。

### 3. 配置

```bash
cp .env.example .env
```

填两个 key：`DEEPSEEK_API_KEY`（必需）、`TAVILY_API_KEY`（不填就没有联网搜索）。

### 4. 启动

```bash
.venv/Scripts/python.exe gui.py        # 图形界面 → http://127.0.0.1:7860
.venv/Scripts/python.exe cli.py        # 命令行
```

> ⚠️ cmd.exe 里路径要用反斜杠（`.venv\Scripts\python.exe`）——
> cmd 把 `/` 当成选项分隔符。Git Bash / PowerShell 两种斜杠都行。

文档不是"放进某个文件夹就自动入库"的 —— 在 GUI 里上传文件（📎 入库）才会切块、嵌入、建边，
一篇几秒。之后就能对话；把满意的问答存成文档（💾 保存对话记录），它就进了下一次检索的语料。

仓库里的 [`samples/`](samples/) 放了 5 篇示例文档（长短不一、带 front-matter 标签），
可以直接上传试手。

会话内命令（CLI 和 GUI 一样）：`/listdoc` `/deldoc` `/tag` `/rebuild` `/state` `/new`

### 国内网络

| 现象 | 解法 |
|---|---|
| PyPI 直连超时（且 uv 仍返回 exit 0，**不可信**） | `--index-url https://pypi.tuna.tsinghua.edu.cn/simple` |
| PyPI 的 torch 是 CPU-only | 从 `download.pytorch.org/whl/cu128` 单独装 |
| huggingface.co 不通 | 设 `HF_ENDPOINT=https://hf-mirror.com`，或改用 ModelScope 下载 |

## 评测

82 条用例 / 50 篇语料 / 5 个类别（可答、多跳、不可答、QA 记忆、边界）。
完整明细见 [`docs/EVAL_REPORT.md`](docs/EVAL_REPORT.md)。

| 指标 | 值 | 含义 |
|---|---|---|
| 用例通过率 | **0.854** | 该引的引用对了、且没乱引 |
| 检索召回率 | 0.901 | 期望的文档有没有被检索到 |
| 引用召回率 | 0.863 | 期望的文档有没有被【引用】（光检索到不算） |
| 引用精确率 | 0.567 | 引用的文档里有多少是该引的 |
| RAGAS 忠实度 | 0.289 | 答案的断言有没有材料支持 |
| RAGAS 切题度 | 0.746 | 答案有没有正面回答问题 |
| RAGAS 上下文精确率 | 0.464 | 检索到的材料里有多少是有用的 |
| 平均耗时 | 20.0s | 一轮完整问答（含联网搜索） |

评测用三个自研指标补 RAGAS 的盲区（RAGAS 不关心"引用指对了哪篇文档"）：
检索召回 / 引用召回 / 引用精确率。标准答案由"只看期望命中的那几篇文档"的 LLM 生成 ——
就是人工标注员会做的事，这样 context_precision / recall 才有参照系。

**短板也写在这里**：忠实度 0.289 说明答案里仍有一半左右的断言没有材料支撑；
引用精确率 0.567 说明它爱多引；不可答类里有一半会跑去联网搜到东西然后引用。

## 关键设计决策

1. **检索是唯一实现，检索结果一律带出处**。检索只在 `retrieval/backend.py` 里实现一次，
   GUI、CLI、子 agent、QA 文档全都走它 —— 不存在"某个入口搜得不一样"。

2. **父块 / 子块分离 + 分数断层切分**。重排用 cross-encoder（子块，512 token 内不截断），
   分数出现断层（Otsu 阈值）就切，之后回溯到父块给模型看完整上下文 ——
   既有 rerank 的精度，又不丢上下文。

3. **可验证的引用**：模型看到的是带编号的材料（S1、S2…），只能引用编号；
   编号由程序统一分配、跨轮连续，答案里出现的每个编号都能追回具体文档和段落。

4. **消息链守卫**（`agent/message_guard.py`）。OpenAI 兼容协议有一条硬规则：
   带 `tool_calls` 的 assistant 消息后面必须紧跟对应的 tool 消息，少一条就 400。
   LangChain 在工具参数解析失败时会把调用挪进 `invalid_tool_calls` ——
   只看 `msg.tool_calls` 会漏掉它，于是悬空的调用被发回 API，整轮请求崩掉。
   所以每次调 LLM 前都过一遍守卫，把漏应答的补上。

5. **长期记忆用 QA 文档，不用向量 memory**。把问答总结成自包含的 markdown，
   当成**一篇普通文档**入库（注册表 + 父块 + 向量）→ 于是它能被检索、被引用、被 `/deldoc` 删掉，
   和别的文档没有区别，也不会多出一套记忆机制。

6. **文档图 + Personalized PageRank**：tag 之间建语义边（每条边 = 一次检索 + 重排），
   QA 问答连到它当时检索到的原始文档。图上的边是"检索的结果"，不是"人工维护的分类"。

7. **自进化靠在线埋点**。轨迹是当时的行为记录，事后没法从状态反推：
   "这次为什么没搜就答了"、"这个检索式好不好" —— 不在线记就永远丢了。
   `evolution/signals.py` 落盘，评测脚本读它反推阈值。

8. **一份逻辑，两个薄适配器**。对话逻辑写在 `chat_core.py`（纯 generator），
   CLI 和 GUI 都只是"把它显示出来"，避免两边行为分叉。

## 目录

```
docmind/
├── agent/                 # 三个 agent
│   ├── main/              #   父 agent：编排、上下文压缩、路由
│   ├── doc/               #   本地文档子 agent：检索 + 引用
│   └── web/               #   联网子 agent：search / finish，预算内多轮
├── retrieval/             # 检索层（唯一实现）
│   ├── parser.py          #   文档解析（pdf / md / txt）
│   ├── chunker.py         #   父子块切分 + 标题层级
│   ├── vector_db.py       #   稠密 + 稀疏（BM42）
│   ├── rerank.py          #   cross-encoder 重排
│   ├── threshold.py       #   分数断层（Otsu）
│   ├── backend.py         #   检索编排 + 引用编号 + QA 展开
│   ├── doc_graph.py       #   文档图 + PPR
│   ├── ingest.py          #   入库（增量）
│   ├── registry.py        #   文档注册表
│   └── qa_docs.py         #   QA 文档（记忆）
├── evolution/signals.py   # 在线埋点（自进化的燃料）
├── agent/message_guard.py # 消息链守卫（tool_call 必须有应答）
├── chat_core.py           # 对话核心（CLI / GUI 共用）
├── cli.py / gui.py        # 两个入口
├── config.py              # 全部阈值和路径
├── docs/                  # 设计文档 + 评测报告
└── requirements.lock.txt  # 锁定的依赖
```

运行期产生的目录（本地数据，不入库）：`data/`（向量库、对话历史、轨迹、评测记录）、
`models/`（模型权重）。

## 已知局限

- **答案不够忠实**：忠实度 0.289 —— 模型仍会做无材料支撑的推断。RAGAS 那 17 条 NaN
  用例也说明裁判本身不够稳。
- **爱多引**：引用精确率 0.567，模型倾向于"能引的都引"。
- **不可答的问题会去找答案**：一半的不可答用例里，它联网搜到了东西就引用了 ——
  对个人助手这其实是能力，但评测标准判为失败。
- **文档不可变**：改了内容 = 删掉重新上传，没有版本管理和增量更新。
- **上下文压缩是摘要式的**：长对话里早先的细节会丢。
- **单用户本地应用**：没有多用户、没有权限、没有并发写入保护。

## 设计文档

| 文档 | 内容 |
|---|---|
| [`docs/DAY2_SPEC.md`](docs/DAY2_SPEC.md) | 文档入库与检索层：解析、切分、混合检索、重排、断层 |
| [`docs/DAY3_SPEC.md`](docs/DAY3_SPEC.md) | 子 agent 拆分、文档关系图 + PPR、上下文压缩、删除文档 |
| [`docs/DAY4_QA.md`](docs/DAY4_QA.md) | QA 文档（记忆机制）、图形界面 |
| [`docs/EVAL_REPORT.md`](docs/EVAL_REPORT.md) | 82 条用例的完整评测结果与失败分析 |

## License

MIT
