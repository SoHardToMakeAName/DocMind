# DocMind · 个人文档助手

> 基于 LangGraph 的个人文档助手：长期记忆 + 本地/联网检索 + 使用中自进化。
> 面向 Agent 算法工程师岗位的简历项目。

**完整开发计划见 [`DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md)。**

![界面](docs/screenshot.png)

---

## 快速开始

```bash
# Windows / Git Bash
bash scripts/setup_env.sh
```

脚本会依次完成：建 venv → 装依赖（走清华镜像）→ 装 CUDA torch（并行分块下载）→ 从 ModelScope 下模型 → 冻结依赖 → 跑环境自检。

> ⚠️ **cmd.exe 里要用反斜杠**：`cmd` 把 `/` 当成选项分隔符（像 `dir /w`），
> 所以 `.venv/Scripts/python.exe` 会报「'.venv' 不是内部或外部命令」。
> 正确写法：`.venv\Scripts\python.exe`（或先 `.venv\Scripts\activate`）。
> Git Bash / PowerShell 两种斜杠都行。

### 手动步骤

```bash
uv venv --python 3.12 .venv

# 核心依赖（PyPI 直连在国内会超时，必须走镜像）
uv pip install --python .venv --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  "langgraph==1.2.24" "langgraph-checkpoint-sqlite==3.1.3" "langchain-core>=1.4.7" \
  "langchain-openai" "langchain-qdrant" "qdrant-client" "langchain-text-splitters" \
  "langchain-huggingface" "sentence-transformers" "fastembed" "pymupdf" \
  "tavily-python" "gradio==6.32.0" "mcp==2.3.0"

# CUDA torch：download.pytorch.org 单连接只有 155KB/s，必须并行分块
# 注意 wheel 文件名必须含版本号，否则 uv 报 "invalid: Must have a version"
python scripts/parallel_download.py \
  "https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl" \
  "vendor/torch-2.11.0+cu128-cp312-cp312-win_amd64.whl" --conns 24 --chunk 16
uv pip install --python .venv --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  "vendor/torch-2.11.0+cu128-cp312-cp312-win_amd64.whl"

# 模型（ModelScope 比 hf-mirror 快 30 倍）
python scripts/download_models.py

cp .env.example .env   # 填 DEEPSEEK_API_KEY / TAVILY_API_KEY
```

## 两个入口

```bash
# 1. 命令行对话（多轮、有记忆）
.venv/Scripts/python.exe cli.py [会话名]
#    会话内：/state /new /listdoc /deldoc /rebuild

# 2. 图形界面
.venv\Scripts\python.exe gui.py               # 默认 http://127.0.0.1:7860
.venv\Scripts\python.exe gui.py --port 8080   # 换端口（--host 0.0.0.0 可让局域网访问）
#    一个对话框 + 三个按钮：📎 上传文件 · 💾 保存对话记录 · 发送
#    勾选对话记录（可多选）→ 保存成一篇可检索的文档（机制③）
#    其他功能在对话框里用命令：/listdoc /deldoc /rebuild /state /new
```

📖 设计与取舍见 [`docs/DAY3_SPEC.md`](docs/DAY3_SPEC.md)（子 agent / 文档图 / 上下文压缩）
和 [`docs/DAY4_QA.md`](docs/DAY4_QA.md)（QA 文档 / 图形界面）。

## 环境自检脚本

| 脚本 | 验证什么 |
|---|---|
| `scripts/verify_day1.py` | `SqliteStore` 向量检索（sqlite-vec 通路）—— **最高风险项** |
| `scripts/verify_graph.py` | LangGraph `StateGraph` + `SqliteSaver` 跨调用持久化、thread 隔离 |
| `scripts/verify_models.py` | 本地嵌入（1024 维）+ BM25 稀疏 + rerank 排序 + Qdrant hybrid |
| `scripts/verify_gradio.py` | Gradio 6.32 启动、messages 格式、metadata 折叠块 |

```bash
.venv/Scripts/python.exe scripts/verify_day1.py
.venv/Scripts/python.exe scripts/verify_graph.py
.venv/Scripts/python.exe scripts/verify_models.py
.venv/Scripts/python.exe scripts/verify_gradio.py
```

## 国内网络的三条硬约束

| 现象 | 解法 |
|---|---|
| PyPI 直连超时（且 uv 仍返回 exit 0，**不可信**） | `--index-url https://pypi.tuna.tsinghua.edu.cn/simple` |
| PyPI 的 torch 是 CPU-only | 从 `download.pytorch.org/whl/cu128` 取 wheel，**用并行分块下载** |
| huggingface.co 不通；hf-mirror 仅 0.28 MB/s | 模型走 ModelScope（8.4 MB/s） |

## 目录

```
docmind/
├── DEVELOPMENT_PLAN.md     # 完整开发计划
├── scripts/                # 环境搭建 + 自检脚本
├── models/                 # 本地模型（ModelScope 下载，不入库）
├── vendor/                 # 大 wheel（不入库）
├── data/                   # 向量库 / checkpoint / 记忆库（不入库）
└── src/docmind/            # 主代码
```
