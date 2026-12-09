<p align="center">
  <h1 align="center">🗂️ DocMind</h1>
  <p align="center"><b>An AI assistant for your own documents — local retrieval, web search, a personal knowledge base</b></p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python">
    <img src="https://img.shields.io/badge/LangGraph-1.2.24-green.svg" alt="LangGraph">
    <img src="https://img.shields.io/badge/License-Apache%202.0-brightgreen.svg" alt="License">
  </p>
</p>

[English](README.en.md) | [中文](README.md)

---

## 🎯 What it is

**Turn your private documents into a knowledge base you can question, and get verifiable answers back.**

Raw files, vectors and conversation history all stay under the local `data/` directory — only your question and the retrieved excerpts are sent to the model, so your material never leaves your machine. The model answers from those documents and gradually becomes an assistant that knows you; the more you use it, the denser the organization between questions and documents, and the better the knowledge base gets.

<p align="center">
  <img src="screenshot.png" alt="DocMind UI" width="820">
</p>

## 🚀 Running it in 5 minutes

### Requirements

| Item | Requirement |
|---|---|
| Python | 3.12 |
| GPU | Optional: an NVIDIA (CUDA) GPU is used when present (6GB VRAM or more); otherwise the models fall back to CPU (slower) |
| API keys | Any OpenAI-compatible LLM service, plus Tavily (leave it out to use local documents only) |

The commands below are written for Windows; on Linux / macOS use `.venv/bin/python` instead of
`.venv/Scripts/python.exe`. Windows-only packages in the lock file carry platform markers and are
skipped elsewhere. Set `DOCMIND_DEVICE=cpu` to force CPU.

### Step 1: install dependencies

```bash
git clone https://github.com/SoHardToMakeAName/DocMind.git && cd DocMind

uv venv --python 3.12 .venv
# CUDA build of torch (the PyPI wheel for Windows is CPU-only)
# Without an NVIDIA GPU use the CPU index instead: https://download.pytorch.org/whl/cpu (macOS: PyPI is fine)
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
uv pip install --python .venv -r requirements.lock.txt
```

### Step 2: download the models

Both models live under `models/` in the project root (directory name = model id with `/` replaced by `__`):

```bash
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-Embedding-0.6B', local_dir='models/Qwen__Qwen3-Embedding-0.6B')"
.venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as d; d('BAAI/bge-reranker-v2-m3', local_dir='models/BAAI__bge-reranker-v2-m3')"
```

The sparse-channel BM42 model (88MB) downloads itself on the first retrieval — nothing to do.

### Step 3: set environment variables

```bash
cp .env.example .env
```

```bash
# Any OpenAI-compatible service: DeepSeek / Kimi / Qwen / local vLLM / Ollama…
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=deepseek-chat

TAVILY_API_KEY=tvly-...        # web search; leave it out to use local documents only
```

The legacy `DEEPSEEK_*` names still work — they are used whenever `LLM_*` is not set.

### Step 4: start it

```bash
.venv/Scripts/python.exe gui.py     # web UI → http://127.0.0.1:7860
.venv/Scripts/python.exe cli.py     # terminal
```

Upload a document in the UI (📎 入库 — it chunks, embeds and links it in a few seconds; `samples/`
ships five ready-made ones), ask a question, and the answer lists its citations — click one to see
the original passage. Save a good answer as a document (💾 保存对话记录) and it becomes part of the
corpus for the next retrieval.

### Optional: Qdrant server mode

Embedded Qdrant can only be opened by one process at a time (an exclusive directory lock), and
payload indexes do not take effect (filtered queries measured 2–3× slower). Setting `QDRANT_URL`
switches to server mode and fixes both.

There are exactly two places to configure: the client reads `QDRANT_URL` and `QDRANT_API_KEY` from
`docmind/.env` (they are not in `.env.example` yet — append them to `.env`); the server reads
`scripts/qdrant_server_config.yaml` (ports, localhost-only binding, storage path — already written,
nothing to change). The key lives only in `.env`: `start_qdrant.bat` reads it at startup and passes
it to the server through the `QDRANT__SERVICE__API_KEY` environment variable, so it never lands in
a config file. It is a shared passphrase you pick yourself; server and client must agree on it.

```bash
# 1. Put the official Windows qdrant.exe in data\qdrant_server\ (https://github.com/qdrant/qdrant/releases)
# 2. Start the server: data goes to data\qdrant_server\storage\, dashboard at http://127.0.0.1:6333/dashboard
#    (the script is Windows-only for now; elsewhere use embedded mode or start a Qdrant server yourself)
scripts\start_qdrant.bat
# 3. One-off migration (reads local, writes server only; local data stays, unset QDRANT_URL to roll back)
.venv/Scripts/python.exe scripts/migrate_qdrant_server.py
```

Without `QDRANT_URL` you are back on embedded mode. When several libraries share one server, the
collection name is derived from the data directory (`child_chunks_<8-char hash>`), so they never
recall each other's documents.

## 💬 Session commands

Type them in either the terminal or the web UI:

| Command | What it does | Usage |
|---|---|---|
| `/listdoc` | List ingested documents (doc_id, title, length, chunk counts, tags) | `/listdoc` |
| `/deldoc` | Delete a document, with a confirmation step | `/deldoc <doc_id or title>`, then send `/deldoc <doc_id> --force` to confirm |
| `/tag` | Tag a document and rebuild its semantic edges — tags are the only entry point for semantic edges, so an untagged document is an island in the graph | `/tag <doc_id or title> tag_1,tag_2` |
| `/rebuild` | Rebuild the whole document graph (rarely needed — uploading builds edges incrementally) | `/rebuild` |
| `/add_folder` | Build the library from a folder: copy the files in → ingest → generate a `tags.md` manifest (with a confirmation step) | `/add_folder <folder path>` |
| `/apply_tags` | Apply the tags written in `documents/tags.md` in one go and rebuild the semantic edges (documents left blank are skipped) | `/apply_tags` |
| `/save_qa` | Save a stretch of conversation as a QA document (↑ picks the starting message, Enter confirms) | `/save_qa` |
| `/state` | Print a state summary (session id, message count, search count, citation sources) | `/state` |
| `/new` | Start a new session and clear the context | `/new` |
| `/help` | List all commands | `/help` |

Bulk import takes two steps: `/add_folder <folder>` copies the documents into the library and
writes `data/documents/tags.md` (`- tags:` pre-filled with the current tags, blank = skip); edit
it, then `/apply_tags` applies the tags in bulk and rebuilds the semantic edges — the order
matters, because the tags are what edge building searches with. In the web UI these are three buttons:
`📁 从文件夹批量建库` (picks the folder in a dialog and shows the preview) → `✅ 确认导入` → `🏷 应用 tags.md`.

## 🔌 MCP server

Local retrieval, document management and web search are exposed as an MCP server, so external
clients such as Claude Code can query your personal knowledge base directly.

**Usage**

```bash
.venv/Scripts/python.exe -m mcp_server
```

Connecting Claude Code — drop a `.mcp.json` in the project folder:

```json
{
  "mcpServers": {
    "docmind": {
      "command": "<repo root>/.venv/Scripts/python.exe",
      "args": ["-m", "mcp_server"],
      "env": {
        "PYTHONPATH": "<repo root>",
        "DOCMIND_DATA_DIR": "<repo root>/data",
        "MCP_ENABLE_WRITE": "1"
      }
    }
  }
}
```

Use absolute paths: a relative path is resolved against the **Claude Code window's working
directory**, not against the directory `.mcp.json` lives in. Measured with `.mcp.json` in `docmind/`
and the window opened one level up, `DOCMIND_DATA_DIR="./data"` landed in the parent's `data/` and
produced an empty library. `claude mcp add` has no `--cwd` flag to override it, and a wrong path
fails silently — DocMind simply creates a new empty library there.

Several projects → separate libraries: one copy of the code is enough — put a `.mcp.json` in each
project folder and change only `DOCMIND_DATA_DIR`. Models and `.env` are shared; documents,
registry, graph, conversation history and vectors all follow the data directory. A relative path
passed to `add_document` / `add_folder` is resolved against the server process's working directory.

Several windows on one project: each window starts its own server process and they fight over
the embedded Qdrant lock — set `QDRANT_URL` and use server mode (see above). Note that every
process loads its own copy of the embedding + reranker models, so VRAM scales with the number of
windows.

**Architecture**

The server is a thin translation layer: every tool forwards to the entry point the GUI and CLI
already use, and no retrieval logic is rewritten.

| Tool | What it does |
|---|---|
| `ask` | Run the full agent pipeline to answer a question (it decides whether to search locally, search the web or ask you first); the answer carries citations |
| `search_documents` | Hybrid search returning parent-chunk passages |
| `list_documents` | The inventory: tags, degree, one-hop neighbours (`link` / `sem` / `qa`) |
| `get_document` | Full text of one document (paginated) |
| `search_web` | Tavily web search |
| `add_document` / `add_folder` | Ingest one document / a whole folder |
| `add_tags` / `apply_tags` | Tag one document / apply `tags.md` in bulk |
| `save_qa` | Save a stretch of conversation as a QA document |
| `rebuild_graph` / `delete_document` | Full graph rebuild / delete a document |

The first five are read-only and are the only ones registered by default; the seven write tools
need `MCP_ENABLE_WRITE=1`.

## 🏗️ Architecture

DocMind is a **multi-agent system**: one parent agent orchestrates and answers, two sub-agents
handle local document retrieval and web search respectively. The parent agent decides the next step
with structured output; the sub-agents use tool calls and decide on their own what to search for
and when to stop.

### Parent agent — orchestration

```
START → prepare_turn → compress → orchestrator ─┬─→ search_document ─────────────┐
                                                ├─→ search_web ──────────────────┤
                                                ├─→ clarify_ask → human_feedback ┤
                                                └─→ model → END ─────────────────│
                 ▲                                                               │
                 └───────────────────────────────────────────────────────────────┘
              after a search or a clarification, back to orchestrator
```

| Node | Done by | What it does |
|---|---|---|
| `prepare_turn` | program | Detect a new turn, reset the search and clarification counters |
| `compress` | LLM | Compress the history into a summary, keep the last few turns verbatim |
| `orchestrator` | LLM | Structured output decides the next step: search local / search web / ask / answer |
| `search_document` | program → sub-agent | Call the document sub-agent for material |
| `search_web` | program → sub-agent | Call the web sub-agent for material |
| `clarify_ask` | program | Write the clarifying question into the conversation history first |
| `human_feedback` | program | Wait for the user to answer a clarification |
| `model` | LLM | Write the answer; material carries ids (`S1`, `S2`…) and only ids may be cited |

Only two hard limits remain — the number of searches and the number of clarifications — to break
loops. Every other judgement is left to the model.

### Document sub-agent — pull material out of the local library

```
START → router ─┬─(query clear)→ rag_search → graph_search → answer → END
                └─(query unclear)─────────────────────────→ answer
```

`router` checks whether the query coming from the parent agent is specific enough. If it is, it
runs `rag_search` (hybrid recall → rerank → gap cut → parent-chunk backtrack) and then
`graph_search` (takes the RAG hits as anchors, spreads over the document graph with PPR, and
searches inside the newly reached documents); if it is not, it stops right away and tells the
parent agent what to ask the user.

`answer` finally writes a three-part report: 【Conclusion】/【Evidence】/【Gap】. The parent agent
reads both sub-agents' reports in the same format — a gap saying "needs a web search for X" turns
into `search_web`, a gap saying "needs confirmation from the user" turns into `clarify`.

### Web sub-agent — pull material from the web

```
START → plan ─┬─(search/finish)→ tools ─┬─(finished)→ END
              │                          └─(continue)→ plan
              └─(no tool call / budget spent)→ finalize → END
```

Same shape as the parent agent: the model decides, the program runs the tool, control goes back to
the model. There are only two tools — `search` (which can take several queries at once) and
`finish` (wrap up and report). Rounds and evidence count are budgeted; when the budget runs out,
`finalize` is forced.

### RAG pipeline

```
document → parse → parent/child chunking → dense vector + sparse vector (BM42) → RRF fusion
          → cross-encoder rerank → score-gap cut → backtrack to parent chunk
          → number the material → answer cites the numbers
```

### Graph search pipeline

**How the graph is built**: one node per document, three kinds of edges —

| Edge | Where it comes from |
|---|---|
| Explicit reference | a `[[link]]` in an md / txt file pointing at another document |
| Tag semantic | documents retrieved as similar by the same tag; every edge is the result of a real retrieval + rerank |
| QA | a QA document linked back to the source documents it retrieved when it was written |

Incremental edge building only handles a new document's own tags, so once new documents (counted by each
document's `is_new` flag) reach 10% of the library the graph is rebuilt in full, refreshing the stale
edges between older documents.

**The knowledge base grows with use**: an answer you keep is summarised into a self-contained
markdown and ingested like any other document — it gets a node, a vector and citations; on ingest
it links back to the sources it came from, so the graph gains an edge. Ask the same thing in
different words next time and the spread follows that edge back to the original document. The more
documents and questions you have, the denser the relations and the better the recall.

**How the search works**:

```
RAG hits → pick anchors → PPR spread → search inside the new documents → merge
```

1. **Pick anchors**: group the RAG hits by doc_id and use each document's best rerank score as its weight
2. **PPR spread**: random walk on the graph starting from the anchors (α = 0.85), jumping back to
   the anchors by weight each round, iterated until it converges — the result is a ranked list of
   related documents
3. **Deduplicate**: drop the documents RAG already hit — no re-reading what was read
4. **Search inside the new documents**: run the original query against those documents → rerank →
   backtrack to the parent chunk (PPR tells you which *document* is relevant, not which *passage*)
5. **Never stop on a QA document**: when a QA document is hit, follow the QA edge one step further
   to the original; original documents rank ahead of QA summaries

## 📁 Project layout

```
DocMind/
├── agent/
│   ├── main/          parent agent: orchestration, context compression, routing
│   ├── doc/           document sub-agent: retrieval + citations
│   ├── web/           web sub-agent: search / finish, multi-round within budget
│   └── message_guard.py  message-chain guard (every tool_call needs an answer)
├── retrieval/         the retrieval layer (single implementation)
│   ├── parser.py      document parsing (PDF / MD / TXT)
│   ├── chunker.py     parent/child chunking + heading hierarchy
│   ├── vector_db.py   dense + sparse (BM42)
│   ├── rerank.py      cross-encoder rerank
│   ├── threshold.py   score-gap cut (Otsu)
│   ├── backend.py     retrieval orchestration + citation ids + QA expansion
│   ├── doc_graph.py   document graph + personalized PageRank
│   ├── ingest.py      ingestion (incremental)
│   ├── registry.py    document registry (incl. the is_new flag)
│   ├── qa_docs.py     QA documents (memory)
│   ├── folder_import.py   bulk folder import (preview / copy / ingest / manifest)
│   └── tags_manifest.py   writing and applying the tags.md manifest
├── mcp_server/        MCP server (12 tools, a thin translation layer — no retrieval logic rewritten)
├── evolution/signals.py  online tracing (the fuel for self-evolution)
├── chat_core.py       conversation core (shared by CLI and GUI)
├── cli.py / gui.py    the two entry points
├── config.py          every threshold and path
├── scripts/           scripts useful at runtime (ingest / migrate data / start the Qdrant server)
├── test_scripts/      tests, acceptance and evaluation scripts (not tracked in git)
└── samples/           sample documents
```

## 🔧 Tech stack

| Layer | Technology | Notes |
|---|---|---|
| Agent framework | **LangGraph 1.2** | each agent is its own graph, the parent drives the sub-agents; SQLite checkpointer persists conversations |
| LLM access | LangChain + OpenAI-compatible protocol | switch providers by changing environment variables |
| Embedding | **Qwen3-Embedding-0.6B** (local, fp16) | dense channel |
| Sparse retrieval | **BM42** (fastembed) | sparse channel, literal matching for Chinese |
| Reranking | **bge-reranker-v2-m3** (local, fp16) | cross-encoder |
| Vector store | **Qdrant** (embedded local mode / server mode) | child-chunk vectors + sparse vectors; set `QDRANT_URL` to switch to server mode |
| MCP | **MCP Python SDK** (`mcp.server.mcpserver`) | 12 tools (5 read-only + 7 write), stdio / streamable-http |
| Graph | SQLite + **Personalized PageRank** | the document relation graph |
| Search | **Tavily** | web search |
| UI | **Gradio 6.32** | the web UI shares its conversation logic with the CLI |
| Storage | SQLite / local files | conversation history, signals, registry — all local |

## 🗺️ TODO

- **Skill self-evolution** — freeze the query rewrites and clarification patterns that keep working
  into reusable skills, and let an evaluation gate decide which ones ship (today there is only
  signal collection and offline evaluation)

## 🙏 Acknowledgements

This project was built with the assistance of AI coding.

It draws on two open-source projects — [agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies) and [deep-search-pro](https://github.com/waseens/deep-search-pro) — and we thank their authors.

## 📄 License

[Apache License 2.0](LICENSE)
