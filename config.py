"""全局配置。

所有阈值/路径集中在这里，其他模块不硬编码常量。
（理由：阈值要靠评测集反推，进化门禁要靠它调）
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# .env 不会自动生效，必须显式加载；必须在读 os.environ 之前
load_dotenv()

# ── 模型 ──────────────────────────────────────────────────
MAIN_MODEL_NAME = os.getenv("LLM_MODEL") or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
MAIN_MODEL_PROVIDER = "openai"
"""所有 OpenAI 兼容的服务都用 "openai" provider + 自定义 base_url。
（写成具体厂商名需要装对应的 langchain 包，本项目不装）"""

MAIN_MODEL_BASE_URL = os.getenv("LLM_BASE_URL") or os.getenv(
    "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"
)
MAIN_MODEL_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY", "")

# ── 联网搜索 ──────────────────────────────────────────────
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

WEB_SEARCH_DEPTH = os.getenv("WEB_SEARCH_DEPTH", "basic")
"""Tavily 的检索深度。basic = 1 额度/次，advanced = 2 额度/次（更准更慢）。
调试/评测阶段用 basic，定稿评测时换 advanced 对比。"""

# ── 预算控制（父 agent）─────────────────────────────────
MAX_SEARCHES = 3
"""单轮对话内最多发起几次检索。超过后强制走 model 作答，
防止 orchestrator 在"再搜一次"里打转。"""

MAX_CLARIFY = 1
"""单轮对话内最多追问用户几次。超过后强制走 model 作答，
防止"问一句、答一句、再问一句"的无限循环。

⚠️ 这是【防打转】的兜底，不是替模型做判断——
   "该不该追问"由 orchestrator 决定，"追问几次为止"由这里兜底。
"""

# ── 预算控制（联网子 agent agent/web/）──────────────────
WEB_MAX_ROUNDS = 2
"""子 agent 最多检索几轮。超了强制走 finalize 收尾。"""

WEB_MAX_QUERIES = 3
"""每轮最多几个检索式（写进 plan 的 prompt，也用来截断模型多给的）。"""

WEB_MAX_RESULTS = 5
"""每次 Tavily 调用的 max_results。"""

WEB_MAX_HITS = 10
"""一轮检索下来保留的命中总数上限（超了按分数截断）。"""

WEB_CONTENT_CHARS = 2000
"""每条命中的正文截断长度（防止单条塞爆 context）。"""

WEB_MAX_EVIDENCE = 5
"""报告【依据】段最多列几条来源。"""

WEB_TIMEOUT = 30
"""单次 Tavily 调用的超时（秒）。"""

# ── 预算控制（本地检索子 agent agent/doc/）──────────────
DOC_MAX_EVIDENCE = 5
"""报告【依据】段最多列几条来源。"""

DOC_MAX_READ_ROUNDS = 2
"""answer 节点最多几轮 read_parent 工具循环（防死循环）。

⚠️ 这是本项目仅剩的两类硬约束之一（另一类是防假引用）。
   LLM 可以在这一轮里拉多个父块，但轮数封顶。
"""

GRAPH_MAX_DOCS = 10
"""PPR 扩散最多返回几篇文档。"""

GRAPH_MAX_HITS = 5
"""图搜索在新文档内部最多召回几个父块。"""

SEM_RECALL_K = 50
"""tag 语义建边时，每个 tag 召回多少 chunk（rerank 之前）。"""

SEM_MIN_TAG_SCORE = 0.05
"""tag 最高分低于这个值 → 跳过这个 tag，不建边。

⚠️ 这是一道【地板】，不是排序规则：
   它只负责挡"这个 tag 在整个语料里压根不存在"（整片长尾）。
   真正决定"谁算邻居"的是 DOC_SCORE_RATIO（相对阈值）——
   不同 tag 的绝对分差 7 倍，绝对阈值不可用。

⚠️ 权威定义在 retrieval/semantic_edges.py（MIN_TAG_SCORE / DOC_SCORE_RATIO），
   这里只是留个镜像方便查。
"""

SEM_DOC_SCORE_THRESHOLD = 0.4
"""doc 分低于【本 tag 最高 chunk 分】的这个比例 → 不建边。

⚠️ 这是【相对阈值】，不是绝对值 —— 见 retrieval/semantic_edges.py
   的 DOC_SCORE_RATIO（那里有完整的依据）。
"""

RECORD_SOURCE_TEXT = os.getenv("RECORD_SOURCE_TEXT", "0") not in ("0", "false", "False")
"""要不要把【材料原文】（父块全文）一起存进 sources。

⚠️ 默认关：材料原文已经在 messages 里给模型看过了，再存一份会让
   对话历史（checkpointer）体积翻倍。
   只有评测/分析需要"模型当时看到的那段原文"时才打开。

   为什么需要它：引用要能被核对，就得知道这条引用指向的到底是哪段话。
   现在 sources 里只有 snippet（命中的子块，200 字），
   而模型读的是 hit["text"]（父块全文，约 2000 字）——
   两套材料必须分开存，否则没法分别回答
   "答案有没有脱离材料"和"用户点开引用能不能核对"。
"""


PPR_ALPHA = 0.85
"""PPR 的重启概率。0.85 = PageRank 常用值，保守 —— anchor 质量高，值得信任。"""

# ── 上下文压缩 ──────────────────────────────────────────
CONTEXT_MAX_TOKENS = 12000
"""消息 token 估算超过这个数就压缩。

⚠️ DeepSeek 的上下文窗口是 64K，但我们的消息里塞的是【父块全文】
   （一篇文档能贡献几千 token），实际涨得比纯对话快得多，
   所以阈值远低于窗口 —— 宁可早压，不要撞墙。
"""

CONTEXT_KEEP_RECENT = 4
"""压缩时保留最近几条消息的原文。

⚠️ 不能全压成摘要 —— 最近几轮的措辞、指代、用户刚说的"改成 XX"
   这些细节会丢。保留原文能保住"当前话题"的精度。
"""

# ── 文档库（入库源头）───────────────────────────────────
CODE_DATA_DIR = Path(__file__).resolve().parent / "data"
"""代码自带的默认数据目录（向后兼容用，别的地方拿它判断"是不是默认库"）。"""

DATA_DIR = Path(os.getenv("DOCMIND_DATA_DIR") or CODE_DATA_DIR).expanduser().resolve()
"""数据根目录。

⚠️ 默认 = 代码旁边的 data/（行为和以前完全一样）。
   MCP server 会在启动时把它指到【当前项目文件夹下的 docmind/data】——
   见 mcp_server/__main__.py。这样不同项目各有自己的知识库，
   而 GUI / CLI 直接从 docmind 目录跑时不受影响。

⚠️ 一旦换了 DATA_DIR，Qdrant collection 名要跟着变（见 QDRANT_COLLECTION），
   否则两个库共用一个 Qdrant server 时会写进同一个 collection。
"""

DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", str(DATA_DIR / "documents")))
"""★ 主人放测试文档的目录。

支持 .md / .txt / .pdf（扫描件 PDF 不行，没有 OCR）。
文件保持原样，不改名不动内容 —— 引用要能回溯到用户的原始文件。

也可以指向主人自己的 Obsidian vault（改环境变量即可）：
    DOCUMENTS_DIR=D:/MyVault
"""

DOCUMENTS_MD_DIR = Path(os.getenv("DOCUMENTS_MD_DIR", str(DATA_DIR / "documents_md")))
"""解析后的 markdown 中间产物（PDF→md）。可以随时重新生成，不用手动维护。"""

REGISTRY_DB_PATH = Path(
    os.getenv("REGISTRY_DB_PATH", str(DATA_DIR / "registry.sqlite"))
)
"""文档注册表（图搜索路径的节点表）。"""

GRAPH_DB_PATH = Path(os.getenv("GRAPH_DB_PATH", str(DATA_DIR / "graph.sqlite")))
"""文档关系图的边表（节点在 registry.sqlite，边在这里）。"""

CHECKPOINT_DB_PATH = Path(
    os.getenv("CHECKPOINT_DB_PATH", str(DATA_DIR / "checkpoints.sqlite"))
)
"""对话历史数据库（LangGraph checkpointer）。

⚠️ 按 thread_id 存每一轮的消息 —— 多轮对话能接上、追问能恢复，靠的就是它。

⚠️ 它【不属于某个知识库】：对话是跨库的，所以默认留在 data/ 下，
   不跟 DOCUMENTS_DIR / LIBRARY_DIR 走。要单独指走就用这个环境变量
   （测试隔离、换库时用）。
"""

PARENT_STORE_DIR = Path(os.getenv("PARENT_STORE_DIR", str(DATA_DIR / "parent_store")))
"""父块存储（RAG 路径）。"""

# ── 切分参数（父子块）───────────────────────────────────
CHILD_CHUNK_SIZE = 500
CHILD_CHUNK_OVERLAP = 100
"""子块：参照参考实现的参数。"""

MIN_PARENT_SIZE = 1000
MAX_PARENT_SIZE = 2500
"""小档（文档 < 3000 字符）的父块大小。

⚠️ 硬约束：MIN_PARENT_SIZE ≥ 2 × CHILD_CHUNK_SIZE —— 父块必须明显大于子块，
   否则 small-to-big 只剩"被找到"没有"读得懂"。
⚠️ 小档 MAX=2500 是按实测语料定的：17 篇笔记最长 2430 字符，
   MAX=2000 会把一篇完整短文切成两半。
"""

PARENT_SIZE_BANDS = (
    # (文档总字符数上限, MIN_PARENT_SIZE, MAX_PARENT_SIZE)
    (3000, 1000, 2500),  # 小：短读书笔记
    (20000, 1200, 3000),  # 中：md 技术文档
    (float("inf"), 2000, 4000),  # 大：论文（参考实现原值）
)
"""自适应块大小分档。按【文档总字符数】选档。

为什么按文档自适应：产品要同时伺候 500 字便签和 5 万字论文。
安全前提：文档不可变（上传即定稿）→ 档位永不跳变 → parent_id 不会漂移。
"""

PARENT_FULL_CHARS = 800
"""父块多长就【直接给全文】，不用问 LLM 要不要。

⚠️ 这是 small-to-big 的【混合策略】：
    · 短父块（≤800字）→ 直接给全文。实测 p50=2491、min=47，
      短父块占不小比例（主人的短笔记常常一篇就一个父块），
      这些"要不要展开"根本不是个问题，展开也没省什么 token。
    · 长父块（>800字）→ 先只给命中的子块片段，
      LLM 觉得不够时再调 read_parent 工具拉全文。

为什么不全固定展开：8 个父块 × 2500 字 ≈ 1.4 万 token，
一次检索就撞上 CONTEXT_MAX_TOKENS（12000）→ 触发上下文压缩。
为什么不全交给 LLM：短父块的判断是白费的 LLM 往返。
"""

MAX_PARENT_HARD = 7500
"""父块硬上限。装表格时可以突破 MAX_PARENT_SIZE，但超过这个就截断并标
`[表格已截断]`。= MAX_PARENT_SIZE(2500) × 3
"""

PDF_USE_TOC = os.getenv("PDF_USE_TOC", "1") not in ("0", "false", "False")
"""是否用 PDF 内嵌目录（TOC）给页面标注章节路径。

⚠️ TOC 只做【标注】，不改变切分边界（页仍然是切分单位）。
没有目录的 PDF（实测 10 篇里 5 篇有）自动退回 "p.N"。
"""

HEADERS_TO_SPLIT_ON = (("#", "H1"), ("##", "H2"), ("###", "H3"))
"""md 的章节切分层级。和参考实现一致：只切 H1/H2/H3，H4 及更深留在正文里。"""

QDRANT_PATH = Path(os.getenv("QDRANT_PATH", str(DATA_DIR / "qdrant")))
"""嵌入式 Qdrant 的本地目录。

⚠️ 只有【嵌入式模式】（QDRANT_URL 为空）才用它。
   配了 QDRANT_URL 之后数据在 server 的 storage 目录里，这个目录不再被读写
   —— 但【留着别删】它是回滚的退路（unset QDRANT_URL 就能退回嵌入式）。
"""

QDRANT_URL = os.getenv("QDRANT_URL", "")
"""Qdrant server 地址（如 http://127.0.0.1:6333）。

⚠️ 空 = 嵌入式本地模式（默认，行为和以前完全一样）。
   非空 = 连 server：多进程可共享，payload index 真正生效（pre-filter）。

   为什么加这个开关而不是直接换掉嵌入式：
     · 嵌入式模式【同一时刻只能被一个进程打开】（独占目录锁）
       → 多个 MCP 客户端 / GUI+CLI 同时开只有一个能检索
     · 嵌入式模式下 payload index【不生效】，带 filter 的查询是后置过滤
       → 实测多跳检索慢 2~3 倍（local 28.4ms vs server 14.3ms @ filter 1 篇）
"""

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
"""Qdrant server 的 api_key。

⚠️ 只在 server 模式有意义，【必须放 .env】（已在 .gitignore 里），不许硬编码。
   Qdrant 开源版不签发 key —— 这是你自己设的共享口令：
   server 端写在 config.yaml 的 service.api_key，客户端连的时候带上。
"""

QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "60"))
"""server 模式的单次请求超时（秒）。嵌入式模式忽略。"""

def _default_collection() -> str:
    """子块向量集合名。

    ⚠️ 默认库（DATA_DIR == 代码旁边的 data/）用 child_chunks —— 名字不变，
       现有的向量继续有效。
    ⚠️ 别的库（DATA_DIR 被指到别处）用【路径哈希】派生名字 ——
       否则两个库共用一个 Qdrant server 时会写进同一个 collection，
       检索会互相召回对方的文档，而且【不报错】。
    """
    if os.getenv("QDRANT_COLLECTION"):
        return os.environ["QDRANT_COLLECTION"]
    if DATA_DIR == CODE_DATA_DIR.resolve():
        return "child_chunks"
    import hashlib

    h = hashlib.sha1(str(DATA_DIR).encode("utf-8")).hexdigest()[:8]
    return f"child_chunks_{h}"


QDRANT_COLLECTION = _default_collection()
"""子块向量集合名。"""

EMBEDDING_MODEL_PATH = Path(
    os.getenv(
        "EMBEDDING_MODEL_PATH",
        str(Path(__file__).resolve().parent / "models" / "Qwen__Qwen3-Embedding-0.6B"),
    )
)
"""本地嵌入模型目录（不联网）。"""

# ── 本地模型的运行设备 ──────────────────────────────────
DEVICE = os.getenv("DOCMIND_DEVICE", "").strip().lower()
"""嵌入 / 精排模型跑在哪个设备上。

留空（默认）= 自动：有 CUDA 用 CUDA，没有就降到 CPU —— CPU 能跑，只是慢一些。
DOCMIND_DEVICE=cpu 可以强制用 CPU（有显卡时也生效，比如把显存让给别的进程）。
其他取值按 torch 的设备名原样传给模型（cuda:0 之类）。
"""


# ── 信号采集（自进化的燃料）────────────────────────
SIGNAL_DB_PATH = os.getenv(
    "SIGNAL_DB_PATH",
    str(DATA_DIR / "signals.sqlite"),
)
"""轨迹库路径。数据在这里落盘 —— 评测和自进化都读它。

⚠️ 跟 DATA_DIR 走（2026-12-08 改）：原先写死在代码目录，
   多知识库时所有库的轨迹混进同一个文件。
   默认库（DATA_DIR = 代码旁边的 data/）路径不变，现有的轨迹库不用搬。

⚠️ 必须【在线埋点】：轨迹是当时的行为记录，事后没法从状态反推。
"""

# ── QA 文档（把一段聊天记录存成可检索的文档）────────────
QA_DIR = Path(os.getenv("QA_DIR", str(DATA_DIR / "documents" / "qa")))
"""QA 文档的落盘目录。

⚠️ 放在 DOCUMENTS_DIR 下面 → 它就是一篇【普通文档】：
   走同一条入库流水线（注册表 + 父块 + 向量），
   所以能被 RAG 检索、被引用、能被 /deldoc 删掉。
   另开一个目录的话，QA 文档就成了"影子文档"——检索不到。
"""

QA_MAX_MESSAGES = 40
"""一次最多总结多少条消息。

⚠️ 太长会撑爆 LLM 的上下文，而且一次总结几十轮对话，
   质量会掉（模型会开始"概括概括"）。
   超过这个数就截断（保留最新的）。
"""

QA_MAX_CHARS = 6000
"""一次总结最多喂给 LLM 多少字的对话内容。"""

QA_SAVE_HINT = os.getenv("QA_SAVE_HINT", "1") not in ("0", "false", "False")
"""【已废弃，只为兼容旧的环境变量】

现在由【模型自己判断】该不该把这轮存成文档（见 agent/main/prompts.py 的 MODEL_PROMPT）：
程序只知道"这轮有没有引用"，判断不了"用户是不是要换话题了" ——
模型能读懂对话，判断"这轮是不是告一段落"。
"""

# ── 图的重建策略 ────────────────────────────────────────
GRAPH_REBUILD_GROWTH = float(os.getenv("GRAPH_REBUILD_GROWTH", "0.10"))
"""文档数增长多少【比例】就触发一次全量重建（默认 10%）。

【为什么不是"每次入库都重建"】
    全量重建的成本 = O(tag 数) 次「检索 + rerank」，
    而 tag 数随文档数线性增长：
        32 篇 / 14 个 tag  → 重建 17~21 秒
        10 万篇 / 几千个 tag → 重建【几十分钟】
    所以新上传文档时只做增量（只跑新文档自己的 tag，1~3 秒），
    隔一段时间再全量重建一次，把"陈旧的边"刷新掉。

【为什么是 10%】
    10 万篇时，10% = 1 万篇 —— 中间隔了 1 万次增量才重建一次，
    摊薄下来每次增量只多花 0.01 秒（可忽略）。
    而 32 篇时，10% = 3 篇 —— 重建仍然频繁，但那时候重建本身也才 20 秒。
"""
