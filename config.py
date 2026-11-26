"""全局配置。

所有阈值/路径集中在这里，其他模块不硬编码常量。
（理由：Day 6 要用评测集反推阈值、Day 7 要调进化门禁）
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# .env 不会自动生效，必须显式加载；必须在读 os.environ 之前
load_dotenv()

# ── 模型 ──────────────────────────────────────────────────
MAIN_MODEL_NAME = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
MAIN_MODEL_PROVIDER = "openai"
"""DeepSeek 走的是 OpenAI 兼容协议，所以 provider 是 "openai" + 自定义 base_url。
（写成 "deepseek" 需要装 langchain-deepseek 包，本项目没装）"""

MAIN_MODEL_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
MAIN_MODEL_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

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

# ── 文档库（入库源头）───────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent / "data"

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

PARENT_STORE_DIR = Path(os.getenv("PARENT_STORE_DIR", str(DATA_DIR / "parent_store")))
"""父块存储（RAG 路径）。"""

# ── 信号采集（Day 7 自进化的燃料）────────────────────────
SIGNAL_DB_PATH = os.getenv(
    "SIGNAL_DB_PATH",
    str(Path(__file__).resolve().parent / "data" / "signals.sqlite"),
)
"""轨迹库路径。数据在这里落盘 —— Day 6 评测和 Day 7 自进化都读它。

⚠️ 必须【在线埋点】：轨迹是当时的行为记录，事后没法从状态反推。
"""
