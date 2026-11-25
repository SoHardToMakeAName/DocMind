"""全局配置。

所有阈值/路径集中在这里，其他模块不硬编码常量。
（理由：Day 6 要用评测集反推阈值、Day 7 要调进化门禁）
"""
import os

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

# ── 预算控制 ──────────────────────────────────────────────
MAX_SEARCHES = 3
"""单轮对话内最多发起几次检索。超过后强制走 model 作答，
防止 orchestrator 在"再搜一次"里打转。"""
