"""模型工厂 —— 所有 agent 共用。

为什么单独成文件：
  父 agent（agent/main/）和子 agent（agent/web/）都要用同一个模型，
  但模型构造细节（provider、base_url、超时）不该在两个包里各写一遍。

接的是任何 OpenAI 兼容的服务（DeepSeek、Kimi、通义、本地 vLLM、Ollama……），
换服务只改环境变量 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL。

⚠️ 用 deepseek-chat，不要用 deepseek-reasoner
   （reasoner 的 tool call 支持在不同版本/代理层有差异，
     有的直接报 "Reasoning model does not support tools"）
"""
from __future__ import annotations

from langchain_openai import ChatOpenAI

import config


def build_model() -> ChatOpenAI:
    """构造模型客户端（OpenAI 兼容协议）。"""
    return ChatOpenAI(
        model=config.MAIN_MODEL_NAME,
        api_key=config.MAIN_MODEL_API_KEY,
        base_url=config.MAIN_MODEL_BASE_URL,
        timeout=60,
    )
