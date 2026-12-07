#!/usr/bin/env bash
# DocMind 环境复现脚本（Windows / Git Bash）
#
# 用法： bash scripts/setup_env.sh
#
# 三条国内网络硬约束已在脚本里固化：
#   1. PyPI 直连超时  -> 走清华镜像
#   2. PyPI 的 torch 是 CPU-only -> 走 download.pytorch.org/whl/cu128
#   3. huggingface.co 不通 -> 模型走 ModelScope（见 scripts/download_models.py）

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYPI="https://pypi.tuna.tsinghua.edu.cn/simple"
TORCH="https://download.pytorch.org/whl/cu128"

echo "==> 1/5 创建 venv (python 3.12)"
if [ ! -d .venv ]; then
  uv venv --python 3.12 .venv
fi

echo "==> 2/5 安装核心依赖（清华镜像）"
uv pip install --python .venv --index-url "$PYPI" \
  "langgraph==1.2.24" \
  "langgraph-checkpoint-sqlite==3.1.3" \
  "langchain-core>=1.4.7" \
  "langchain-openai" \
  "langchain-qdrant" \
  "qdrant-client" \
  "langchain-text-splitters" \
  "langchain-huggingface" \
  "sentence-transformers" \
  "fastembed" \
  "pymupdf" \
  "tavily-python" \
  "gradio==6.32.0" \
  "mcp==2.3.0"

echo "==> 3/5 安装 CUDA 版 torch（PyPI 的 torch 是 CPU-only）"
# download.pytorch.org 单连接被限速到 ~155KB/s（2.6GB 要 5 小时），
# 必须用并行分块下载器（实测 8.1MB/s，325 秒完成）
# 注意：wheel 文件名必须含版本号，否则 uv 报 "invalid: Must have a version"
TORCH_WHL="torch-2.11.0+cu128-cp312-cp312-win_amd64.whl"
mkdir -p vendor
if [ ! -f "vendor/$TORCH_WHL" ]; then
  python scripts/parallel_download.py \
    "$TORCH/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl" "vendor/$TORCH_WHL" \
    --conns 24 --chunk 16
fi
uv pip install --python .venv --index-url "$PYPI" "vendor/$TORCH_WHL"

echo "==> 4/5 下载本地模型（ModelScope，比 hf-mirror 快 30 倍）"
python scripts/download_models.py || echo "  (下载失败可稍后重跑，不阻塞后续步骤)"

echo "==> 5/5 冻结依赖"
uv pip freeze --python .venv > requirements.lock.txt
echo "  -> requirements.lock.txt"

echo
echo "==> 校验环境"
.venv/Scripts/python.exe test_scripts/verify_day1.py
.venv/Scripts/python.exe test_scripts/verify_graph.py
.venv/Scripts/python.exe test_scripts/verify_gradio.py

echo
echo "完成。复制 .env.example 为 .env 并填入 DEEPSEEK_API_KEY / TAVILY_API_KEY"
