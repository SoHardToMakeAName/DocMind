"""rerank —— 交叉编码器精排。

【为什么需要】
双塔（embedding）把 query 和 doc **分别**编码 → doc 向量能预计算 → 扫全库毫秒级，
但两者**从未互相看见**，交互只发生在最后的点积上。
交叉编码器把 [query + doc] 拼在一起进模型 → 逐层 attention 交互 → 精度高得多，
但**不能预计算** → 每个候选都得跑一次。

矛盾：要精度就得用交叉编码器，用交叉编码器就只能对少量候选用 →
**两阶段**：便宜的粗排召回 top-20，贵的精排挑出最好的几个。

以 `How does CLIP do contrastive learning?` 为例
    双塔分数：0.730 / 0.720 / 0.717 / 0.685 / 0.684 / 0.684   ← 挤成一团，没区分度
    rerank ：0.856 / 0.709 / 0.600 │ 0.022 / 0.008 / 0.007   ← 断层清晰
真正含 "Contrastive" 的那段被从第 4 位提到第 1 位。

【加载配方】
    CrossEncoder(path, max_length=512, device="cuda", model_kwargs={"dtype":"float16"})
    fp32 + max_length=1024 → 7.6GB → OOM
    fp16 + max_length=512  → 1.1GB ✅（和嵌入模型 1.2GB 共存没问题）

⚠️ max_length=512 的原因：子块 500 字 ≈ 400 token < 512 → 不截断。
   父块 2000 字 ≈ 1500 token → 会截断 → **所以 rerank 的输入必须是子块**。
"""
from __future__ import annotations

import threading
from pathlib import Path

import config

RERANKER_MODEL_PATH = Path(
    __file__).resolve().parents[1] / "models" / "BAAI__bge-reranker-v2-m3"
"""本地 reranker 目录（不联网）。"""

MIN_KEEP = 1
"""保底保留几个（几乎用不到，断层判断本身就够）。"""

MAX_KEEP = 8
"""断层切分后最多保留几个（防止一次喂太多给 LLM）。"""

GAP_RATIO = 3.0
"""相邻分数比值超过这个数，才算【断崖】。

为什么要阈值：不是所有相邻下降都是"从相关掉到不相关"。
    [0.999, 0.996, 0.038, …]  → 比值 26.2 → 真断崖 → 切在 index 1
    [0.90,  0.85,  0.80,  …]  → 比值 1.06 → 只是平缓下降 → 不切，取 max_k
没阈值的话，1.06 这种正常波动也会被当成断崖，白白砍掉一堆相关结果。
"""


class Reranker:
    """交叉编码器 rerank 模型（懒加载单例）。"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
        max_length: int = 512,
    ):
        from sentence_transformers import CrossEncoder

        if device is None:
            import torch

            # ⚠️ 没显卡不能直接崩 —— 降到 CPU 照样能用（慢一些）。
            device = config.DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.max_length = max_length
        self._model = CrossEncoder(
            str(model_path or RERANKER_MODEL_PATH),
            max_length=max_length,
            device=device,
            model_kwargs={"dtype": "float16"} if device == "cuda" else {},
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        """给每个候选打一个相关性分（越大越相关）。"""
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        scores = self._model.predict(pairs, batch_size=8, show_progress_bar=False)
        return [float(s) for s in scores]

    def rank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        """返回 [(原下标, 分数)]，按分数降序。"""
        scores = self.score(query, texts)
        return sorted(enumerate(scores), key=lambda item: -item[1])


# ═══════════════════════════════════════════════════════════
# 断层切分
# ═══════════════════════════════════════════════════════════
def cut_by_gap(
    scores: list[float],
    min_k: int = MIN_KEEP,
    max_k: int = MAX_KEEP,
    gap_ratio: float = GAP_RATIO,
) -> list[int]:
    """按分数【断层】决定保留几个，返回下标列表（输入需已按分数降序）。

    规则：找相邻两项中 **s[i] / s[i+1] 最大的位置**，
    如果这个比值 ≥ gap_ratio（真断崖），就在那里切开；否则不切，取 max_k。

    为什么用"比值"而不是"绝对差"：
      · 绝对差在高分区会误判（0.90 → 0.85 差 0.05 但都很相关）
      · 比值是"相对的断崖"，更符合"从相关掉到不相关"的直觉

    为什么要有 gap_ratio 阈值：
      平缓下降（比值 1.06）不是断崖，不该切。阈值以下的直接取 max_k。

    以「怎么做 RAG 的向量检索」为例
      [0.999, 0.996, 0.038, 0.031, 0.018, 0.007] → 比值 1.00/26.2/1.23/1.72/2.57
          → 断崖在 index 1 → 保留前 2 个 ✅
      [0.856, 0.709, 0.600, 0.022, 0.008, 0.007] → 比值 1.21/1.18/27.3/2.75/1.14
          → 断崖在 index 2 → 保留前 3 个 ✅
      [0.90, 0.10, 0.09, …] → 比值 9.0 → 断崖 → 保留前 2 个
      [0.50]×10 → 比值 1.0 → 无断崖 → 取 max_k
    """
    n = len(scores)
    if n == 0:
        return []
    if n <= min_k:
        return list(range(n))

    best_i: int | None = None
    best_ratio = 1.0
    for i in range(n - 1):
        hi, lo = scores[i], scores[i + 1]
        if lo <= 0:
            ratio = float("inf") if hi > 0 else 1.0
        else:
            ratio = hi / lo
        if ratio > best_ratio:
            best_ratio = ratio
            best_i = i

    if best_i is not None and best_ratio >= gap_ratio:
        cut = best_i + 1
    else:
        cut = max_k
    cut = max(min_k, min(cut, max_k, n))
    return list(range(cut))


# ═══════════════════════════════════════════════════════════
# 进程内单例
# ═══════════════════════════════════════════════════════════
_reranker: Reranker | None = None
_lock = threading.Lock()


def get_reranker() -> Reranker:
    """懒加载单例（模型加载要几秒，别重复加载）。"""
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                _reranker = Reranker()
    return _reranker
