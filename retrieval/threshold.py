"""阈值切分 —— 从一堆分数里切出"相关的"和"不相关的"。

【为什么需要】
    rerank 给出 0~1 的相关性分。要按"关联度高"建边，
    就得先回答："哪些 chunk 算相关？"
    这就是【一维阈值切分】问题 —— 有成熟的算法，不用自己造。

【有哪些成熟方法】（都实现了，可以对比着看）
    · 大津法 Otsu       —— 最大化类间方差（图像二值化的经典方法）
    · 双高斯混合 GMM    —— EM 拟合两个正态，取交点当阈值
    · 肘部法 Elbow      —— 找离连线最远的点（Kneedle 的思路）
    · 首个断层 FirstGap  —— 第一个超过比值阈值的位置（最朴素但最稳）
    · 相对阈值 Relative —— 分数 ≥ ratio × 最高分（信息检索里的常用做法）
    · 绝对阈值 Fixed     —— 固定分数线（当基线用）

【关键教训：为什么"最大比值"不行】
    尾部分数接近 0 时，相邻比值会暴涨（0.001/0.0002 = 5），
    "取最大比值"会选中【数组末尾】那个噪声比值 —— 切点在错误的位置。
    正确做法要么用"第一个超过阈值的比值"，要么用 Otsu 这类
    【全局最优】的方法。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Cut:
    """一次切分的结果。"""

    index: int
    """保留前几个（输入是降序排列的分数）"""

    threshold: float
    """对应的分数阈值 —— 分数 ≥ 它就算「相关」"""

    method: str
    """用的哪个方法"""

    info: dict = field(default_factory=dict)
    """方法的诊断信息（比值、类间方差等），便于调试"""


def _as_desc(scores: list[float]) -> list[float]:
    """确保降序。"""
    return sorted(scores, reverse=True)


# ═══════════════════════════════════════════════════════════
# 大津法 Otsu
# ═══════════════════════════════════════════════════════════
def otsu(scores: list[float]) -> Cut:
    """大津法 —— 最大化类间方差 σ²_b = w0·w1·(μ1-μ0)²。

    直觉：找一个阈值，把分数分成"低"和"高"两堆，
    让这两堆的【均值差得最远】（同时考虑堆的大小）。

    图像二值化的经典方法（Otsu 1979），
    用在这里是"无监督阈值分割"的标准做法。

    ✅ 对"一根尖峰 + 一片低原野"的分布很灵
       （政治哲学：0.864 一个尖峰，剩下全是 0.1 左右的原野）
    ⚠️ 对"整条曲线都很高"的分布会在中间乱切
       （多模态：0.94 一路到 0.68，没有天然的界）
    """
    s = _as_desc(scores)
    n = len(s)
    if n < 2:
        return Cut(n, s[0] if s else 0.0, "otsu", {"note": "too few scores"})

    v = list(reversed(s))  # 升序
    total = sum(v)
    best_sigma, best_t = -1.0, 1
    prefix = 0.0

    for t in range(1, n):
        prefix += v[t - 1]
        mu0 = prefix / t
        mu1 = (total - prefix) / (n - t)
        w0 = t / n
        w1 = (n - t) / n
        sigma = w0 * w1 * (mu1 - mu0) ** 2
        if sigma > best_sigma:
            best_sigma = sigma
            best_t = t

    threshold = (v[best_t - 1] + v[best_t]) / 2
    index = sum(1 for x in s if x >= threshold)
    return Cut(
        index,
        threshold,
        "otsu",
        {"sigma_b": best_sigma, "mu_low": sum(v[:best_t]) / best_t,
         "mu_high": sum(v[best_t:]) / (n - best_t)},
    )


# ═══════════════════════════════════════════════════════════
# 双高斯混合 GMM
# ═══════════════════════════════════════════════════════════
def gmm(scores: list[float], iters: int = 100) -> Cut:
    """双高斯混合 —— EM 拟合两个正态分布，取交点当阈值。

    比 Otsu 更有概率意义：能处理【两个峰的宽度不一样】的情况
    （比如"相关簇很窄、不相关簇很宽"）。

    阈值 = 两个正态的交点（解二次方程）。
    """
    import math

    s = _as_desc(scores)
    n = len(s)
    if n < 4:
        return otsu(s)

    mu = [s[0], s[-1]]
    var = [max((x - sum(s) / n) ** 2 for x in s), 1e-9] * 2
    floor = 1e-6

    for _ in range(iters):
        # E 步
        resp = []
        for x in s:
            p0 = math.exp(-((x - mu[0]) ** 2) / (2 * var[0])) / math.sqrt(var[0])
            p1 = math.exp(-((x - mu[1]) ** 2) / (2 * var[1])) / math.sqrt(var[1])
            tot = p0 + p1
            resp.append((p1 / tot if tot > 0 else 0.5, 1 - (p1 / tot if tot > 0 else 0.5)))
        # M 步
        for k in (0, 1):
            w = sum(r[k] for r in resp)
            if w <= 0:
                continue
            m = sum(s[i] * resp[i][k] for i in range(n)) / w
            v_ = sum(resp[i][k] * (s[i] - m) ** 2 for i in range(n)) / w
            mu[k] = m
            var[k] = max(v_, floor)

    # 求交点：(x-mu0)²/var0 = (x-mu1)²/var1
    a = 1 / var[0] - 1 / var[1]
    b = -2 * mu[0] / var[0] + 2 * mu[1] / var[1]
    c = mu[0] ** 2 / var[0] - mu[1] ** 2 / var[1]

    threshold = None
    if abs(a) > 1e-12:
        disc = b * b - 4 * a * c
        if disc >= 0:
            roots = [(-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)]
            roots = [r for r in roots if min(mu) <= r <= max(mu)]
            if roots:
                threshold = roots[0]

    if threshold is None:
        threshold = (mu[0] + mu[1]) / 2

    index = sum(1 for x in s if x >= threshold)
    return Cut(index, threshold, "gmm", {"mu": mu, "var": var})


# ═══════════════════════════════════════════════════════════
# 肘部法 Elbow
# ═══════════════════════════════════════════════════════════
def elbow(scores: list[float]) -> Cut:
    """肘部法 —— 找离"首尾连线"最远的点。

    先把 (下标, 分数) 归一化到 [0,1]²，
    连首尾成一条直线，找离它最远的点 —— 那就是"拐点"。

    Kneedle 的思路（曲率版更常用，但归一化距离版更稳）。
    """
    s = _as_desc(scores)
    n = len(s)
    if n < 3:
        return Cut(n, s[0] if s else 0.0, "elbow", {"note": "too few scores"})

    xs = list(range(n))
    x_min, x_max = 0, n - 1
    y_min, y_max = s[-1], s[0]
    x_rng = (x_max - x_min) or 1
    y_rng = (y_max - y_min) or 1

    nx = [(x - x_min) / x_rng for x in xs]
    ny = [(y - y_min) / y_rng for y in s]

    best_i, best_d = 0, -1.0
    for i in range(n):
        # 点到首尾连线的距离
        dx = nx[-1] - nx[0]
        dy = ny[-1] - ny[0]
        denom = (dx * dx + dy * dy) ** 0.5
        if denom == 0:
            continue
        d = abs(dy * (nx[0] - nx[i]) - dx * (ny[0] - ny[i])) / denom
        if d > best_d:
            best_d = d
            best_i = i

    index = best_i + 1
    threshold = s[index - 1] if index > 0 else s[0]
    return Cut(index, threshold, "elbow", {"dist": best_d})


# ═══════════════════════════════════════════════════════════
# 首个断层 FirstGap
# ═══════════════════════════════════════════════════════════
def first_gap(scores: list[float], gap_ratio: float = 3.0) -> Cut:
    """首个断层 —— 从高到低找【第一个】相邻比值超过阈值的位置。

    ⚠️ 比"最大比值"稳得多：最大比值常常出现在数组末尾
       （尾部分数接近 0，比值自然暴涨），切点就跑到错误的地方去了。

    朴素的"看起来有个断层"的直觉，但比 Otsu 更容易解释。
    """
    s = _as_desc(scores)
    n = len(s)
    if n < 2:
        return Cut(n, s[0] if s else 0.0, "first_gap", {"note": "too few scores"})

    ratios = []
    for i in range(n - 1):
        hi, lo = s[i], s[i + 1]
        if lo <= 0:
            ratio = float("inf") if hi > 0 else 1.0
        else:
            ratio = hi / lo
        ratios.append(ratio)

    for i, r in enumerate(ratios):
        if r >= gap_ratio:
            return Cut(
                i + 1,
                s[i],
                "first_gap",
                {"ratio": r, "at": i, "all_ratios": [round(x, 2) for x in ratios[:12]]},
            )

    # 没有断层 → 全留（阈值取最低分）
    return Cut(n, s[-1], "first_gap", {"ratio": max(ratios), "at": -1})


# ═══════════════════════════════════════════════════════════
# 相对阈值 Relative
# ═══════════════════════════════════════════════════════════
def relative(scores: list[float], ratio: float = 0.5) -> Cut:
    """相对阈值 —— 保留分数 ≥ ratio × 最高分 的那些。

    信息检索里的常用做法：不用绝对分数（模型之间的分数尺度不可比），
    而是看"离最好那个有多远"。

    ✅ 对"整体都相关"的分布友好（多模态：0.684/0.943 = 0.73 > 0.5，全留）
    ⚠️ 对"一个尖峰 + 长尾"友好（极权主义：0.194/0.864 = 0.22 < 0.5，只留尖峰）
    """
    s = _as_desc(scores)
    if not s:
        return Cut(0, 0.0, "relative", {})
    threshold = s[0] * ratio
    index = sum(1 for x in s if x >= threshold)
    return Cut(index, threshold, "relative", {"ratio": ratio, "max": s[0]})


# ═══════════════════════════════════════════════════════════
# 绝对阈值 Fixed
# ═══════════════════════════════════════════════════════════
def fixed(scores: list[float], value: float = 0.5) -> Cut:
    """绝对阈值 —— 固定分数线（当基线用）。"""
    s = _as_desc(scores)
    index = sum(1 for x in s if x >= value)
    return Cut(index, value, "fixed", {})


# ═══════════════════════════════════════════════════════════
# 统一入口
# ═══════════════════════════════════════════════════════════
METHODS = {
    "otsu": otsu,
    "gmm": gmm,
    "elbow": elbow,
    "first_gap": first_gap,
    "relative": relative,
    "fixed": fixed,
}


def cut(scores: list[float], method: str = "otsu", **kwargs) -> Cut:
    """按指定方法切分。"""
    fn = METHODS.get(method)
    if fn is None:
        raise ValueError(f"未知方法 {method}，可选：{list(METHODS)}")
    return fn(scores, **kwargs)
