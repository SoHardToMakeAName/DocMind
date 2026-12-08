"""对话核心 —— 【纯 Python generator】，不依赖 Gradio 也不依赖 CLI。

为什么要有这一层：
    对话逻辑写一次，两个薄适配器：
        chat_core.stream(query, thread_id)
            ├─→ cli.py       打印（调试用：快、无浏览器 round-trip、traceback 直接看）
            └─→ gui.py       yield（演示用）

    CLI 和 GUI 各写一套的话，行为会慢慢分叉（"GUI 里能问，CLI 里不行"）。
    合成一层就只有一个真相。

事件（yield 出去的 dict）：
    {"kind": "user",       "content": str}
    {"kind": "answer",     "content": str, "clarify": bool}
    {"kind": "metadata",   "title": str, "log": str, "duration": float|None}
    {"kind": "sources",    "items": [ {...} ], "total": int, "used": bool}
        items = 答案【真正引用过】的来源；只有模型没给"用到的资料"清单时才是全量（used=False）
        total = 这一轮检索到的材料总数（不管有没有被引用）
    {"kind": "error",      "content": str}

⚠️ 澄清（interrupt）也走同一个流：kind="answer" 且 clarify=True。
   主人回答后再调一次 stream()，图会从挂起的地方继续。
"""
from __future__ import annotations

import re
import time
from contextlib import ExitStack
from typing import Any, Iterator

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

# ── 进程内的图 + checkpointer（懒加载，只建一次）────────
_STACK = ExitStack()
_GRAPH = None
_SAVER = None


def get_graph():
    """拿到【同一个】主图实例。

    ⚠️ 为什么缓存在进程级：
       每轮重建图 = 每轮 new 一遍 ChatOpenAI + 两个子图 + 各种对象，
       虽然不加载本地模型（那是懒加载单例），但也是白花的开销。
    """
    global _GRAPH, _SAVER
    if _GRAPH is None:
        from agent.main.graph import build_graph, get_checkpointer

        _SAVER = _STACK.enter_context(get_checkpointer())
        _GRAPH = build_graph(checkpointer=_SAVER)
    return _GRAPH


def _last_answer(result: dict) -> str | None:
    """取最后一条"没有 tool_call 的 AI 消息" —— 那才是给人看的答案。

    注意：human_feedback 节点也会写一条 AIMessage（澄清问题），
    所以不能简单取 messages[-1]。
    """
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            if msg.content:
                return msg.content
    return None


USED_SECTION = "## 用到的资料"
"""答案里"引用清单"小节的标题。

⚠️ 这是【prompt 和程序之间的契约】：
   格式由 agent/main/prompts.py 的 MODEL_PROMPT 定义（让 LLM 自己输出），
   程序只负责读这个清单 —— 【不去猜正文里的行内标记】。
   早前的做法是在程序里硬匹配 "[[S1]]"，那是把 prompt 的格式又抄了一遍：
   模型换个写法（[S1]、（S1））过滤就静默失效，
   三十来篇检索结果又全被当成"引用"列出来。
"""


def _parse_used_sources(answer: str) -> list[str]:
    """从答案里读出"用到的资料"清单（格式是 prompt 定的，这里只负责读）。"""
    if not answer or USED_SECTION not in answer:
        return []
    tail = answer.split(USED_SECTION, 1)[1]
    ids: list[str] = []
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("-"):
            if ids:  # 清单结束了
                break
            continue
        sid = line.lstrip("-").strip().strip("`")
        if sid and sid not in ids:
            ids.append(sid)
    return ids


def _renumber_citations(answer: str) -> tuple[str, dict[str, str]]:
    """把用到的引用重新编号成【连续的】S1..Sn。

    ⚠️ 为什么要在显示层重编号：
       S 号是【检索顺序】的全局编号（这一轮检索了 30 篇 → S1..S30），
       但模型只会用到其中 9 篇 —— 于是正文里出现 [[S1]] [[S7]] [[S23]]，
       观感很差（"为什么跳号了"）。

    ⚠️ 这是【纯展示层】的变换：
       编号变了，但"哪个 S 号对应哪篇文档"的映射由来源块给出，一一对应。
    """
    used = _parse_used_sources(answer)
    if not used:
        return answer, {}
    mapping = {old: f"S{i + 1}" for i, old in enumerate(used)}

    def _repl(m: re.Match) -> str:
        old = m.group(1)
        return f"[[{mapping.get(old, old)}]]"

    out = re.sub(r"\[\[(S\d+)\]\]", _repl, answer)
    # ⚠️ 有些模型会把编号写成 [[1]]（漏了 S）——
    #    那种指的是"用到的资料"清单里的第几个，按序号映射回去，
    #    否则这个引用在界面上是坏的（用户点不开，也统计不到）。
    out = re.sub(
        r"\[\[(\d+)\]\]",
        lambda m: f"[[{mapping.get('S' + m.group(1), 'S' + m.group(1))}]]",
        out,
    )
    # 清单里的编号也一起改
    # ⚠️ 行尾用 [ \t]* 而不是 \s* —— \s 会吃掉换行，把空行也吞了
    out = re.sub(
        r"^([ \t]*-[ \t]*)(S\d+)[ \t]*$",
        lambda m: m.group(1) + mapping.get(m.group(2), m.group(2)),
        out,
        flags=re.M,
    )
    return out, mapping


def _fmt_sources(sources: list[dict], mapping: dict[str, str] | None = None) -> list[dict]:
    """把来源整理成给 UI 用的结构（顺便把 S 号换成重编号后的）。"""
    mapping = mapping or {}
    out = []
    for s in sources:
        sid = s.get("source_id", "")
        out.append(
            {
                "id": mapping.get(sid, sid),
                "doc_id": s.get("doc_id", ""),
                "title": s.get("doc_title", "") or s.get("source_title", ""),
                "kind": s.get("kind", ""),
                "path": s.get("section_path", "") or s.get("url", ""),
                "page": s.get("page_no"),
                "snippet": (s.get("snippet", "") or "")[:200],
                # 材料原文：只有评测开着 RECORD_SOURCE_TEXT 时才有
                **({"text": s.get("text", "")} if s.get("text") else {}),
            }
        )
    return out


def _used_sources(sources: list[dict], mapping: dict[str, str]) -> tuple[list[dict], bool]:
    """只留答案【真正引用过】的那些来源。返回 (来源, 这次筛选是否可信)。

    ⚠️ 过滤必须放在这里（而不是各个界面里）——
       "这一轮引用了谁"是事实，GUI / CLI / MCP 该拿到同一份。
       早先只有 GUI 自己筛（gui.py 的 _cited_doc_ids / _sources_block），
       CLI 和 MCP 把"检索到的全量"当成了"引用"，存 QA 时连出一堆噪声边。

    ⚠️ 按【原始 source_id】匹配，不按重编号后的 id ——
       未引用的来源保留着旧编号，会和重编号后的撞号。

    ⚠️ 一个都没匹配上（模型把清单格式写歪了 / 列了不存在的编号）→
       当作"没给清单"：全量返回且标记不可信，
       消费方标成"检索到的材料"、不拿它建边。宁可多列，不能清空。
    """
    if not mapping:
        return list(sources), False
    used = [s for s in sources if s.get("source_id") in mapping]
    if not used:
        return list(sources), False
    return used, True


# 轨迹信号的 kind → 中文名（算耗时分解用）
_STAGE_NAMES = {
    "decision": "编排",
    "route": "路由",
    "rag_search": "检索",
    "graph_search": "图搜索",
    "read_parent": "读父块",
    "answer": "子agent作答",
    "search": "检索",
    "plan": "联网规划",
    "compress": "压缩",
}


def _timing_breakdown(turn_id: str, total: float) -> str:
    """从轨迹表算"每段耗时"，看时间到底花在哪。

    ⚠️ 轨迹表里每条信号都带时间戳（ts）——
       相邻两条的差 = 上一段动作的耗时（含它内部的等待）。
       不用改任何节点的埋点，事后就能算出来。

    ⚠️ 这不是精确 profiling（信号之间可能有空隙），
       但足够回答"慢在哪一段"。
    """
    if not turn_id:
        return ""
    try:
        from evolution.signals import get_store

        sigs = get_store().signals_of(turn_id)
    except Exception:  # noqa: BLE001
        return ""

    sigs = [s for s in sigs if s.get("ts")]
    if not sigs:
        return ""

    # 合并同名段（一次对话里可能有多次检索）
    per_kind: dict[str, float] = {}
    for i, s in enumerate(sigs):
        kind = s.get("kind", "")
        if kind not in _STAGE_NAMES:
            continue
        nxt = sigs[i + 1]["ts"] if i + 1 < len(sigs) else total
        dt = max(0.0, nxt - s["ts"])
        # 最后一条到"现在"可能包含收尾，别算太长
        if i + 1 == len(sigs):
            dt = min(dt, 5.0)
        per_kind[kind] = per_kind.get(kind, 0.0) + dt

    if not per_kind:
        return ""
    parts = [f"{_STAGE_NAMES[k]} {v:.1f}s" for k, v in per_kind.items()]
    return " · ".join(parts)


def stream(query: str, thread_id: str) -> Iterator[dict]:
    """跑一轮对话，把过程和结果一条条 yield 出来。

    ⚠️ 这个函数【不会】在中断（要澄清）时抛异常 ——
       它把问题当成一条 answer 事件 yield 出去（clarify=True），
       主人回答后再调一次就行。
    """
    graph = get_graph()
    cfg = {"configurable": {"thread_id": thread_id}}
    t0 = time.time()

    yield {"kind": "user", "content": query}

    try:
        # 图正挂起（等澄清）→ 本轮输入就是对澄清问题的回答
        if graph.get_state(cfg).next:
            result = graph.invoke(Command(resume=query), config=cfg)
        else:
            result = graph.invoke(
                {"messages": [HumanMessage(content=query)]}, config=cfg
            )
    except Exception as exc:  # noqa: BLE001 —— 别把整个 UI 搞崩
        yield {"kind": "error", "content": f"{type(exc).__name__}: {exc}"}
        return

    duration = time.time() - t0

    # ── 挂起 = 要澄清 ──
    interrupts = result.get("__interrupt__", [])
    if interrupts:
        for intr in interrupts:
            value = intr.value
            payload = value if isinstance(value, dict) else {"question": str(value)}
            yield {
                "kind": "answer",
                "content": payload.get("question", "（需要你补充信息）"),
                "clarify": True,
            }
        return

    # ── 正常答案 ──
    answer = _last_answer(result)
    # ⚠️ 重编号在【这里】做（不是 UI 层）——
    #    答案和来源块必须用同一套新编号，两边才对得上。
    answer, mapping = _renumber_citations(answer or "")
    if answer:
        yield {"kind": "answer", "content": answer, "clarify": False}

    # ── 决策痕迹（给 UI 的折叠块）──
    action = result.get("action", "")
    sources = result.get("sources", [])
    search_count = result.get("search_count", 0)

    used, is_used = _used_sources(sources, mapping)
    breakdown = _timing_breakdown(result.get("turn_id", ""), duration)
    log = (
        f"动作={action or '-'} · 检索 {search_count} 次 · "
        f"材料 {len(sources)} 条 · "
        + (f"引用 {len(used)} 条" if is_used else "模型没给引用清单")
        + f" · 总耗时 {duration:.1f}s"
    )
    if breakdown:
        log += f"　|　{breakdown}"

    yield {
        "kind": "metadata",
        "title": "🧭 路由与检索",
        "log": log,
        "duration": round(duration, 2),
    }

    if sources:
        yield {
            "kind": "sources",
            "items": _fmt_sources(used, mapping),
            "total": len(sources),
            "used": is_used,
        }


def new_thread_id(prefix: str = "gui") -> str:
    """新会话 id。"""
    import time as _time

    return f"{prefix}-{int(_time.time())}"


def preload_models() -> None:
    """启动时就把本地模型加载好（GUI / CLI 共用，别各写一份）。

    ⚠️ 嵌入模型（Qwen3-Embedding-0.6B）和 rerank 模型是【懒加载单例】，
       第一次检索时才加载 —— 于是"用户的第一句话"要等十几秒，
       看起来像卡住了（其实是在加载模型）。启动时加载完，第一句就是秒回。

    ⚠️ 加载失败不能挡住启动 —— 检索会退化成报错，但界面还能用。
    """
    print("加载本地模型（嵌入 + rerank）…")
    t0 = time.time()
    try:
        from retrieval.backend import get_store
        from retrieval.rerank import get_reranker

        get_store()      # 嵌入模型 + 向量库
        get_reranker()   # 精排模型
        print(f"  ✅ 模型就绪（{time.time() - t0:.1f}s）")
    except Exception as exc:  # noqa: BLE001
        print(f"  ⚠️ 模型加载失败：{type(exc).__name__}: {exc}")
