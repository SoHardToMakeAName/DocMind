"""业务会话：session_id ↔ LangGraph thread_id 的映射。

【为什么不能直接用 chat_core.new_thread_id()】
它生成的是 f"{prefix}-{int(time.time())}" —— **同一秒内建两个会话会撞 id**。
所以业务 session 用 uuid，thread_id 也自己拼一个保证唯一的。

【为什么必须落盘】
daemon 重启后，客户端手里还攥着老的 session_id —— 查不到就断线了。
落盘之后：session_id → thread_id 还在 → LangGraph 的 checkpointer 里
那一轮的历史也还在 → **能接着聊**。

【为什么和 MCP 协议层的 session 是两回事】
  · MCP 协议 session —— SDK 分配的 mcp-session-id，把一串 JSON-RPC
    请求绑成一个逻辑会话，跟对话内容无关。
  · 业务 session（本文件）—— 我发给客户端的 session_id，映射到
    LangGraph 的 thread_id，决定「多轮对话的历史在哪」。
两者互相独立，不许混用。

【边界】本文件只存自己的一张表，不碰 agent / retrieval 的任何东西。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import config

DB_PATH = Path(config.DATA_DIR) / "mcp_sessions.sqlite"
"""本包自己的会话表。放在 data/ 下，和 DocMind 其它数据同目录。"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    thread_id    TEXT NOT NULL,
    label        TEXT NOT NULL DEFAULT '',
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    last_sources TEXT NOT NULL DEFAULT ''
);
"""

_MIGRATE_LAST_SOURCES = (
    "ALTER TABLE sessions ADD COLUMN last_sources TEXT NOT NULL DEFAULT ''"
)
"""老表没有 last_sources 列 → 补上。

⚠️ last_sources 存的是【最近一次 ask 真正引用过的 doc_id 列表】（JSON）。
   save_qa 优先用它建 qa 边 —— 比"从轨迹/正文反查"的兜底路径准
   （GUI 就是这么做的：优先用答案里真正引用过的那几篇）。
"""

_lock = threading.Lock()
"""进程内的写锁。

⚠️ sqlite 自己也有锁，但那只管「一次写事务」；
   这里额外串一下，是为了避免两个线程同时 upsert 时
   一个撞 "database is locked"（超时重试也救不了高频写）。
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_schema() -> None:
    conn = _connect()
    try:
        conn.execute(_SCHEMA)
        # 老库补列（CREATE TABLE IF NOT EXISTS 不会给已有的表加列）
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)")}
        if "last_sources" not in cols:
            conn.execute(_MIGRATE_LAST_SOURCES)
        conn.commit()
    finally:
        conn.close()


def _new_thread_id() -> str:
    """一个保证唯一的 thread_id。

    ⚠️ 不用 chat_core.new_thread_id() —— 它是「前缀+秒级时间戳」，
       同一秒建两个会话就撞了。
    """
    return f"mcp-{uuid.uuid4().hex}"


def get(session_id: str) -> dict | None:
    """查一个 session。查不到返回 None。"""
    if not session_id:
        return None
    _ensure_schema()
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    finally:
        conn.close()
    return dict(row) if row else None


def resolve(session_id: str | None) -> tuple[str, str]:
    """拿到 (session_id, thread_id)。

    · session_id 为空  → 新建一个，返回新的
    · session_id 存在  → 续上原来的（**追问就靠这个**）
    · session_id 不存在 → 当成新会话建一个（不报错）
    """
    if session_id:
        row = get(session_id)
        if row:
            touch(session_id)
            return row["session_id"], row["thread_id"]

    sid = f"mcp-{uuid.uuid4().hex[:12]}"
    tid = _new_thread_id()
    now = time.time()
    _ensure_schema()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "INSERT INTO sessions (session_id, thread_id, label, created_at, updated_at)"
                " VALUES (?, ?, '', ?, ?)",
                (sid, tid, now, now),
            )
            conn.commit()
        finally:
            conn.close()
    return sid, tid


def touch(session_id: str) -> None:
    """更新「最后活跃时间」。"""
    if not session_id:
        return
    _ensure_schema()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (time.time(), session_id),
            )
            conn.commit()
        finally:
            conn.close()


def set_label(session_id: str, label: str) -> None:
    """给会话起个名（给 list_sessions 用）。"""
    if not session_id:
        return
    _ensure_schema()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE sessions SET label = ? WHERE session_id = ?",
                (label or "", session_id),
            )
            conn.commit()
        finally:
            conn.close()


def set_last_sources(session_id: str, doc_ids: list[str]) -> None:
    """记下【最近一次 ask 真正引用过的】doc_id 列表。

    ⚠️ 给 save_qa 用 —— 它要拿这个建 qa 边（"这篇问答 ↔ 那轮问答引用过的原始文档"）。
       没有它就只能走兜底路径（从轨迹/正文反查），那是召回级的，会有噪声。
    """
    if not session_id:
        return
    _ensure_schema()
    payload = json.dumps([d for d in doc_ids if d], ensure_ascii=False)
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE sessions SET last_sources = ? WHERE session_id = ?",
                (payload, session_id),
            )
            conn.commit()
        finally:
            conn.close()


def get_last_sources(session_id: str) -> list[str]:
    """读回最近一次 ask 引用过的 doc_id（没有记录 → 空列表）。"""
    row = get(session_id)
    if not row:
        return []
    raw = row.get("last_sources") or ""
    if not raw:
        return []
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [str(x) for x in out if x]


def list_sessions(limit: int = 50) -> list[dict]:
    """列出最近的会话（新的在前）。"""
    _ensure_schema()
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def delete(session_id: str) -> bool:
    """删一个会话记录。

    ⚠️ 只删【映射】—— LangGraph checkpointer 里的对话历史不动
    （那是 DocMind 的数据，不是本表的）。
    """
    if not session_id:
        return False
    _ensure_schema()
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()
