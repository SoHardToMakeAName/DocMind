"""信号采集器 —— Day 7 自进化的【燃料】。

⚠️ 为什么必须现在就埋：
   轨迹是【当时的行为记录】，事后没法从状态反推。
   比如"这次为什么没搜就答了"、"这个 query 改写得好不好"，
   事后只看最终的 state 是看不出来的 —— 必须在线记。

Day 7 的自进化要回答的问题，全部依赖这里的数据：
  · 哪些检索策略反复失败 → 该写进负面清单
  · 哪种 query 改写方式成功率高 → 该固化成 skill
  · 哪些追问是多余的 → 该收紧 orchestrator 的 prompt

表结构：
  turns     一轮对话（用户的一次提问 → 一次回答）
  signals   这一轮里发生的每一个动作（父 agent 和子 agent 都往里写）

⚠️ 【共现边表】不用单独建 —— 它可以从 signals 里的 query 事后推出来
   （同一轮里出现过的检索式两两共现）。所以只要 signals 记全了就不会丢。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import config

# ── 表结构 ────────────────────────────────────────────────
_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    turn_id    TEXT PRIMARY KEY,
    thread_id  TEXT,
    user_input TEXT,
    started_at REAL,
    ended_at   REAL,
    outcome    TEXT,
    payload    TEXT
);

CREATE TABLE IF NOT EXISTS signals (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id  TEXT NOT NULL,
    agent    TEXT NOT NULL,
    kind     TEXT NOT NULL,
    payload  TEXT,
    ts       REAL
);

CREATE INDEX IF NOT EXISTS idx_signals_turn ON signals(turn_id);
CREATE INDEX IF NOT EXISTS idx_signals_kind ON signals(kind);
"""


def new_turn_id() -> str:
    """生成一轮对话的 id。"""
    return uuid.uuid4().hex[:16]


class SignalStore:
    """信号仓库（SQLite）。

    ⚠️ 采集器绝不能把主流程带崩 —— 所有写库操作都吞异常。
       写信号失败最多丢数据，不能让用户的对话失败。
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ── 写 ────────────────────────────────────────────────
    def start_turn(self, turn_id: str, thread_id: str, user_input: str) -> None:
        self._write(
            "INSERT OR REPLACE INTO turns"
            " (turn_id, thread_id, user_input, started_at) VALUES (?,?,?,?)",
            (turn_id, thread_id, user_input, time.time()),
        )

    def record(self, turn_id: str, agent: str, kind: str, **payload: Any) -> None:
        self._write(
            "INSERT INTO signals (turn_id, agent, kind, payload, ts) VALUES (?,?,?,?,?)",
            (
                turn_id,
                agent,
                kind,
                json.dumps(payload, ensure_ascii=False, default=str),
                time.time(),
            ),
        )

    def end_turn(self, turn_id: str, outcome: str, **payload: Any) -> None:
        self._write(
            "UPDATE turns SET ended_at=?, outcome=?, payload=? WHERE turn_id=?",
            (
                time.time(),
                outcome,
                json.dumps(payload, ensure_ascii=False, default=str),
                turn_id,
            ),
        )

    def _write(self, sql: str, args: tuple) -> None:
        try:
            with self._lock:
                self._conn.execute(sql, args)
                self._conn.commit()
        except Exception:  # noqa: BLE001 —— 采集失败不能影响主流程
            pass

    # ── 读（Day 6 评测 / Day 7 进化用）───────────────────
    def recent_turns(self, limit: int = 50) -> list[dict]:
        try:
            cur = self._conn.execute(
                "SELECT * FROM turns ORDER BY started_at DESC LIMIT ?", (limit,)
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        except Exception:  # noqa: BLE001
            return []

    def signals_of(self, turn_id: str) -> list[dict]:
        try:
            cur = self._conn.execute(
                "SELECT * FROM signals WHERE turn_id=? ORDER BY id", (turn_id,)
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        except Exception:  # noqa: BLE001
            return []

    def turns_of_thread(self, thread_id: str) -> list[dict]:
        """某个会话的所有轮次（按时间正序）。

        ⚠️ 不能用 recent_turns() —— 它是"最近 N 轮"，
           会话多了就漏掉早期的轮次。
        """
        try:
            cur = self._conn.execute(
                "SELECT * FROM turns WHERE thread_id=? ORDER BY started_at", (thread_id,)
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        except Exception:  # noqa: BLE001
            return []

    def count(self) -> dict[str, int]:
        try:
            turns = self._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
            sigs = self._conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
            return {"turns": turns, "signals": sigs}
        except Exception:  # noqa: BLE001
            return {"turns": 0, "signals": 0}


# ── 进程内单例 ────────────────────────────────────────────
_store: SignalStore | None = None
_store_lock = threading.Lock()


def get_store() -> SignalStore:
    """懒加载单例。"""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = SignalStore(config.SIGNAL_DB_PATH)
    return _store


def record(turn_id: str, agent: str, kind: str, **payload: Any) -> None:
    """记一条信号（turn_id 为空就跳过）。"""
    if not turn_id:
        return
    get_store().record(turn_id, agent, kind, **payload)
