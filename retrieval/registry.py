"""文档注册表 —— 图搜索路径的节点表。

【和 RAG 路径的关系】
  · RAG 路径的节点是**父块/子块**（parent_store + Qdrant）
  · 图搜索路径的节点是**文档**（本文件）
两条路径互不依赖，只在"上传"这一个动作上汇合。

【doc_id 的稳定性】
文档不可变（上传即定稿），所以 doc_id 一经分配就永不改变。
同一份文件上传两次 = 两个文档（当前版本不做去重/删除，留扩展位）。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    path         TEXT NOT NULL,
    title        TEXT NOT NULL,
    format       TEXT NOT NULL,
    char_len     INTEGER NOT NULL,
    tags_json    TEXT,
    summary      TEXT,
    n_parents    INTEGER,
    n_children   INTEGER,
    ingested_at  REAL NOT NULL,
    updated_at   REAL NOT NULL,
    is_new       INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path);
"""


class DocRegistry:
    """文档注册表（SQLite）。"""

    def __init__(self, db_path: str | Path | None = None):
        self.path = Path(db_path or config.REGISTRY_DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        # ⚠️ 必须设 row_factory，否则 fetchall() 返回的是 tuple，
        #    dict(row) 会报 "dictionary update sequence element #0 has length 10"
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._migrate_is_new()
        self._conn.commit()

    def _migrate_is_new(self) -> None:
        """老库没有 is_new 列 → 补上。

        ⚠️ 老文档一律算【旧】（DEFAULT 0）—— 它们已经建过边了，
           不该因为加了这一列就触发一次全量重建。
        """
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(documents)")}
        if "is_new" not in cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN is_new INTEGER NOT NULL DEFAULT 0"
            )

    # ── 写 ────────────────────────────────────────────────
    def upsert(
        self,
        doc_id: str,
        path: str,
        title: str,
        fmt: str,
        char_len: int,
        tags: list[str] | None = None,
        summary: str | None = None,
        n_parents: int = 0,
        n_children: int = 0,
        is_new: int = 1,
    ) -> None:
        """写入/更新一篇文档。

        ⚠️ is_new 默认 1 —— 刚入库的文档算"新增"，
           全量重建之后由 mark_all_old() 统一清零。
        """
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO documents"
                " (doc_id, path, title, format, char_len, tags_json, summary,"
                "  n_parents, n_children, ingested_at, updated_at, is_new)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    doc_id,
                    path,
                    title,
                    fmt,
                    char_len,
                    json.dumps(tags or [], ensure_ascii=False),
                    summary,
                    n_parents,
                    n_children,
                    now,
                    now,
                    int(bool(is_new)),
                ),
            )
            self._conn.commit()

    def delete(self, doc_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            self._conn.commit()

    # ── 读 ────────────────────────────────────────────────
    def find_by_path(self, path: str) -> str | None:
        """按路径找 doc_id（重新入库时复用同一个 id）。"""
        row = self._conn.execute(
            "SELECT doc_id FROM documents WHERE path=?", (path,)
        ).fetchone()
        return row[0] if row else None

    def find_by_title(self, title: str) -> str | None:
        """按标题找 doc_id（/deldoc 用标题删除时用）。"""
        row = self._conn.execute(
            "SELECT doc_id FROM documents WHERE title = ? LIMIT 1", (title,)
        ).fetchone()
        return row[0] if row else None

    def update_tags(self, doc_id: str, tags: list[str]) -> None:
        """只改 tag（不动内容、不重新切分、不重新向量化）。

        tag 是纯元数据 —— 改它不需要重建索引。
        """
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET tags_json = ? WHERE doc_id = ?",
                (json.dumps(tags or [], ensure_ascii=False), doc_id),
            )
            self._conn.commit()

    def update_summary(self, doc_id: str, summary: str) -> None:
        """只改摘要（不动内容、不重新切分、不重新向量化）。"""
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET summary = ? WHERE doc_id = ?",
                (summary, doc_id),
            )
            self._conn.commit()

    def get(self, doc_id: str) -> dict | None:
        cur = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id=?", (doc_id,)
        )
        row = cur.fetchone()
        return self._to_dict(row) if row else None

    def list_all(self) -> list[dict]:
        cur = self._conn.execute("SELECT * FROM documents ORDER BY ingested_at")
        return [self._to_dict(r) for r in cur.fetchall()]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    def count_new(self) -> int:
        """库里【新增】文档数 —— 上次全量重建之后入库的。

        ⚠️ 为什么要有这个（而不是"当前总数 − 上次重建时的总数"）：
           差值法处理不了【删一批又加一批】—— 净增 0 就永远不重建，
           但实际有一批新文档的边是"增量算出来的、没看过全局"。
           is_new 是每篇文档自己的状态，删掉旧文档不会把新文档的标记带走。
        """
        return self._conn.execute(
            "SELECT COUNT(*) FROM documents WHERE is_new = 1"
        ).fetchone()[0]

    def mark_all_old(self) -> int:
        """把所有文档标成"旧"（全量重建之后调）。返回改了几行。"""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE documents SET is_new = 0 WHERE is_new = 1"
            )
            self._conn.commit()
            return cur.rowcount

    # ⚠️ 故意【没有】mark_new(doc_id)：
    #    add_tags 改 tag 之后不标新 —— 它本身就会调 build_edges_for_doc
    #    重建那篇文档的语义边，图结构已经更新了，不该再去触发全量重建。

    @staticmethod
    def _to_dict(row) -> dict:
        d = dict(row)
        if d.get("tags_json"):
            try:
                d["tags"] = json.loads(d["tags_json"])
            except json.JSONDecodeError:
                d["tags"] = []
        return d
