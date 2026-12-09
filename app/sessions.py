"""历史会话持久化：用 SQLite 保存对话、问答模式、引用来源与检索范围。

数据落在 DATA_DIR/sessions.db，随 data 目录一起挂载/备份。
会话在第一次提问成功后才创建，避免产生空会话。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from uuid import uuid4

from .config import DATA_DIR

DB_PATH = Path(DATA_DIR) / "sessions.db"

MAX_SESSIONS = 200
MAX_MESSAGES_PER_SESSION = 200
MAX_TITLE_LENGTH = 60
DEFAULT_TITLE = "新对话"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    file_id    TEXT,
    use_knowledge_base INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    sources    TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
"""


def _clean_title(title: str) -> str:
    text = " ".join((title or "").split())
    return text[:MAX_TITLE_LENGTH] if text else DEFAULT_TITLE


def _title_from_question(question: str) -> str:
    text = " ".join((question or "").split())
    if len(text) <= 28:
        return text or DEFAULT_TITLE
    return text[:27] + "…"


class SessionStore:
    """线程安全的会话存储（每次操作使用独立连接 + WAL）。"""

    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._db() as conn:
            conn.executescript(_SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)")}
            if "use_knowledge_base" not in columns:
                conn.execute("ALTER TABLE sessions ADD COLUMN use_knowledge_base INTEGER NOT NULL DEFAULT 1")

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """打开连接；正常退出提交，异常回滚，结束后关闭。"""
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------ 读

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock, self._db() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.file_id, s.use_knowledge_base, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count,
                       (SELECT m.content FROM messages m WHERE m.session_id = s.id
                         ORDER BY m.id DESC LIMIT 1) AS preview
                  FROM sessions s
                 ORDER BY s.updated_at DESC, s.rowid DESC
                """
            ).fetchall()
        return [self._summary(row) for row in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._db() as conn:
            row = conn.execute(
                "SELECT id, title, file_id, use_knowledge_base, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            messages = conn.execute(
                "SELECT id, role, content, sources, created_at FROM messages"
                " WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        session = self._summary(row, message_count=len(messages))
        session["messages"] = [
            {
                "id": item["id"],
                "role": item["role"],
                "content": item["content"],
                "sources": _loads(item["sources"]),
                "created_at": item["created_at"],
            }
            for item in messages
        ]
        return session

    # ------------------------------------------------------------------ 写

    def create_session(self, title: str = "", file_id: Optional[str] = None) -> Dict[str, Any]:
        now = time.time()
        session_id = uuid4().hex
        with self._lock, self._db() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, file_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, _clean_title(title), file_id, now, now),
            )
            self._prune(conn)
        return {
            "id": session_id,
            "title": _clean_title(title),
            "file_id": file_id,
            "use_knowledge_base": True,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "preview": "",
        }

    def rename_session(self, session_id: str, title: str) -> Optional[Dict[str, Any]]:
        cleaned = _clean_title(title)
        with self._lock, self._db() as conn:
            cursor = conn.execute(
                "UPDATE sessions SET title = ? WHERE id = ?", (cleaned, session_id)
            )
            if cursor.rowcount == 0:
                return None
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._db() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cursor.rowcount > 0

    def record_exchange(
        self,
        session_id: Optional[str],
        question: str,
        answer: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        file_id: Optional[str] = None,
        *,
        use_knowledge_base: bool = True,
    ) -> Dict[str, Any]:
        """写入一轮问答。没有对应模式的会话时自动新建。"""
        now = time.time()
        payload = json.dumps(sources or [], ensure_ascii=False)
        with self._lock, self._db() as conn:
            exists = False
            if session_id:
                exists = (
                    conn.execute(
                        "SELECT 1 FROM sessions WHERE id = ? AND use_knowledge_base = ?",
                        (session_id, use_knowledge_base),
                    ).fetchone()
                    is not None
                )
            if not exists:
                session_id = uuid4().hex
                conn.execute(
                    "INSERT INTO sessions (id, title, file_id, use_knowledge_base, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, _title_from_question(question), file_id, use_knowledge_base, now, now),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, file_id = ? WHERE id = ?",
                    (now, file_id, session_id),
                )
            conn.executemany(
                "INSERT INTO messages (session_id, role, content, sources, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (session_id, "user", question, "[]", now),
                    (session_id, "assistant", answer, payload, now + 0.001),
                ],
            )
            conn.execute(
                """
                DELETE FROM messages
                 WHERE session_id = ?
                   AND id NOT IN (
                       SELECT id FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?
                   )
                """,
                (session_id, session_id, MAX_MESSAGES_PER_SESSION),
            )
            self._prune(conn)
            row = conn.execute(
                """
                SELECT s.id, s.title, s.file_id, s.use_knowledge_base, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count,
                       (SELECT m.content FROM messages m WHERE m.session_id = s.id
                         ORDER BY m.id DESC LIMIT 1) AS preview
                  FROM sessions s WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
        return self._summary(row)

    # ------------------------------------------------------------------ 内部

    @staticmethod
    def _prune(conn: sqlite3.Connection) -> None:
        """超出上限时删除最久未更新的会话。"""
        conn.execute(
            """
            DELETE FROM sessions
             WHERE id NOT IN (
                 SELECT id FROM sessions ORDER BY updated_at DESC, rowid DESC LIMIT ?
             )
            """,
            (MAX_SESSIONS,),
        )

    @staticmethod
    def _summary(row: sqlite3.Row, message_count: Optional[int] = None) -> Dict[str, Any]:
        preview = row["preview"] if "preview" in row.keys() else ""
        return {
            "id": row["id"],
            "title": row["title"],
            "file_id": row["file_id"],
            "use_knowledge_base": bool(row["use_knowledge_base"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": (
                message_count if message_count is not None else row["message_count"]
            ),
            "preview": (preview or "")[:80],
        }


def _loads(raw: str) -> List[Dict[str, Any]]:
    try:
        data = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return data if isinstance(data, list) else []
