from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from typing import Optional, List

from schemas import UserProfile, HistoryItem


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteMemoryStore:
    """
    External long-term memory store (SQLite).
    Easy to migrate to Postgres later (same interface).
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.getenv("DB_PATH", "./agent_memory.sqlite")
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profile (
                    user_id TEXT PRIMARY KEY,
                    name TEXT,
                    email TEXT,
                    locale TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    user_query TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    created_at_iso TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_history_user ON user_history(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_history_thread ON user_history(thread_id)")

    # ---- Profile ----
    def upsert_profile(self, profile: UserProfile) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO user_profile(user_id, name, email, locale)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    name=excluded.name,
                    email=excluded.email,
                    locale=excluded.locale
                """,
                (profile.user_id, profile.name, profile.email, profile.locale),
            )

    def get_profile(self, user_id: str) -> Optional[UserProfile]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT user_id, name, email, locale FROM user_profile WHERE user_id=?",
                (user_id,),
            ).fetchone()
            if not row:
                return None
            return UserProfile(**dict(row))

    # ---- History ----
    def add_history(self, user_id: str, thread_id: str, user_query: str, resolution: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO user_history(user_id, thread_id, user_query, resolution, created_at_iso)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, thread_id, user_query, resolution, _now_iso()),
            )

    def get_recent_history(self, user_id: str, limit: int = 10) -> List[HistoryItem]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT user_id, thread_id, user_query, resolution, created_at_iso
                FROM user_history
                WHERE user_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [HistoryItem(**dict(r)) for r in rows]

    def get_thread_history(self, user_id: str, thread_id: str, limit: int = 20) -> List[HistoryItem]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT user_id, thread_id, user_query, resolution, created_at_iso
                FROM user_history
                WHERE user_id=? AND thread_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, thread_id, limit),
            ).fetchall()
            return [HistoryItem(**dict(r)) for r in rows]
