from __future__ import annotations
import os, sqlite3
from dataclasses import dataclass
from typing import Optional
from .state import LongTermArtifact

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS long_term_artifacts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  artifact_type TEXT NOT NULL,
  title TEXT NOT NULL,
  content TEXT NOT NULL,
  disease_focus TEXT,
  project_id TEXT,
  researcher_id TEXT,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lta_project ON long_term_artifacts(project_id);
CREATE INDEX IF NOT EXISTS idx_lta_disease ON long_term_artifacts(disease_focus);
"""

@dataclass
class MemoryStore:
    db_path: str

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def init(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def save_artifact(self, artifact: LongTermArtifact) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO long_term_artifacts
                (artifact_type,title,content,disease_focus,project_id,researcher_id,created_ts_utc)
                VALUES (?,?,?,?,?,?,?)""",
                (artifact.artifact_type, artifact.title, artifact.content,
                 artifact.disease_focus, artifact.project_id, artifact.researcher_id, artifact.created_ts_utc),
            )
            conn.commit()
            return int(cur.lastrowid)

    def search_long_term(self, query: str, project_id: Optional[str]=None, disease_focus: Optional[str]=None, limit: int=5) -> list[dict]:
        q = f"%{query.strip()}%"
        where = []
        params = []
        if project_id:
            where.append("project_id = ?"); params.append(project_id)
        if disease_focus:
            where.append("disease_focus = ?"); params.append(disease_focus)

        if where:
            where_sql = "WHERE " + " AND ".join(where) + " AND (title LIKE ? OR content LIKE ?)"
            params.extend([q,q,limit])
        else:
            where_sql = "WHERE (title LIKE ? OR content LIKE ?)"
            params = [q,q,limit]

        sql = f"""SELECT id,artifact_type,title,content,disease_focus,project_id,researcher_id,created_ts_utc
                  FROM long_term_artifacts
                  {where_sql}
                  ORDER BY id DESC
                  LIMIT ?"""
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        cols = ["id","artifact_type","title","content","disease_focus","project_id","researcher_id","created_ts_utc"]
        return [dict(zip(cols, r)) for r in rows]
