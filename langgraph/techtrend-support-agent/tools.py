from __future__ import annotations

from typing import List

from memory_store import SQLiteMemoryStore
from schemas import HistoryItem


def fetch_user_history_tool(user_id: str, limit: int = 5) -> List[HistoryItem]:
    store = SQLiteMemoryStore()
    return store.get_recent_history(user_id=user_id, limit=limit)


def format_history_for_prompt(history: List[HistoryItem]) -> str:
    if not history:
        return "No prior history found."
    lines = []
    for h in history[:5]:
        lines.append(f"- [{h.created_at_iso}] Q: {h.user_query} | Resolution: {h.resolution}")
    return "\n".join(lines)
