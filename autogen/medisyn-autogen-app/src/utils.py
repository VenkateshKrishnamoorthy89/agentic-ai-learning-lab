from __future__ import annotations
import re
from datetime import datetime, timezone

_GREETING_RE = re.compile(r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you)\b", re.I)

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def is_informational(user_text: str) -> bool:
    t = user_text.strip()
    if not t:
        return False
    if len(t) < 4 and t.lower() in {"ok","k","yo"}:
        return False
    if _GREETING_RE.search(t):
        return "?" in t or len(t.split()) > 6
    if len(t.split()) <= 2 and "?" not in t:
        return False
    return True

def clamp_turns(turns: list, limit_pairs: int) -> list:
    if limit_pairs <= 0:
        return []
    return turns[-(limit_pairs * 2):]
