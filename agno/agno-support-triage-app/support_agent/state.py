from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class SessionState:
    uploads: List[Dict[str, Any]]
    chat_history: List[Dict[str, Any]]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(s: str) -> "SessionState":
        obj = json.loads(s)
        return SessionState(uploads=obj.get("uploads", []), chat_history=obj.get("chat_history", []))

    def save_json(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def load_json(path: Path) -> "SessionState":
        return SessionState.from_json(path.read_text(encoding="utf-8"))

    def save_pickle(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load_pickle(path: Path) -> "SessionState":
        return pickle.loads(path.read_bytes())
