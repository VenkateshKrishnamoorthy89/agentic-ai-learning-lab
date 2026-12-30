from __future__ import annotations
from dataclasses import dataclass
import os
from dotenv import load_dotenv

# Explicitly load variables from .env file
# It will look for .env in the project root by default
load_dotenv()

def _get_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}

@dataclass(frozen=True)
class Settings:
    # Gemini configuration (from .env)
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    gemini_base_url: str = os.getenv(
        "GEMINI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    # Memory configuration
    short_term_limit_pairs: int = int(os.getenv("SHORT_TERM_LIMIT_PAIRS", "7"))
    db_path: str = os.getenv("MEMORY_DB_PATH", "data/medisyn_memory.sqlite3")

    # Human-in-the-loop flag
    hitl_required: bool = _get_bool(os.getenv("HITL_REQUIRED"), True)

SETTINGS = Settings()