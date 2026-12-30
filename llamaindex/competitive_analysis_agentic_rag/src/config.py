import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class AppConfig:
    cohere_api_key: str
    embed_model_name: str = "embed-english-v3.0"
    llm_model_name: str = "command-a-03-2025"
    storage_dir: str = "storage"

def get_config() -> AppConfig:
    api_key = os.getenv("COHERE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing COHERE_API_KEY. Set it in your environment or in a .env file."
        )
    return AppConfig(cohere_api_key=api_key)
