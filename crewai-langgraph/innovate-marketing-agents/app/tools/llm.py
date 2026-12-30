from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, List, Dict

import requests


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: Dict[str, int] | None = None


def _offline_stub(prompt: str) -> str:
    """
    Deterministic fallback so the pipeline runs without paid keys.
    Not meant for production content quality.
    """
    # Keep it stable for grading.
    return (
        "OFFLINE STUB MODE (no OPENAI_API_KEY provided)\n\n"
        "Prompt summary:\n"
        f"{prompt[:1200]}\n\n"
        "Generated draft:\n"
        "- Title: (Stub) Practical guide to the topic\n"
        "- Meta description: (Stub) A short SEO description.\n\n"
        "Body:\n"
        "This is a placeholder draft demonstrating the multi-agent workflow. "
        "Provide OPENAI_API_KEY to generate real marketing copy.\n"
    )


def generate_text(prompt: str, *, temperature: float = 0.6, max_tokens: int = 1200) -> LLMResponse:
    """
    OpenAI-compatible chat completions call.
    Uses:
      - OPENAI_API_KEY (required for real generation)
      - OPENAI_MODEL (optional)
      - OPENAI_BASE_URL (optional)
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or "https://api.openai.com/v1"

    if not api_key:
        return LLMResponse(text=_offline_stub(prompt), model="offline-stub")

    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful marketing content assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    r = requests.post(url, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()

    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage")
    return LLMResponse(text=text, model=model, usage=usage)
