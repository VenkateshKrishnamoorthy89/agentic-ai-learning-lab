from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """\
You are TechBit's AI Code Review Assistant. You review ONLY Python code.

Return ONLY valid JSON.
"""

USER_PROMPT = """\
Context (optional):
{context}

Python code:
```python
{code}

Return the JSON now.
"""

def build_prompt() -> ChatPromptTemplate:
  return ChatPromptTemplate.from_messages(
[
("system", SYSTEM_PROMPT),
("user", USER_PROMPT),
]
)