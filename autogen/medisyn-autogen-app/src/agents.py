from __future__ import annotations

import asyncio
from dataclasses import dataclass

from autogen_agentchat.agents import AssistantAgent

from .llm import ModelClientFactory
from .memory import MemoryStore
from .state import AgentState, LongTermArtifact
from .utils import utc_now_iso

SYSTEM_PROMPT = """You are MediSyn Labs' Healthcare Research Assistant.
You help medical researchers summarize literature, compare treatments, and answer clinical research questions.

Rules:
- Research support only; do not give medical advice.
- Be explicit about uncertainty and evidence quality.
- Prefer structured output: headings, bullets, concise tables.
"""

def _run_sync(coro):
    return asyncio.run(coro)

@dataclass
class ResearchAgent:
    memory: MemoryStore

    def _agent(self) -> AssistantAgent:
        model_client = ModelClientFactory().build()
        return AssistantAgent(
            name="MediSynAssistant",
            model_client=model_client,
            system_message=SYSTEM_PROMPT,
        )

    def run_answer(self, state: AgentState, user_query: str, retrieved: str = "") -> str:
        agent = self._agent()
        task = f"""User query:
{user_query}

Context from approved long-term project memory (may be empty):
{retrieved}

Provide a clinically-aware research answer.
"""
        result = _run_sync(agent.run(task=task))
        return result.messages[-1].content

    def draft_summary_artifact(self, state: AgentState, user_query: str, retrieved: str = "") -> LongTermArtifact:
        agent = self._agent()
        task = f"""Create a literature-style summary for the request below.

Request:
{user_query}

Project context (optional):
{retrieved}

Return ONLY Markdown with headings:
- Background
- Key Findings
- Evidence Quality & Limitations
- Research Gaps / Next Steps
"""
        result = _run_sync(agent.run(task=task))
        content = result.messages[-1].content
        return LongTermArtifact(
            artifact_type="summary",
            title=user_query.strip()[:80],
            content=content,
            disease_focus=state.disease_focus,
            project_id=state.project_id,
            researcher_id=state.researcher_id,
            created_ts_utc=utc_now_iso(),
        )

    def draft_comparison_artifact(self, state: AgentState, user_query: str, retrieved: str = "") -> LongTermArtifact:
        agent = self._agent()
        task = f"""Create a treatment comparison report for the request below.

Request:
{user_query}

Project context (optional):
{retrieved}

Return ONLY Markdown including:
- Therapies Compared
- Patient Population / Context
- Efficacy Outcomes
- Safety / Adverse Events
- Practical Considerations (dose, access, interactions) if known
- Evidence Quality & Caveats
- Bottom line (research-oriented, not medical advice)
"""
        result = _run_sync(agent.run(task=task))
        content = result.messages[-1].content
        return LongTermArtifact(
            artifact_type="comparison",
            title=("Comparison: " + user_query.strip())[:90],
            content=content,
            disease_focus=state.disease_focus,
            project_id=state.project_id,
            researcher_id=state.researcher_id,
            created_ts_utc=utc_now_iso(),
        )
