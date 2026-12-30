from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

# Agno (formerly Phidata) imports
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.calculator import CalculatorTools

from .retrieval import Chunk, HybridIndex


class TicketAnalysis(BaseModel):
    intent: str = Field(..., description="One of: refund, shipping, product_issue, account, payment, other")
    sentiment: str = Field(..., description="positive, neutral, negative")
    urgency: str = Field(..., description="low, medium, high")
    key_entities: List[str] = Field(default_factory=list, description="Order IDs, product names, dates, etc.")
    summary: str = Field(..., description="1-2 sentence summary of the ticket")
    escalation_needed: bool = Field(..., description="True if should be escalated to a human supervisor")


class SupportTriageAgent:
    """LLM-powered triage + retrieval utilities."""

    def __init__(self, index: HybridIndex, session_id: str = "default"):
        self.index = index
        self.session_id = session_id

        model_id = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.agent = Agent(
            model=OpenAIChat(id=model_id),
            tools=[DuckDuckGoTools(), CalculatorTools()],
            markdown=True,
            instructions=[
                "You are a customer support triage agent for an e-commerce platform.",
                "Be concise, action-oriented, and cite sources when provided.",
                "If policies are available, follow them and quote short relevant clauses.",
            ],
        )

    def retrieve(self, query: str, k: int = 6, source_type: Optional[str] = None) -> List[Tuple[Chunk, float]]:
        results = self.index.search(query, k=k)
        if source_type:
            results = [(c, s) for (c, s) in results if c.metadata.get("source_type") == source_type]
        return results

    def analyze_ticket(self, ticket_text: str, tagged: Optional[Dict[str, Any]] = None) -> TicketAnalysis:
        """Use the LLM to extract structured insights."""
        tagged = tagged or {}
        prompt = f"""Analyze this customer support ticket and return JSON matching this schema:
{TicketAnalysis.model_json_schema()}

Ticket:
{ticket_text}

Optional tags from source data (may be blank): {tagged}
"""
        res = self.agent.run(prompt, stream=False)
        # agent.run returns a RunResponse-like object with .content
        content = getattr(res, "content", str(res))
        return TicketAnalysis.model_validate_json(_extract_json(content))

    def suggest_reply(
        self,
        ticket_text: str,
        analysis: TicketAnalysis,
        policy_snippets: List[Chunk],
    ) -> str:
        policy_block = "\n\n".join(
            [f"- ({p.metadata.get('source_file')}): {p.text[:700]}" for p in policy_snippets]
        )
        prompt = f"""Draft a helpful support reply to the customer.

Constraints:
- Follow company policies provided.
- Be empathetic if sentiment is negative.
- If escalation_needed is true, ask for required info and indicate next steps.
- Keep it under 170 words.
- If you rely on policy, include a short 'Policy reference:' line.

Ticket: {ticket_text}

Analysis: {analysis.model_dump()}

Policy snippets (if any):
{policy_block if policy_block else "None"}
"""
        res = self.agent.run(prompt, stream=False)
        return getattr(res, "content", str(res))

    def answer_supervisor_query(self, question: str, context_chunks: List[Chunk]) -> str:
        ctx = "\n\n".join(
            [f"[Source: {c.metadata.get('source_file')} | {c.metadata.get('source_type')}]\n{c.text[:900]}" for c in context_chunks]
        )
        prompt = f"""You are helping a support supervisor. Answer the question using the provided context.
- Prefer factual aggregation (counts, trends) when asked.
- If evidence is insufficient, say so and suggest what to upload.
- Always include a 'Sources:' section listing the source_file names you used.

Question: {question}

Context:
{ctx}
"""
        res = self.agent.run(prompt, stream=False)
        return getattr(res, "content", str(res))


def _extract_json(text: str) -> str:
    """Best-effort extraction of a JSON object from an LLM response."""
    import re, json
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Could not find JSON in response: {text[:500]}")
    candidate = m.group(0)
    # Fix common trailing commas
    candidate = re.sub(r",\s*\}", "}", candidate)
    candidate = re.sub(r",\s*\]", "]", candidate)
    json.loads(candidate)  # validate
    return candidate
