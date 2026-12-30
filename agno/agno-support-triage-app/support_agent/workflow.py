from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .agent import SupportTriageAgent, TicketAnalysis
from .ingest import IngestedRecord
from .retrieval import Chunk, HybridIndex


def _stable_id(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


@dataclass
class TriageResult:
    analysis: TicketAnalysis
    draft_reply: str
    similar_issues: List[Tuple[Chunk, float]]
    matched_policies: List[Tuple[Chunk, float]]


class SupportTriageWorkflow:
    """Pure-python orchestration (matches the required flow)."""

    def __init__(self, index: HybridIndex):
        self.index = index
        self.agent = SupportTriageAgent(index=index)

    def build_index(self, records: List[IngestedRecord]) -> None:
        chunks: List[Chunk] = []
        for r in records:
            cid = _stable_id(f"{r.source_file}|{r.source_type}|{r.timestamp or ''}|{r.text[:200]}")
            chunks.append(
                Chunk(
                    id=cid,
                    text=r.text,
                    metadata={
                        "source_file": r.source_file,
                        "source_type": r.source_type,
                        "timestamp": r.timestamp,
                        "response": r.response,
                    },
                )
            )
        self.index.add(chunks)
        self.index.build()

    def triage_ticket(self, ticket_text: str, tagged: Optional[Dict[str, Any]] = None) -> TriageResult:
        # 1) intent/sentiment extraction
        analysis = self.agent.analyze_ticket(ticket_text, tagged=tagged)

        # 2) retrieve similar issues from tickets
        similar = self.agent.retrieve(f"{analysis.intent}: {ticket_text}", k=6, source_type="ticket")

        # 3) retrieve matching policy sections
        policies = self.agent.retrieve(f"{analysis.intent} policy: {ticket_text}", k=5, source_type="policy")

        # 4) generate suggested response
        policy_chunks = [c for (c, _) in policies]
        reply = self.agent.suggest_reply(ticket_text, analysis, policy_snippets=policy_chunks)

        return TriageResult(
            analysis=analysis,
            draft_reply=reply,
            similar_issues=similar,
            matched_policies=policies,
        )

    def supervisor_answer(self, question: str) -> str:
        ctx = [c for (c, _) in self.index.search(question, k=10)]
        return self.agent.answer_supervisor_query(question, ctx)
