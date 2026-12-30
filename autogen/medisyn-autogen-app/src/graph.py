from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

from .config import SETTINGS
from .memory import MemoryStore
from .state import AgentState, Turn
from .utils import clamp_turns, is_informational, utc_now_iso
from .agents import ResearchAgent

NodeName = Literal["ANSWER", "SUMMARIZE", "COMPARE"]

def route_intent(user_text: str) -> NodeName:
    t = user_text.lower()
    if any(k in t for k in ["compare", "versus", "vs", "difference between"]):
        return "COMPARE"
    if any(k in t for k in ["summarize", "summary", "literature", "systematic review", "meta-analysis"]):
        return "SUMMARIZE"
    return "ANSWER"

def format_retrieval(mem_rows: list[dict]) -> str:
    if not mem_rows:
        return ""
    parts = []
    for r in mem_rows:
        parts.append(f"## [{r['artifact_type']}] {r['title']} (id={r['id']}, {r['created_ts_utc']})\n{r['content']}\n")
    return "\n---\n".join(parts)

def state_reducer(state: AgentState, user_text: str, assistant_text: str) -> AgentState:
    if is_informational(user_text):
        state.short_term.append(Turn(role="user", content=user_text, ts_utc=utc_now_iso()))
        state.short_term.append(Turn(role="assistant", content=assistant_text, ts_utc=utc_now_iso()))
        state.short_term = clamp_turns(state.short_term, SETTINGS.short_term_limit_pairs)
    state.last_response = assistant_text
    return state

@dataclass
class StateGraph:
    memory: MemoryStore

    def step(self, state: AgentState, user_text: str) -> AgentState:
        if not is_informational(user_text):
            state.last_response = "I’m here—please share a research question (summarize / compare / ask)."
            return state

        agent = ResearchAgent(memory=self.memory)
        mem_rows = self.memory.search_long_term(
            query=user_text,
            project_id=state.project_id,
            disease_focus=state.disease_focus,
            limit=5,
        )
        retrieved = format_retrieval(mem_rows)
        intent = route_intent(user_text)
        state.debug = {"intent": intent, "retrieved_count": len(mem_rows)}

        if intent == "SUMMARIZE":
            artifact = agent.draft_summary_artifact(state, user_text, retrieved=retrieved)
            state.pending_artifact = artifact
            assistant_text = "### Draft summary (needs approval)\n\n" + artifact.content
            return state_reducer(state, user_text, assistant_text)

        if intent == "COMPARE":
            artifact = agent.draft_comparison_artifact(state, user_text, retrieved=retrieved)
            state.pending_artifact = artifact
            assistant_text = "### Draft comparison (needs approval)\n\n" + artifact.content
            return state_reducer(state, user_text, assistant_text)

        assistant_text = agent.run_answer(state, user_text, retrieved=retrieved)
        state.pending_artifact = None
        return state_reducer(state, user_text, assistant_text)
