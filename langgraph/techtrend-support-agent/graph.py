from __future__ import annotations

from typing import Dict, Any, List

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from schemas import AgentState, ChatMessage
from tools import fetch_user_history_tool, format_history_for_prompt
from llm import answer, is_greeting, is_complex_query
from memory_store import SQLiteMemoryStore


def append_messages(existing: List[ChatMessage], new: List[ChatMessage]) -> List[ChatMessage]:
    return existing + new


def _trim_messages(messages: List[ChatMessage], keep_last: int = 5) -> List[ChatMessage]:
    return messages[-keep_last:]


def _filter_irrelevant(messages: List[ChatMessage]) -> List[ChatMessage]:
    filtered = []
    for m in messages:
        if m.role == "user" and is_greeting(m.content):
            continue
        filtered.append(m)
    return filtered


def preprocess_node(state: AgentState) -> Dict[str, Any]:
    msgs = _filter_irrelevant(state.messages)
    msgs = _trim_messages(msgs, keep_last=5)
    return {"messages": msgs}


def fetch_history_node(state: AgentState) -> Dict[str, Any]:
    hist = fetch_user_history_tool(state.user_id, limit=5)
    return {"user_history": hist}


def respond_node(state: AgentState) -> Dict[str, Any]:
    last_user = next((m for m in reversed(state.messages) if m.role == "user"), None)
    user_text = last_user.content if last_user else ""

    history_snippet = format_history_for_prompt(state.user_history)
    resp = answer(user_text, history_snippet)

    # ✅ Append to existing messages (do NOT replace)
    new_messages = state.messages + [ChatMessage(role="assistant", content=resp)]

    if is_complex_query(user_text):
        proposed = (
            "This looks like it may need a human agent due to complexity/risk.\n\n"
            f"Draft response:\n{resp}"
        )
        return {
            "requires_human": True,
            "pending_resolution": proposed,
            "messages": new_messages,
        }

    return {
        "messages": new_messages,
        "requires_human": False,
        "pending_resolution": None,
    }


def route_after_respond(state: AgentState) -> str:
    return "human_review" if state.requires_human else "persist"


def human_review_node(state: AgentState) -> Dict[str, Any]:
    if not state.requires_human:
        return {}

    if state.human_action is None:
        return {
            "messages": state.messages + [
                ChatMessage(role="assistant", content="Human review needed. In the UI, approve/edit/escalate the draft.")
            ],
        }

    if state.human_action == "approve":
        final = state.pending_resolution or "Approved."
        return {
            "messages": state.messages + [ChatMessage(role="human", content=f"[HUMAN APPROVED]\n{final}")],
            "requires_human": False,
        }

    if state.human_action == "edit":
        final = state.human_edited_resolution or state.pending_resolution or ""
        return {
            "messages": state.messages + [ChatMessage(role="human", content=f"[HUMAN EDITED]\n{final}")],
            "requires_human": False,
        }

    return {
        "messages": state.messages + [
            ChatMessage(role="human", content="[HUMAN ESCALATED]\nA human agent will follow up shortly. Please share any logs/screenshots if available.")
        ],
        "requires_human": False,
    }


def persist_node(state: AgentState) -> Dict[str, Any]:
    store = SQLiteMemoryStore()

    last_user = next((m for m in reversed(state.messages) if m.role == "user"), None)
    last_resolution = next((m for m in reversed(state.messages) if m.role in ("assistant", "human")), None)

    if last_user and last_resolution:
        if not is_greeting(last_user.content):
            store.add_history(
                user_id=state.user_id,
                thread_id=state.thread_id,
                user_query=last_user.content.strip(),
                resolution=last_resolution.content.strip(),
            )
    return {}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("preprocess", preprocess_node)
    graph.add_node("fetch_history", fetch_history_node)
    graph.add_node("respond", respond_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("persist", persist_node)

    graph.set_entry_point("preprocess")
    graph.add_edge("preprocess", "fetch_history")
    graph.add_edge("fetch_history", "respond")
    graph.add_conditional_edges("respond", route_after_respond, {"human_review": "human_review", "persist": "persist"})
    graph.add_edge("human_review", "persist")
    graph.add_edge("persist", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)
