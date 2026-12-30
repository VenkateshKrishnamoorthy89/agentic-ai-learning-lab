from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from src.config import SETTINGS
from src.memory import MemoryStore
from src.state import AgentState
from src.graph import StateGraph
from src.utils import utc_now_iso

load_dotenv()

st.set_page_config(page_title="MediSyn Healthcare Research Assistant", layout="wide")
st.title("🧠 MediSyn Labs – Healthcare Research Assistant")
st.caption("AutoGen AgentChat + Gemini (OpenAI-compatible endpoint) + Streamlit | Research support only.")

with st.sidebar:
    st.header("Session metadata")
    researcher_id = st.text_input("researcher_id", value=st.session_state.get("researcher_id", "researcher-001"))
    project_id = st.text_input("project_id", value=st.session_state.get("project_id", "project-alpha"))
    disease_focus = st.text_input("disease_focus", value=st.session_state.get("disease_focus", "general"))
    st.session_state.update({"researcher_id": researcher_id, "project_id": project_id, "disease_focus": disease_focus})

    st.divider()
    st.write("**Model**")
    st.write(f"Model: `{SETTINGS.gemini_model}`")
    st.write(f"Base URL: `{SETTINGS.gemini_base_url}`")
    st.write("**Memory**")
    st.write(f"DB: `{SETTINGS.db_path}`")

mem = MemoryStore(db_path=SETTINGS.db_path)
mem.init()
graph = StateGraph(memory=mem)

if "agent_state" not in st.session_state:
    st.session_state["agent_state"] = AgentState(
        researcher_id=researcher_id,
        project_id=project_id,
        disease_focus=disease_focus,
    )

state: AgentState = st.session_state["agent_state"]
state.researcher_id = researcher_id
state.project_id = project_id
state.disease_focus = disease_focus

st.subheader("Chat")
with st.container():
    if state.short_term:
        for t in state.short_term:
            if t.role == "user":
                st.markdown(f"**You:** {t.content}")
            else:
                st.markdown(f"**Assistant:**\n\n{t.content}")
    elif not state.last_response:
        st.info("Try: “Summarize …” or “Compare X vs Y …” or ask a clinical research question.")

user_text = st.text_input("Your question", key="user_input", placeholder="e.g., Compare Paxlovid vs Remdesivir in older adults...")
c1, c2, c3 = st.columns([1, 1, 2])
send = c1.button("Send", type="primary", use_container_width=True)
clear = c2.button("Clear session", use_container_width=True)

if clear:
    st.session_state["agent_state"] = AgentState(
        researcher_id=researcher_id,
        project_id=project_id,
        disease_focus=disease_focus,
    )
    st.rerun()

if send and user_text:
    try:
        st.session_state["agent_state"] = graph.step(state, user_text)
        st.rerun()
    except Exception as e:
        st.error(f"Error: {e}")

if state.pending_artifact is not None and SETTINGS.hitl_required:
    st.divider()
    st.subheader("Human-in-the-loop approval")
    st.write("Approve to save to long-term memory (SQLite).")
    st.write(f"**Type:** {state.pending_artifact.artifact_type}")
    st.write(f"**Title:** {state.pending_artifact.title}")

    a1, a2, _ = st.columns([1, 1, 4])
    approve = a1.button("✅ Approve", use_container_width=True)
    reject = a2.button("❌ Reject", use_container_width=True)

    if approve:
        mem.save_artifact(state.pending_artifact)
        state.pending_artifact = None
        state.last_response = "Saved to long-term memory ✅"
        st.session_state["agent_state"] = state
        st.rerun()

    if reject:
        state.pending_artifact = None
        state.last_response = "Not saved. Refine prompt and try again."
        st.session_state["agent_state"] = state
        st.rerun()

st.divider()
st.subheader("Download session report")

def build_report_md(s: AgentState) -> str:
    lines = [
        "# MediSyn Session Report",
        f"- Generated: {utc_now_iso()}",
        f"- researcher_id: {s.researcher_id}",
        f"- project_id: {s.project_id}",
        f"- disease_focus: {s.disease_focus}",
        "",
        "## Conversation (short-term memory)",
    ]
    if not s.short_term:
        lines.append("_No conversation yet._")
    else:
        for t in s.short_term:
            who = "Researcher" if t.role == "user" else "Assistant"
            lines += [f"### {who} ({t.ts_utc})", t.content, ""]
    return "\n".join(lines)

st.download_button(
    "⬇️ Download report (Markdown)",
    data=build_report_md(state).encode("utf-8"),
    file_name=f"medisyn_report_{state.project_id}.md",
    mime="text/markdown",
)

with st.expander("Debug"):
    st.json(state.debug)
