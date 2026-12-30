import os
import uuid
import streamlit as st
from dotenv import load_dotenv

from schemas import AgentState, ChatMessage
from graph import build_graph

load_dotenv(override=False)

st.set_page_config(page_title="TechTrend Support Agent", page_icon="💬", layout="centered")
st.title("💬 TechTrend Innovations — Customer Support Agent")

graph = build_graph()

if "user_id" not in st.session_state:
    st.session_state.user_id = "user_" + uuid.uuid4().hex[:8]

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "thread_" + uuid.uuid4().hex[:8]

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_human" not in st.session_state:
    st.session_state.pending_human = False

if "pending_resolution" not in st.session_state:
    st.session_state.pending_resolution = None


with st.sidebar:
    st.subheader("Session")
    st.write("**user_id:**", st.session_state.user_id)
    st.write("**thread_id:**", st.session_state.thread_id)

    if st.button("New Thread"):
        st.session_state.thread_id = "thread_" + uuid.uuid4().hex[:8]
        st.session_state.messages = []
        st.session_state.pending_human = False
        st.session_state.pending_resolution = None
        st.rerun()

    st.subheader("Config")
    st.write("USE_REAL_LLM =", os.getenv("USE_REAL_LLM", "false"))
    st.write("DB_PATH =", os.getenv("DB_PATH", "./agent_memory.sqlite"))


for m in st.session_state.messages:
    with st.chat_message("assistant" if m["role"] in ("assistant", "human") else "user"):
        st.markdown(m["content"])


def run_agent(user_text: str | None, human_action=None, human_edited=None):
    current = [ChatMessage(role=msg["role"], content=msg["content"]) for msg in st.session_state.messages]
    if user_text:
        current.append(ChatMessage(role="user", content=user_text))

    state = AgentState(
        user_id=st.session_state.user_id,
        thread_id=st.session_state.thread_id,
        messages=current,
        human_action=human_action,
        human_edited_resolution=human_edited,
    )

    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    out = graph.invoke(state, config=cfg)  

    # Append ONLY the latest assistant/human response to UI transcript
    out_messages = out.get("messages", [])
    last_response = next((m for m in reversed(out_messages) if getattr(m, "role", None) in ("assistant", "human")), None)
    #last_response = next((m for m in reversed(out.messages) if m.role in ("assistant", "human")), None) # type: ignore
    if last_response:
     st.session_state.messages.append({"role": last_response.role, "content": last_response.content})

     st.session_state.pending_human = bool(out.get("requires_human", False))
     st.session_state.pending_resolution = out.get("pending_resolution", None)


if not st.session_state.pending_human:
    user_text = st.chat_input("Ask a support question (e.g., 'How do I reset my password?')")
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        run_agent(user_text=None)
        st.rerun()
else:
    st.warning("Human-in-the-loop review required.")
    st.markdown("**Approve this resolution:**")
    st.code(st.session_state.pending_resolution or "", language="text")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("✅ Approve"):
            run_agent(user_text=None, human_action="approve")
            st.rerun()

    with col2:
        if st.button("✏️ Edit"):
            st.session_state.show_edit = True

    with col3:
        if st.button("🚨 Escalate"):
            run_agent(user_text=None, human_action="escalate")
            st.rerun()

    if st.session_state.get("show_edit", False):
        edited = st.text_area("Edit the resolution before sending:", value=st.session_state.pending_resolution or "")
        if st.button("Send Edited Resolution"):
            run_agent(user_text=None, human_action="edit", human_edited=edited)
            st.session_state.show_edit = False
            st.rerun()
