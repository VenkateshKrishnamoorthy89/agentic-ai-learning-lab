import os
import time
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

from support_agent.ingest import ingest_files
from support_agent.retrieval import HybridIndex
from support_agent.workflow import SupportTriageWorkflow
from support_agent.state import SessionState


APP_TITLE = "YNC — Customer Support Triage Agent (Agno)"

STATE_DIR = Path(".state")
STATE_DIR.mkdir(exist_ok=True)


def _ensure_state() -> None:
    if "session" not in st.session_state:
        st.session_state.session = SessionState(uploads=[], chat_history=[])
    if "workflow" not in st.session_state:
        st.session_state.workflow = None
    if "records_loaded" not in st.session_state:
        st.session_state.records_loaded = False


def _save_state() -> None:
    session: SessionState = st.session_state.session
    session.save_json(STATE_DIR / "session_state.json")


def _load_state_if_exists() -> None:
    p = STATE_DIR / "session_state.json"
    if p.exists():
        st.session_state.session = SessionState.load_json(p)


def _make_dashboard_table(records) -> pd.DataFrame:
    rows = []
    for r in records:
        if r.source_type != "ticket":
            continue
        raw = r.raw or {}
        rows.append(
            {
                "source_file": r.source_file,
                "timestamp": r.timestamp,
                "text": r.text[:200],
                "tag_intent": raw.get("_tag_intent"),
                "tag_sentiment": raw.get("_tag_sentiment"),
                "tag_urgency": raw.get("_tag_urgency"),
            }
        )
    df = pd.DataFrame(rows)
    return df


st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption("Upload support logs (CSV/TXT) and policy docs (PDF), then triage tickets & query trends via chat.")

_ensure_state()
_load_state_if_exists()

with st.sidebar:
    st.header("Configuration")
    st.write("Set your API key(s) via environment variables (recommended):")
    st.code("OPENAI_API_KEY=...\nOPENAI_MODEL=gpt-4o-mini", language="bash")
    embed_model = st.text_input("Embedding model", value=st.session_state.get("embed_model", "all-MiniLM-L6-v2"))
    st.session_state.embed_model = embed_model

    st.divider()
    st.subheader("Session")
    if st.button("Save session state"):
        _save_state()
        st.success("Saved to .state/session_state.json")
    if st.button("Clear session (UI only)"):
        st.session_state.clear()
        st.rerun()

col1, col2 = st.columns([1.2, 1.0], gap="large")

with col1:
    st.subheader("1) Upload data")
    uploads = st.file_uploader(
        "Upload one or more files",
        type=["csv", "txt", "pdf"],
        accept_multiple_files=True,
        help="CSV/TXT = support logs. PDF = policies.",
    )

    ingest_btn = st.button("Ingest & Build Index", type="primary", disabled=not uploads)

    if ingest_btn and uploads:
        files: List[Tuple[str, bytes]] = [(f.name, f.getvalue()) for f in uploads]
        records = ingest_files(files)

        # Build workflow + index
        idx = HybridIndex(embed_model=embed_model)
        wf = SupportTriageWorkflow(index=idx)
        wf.build_index(records)

        st.session_state.workflow = wf
        st.session_state.records = records
        st.session_state.records_loaded = True

        st.session_state.session.uploads.append(
            {"ts": time.time(), "files": [f.name for f in uploads], "n_records": len(records)}
        )
        _save_state()
        st.success(f"Ingested {len(records)} chunks across {len(uploads)} files and built the hybrid index.")

    if st.session_state.get("records_loaded"):
        st.info("Index ready ✅")

        df = _make_dashboard_table(st.session_state.records)
        st.subheader("Summary dashboard (from uploaded logs)")
        if len(df) == 0:
            st.write("No ticket-like records found yet (upload CSV/TXT logs).")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Ticket chunks", len(df))
            c2.metric("Files", df["source_file"].nunique())
            c3.metric("Tagged sentiment rows", int(df["tag_sentiment"].notna().sum()))

            st.dataframe(df, use_container_width=True, height=280)

with col2:
    st.subheader("2) Triage a new ticket")
    ticket_text = st.text_area(
        "Paste a customer ticket (or message thread)",
        height=140,
        placeholder="Example: My package is 10 days late and tracking hasn't updated. I need this ASAP...",
    )

    triage_btn = st.button("Run triage", disabled=not (st.session_state.get("records_loaded") and ticket_text.strip()))

    if triage_btn:
        wf: SupportTriageWorkflow = st.session_state.workflow
        result = wf.triage_ticket(ticket_text)

        st.markdown("### Extracted insights")
        st.json(result.analysis.model_dump(), expanded=True)

        st.markdown("### Suggested reply (editable)")
        draft = st.text_area("Draft", value=result.draft_reply, height=180)
        st.download_button("Download draft reply", data=draft.encode("utf-8"), file_name="draft_reply.txt")

        st.markdown("### Similar past issues")
        for ch, score in result.similar_issues:
            with st.expander(f"{ch.metadata.get('source_file')} (score={score:.2f})"):
                st.write(ch.text)
                if ch.metadata.get("timestamp"):
                    st.caption(f"Timestamp: {ch.metadata.get('timestamp')}")

        st.markdown("### Matched policy sections")
        for ch, score in result.matched_policies:
            with st.expander(f"{ch.metadata.get('source_file')} (score={score:.2f})"):
                st.write(ch.text)

        st.session_state.session.chat_history.append(
            {"ts": time.time(), "type": "triage", "ticket": ticket_text, "analysis": result.analysis.model_dump()}
        )
        _save_state()

st.divider()
st.subheader("3) Supervisor chat (query trends / summaries)")
st.caption("Examples: “Summarize refund-related complaints from last week” • “Top 3 customer pain points this month?”")

chat_q = st.chat_input("Ask a question about the uploaded logs/policies…", disabled=not st.session_state.get("records_loaded"))

if chat_q:
    wf: SupportTriageWorkflow = st.session_state.workflow
    answer = wf.supervisor_answer(chat_q)

    st.session_state.session.chat_history.append({"ts": time.time(), "type": "chat", "q": chat_q, "a": answer})
    _save_state()

# Render chat history
session: SessionState = st.session_state.session
for item in session.chat_history[-20:]:
    if item.get("type") == "chat":
        with st.chat_message("user"):
            st.write(item["q"])
        with st.chat_message("assistant"):
            st.write(item["a"])
    elif item.get("type") == "triage":
        with st.chat_message("assistant"):
            st.write("Triage run completed. (See above panels for details.)")
