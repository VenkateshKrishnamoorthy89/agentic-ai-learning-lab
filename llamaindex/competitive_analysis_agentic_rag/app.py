import streamlit as st

from src.agent import CompetitiveAnalysisAgent
from src.indexing import load_index

st.set_page_config(page_title="Competitive Analysis Agentic RAG", layout="wide")

st.title("📊 Competitive Analysis – Agentic AI RAG")
st.markdown("Ask strategic questions about competitors using Agentic RAG powered by LlamaIndex + Cohere.")

# ----------------------------
# Session state init
# ----------------------------
if "response" not in st.session_state:
    st.session_state.response = None

if "history" not in st.session_state:
    st.session_state.history = []

# ----------------------------
# Initialize agent + index
# ----------------------------
@st.cache_resource
def initialize_agent():
    idx = load_index()
    return CompetitiveAnalysisAgent(index=idx)

agent = initialize_agent()

# ----------------------------
# Sidebar: controls + history
# ----------------------------
st.sidebar.header("Settings")

if st.sidebar.button("Clear History"):
    # clear both agent-side and UI-side history
    if hasattr(agent, "clear_history"):
        agent.clear_history()
    st.session_state.history = []
    st.session_state.response = None
    st.sidebar.success("History cleared!")

st.sidebar.markdown("### Query History")

if st.session_state.history:
    for i, q in enumerate(st.session_state.history, 1):
        st.sidebar.markdown(f"{i}. {q}")
else:
    st.sidebar.caption("No queries yet.")

# ----------------------------
# Main: query + analyze
# ----------------------------
query = st.text_input("Enter your competitive strategy question:")

if st.button("Analyze"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        # ✅ Update history FIRST so sidebar reflects it immediately on rerun
        st.session_state.history.append(query.strip())

        with st.spinner("Thinking..."):
            st.session_state.response = agent.query(query)

# ----------------------------
# Render results (if available)
# ----------------------------
if st.session_state.response:
    response = st.session_state.response

    st.markdown("## 🧠 Final Answer")
    st.markdown(response.get("answer", ""))

    st.markdown("## 🔍 Agent Reasoning Trace")
    st.markdown(response.get("reasoning", ""))

    st.markdown("## 📚 Retrieved Sources")
    sources = response.get("sources", [])

    if sources:
        for i, src in enumerate(sources, 1):
            st.markdown(f"""
### {i}. {src.get("competitor_name", "Unknown")}

- Product: {src.get("product_description", "N/A")}
- Marketing: {src.get("marketing_strategy", "N/A")}
- Financials: {src.get("financial_summary", "N/A")}
- Last Updated: {src.get("last_updated", "N/A")}
""")
    else:
        st.info("No sources retrieved.")
else:
    st.caption("Run an analysis to see results here.")