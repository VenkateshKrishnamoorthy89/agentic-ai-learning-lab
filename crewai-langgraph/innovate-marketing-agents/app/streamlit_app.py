from __future__ import annotations

import os
import streamlit as st
from dotenv import load_dotenv

from app.pipelines.langgraph_pipeline import run_langgraph
from app.pipelines.crewai_pipeline import run_crewai
from app.utils.io import save_output

load_dotenv()

st.set_page_config(page_title="Innovate Marketing Agents", layout="wide")

st.title("Innovate Marketing Solutions — Agentic Content Creation")
st.caption("Multi-agent content pipeline using LangGraph + CrewAI (with research, SEO, verification, and feedback loop).")

with st.sidebar:
    st.header("Run settings")
    engine = st.selectbox("Engine", ["langgraph", "crewai"], index=0)
    platform = st.selectbox("Content type / platform", ["blog", "social", "website"], index=0)

    st.divider()
    st.subheader("LLM status")
    if os.getenv("OPENAI_API_KEY"):
        st.success("OPENAI_API_KEY detected (real LLM mode).")
    else:
        st.warning("OPENAI_API_KEY not set (offline stub mode).")

col1, col2 = st.columns(2)

with col1:
    topic = st.text_input("Topic / client niche", value="AI agents for marketing teams")
    audience = st.text_input("Audience", value="Marketing leaders at technology startups")
    goal = st.text_input("Goal", value="Generate qualified leads and educate prospects")
    tone = st.selectbox("Tone", ["professional", "friendly", "authoritative", "playful"], index=0)

with col2:
    st.markdown("### Brand guidelines")
    brand_guidelines = st.text_area(
        "Brand guidelines (bullets)",
        value="- Use clear, practical language.\n- Avoid exaggerated claims.\n- Prefer short paragraphs and scannable headings.\n- Include a gentle call-to-action.",
        height=180,
    )
    st.markdown("### Human feedback (optional)")
    human_feedback = st.text_area(
        "If you already have editor feedback, paste it here (you can also add after first run).",
        value="",
        height=120,
    )

run = st.button("Generate", type="primary")

if run:
    with st.spinner("Running multi-agent workflow..."):
        if engine == "langgraph":
            out = run_langgraph(
                topic=topic,
                platform=platform,
                audience=audience,
                goal=goal,
                tone=tone,
                brand_guidelines=brand_guidelines,
                human_feedback=human_feedback,
            )
        else:
            out = run_crewai(
                topic=topic,
                platform=platform,
                audience=audience,
                goal=goal,
                tone=tone,
                brand_guidelines=brand_guidelines,
                human_feedback=human_feedback,
            )

        content = out["content"]
        trace = out["trace"]
        md_path, json_path = save_output(engine=engine, platform=platform, content_md=content, trace=trace)

    st.success("Done!")

    st.markdown("## Generated content")
    st.markdown(content)

    st.markdown("## Trace / evaluation")
    st.json(trace)

    st.markdown("## Saved files")
    st.code(md_path)
    st.code(json_path)

    st.session_state["last_engine"] = engine
    st.session_state["last_platform"] = platform
    st.session_state["last_topic"] = topic
    st.session_state["last_inputs"] = dict(
        topic=topic,
        platform=platform,
        audience=audience,
        goal=goal,
        tone=tone,
        brand_guidelines=brand_guidelines,
    )
    st.session_state["last_content"] = content
    st.session_state["last_trace"] = trace

st.divider()
st.markdown("## Apply feedback & re-run (human-in-the-loop)")
feedback2 = st.text_area("Add feedback to improve the last output", value="", height=120)
rerun = st.button("Apply feedback & Re-run")

if rerun:
    last = st.session_state.get("last_inputs")
    if not last:
        st.error("Run Generate first.")
    else:
        engine = st.session_state.get("last_engine", "langgraph")
        platform = st.session_state.get("last_platform", "blog")
        with st.spinner("Re-running with feedback..."):
            if engine == "langgraph":
                out = run_langgraph(**last, human_feedback=feedback2)
            else:
                out = run_crewai(**last, human_feedback=feedback2)

            content = out["content"]
            trace = out["trace"]
            md_path, json_path = save_output(engine=engine, platform=platform, content_md=content, trace=trace)

        st.success("Updated output generated!")
        st.markdown(content)
        st.json(trace)
        st.code(md_path)
        st.code(json_path)
