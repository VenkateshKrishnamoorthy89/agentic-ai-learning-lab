from __future__ import annotations

import os
import platform
import sys
import time

import streamlit as st
from dotenv import load_dotenv

from src.reviewer import build_code_review_chain


load_dotenv()

st.set_page_config(page_title="TechBit Code Review Assistant", layout="wide")

st.title("🧪 TechBit: AI Code Review Assistant (LangSmith Observability)")

with st.expander("Observability status", expanded=False):
    st.write("LangSmith tracing is controlled by environment variables:")
    st.code(
        "\n".join(
            [
                f"LANGCHAIN_TRACING_V2={os.getenv('LANGCHAIN_TRACING_V2')}",
                f"LANGCHAIN_PROJECT={os.getenv('LANGCHAIN_PROJECT')}",
                f"LANGCHAIN_API_KEY={'set' if os.getenv('LANGCHAIN_API_KEY') else 'missing'}",
            ]
        )
    )
    st.write("Runtime environment metadata (added to each run as metadata):")
    st.json(
        {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "streamlit": st.__version__,
        }
    )

review_fn = build_code_review_chain()

col1, col2 = st.columns([2, 1])

with col1:
    context = st.text_input(
        "Optional context (purpose/domain)",
        placeholder="e.g., This function authenticates users in a web app",
    )
    code = st.text_area(
        "Paste Python code to review",
        height=320,
        placeholder="def foo(x):\n    return eval(x)",
    )

with col2:
    st.subheader("Options")
    tags = st.text_input("Tags (comma-separated)", value="streamlit,manual")
    run_button = st.button("Get Review ✅", type="primary")

if run_button:
    tags_list = [t.strip() for t in tags.split(",") if t.strip()]
    metadata = {
        "ui": "streamlit",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }

    with st.spinner("Reviewing... (traces will appear in LangSmith if enabled)"):
        t0 = time.perf_counter()
        report, err = review_fn(code, context=context, metadata=metadata, tags=tags_list)
        elapsed = time.perf_counter() - t0

    if err:
        st.error(err)
        st.info("If this was a model/API error, check the LangSmith trace for details.")
    else:
        st.success(f"Review complete in {elapsed:.2f}s")

        st.subheader("Summary")
        st.write(report.summary)
        st.metric("Rating (out of 10)", report.rating_out_of_10)

        st.subheader("Issues")
        if not report.issues:
            st.write("✅ No issues detected.")
        else:
            for i, issue in enumerate(report.issues, start=1):
                with st.expander(f"{i}. [{issue.severity.upper()}] {issue.category}: {issue.title}", expanded=False):
                    st.write(issue.description)
                    st.write("**Recommendation:**", issue.recommendation)
                    st.write("**Lines:**", f"{issue.line_start}–{issue.line_end}" if issue.line_start else "n/a")
                    if issue.snippet:
                        st.code(issue.snippet, language="python")

        st.subheader("Recommendations (prioritized)")
        for r in report.recommendations:
            st.write(f"- {r}")

        if report.improved_code:
            st.subheader("Improved code (suggested)")
            st.code(report.improved_code, language="python")

        with st.expander("Raw JSON", expanded=False):
            st.code(report.model_dump_json(indent=2), language="json")
