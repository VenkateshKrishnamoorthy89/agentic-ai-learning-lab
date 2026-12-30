\
from __future__ import annotations

import os
import pandas as pd
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv
from src.pipeline import RunConfig, run_pipeline, DEFAULT_PRIORITY_BY_CATEGORY
from src.io_utils import write_csv

ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=ROOT / ".env", override=True)

# print("OPENAI_API_KEY loaded?", bool(os.getenv("OPENAI_API_KEY")))

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

st.set_page_config(page_title="Agentic Feedback Triage (Multi-Agent)", layout="wide")

st.title("🧠 Agentic User Feedback Analysis & Ticketing (Multi-Agent)")

DATA_DIR_DEFAULT = "data"
OUT_DIR_DEFAULT = "outputs"

with st.sidebar:
    st.header("Configuration")

    data_dir = st.text_input("Input data directory", value=DATA_DIR_DEFAULT, help="Folder containing app_store_reviews.csv and support_emails.csv")
    output_dir = st.text_input("Output directory", value=OUT_DIR_DEFAULT, help="Folder to write generated_tickets.csv, processing_log.csv, metrics.csv")

    min_conf = st.slider("Min confidence (below this → Needs Review)", 0.0, 1.0, 0.65, 0.05)

    st.subheader("Priority mapping by category")
    priority_by_category = {}
    for cat, default_pr in DEFAULT_PRIORITY_BY_CATEGORY.items():
        priority_by_category[cat] = st.selectbox(
            f"{cat}",
            options=["Critical", "High", "Medium", "Low"],
            index=["Critical", "High", "Medium", "Low"].index(default_pr),
        )

    spam_auto_reject = st.checkbox("Auto-reject Spam tickets", value=True)

    run_btn = st.button("▶ Run Processing", type="primary")

if "tickets_df" not in st.session_state:
    st.session_state.tickets_df = pd.DataFrame()
if "metrics_df" not in st.session_state:
    st.session_state.metrics_df = pd.DataFrame()
if "expected_vs_pred" not in st.session_state:
    st.session_state.expected_vs_pred = pd.DataFrame()

if run_btn:
    cfg = RunConfig(min_confidence=min_conf, priority_by_category=priority_by_category, spam_auto_reject=spam_auto_reject)
    try:
        result = run_pipeline(data_dir=data_dir, output_dir=output_dir, config=cfg)
        st.session_state.tickets_df = result["tickets"]
        st.session_state.metrics_df = result["metrics"]
        st.session_state.expected_vs_pred = result["expected_vs_pred"]
        st.success("Processing completed. Outputs written to CSV.")
    except Exception as e:
        st.error(f"Run failed: {e}")

tickets_df = st.session_state.tickets_df
metrics_df = st.session_state.metrics_df
expected_vs_pred = st.session_state.expected_vs_pred

tab1, tab2, tab3 = st.tabs(["Dashboard", "Manual Override", "Analytics"])

with tab1:
    colA, colB = st.columns([2, 1], gap="large")

    with colB:
        st.subheader("Metrics")
        if not metrics_df.empty:
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run the pipeline to generate metrics.")

    with colA:
        st.subheader("Generated Tickets")
        if not tickets_df.empty:
            st.dataframe(tickets_df, use_container_width=True, hide_index=True)
        else:
            st.info("No tickets yet. Click **Run Processing** in the sidebar.")

with tab2:
    st.subheader("Edit / Approve Tickets")
    if tickets_df.empty:
        st.info("Run the pipeline first.")
    else:
        ticket_ids = tickets_df["ticket_id"].tolist()
        selected = st.selectbox("Select ticket", options=ticket_ids)
        row = tickets_df.loc[tickets_df["ticket_id"] == selected].iloc[0].to_dict()

        with st.form("edit_form"):
            title = st.text_input("Title", value=row["title"])
            category = st.selectbox("Category", ["Bug", "Feature Request", "Praise", "Complaint", "Spam"], index=["Bug", "Feature Request", "Praise", "Complaint", "Spam"].index(row["category"]))
            priority = st.selectbox("Priority", ["Critical", "High", "Medium", "Low"], index=["Critical", "High", "Medium", "Low"].index(row["priority"]))
            status = st.selectbox("Status", ["auto_approved", "needs_review", "manually_approved", "rejected"], index=["auto_approved", "needs_review", "manually_approved", "rejected"].index(row["status"]))
            description = st.text_area("Description (markdown)", value=row["description"], height=260)
            technical_details = st.text_area("Technical details (JSON/text)", value=row.get("technical_details", ""), height=160)

            submitted = st.form_submit_button("💾 Save changes")

        if submitted:
            tickets_df.loc[tickets_df["ticket_id"] == selected, ["title", "category", "priority", "status", "description", "technical_details"]] = [
                title, category, priority, status, description, technical_details
            ]
            st.session_state.tickets_df = tickets_df
            # Persist back to output CSV for traceability / offline analysis
            os.makedirs(output_dir, exist_ok=True)
            write_csv(os.path.join(output_dir, "generated_tickets.csv"), tickets_df)
            st.success("Saved. generated_tickets.csv updated.")

with tab3:
    st.subheader("Analytics")
    if metrics_df.empty or tickets_df.empty:
        st.info("Run the pipeline first.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Tickets by category")
            counts = tickets_df["category"].value_counts()
            st.bar_chart(counts)
        with c2:
            st.caption("Tickets by status")
            counts2 = tickets_df["status"].value_counts()
            st.bar_chart(counts2)

        if not expected_vs_pred.empty:
            st.markdown("#### Accuracy vs expected_classifications.csv")
            st.dataframe(expected_vs_pred, use_container_width=True, hide_index=True)

            acc = {
                "Category match rate": float(expected_vs_pred["category_match"].mean()) if "category_match" in expected_vs_pred.columns else 0.0,
                "Priority match rate": float(expected_vs_pred["priority_match"].mean()) if "priority_match" in expected_vs_pred.columns else 0.0,
            }
            st.json(acc)
        else:
            st.caption("No expected_classifications.csv found (or empty), so accuracy comparison is skipped.")
