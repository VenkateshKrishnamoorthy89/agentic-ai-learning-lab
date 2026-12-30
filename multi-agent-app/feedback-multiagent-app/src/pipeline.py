\
from __future__ import annotations

import os
import time
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .agents import (
    Ticket,
    Category,
    Priority,
    FeedbackItem,
    build_crewai_agents,
    classify_feedback,
    extract_details,
)
from .io_utils import (
    read_app_store_reviews,
    read_support_emails,
    next_ticket_id,
    tickets_to_df,
    write_csv,
    append_processing_log,
)


DEFAULT_PRIORITY_BY_CATEGORY: Dict[Category, Priority] = {
    "Bug": "High",
    "Feature Request": "Medium",
    "Praise": "Low",
    "Complaint": "Medium",
    "Spam": "Low",
}


@dataclass
class RunConfig:
    min_confidence: float = 0.65
    priority_by_category: Dict[Category, Priority] = None  # type: ignore
    spam_auto_reject: bool = True

    def __post_init__(self):
        if self.priority_by_category is None:
            self.priority_by_category = dict(DEFAULT_PRIORITY_BY_CATEGORY)


def _priority_from_bug_severity(sev: str) -> Priority:
    if sev in ("Critical", "High", "Medium", "Low"):
        return sev  # type: ignore
    return "Medium"


def _make_title(item: FeedbackItem, category: Category, tech: str) -> str:
    base = item.text.strip().splitlines()[0][:80]
    if category == "Bug":
        return f"[Bug] {base}"
    if category == "Feature Request":
        return f"[Feature] {base}"
    if category == "Praise":
        return f"[Praise] {base}"
    if category == "Complaint":
        return f"[Complaint] {base}"
    return f"[Spam] {base}"


def _make_description(item: FeedbackItem, category: Category, technical_details: str) -> str:
    meta = "\n".join([f"- {k}: {v}" for k, v in item.metadata.items() if v not in ("", None)])
    return (
        f"## Source\n"
        f"- source_type: {item.source_type}\n"
        f"- source_id: {item.source_id}\n\n"
        f"## Metadata\n{meta or '- (none)'}\n\n"
        f"## User Feedback\n{item.text}\n\n"
        f"## Extracted Details\n{technical_details or '(none)'}\n"
    )


def quality_review(ticket: Ticket) -> Tuple[Ticket, List[str]]:
    """Automated critic rules (deterministic)."""
    issues: List[str] = []
    if not ticket.title or len(ticket.title) < 8:
        issues.append("Title too short.")
    if not ticket.description or "## User Feedback" not in ticket.description:
        issues.append("Missing user feedback section.")
    if ticket.category == "Bug" and not ticket.technical_details:
        issues.append("Bug ticket missing technical details.")
    if ticket.category == "Spam":
        issues.append("Spam detected.")
    # Ensure traceability
    if not ticket.source_id:
        issues.append("Missing source_id.")

    # Normalize priority
    if ticket.category in ("Praise", "Spam") and ticket.priority in ("Critical", "High"):
        issues.append("Priority too high for non-actionable category.")

    return ticket, issues


def run_pipeline(
    data_dir: str,
    output_dir: str,
    config: RunConfig,
) -> Dict[str, pd.DataFrame]:
    """
    End-to-end run:
    - Reads app_store_reviews.csv and support_emails.csv
    - Classifies + extracts details via multi-agent functions
    - Creates tickets
    - Quality critic checks
    - Writes outputs: generated_tickets.csv, processing_log.csv, metrics.csv
    Returns dataframes for UI.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Instantiate CrewAI agents for traceability (architecture requirement).
    _agents = build_crewai_agents()

    app_path = os.path.join(data_dir, "app_store_reviews.csv")
    email_path = os.path.join(data_dir, "support_emails.csv")
    expected_path = os.path.join(data_dir, "expected_classifications.csv")

    t0 = time.time()

    items: List[FeedbackItem] = []
    if os.path.exists(app_path):
        items += read_app_store_reviews(app_path)
    if os.path.exists(email_path):
        items += read_support_emails(email_path)

    append_processing_log(
        os.path.join(output_dir, "processing_log.csv"),
        "ingestion_complete",
        "system",
        "all",
        {"items": len(items)},
    )

    tickets: List[Ticket] = []
    for item in items:
        try:
            cls, needs_review = classify_feedback(item.text, config.min_confidence)
            append_processing_log(
                os.path.join(output_dir, "processing_log.csv"),
                "classified",
                item.source_type,
                item.source_id,
                {"category": cls.category, "confidence": cls.confidence, "rationale": cls.rationale},
            )

            technical_details, bug, feat = extract_details(item, cls.category)

            priority = config.priority_by_category.get(cls.category, "Medium")
            # If bug severity available, override priority
            if bug is not None:
                priority = _priority_from_bug_severity(bug.severity)

            status = "needs_review" if needs_review else "auto_approved"
            if config.spam_auto_reject and cls.category == "Spam":
                status = "rejected"

            ticket = Ticket(
                ticket_id=next_ticket_id(),
                source_type=item.source_type,
                source_id=item.source_id,
                category=cls.category,
                priority=priority,
                title=_make_title(item, cls.category, technical_details),
                description=_make_description(item, cls.category, technical_details),
                confidence=cls.confidence,
                technical_details=technical_details,
                status=status,
                tags=[item.source_type, cls.category.replace(" ", "_").lower()],
            )

            ticket, issues = quality_review(ticket)
            if issues and ticket.status not in ("rejected",):
                ticket.status = "needs_review"

            append_processing_log(
                os.path.join(output_dir, "processing_log.csv"),
                "ticket_created",
                item.source_type,
                item.source_id,
                {"ticket_id": ticket.ticket_id, "status": ticket.status, "issues": issues},
            )

            tickets.append(ticket)

        except Exception as e:
            logging.exception("Failed processing item.")
            append_processing_log(
                os.path.join(output_dir, "processing_log.csv"),
                "error",
                item.source_type,
                item.source_id,
                {"error": str(e)},
            )

    tickets_df = tickets_to_df(tickets)
    write_csv(os.path.join(output_dir, "generated_tickets.csv"), tickets_df)

    # Metrics
    metrics = []
    metrics.append({"metric": "items_processed", "value": len(items)})
    metrics.append({"metric": "tickets_created", "value": len(tickets)})
    metrics.append({"metric": "auto_approved", "value": int((tickets_df["status"] == "auto_approved").sum())})
    metrics.append({"metric": "needs_review", "value": int((tickets_df["status"] == "needs_review").sum())})
    metrics.append({"metric": "rejected", "value": int((tickets_df["status"] == "rejected").sum())})
    metrics.append({"metric": "runtime_seconds", "value": round(time.time() - t0, 3)})

    # Accuracy vs expected (if present)
    if os.path.exists(expected_path):
        exp = pd.read_csv(expected_path)
        # Join by source_id/source_type
        pred = tickets_df[["source_id", "source_type", "category", "priority"]].copy()
        merged = exp.merge(pred, on=["source_id", "source_type"], how="left", suffixes=("_expected", "_pred"))
        merged["category_match"] = merged["category_expected"] == merged["category_pred"]
        merged["priority_match"] = merged["priority_expected"] == merged["priority_pred"]
        cat_acc = float(merged["category_match"].mean()) if len(merged) else 0.0
        pri_acc = float(merged["priority_match"].mean()) if len(merged) else 0.0
        metrics.append({"metric": "category_accuracy", "value": round(cat_acc, 3)})
        metrics.append({"metric": "priority_accuracy", "value": round(pri_acc, 3)})
        write_csv(os.path.join(output_dir, "expected_vs_pred.csv"), merged)
    else:
        merged = pd.DataFrame()

    metrics_df = pd.DataFrame(metrics)
    write_csv(os.path.join(output_dir, "metrics.csv"), metrics_df)

    return {
        "tickets": tickets_df,
        "metrics": metrics_df,
        "expected_vs_pred": merged,
    }
