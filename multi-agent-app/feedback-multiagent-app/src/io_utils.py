\
from __future__ import annotations

import csv
import os
import uuid
import logging
import json
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd

from .agents import FeedbackItem, Ticket, Category, Priority


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def read_app_store_reviews(path: str) -> List[FeedbackItem]:
    df = pd.read_csv(path)
    items: List[FeedbackItem] = []
    for _, r in df.iterrows():
        items.append(
            FeedbackItem(
                source_type="app_store_review",
                source_id=str(r["review_id"]),
                text=str(r["review_text"]),
                metadata={
                    "platform": str(r.get("platform", "")),
                    "rating": int(r.get("rating", 0)),
                    "user_name": str(r.get("user_name", "")),
                    "date": str(r.get("date", "")),
                    "app_version": str(r.get("app_version", "")),
                },
            )
        )
    return items


def read_support_emails(path: str) -> List[FeedbackItem]:
    df = pd.read_csv(path)
    items: List[FeedbackItem] = []
    for _, r in df.iterrows():
        text = f"Subject: {r.get('subject','')}\n\n{r.get('body','')}"
        items.append(
            FeedbackItem(
                source_type="support_email",
                source_id=str(r["email_id"]),
                text=str(text),
                metadata={
                    "sender_email": str(r.get("sender_email", "")),
                    "timestamp": str(r.get("timestamp", "")),
                    "reported_priority": str(r.get("priority", "")),
                },
            )
        )
    return items


def next_ticket_id(prefix: str = "TCK") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


def tickets_to_df(tickets: List[Ticket]) -> pd.DataFrame:
    return pd.DataFrame([t.model_dump() for t in tickets])


def write_csv(path: str, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)


def append_processing_log(
    path: str,
    event_type: str,
    source_type: str,
    source_id: str,
    details: Dict[str, Any],
) -> None:
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["timestamp", "event_type", "source_type", "source_id", "details_json"],
        )
        if not exists:
            w.writeheader()
        w.writerow(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "event_type": event_type,
                "source_type": source_type,
                "source_id": source_id,
                "details_json":json.dumps(details),
            }
        )
