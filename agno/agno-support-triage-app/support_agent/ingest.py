from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pdfplumber


@dataclass
class IngestedRecord:
    """A normalized representation of either a support log ticket/chat chunk or a policy section."""
    text: str
    source_file: str
    source_type: str  # "ticket" | "policy"
    timestamp: Optional[str] = None
    response: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None


def _guess_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def read_csv_support_log(file_bytes: bytes, filename: str) -> List[IngestedRecord]:
    """Parse CSV support logs with flexible column names."""
    df = pd.read_csv(io.BytesIO(file_bytes))
    issue_col = _guess_col(df, ["issue", "message", "ticket", "query", "customer_issue", "complaint", "description", "body"])
    ts_col = _guess_col(df, ["timestamp", "time", "created_at", "date", "created"])
    resp_col = _guess_col(df, ["response", "agent_response", "resolution", "reply"])
    sentiment_col = _guess_col(df, ["sentiment"])
    urgency_col = _guess_col(df, ["urgency", "priority"])
    intent_col = _guess_col(df, ["intent", "category", "topic"])

    records: List[IngestedRecord] = []
    for _, row in df.iterrows():
        issue = str(row[issue_col]) if issue_col and pd.notna(row.get(issue_col)) else str(row.to_dict())
        ts = None
        if ts_col and pd.notna(row.get(ts_col)):
            ts = str(row[ts_col])
        response = None
        if resp_col and pd.notna(row.get(resp_col)):
            response = str(row[resp_col])

        raw = row.to_dict()
        # Keep optional tags in raw for downstream tools
        if sentiment_col and pd.notna(row.get(sentiment_col)):
            raw["_tag_sentiment"] = str(row[sentiment_col])
        if urgency_col and pd.notna(row.get(urgency_col)):
            raw["_tag_urgency"] = str(row[urgency_col])
        if intent_col and pd.notna(row.get(intent_col)):
            raw["_tag_intent"] = str(row[intent_col])

        records.append(
            IngestedRecord(
                text=issue,
                source_file=filename,
                source_type="ticket",
                timestamp=ts,
                response=response,
                raw=raw,
            )
        )
    return records


def read_txt_log(file_bytes: bytes, filename: str) -> List[IngestedRecord]:
    """Parse internal notes/chat logs. We chunk by blank lines or obvious separators."""
    text = file_bytes.decode("utf-8", errors="ignore")
    # Split on 2+ newlines OR common separators
    parts = re.split(r"\n\s*\n+|\n[-=]{3,}\n", text)
    parts = [p.strip() for p in parts if p.strip()]
    return [
        IngestedRecord(text=p, source_file=filename, source_type="ticket", raw={"_raw_format": "txt"})
        for p in parts
    ]


def read_pdf_policy(file_bytes: bytes, filename: str) -> List[IngestedRecord]:
    """Extract PDF policy text using pdfplumber."""
    text_chunks: List[str] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_chunks.append(page_text.strip())
    full = "\n\n".join(text_chunks)

    # Chunk by headings-ish: lines in ALL CAPS, numbered headings, or long gaps
    # Fall back to paragraph chunking.
    splits = re.split(r"\n\s*(?:\d+\.|[A-Z][A-Z\s]{6,}|SECTION\s+\d+)\s*\n", full)
    splits = [s.strip() for s in splits if s.strip()]
    if not splits:
        splits = [full.strip()] if full.strip() else []

    return [
        IngestedRecord(text=s, source_file=filename, source_type="policy", raw={"_raw_format": "pdf"})
        for s in splits
    ]


def ingest_files(files: List[Tuple[str, bytes]]) -> List[IngestedRecord]:
    """Ingest multiple files. Each item is (filename, file_bytes)."""
    all_records: List[IngestedRecord] = []
    for filename, data in files:
        lower = filename.lower()
        if lower.endswith(".csv"):
            all_records.extend(read_csv_support_log(data, filename))
        elif lower.endswith(".txt"):
            all_records.extend(read_txt_log(data, filename))
        elif lower.endswith(".pdf"):
            all_records.extend(read_pdf_policy(data, filename))
        else:
            raise ValueError(f"Unsupported file type: {filename}")
    return all_records
