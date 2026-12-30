\
from __future__ import annotations

import os
import re
import json
import logging
from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=ROOT / ".env", override=True)

from pydantic import BaseModel, Field, ValidationError

# CrewAI + LLM (optional; app falls back to deterministic logic if no API key)
from crewai import Agent
from langchain_openai import ChatOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

Category = Literal["Bug", "Feature Request", "Praise", "Complaint", "Spam"]
Priority = Literal["Critical", "High", "Medium", "Low"]


@dataclass
class FeedbackItem:
    source_type: Literal["app_store_review", "support_email"]
    source_id: str
    text: str
    metadata: Dict[str, Any]


class ClassificationResult(BaseModel):
    category: Category
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(default="")


class BugDetails(BaseModel):
    severity: Literal["Critical", "High", "Medium", "Low"]
    steps_to_reproduce: List[str] = Field(default_factory=list)
    expected_behavior: str = ""
    actual_behavior: str = ""
    environment: Dict[str, str] = Field(default_factory=dict)  # device/os/app_version/platform
    suspected_area: str = ""


class FeatureDetails(BaseModel):
    requested_feature: str
    user_impact: Literal["High", "Medium", "Low"]
    frequency_hint: str = ""  # e.g., "multiple users ask for this"
    acceptance_criteria: List[str] = Field(default_factory=list)


class Ticket(BaseModel):
    ticket_id: str
    source_type: Literal["app_store_review", "support_email"]
    source_id: str
    category: Category
    priority: Priority
    title: str
    description: str
    confidence: float = Field(ge=0.0, le=1.0)
    technical_details: str = ""
    status: Literal["auto_approved", "needs_review", "manually_approved", "rejected"] = "auto_approved"
    tags: List[str] = Field(default_factory=list)


# -----------------------
# Helpers / LLM wrapper
# -----------------------

def _has_llm() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def _make_llm() -> ChatOpenAI:
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
def _llm_json(llm: ChatOpenAI, system: str, user: str) -> Dict[str, Any]:
    """Call an LLM and force JSON output."""
    msg = llm.invoke(
        [
            ("system", system + "\nReturn ONLY valid JSON. No markdown."),
            ("user", user),
        ]
    )
    text = msg.content.strip()

    # Try to extract JSON object even if extra text appears.
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"Model did not return JSON. Got: {text[:200]}")
    return json.loads(m.group(0))


# -----------------------
# Rule-based NLP fallback
# -----------------------

BUG_KW = ["crash", "crashes", "bug", "error", "fails", "failure", "can't", "cannot", "won't", "doesn't", "freeze", "stuck", "login", "sync", "data loss", "lost my data"]
FEATURE_KW = ["please add", "feature", "request", "would love", "could you", "can you add", "missing", "support for", "dark mode", "export", "widget", "integration"]
PRAISE_KW = ["love", "amazing", "great", "awesome", "perfect", "fantastic", "best app", "works perfectly"]
COMPLAINT_KW = ["too expensive", "price", "subscription", "slow", "lag", "bad support", "customer service", "annoying", "disappointed", "hate"]
SPAM_KW = ["http", "www", "buy now", "promo", "discount", "free money", "click here", "!!!", "xxxx", "asdf", "telegram"]


def _score_keywords(text: str, kws: List[str]) -> float:
    t = text.lower()
    hits = sum(1 for k in kws if k in t)
    return hits / max(3, len(kws) ** 0.5)


def rule_classify(text: str) -> ClassificationResult:
    scores = {
        "Bug": _score_keywords(text, BUG_KW),
        "Feature Request": _score_keywords(text, FEATURE_KW),
        "Praise": _score_keywords(text, PRAISE_KW),
        "Complaint": _score_keywords(text, COMPLAINT_KW),
        "Spam": _score_keywords(text, SPAM_KW),
    }
    category = max(scores, key=scores.get)
    conf = max(0.2, min(0.95, float(scores[category])))
    rationale = f"Keyword scores={scores}"
    return ClassificationResult(category=category, confidence=conf, rationale=rationale)


def rule_bug_details(item: FeedbackItem) -> BugDetails:
    t = item.text.lower()
    severity: Priority = "Medium"
    if "data loss" in t or "lost my data" in t:
        severity = "Critical"
    elif "crash" in t or "can't login" in t or "cannot login" in t:
        severity = "High"
    elif "slow" in t or "lag" in t:
        severity = "Low"

    env = {}
    for k in ["platform", "app_version", "device", "os"]:
        if k in item.metadata and item.metadata[k]:
            env[k] = str(item.metadata[k])

    steps = []
    m = re.findall(r"(?:step\s*\d+[:\-]\s*)(.+)", item.text, flags=re.I)
    steps.extend([s.strip() for s in m])

    return BugDetails(
        severity=severity, steps_to_reproduce=steps, environment=env,
        actual_behavior=item.text[:300], expected_behavior="", suspected_area=""
    )


def rule_feature_details(item: FeedbackItem) -> FeatureDetails:
    # Naive extraction: take sentence with "add"/"please"/"would love"
    sentences = re.split(r"[.\n]", item.text)
    candidate = ""
    for s in sentences:
        if re.search(r"\b(add|please|would love|missing|feature)\b", s, flags=re.I):
            candidate = s.strip()
            break
    if not candidate:
        candidate = item.text.strip()[:120]
    return FeatureDetails(
        requested_feature=candidate,
        user_impact="Medium",
        frequency_hint="",
        acceptance_criteria=[]
    )


# -----------------------
# CrewAI agent wrappers
# -----------------------

def build_crewai_agents() -> Dict[str, Agent]:
    """Create CrewAI Agent objects (mostly for traceability / architecture)."""
    llm = _make_llm() if _has_llm() else None

    def _agent(role: str, goal: str, backstory: str) -> Agent:
        return Agent(
            role=role,
            goal=goal,
            backstory=backstory,
            llm=llm,  # None is okay; the orchestrator can still run (we use fallback logic in code)
            verbose=False,
            allow_delegation=False,
        )

    return {
        "csv_reader": _agent(
            "CSV Reader Agent",
            "Read feedback items from CSV and normalize them into a single schema.",
            "Expert in data ingestion, CSV edge cases, parsing dates, and normalizing fields."
        ),
        "classifier": _agent(
            "Feedback Classifier Agent",
            "Classify feedback into Bug / Feature Request / Praise / Complaint / Spam with confidence.",
            "Skilled at NLP categorization and consistent labeling."
        ),
        "bug_analyst": _agent(
            "Bug Analysis Agent",
            "Extract technical details for bug reports: steps, environment, severity.",
            "Experienced QA engineer who can derive crisp repro steps and severity."
        ),
        "feature_extractor": _agent(
            "Feature Extractor Agent",
            "Extract feature requests and estimate user impact/demand.",
            "Product analyst who can turn messy requests into actionable requirements."
        ),
        "ticket_creator": _agent(
            "Ticket Creator Agent",
            "Create structured engineering tickets with title, description, priority, metadata.",
            "Senior PM/Eng who writes excellent tickets."
        ),
        "quality_critic": _agent(
            "Quality Critic Agent",
            "Review tickets for completeness, accuracy, and consistent formatting.",
            "Strict reviewer ensuring clarity, traceability, and correct priorities."
        ),
    }


# -----------------------
# LLM-powered functions
# -----------------------

def llm_classify(text: str) -> ClassificationResult:
    llm = _make_llm()
    system = "You classify user feedback for a productivity mobile app."
    user = f"""
Classify the feedback into exactly one of:
Bug, Feature Request, Praise, Complaint, Spam.

Return JSON:
{{
  "category": "...",
  "confidence": 0.0-1.0,
  "rationale": "short"
}}

Feedback:
{text}
"""
    data = _llm_json(llm, system, user)
    return ClassificationResult(**data)


def llm_bug_details(item: FeedbackItem) -> BugDetails:
    llm = _make_llm()
    system = "You extract actionable bug details for engineering."
    user = f"""
Given the feedback below, extract bug details.

Return JSON:
{{
  "severity": "Critical|High|Medium|Low",
  "steps_to_reproduce": ["..."],
  "expected_behavior": "...",
  "actual_behavior": "...",
  "environment": {{"platform":"", "app_version":"", "device":"", "os":""}},
  "suspected_area": "short"
}}

Metadata: {json.dumps(item.metadata, ensure_ascii=False)}
Feedback text: {item.text}
"""
    data = _llm_json(llm, system, user)
    return BugDetails(**data)


def llm_feature_details(item: FeedbackItem) -> FeatureDetails:
    llm = _make_llm()
    system = "You extract actionable feature request details."
    user = f"""
Given the feedback below, extract feature details.

Return JSON:
{{
  "requested_feature": "...",
  "user_impact": "High|Medium|Low",
  "frequency_hint": "short",
  "acceptance_criteria": ["..."]
}}

Metadata: {json.dumps(item.metadata, ensure_ascii=False)}
Feedback text: {item.text}
"""
    data = _llm_json(llm, system, user)
    return FeatureDetails(**data)


# -----------------------
# Orchestration-facing API
# -----------------------

def classify_feedback(text: str, min_confidence: float) -> Tuple[ClassificationResult, bool]:
    """
    Returns (result, needs_review).
    If confidence is below threshold, mark as needs_review.
    """
    try:
        result = llm_classify(text) if _has_llm() else rule_classify(text)
    except Exception as e:
        logging.exception("Classification failed; falling back to rule-based.")
        result = rule_classify(text)
        result.rationale = f"Fallback due to error: {e}"

    needs_review = result.confidence < min_confidence
    return result, needs_review


def extract_details(item: FeedbackItem, category: Category) -> Tuple[str, Optional[BugDetails], Optional[FeatureDetails]]:
    """
    Returns (technical_details_str, bug_details, feature_details)
    """
    bug = None
    feat = None
    technical_details = ""

    try:
        if category == "Bug":
            bug = llm_bug_details(item) if _has_llm() else rule_bug_details(item)
            technical_details = bug.model_dump_json(indent=2)
        elif category == "Feature Request":
            feat = llm_feature_details(item) if _has_llm() else rule_feature_details(item)
            technical_details = feat.model_dump_json(indent=2)
        else:
            technical_details = ""
    except (ValidationError, Exception) as e:
        logging.exception("Detail extraction failed; using minimal details.")
        technical_details = f"Extraction error: {e}"

    return technical_details, bug, feat
