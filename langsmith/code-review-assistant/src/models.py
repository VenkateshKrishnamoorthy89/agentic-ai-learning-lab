from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class Issue(BaseModel):
    category: str = Field(..., description="One of: security, performance, style, logic, best_practice")
    severity: str = Field(..., description="One of: low, medium, high, critical")
    title: str = Field(..., description="Short issue title")
    description: str = Field(..., description="What is wrong and why it matters")
    recommendation: str = Field(..., description="Actionable fix recommendation")
    line_start: Optional[int] = Field(None, description="Starting line number (1-indexed)")
    line_end: Optional[int] = Field(None, description="Ending line number (1-indexed)")
    snippet: Optional[str] = Field(None, description="Relevant code excerpt")


class CodeReviewReport(BaseModel):
    rating_out_of_10: int = Field(..., ge=0, le=10, description="Overall code quality rating")
    summary: str = Field(..., description="High-level assessment (2-5 sentences)")
    issues: List[Issue] = Field(default_factory=list, description="Detected issues")
    recommendations: List[str] = Field(default_factory=list, description="Prioritized actionable suggestions")
    improved_code: Optional[str] = Field(None, description="Optional improved version of the code")
    notes: Optional[str] = Field(None, description="Any assumptions or extra context")
