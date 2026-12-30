from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Any, Literal

Role = Literal["user", "assistant"]

class Turn(BaseModel):
    role: Role
    content: str
    ts_utc: str

class LongTermArtifact(BaseModel):
    artifact_type: Literal["summary", "comparison", "note"]
    title: str
    content: str
    disease_focus: str = ""
    project_id: str = ""
    researcher_id: str = ""
    created_ts_utc: str

class AgentState(BaseModel):
    researcher_id: str = "anonymous"
    project_id: str = "default-project"
    disease_focus: str = "general"

    short_term: list[Turn] = Field(default_factory=list)
    pending_artifact: LongTermArtifact | None = None
    last_response: str = ""
    debug: dict[str, Any] = Field(default_factory=dict)
