from __future__ import annotations

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


class ChatMessage(BaseModel):
    """Simple validated message schema."""
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant", "system", "human"]  # "human" = HITL agent
    content: str


class UserProfile(BaseModel):
    """Separate schema for user personal info (suggested feature)."""
    model_config = ConfigDict(extra="forbid")
    user_id: str
    name: Optional[str] = None
    email: Optional[str] = None
    locale: Optional[str] = None


class HistoryItem(BaseModel):
    """Separate schema for query history (suggested feature)."""
    model_config = ConfigDict(extra="forbid")
    user_id: str
    thread_id: str
    user_query: str
    resolution: str
    created_at_iso: str


class AgentState(BaseModel):
    """
    Main LangGraph state schema:
    - short-term memory: messages
    - long-term memory: user_history (recent items loaded from DB/tool)
    - metadata: user_id, thread_id
    - HITL fields
    """
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1)
    thread_id: str = Field(..., min_length=1)

    # Short-term memory
    messages: List[ChatMessage] = Field(default_factory=list)

    # Long-term memory (hydrated from external store)
    user_history: List[HistoryItem] = Field(default_factory=list)

    # HITL control
    requires_human: bool = False
    pending_resolution: Optional[str] = None
    human_action: Optional[Literal["approve", "edit", "escalate"]] = None
    human_edited_resolution: Optional[str] = None

    # Optional scratchpad
    meta: Dict[str, Any] = Field(default_factory=dict)
