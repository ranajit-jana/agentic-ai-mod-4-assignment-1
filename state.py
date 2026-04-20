from __future__ import annotations

from datetime import datetime
from typing import Annotated
from pydantic import BaseModel, ConfigDict, field_validator

from langgraph.graph.message import add_messages


# --- Pydantic schemas for structured data validation ---

class UserProfile(BaseModel):
    user_id: str
    username: str
    email: str = ""

    @field_validator("user_id", "username")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field must not be empty")
        return v


class QueryHistory(BaseModel):
    query: str
    resolution: str
    timestamp: str = ""

    def __init__(self, **data):
        if not data.get("timestamp"):
            data["timestamp"] = datetime.now().isoformat()
        super().__init__(**data)


# --- AgentState: the single source of truth passed through the LangGraph graph ---

class AgentState(BaseModel):
    # Short-term: current session messages (add_messages reducer appends instead of overwriting)
    messages: Annotated[list, add_messages] = []

    # Identity
    user_id: str = ""
    thread_id: str = ""

    # Long-term: persisted across sessions
    user_history: list[QueryHistory] = []

    # Optional structured profile
    profile: UserProfile | None = None

    # HITL fields
    escalated: bool = False
    proposed_resolution: str = ""   # AI's proposed answer waiting for human approval

    @field_validator("user_id", "thread_id", mode="before")
    @classmethod
    def coerce_str(cls, v) -> str:
        return str(v) if v is not None else ""

    model_config = ConfigDict(arbitrary_types_allowed=True)


# --- Quick self-test ---
if __name__ == "__main__":
    profile = UserProfile(user_id="u001", username="Alice")
    history = [
        QueryHistory(query="How do I reset my password?", resolution="Reset link sent to email."),
        QueryHistory(query="Where is my invoice?", resolution="Invoice emailed to alice@example.com."),
    ]
    state = AgentState(
        user_id="u001",
        thread_id="thread_abc",
        profile=profile,
        user_history=history,
    )
    print("AgentState created successfully:")
    print(f"  user_id   : {state.user_id}")
    print(f"  thread_id : {state.thread_id}")
    print(f"  profile   : {state.profile}")
    print(f"  history   : {len(state.user_history)} entries")
    print(f"  escalated : {state.escalated}")

    # Validation test — should raise
    try:
        UserProfile(user_id="", username="bad")
    except Exception as e:
        print(f"\nValidation correctly rejected empty user_id: {e}")
