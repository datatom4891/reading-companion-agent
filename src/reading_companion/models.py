"""Domain models and LangGraph state definitions."""

from datetime import UTC, datetime
from typing import Annotated, TypedDict, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from pydantic import BaseModel, Field


TopicStatus = Literal["struggling", "learning", "understood"] 

def utc_now() -> datetime:
    return datetime.now(UTC)

class CompanionState(TypedDict):
    "Short-term memory graph state"
    messages: Annotated[list[AnyMessage], add_messages]
    book_or_topic: str
    current_chapter: str
    current_concept: str

class LearnerProfile(BaseModel):
    "Long-term agent memory, one per user"
    domain_levels: dict[str, str] = Field(default_factory=dict)
    preferred_styles: list[str] = Field(default_factory=list)
    avoid_styles: list[str] = Field(default_factory=list)
    learning_goals: list[str] = Field(default_factory=list)
    last_updated_thread_id: str | None = None
    updated_at: datetime = Field(default_factory=utc_now)

class TopicMemory(BaseModel):
    "Long-term agent memory, a user can have multiple"
    slug: str
    topic: str
    book_or_subject: str | None = None
    status: TopicStatus = "struggling"
    confusion_details: str | None = None
    helpful_explanation: str | None = None
    source_thread_ids: list[str] = Field(default_factory=list)
    times_revisited: int = Field(default=1, ge=1)
    updated_at: datetime = Field(default_factory=utc_now)

class TopicUpdate(BaseModel):
    "LLM DTO for updating a topic memory"
    topic: str
    status: TopicStatus
    confusion_details: str | None = None
    helpful_explanation: str | None = None  # only applied when status == "understood"


class MemoryDelta(BaseModel):
    "LLM DTO for updating learner profile and topic memories"    
    should_update: bool = False
    domain_levels: dict[str, str] = Field(default_factory=dict)
    add_preferred_styles: list[str] = Field(default_factory=list)
    add_avoid_styles: list[str] = Field(default_factory=list)
    add_learning_goals: list[str] = Field(default_factory=list)
    topic_updates: list[TopicUpdate] = Field(default_factory=list)

class StudySession(BaseModel):
    thread_id: str
    user_id: str
    title: str
    book_or_topic: str
    current_chapter: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    last_active_at: datetime = Field(default_factory=utc_now)

class MemoryApplyResult(BaseModel):
    updated: bool = False
    profile_updated: bool = False
    updated_topic_slugs: list[str] = Field(default_factory=list)

class ChatMessage(BaseModel):
    role: Literal["human", "ai"]
    content: str


class SessionDetail(BaseModel):
    session: StudySession
    current_concept: str = ""
    messages: list[ChatMessage] = Field(default_factory=list)

class ChatEvent(BaseModel):
    type: Literal["token", "done", "error"]
    content: str | None = None
    current_concept: str | None = None
    memory_updated: bool | None = None
    detail: str | None = None

