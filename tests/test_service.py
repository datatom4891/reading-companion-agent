"""Unit tests for CompanionService orchestration."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from reading_companion.agent.graph import MemoryDeltaExtraction, build_graph
from reading_companion.config import Settings
from reading_companion.models import (
    LearnerProfile,
    MemoryDelta,
    StudySession,
    TopicMemory,
    TopicUpdate,
    utc_now,
)
from reading_companion.persistence.memory_repo import MemoryRepository
from reading_companion.service import CompanionService, SessionNotFoundError


class InMemorySessionRepository:
    """Lightweight in-memory SessionRepository test double."""

    def __init__(self) -> None:
        self._sessions: dict[str, StudySession] = {}

    def create(self, session: StudySession) -> StudySession:
        self._sessions[session.thread_id] = session
        return session

    def get(self, thread_id: str) -> StudySession | None:
        return self._sessions.get(thread_id)

    def list_by_user(self, user_id: str) -> list[StudySession]:
        matching = [s for s in self._sessions.values() if s.user_id == user_id]
        return sorted(matching, key=lambda s: s.last_active_at, reverse=True)

    def update_context(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        book_or_topic: str | None = None,
        current_chapter: str | None = None,
    ) -> StudySession | None:
        existing = self._sessions.get(thread_id)
        if existing is None:
            return None
        updated = existing.model_copy(
            update={
                "title": title if title is not None else existing.title,
                "book_or_topic": (
                    book_or_topic if book_or_topic is not None else existing.book_or_topic
                ),
                "current_chapter": (
                    current_chapter if current_chapter is not None else existing.current_chapter
                ),
                "last_active_at": utc_now(),
            }
        )
        self._sessions[thread_id] = updated
        return updated

    def touch(self, thread_id: str) -> None:
        existing = self._sessions.get(thread_id)
        if existing is not None:
            self._sessions[thread_id] = existing.model_copy(update={"last_active_at": utc_now()})

    def delete(self, thread_id: str) -> bool:
        return self._sessions.pop(thread_id, None) is not None


class FakeStreamingLLM:
    """Fake LLM compatible with LangGraph stream_mode='messages' and structured output."""

    def __init__(
        self,
        *,
        reply: str = "Raft uses randomized election timeouts.",
        delta: MemoryDelta | None = None,
    ) -> None:
        self._reply = reply
        self._delta = delta or MemoryDelta(should_update=False)

    def invoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
        del messages, config
        return AIMessage(content=self._reply)

    def stream(self, messages: list[BaseMessage], config: Any = None):
        del messages, config
        for token in self._reply.split(" "):
            yield AIMessageChunk(content=f"{token} ")

    def with_structured_output(self, schema: type[MemoryDeltaExtraction]) -> RunnableLambda:
        assert schema is MemoryDeltaExtraction
        return RunnableLambda(lambda _msgs: self._delta)


def _make_service(
    *,
    reply: str = "Raft uses randomized election timeouts.",
    delta: MemoryDelta | None = None,
) -> tuple[CompanionService, MemorySaver, InMemoryStore, InMemorySessionRepository]:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="gpt-5.4-mini",
        llm_api_key="sk-test",
    )
    checkpointer = MemorySaver()
    store = InMemoryStore()
    memory_repo = MemoryRepository(store)
    session_repo = InMemorySessionRepository()
    fake_llm = FakeStreamingLLM(reply=reply, delta=delta)

    def llm_factory(_s: Settings, *, model_name: str | None = None, streaming: bool = False):
        del model_name, streaming
        return fake_llm

    graph = build_graph(checkpointer, store, settings=settings, llm_factory=llm_factory)
    service = CompanionService(
        graph=graph,
        checkpointer=checkpointer,
        store=store,
        memory_repo=memory_repo,
        session_repo=session_repo,  # type: ignore[arg-type]
        settings=settings,
        llm_factory=llm_factory,
    )
    return service, checkpointer, store, session_repo


def test_session_crud_and_context_sync() -> None:
    service, _cp, _store, _repo = _make_service()

    session = service.create_session(
        user_id="alice",
        title="DDIA Ch. 9",
        book_or_topic="Designing Data-Intensive Applications",
        current_chapter="Chapter 9",
    )
    assert session.thread_id.startswith("sess_")
    assert len(service.list_sessions("alice")) == 1

    updated = service.update_session_context(
        session.thread_id,
        title="DDIA Ch. 9 — Consensus",
        current_chapter="Chapter 9.3",
        current_concept="Raft Leader Election",
    )
    assert updated.title == "DDIA Ch. 9 — Consensus"
    assert updated.current_chapter == "Chapter 9.3"

    detail = service.get_session_detail(session.thread_id)
    assert detail.session.title == "DDIA Ch. 9 — Consensus"
    assert detail.current_concept == "Raft Leader Election"
    assert detail.messages == []


def test_stream_chat_emits_only_tutor_tokens_and_updates_memory() -> None:
    delta = MemoryDelta(
        should_update=True,
        add_preferred_styles=["analogies"],
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="struggling",
                confusion_details="Unsure why split votes recover.",
            )
        ],
    )
    service, _cp, _store, _repo = _make_service(
        reply="Think of a committee taking a vote.",
        delta=delta,
    )
    session = service.create_session("alice", "DDIA", "DDIA", "Ch. 9")

    events = list(
        service.stream_chat(
            session.thread_id,
            "alice",
            "I prefer analogies and I'm confused by Raft leader election.",
            auto_extract_memory=True,
        )
    )

    token_events = [e for e in events if e.type == "token"]
    done_events = [e for e in events if e.type == "done"]

    assert len(token_events) >= 1
    combined_reply = "".join(e.content or "" for e in token_events).strip()
    assert "committee" in combined_reply
    assert len(done_events) == 1
    assert done_events[0].current_concept == "Raft Leader Election"
    assert done_events[0].memory_updated is True

    detail = service.get_session_detail(session.thread_id)
    assert len(detail.messages) == 2
    assert detail.messages[0].role == "human"
    assert detail.messages[1].role == "ai"
    assert detail.current_concept == "Raft Leader Election"


def test_delete_session_clears_checkpoints_but_preserves_long_term_memory() -> None:
    delta = MemoryDelta(
        should_update=True,
        domain_levels={"distributed_systems": "beginner"},
        topic_updates=[TopicUpdate(topic="Raft", status="struggling", confusion_details="Split votes")],
    )
    service, _cp, _store, _repo = _make_service(delta=delta)
    session = service.create_session("alice", "DDIA", "DDIA", "Ch. 9")

    list(service.stream_chat(session.thread_id, "alice", "Explain Raft"))
    assert len(service.list_topics("alice")) == 1
    assert service.get_profile("alice").domain_levels == {"distributed_systems": "beginner"}

    service.delete_session(session.thread_id)

    with pytest.raises(SessionNotFoundError):
        service.get_session_detail(session.thread_id)

    # Long-term memory (and soft provenance) remains completely intact
    assert service.get_profile("alice").domain_levels == {"distributed_systems": "beginner"}
    assert service.get_profile("alice").last_updated_thread_id == session.thread_id
    topics = service.list_topics("alice")
    assert len(topics) == 1
    assert topics[0].source_thread_ids == [session.thread_id]


def test_manual_extract_memory_now_and_inspector_crud() -> None:
    delta = MemoryDelta(
        should_update=True,
        topic_updates=[
            TopicUpdate(
                topic="Snapshot Isolation",
                status="understood",
                helpful_explanation="Whiteboard photo analogy",
            )
        ],
    )
    service, _cp, _store, _repo = _make_service(delta=delta)
    session = service.create_session("alice", "DDIA", "DDIA", "Ch. 7")

    # Auto extraction off
    events = list(
        service.stream_chat(
            session.thread_id,
            "alice",
            "That whiteboard analogy clicks!",
            auto_extract_memory=False,
        )
    )
    assert events[-1].type == "done"
    assert events[-1].memory_updated is False
    assert service.list_topics("alice") == []

    # Manual extraction
    apply_result = service.extract_memory_now(session.thread_id, "alice")
    assert apply_result.updated is True
    assert apply_result.updated_topic_slugs == ["snapshot-isolation"]
    assert service.get_session_detail(session.thread_id).current_concept == "Snapshot Isolation"

    # Memory inspector pass-throughs
    saved_profile = service.update_profile(
        "alice",
        LearnerProfile(preferred_styles=["diagrams"]),
    )
    assert saved_profile.preferred_styles == ["diagrams"]
    service.reset_profile("alice")
    assert service.get_profile("alice").preferred_styles == []

    saved_topic = service.upsert_topic(
        "alice",
        TopicMemory(slug="paxos", topic="Paxos", status="learning"),
    )
    assert saved_topic.slug == "paxos"
    service.delete_topic("alice", "paxos")
    assert all(t.slug != "paxos" for t in service.list_topics("alice"))
