"""Integration tests against local PostgreSQL (PostgresSaver, PostgresStore, SessionRepository)."""

from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.runnables import RunnableLambda

from reading_companion.agent.graph import MemoryDeltaExtraction, build_graph
from reading_companion.config import Settings
from reading_companion.models import MemoryDelta, TopicUpdate
from reading_companion.persistence.db import create_persistence_bundle
from reading_companion.service import CompanionService, SessionNotFoundError


class ScriptedLLM:
    """Deterministic LLM for testing real PostgreSQL persistence without live OpenAI calls."""

    def __init__(self, *, reply: str, delta: MemoryDelta) -> None:
        self._reply = reply
        self._delta = delta
        self.seen_system_prompts: list[str] = []

    def invoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
        del config
        if messages:
            self.seen_system_prompts.append(str(messages[0].content))
        return AIMessage(content=self._reply)

    def stream(self, messages: list[BaseMessage], config: Any = None):
        del config
        if messages:
            self.seen_system_prompts.append(str(messages[0].content))
        for word in self._reply.split(" "):
            yield AIMessageChunk(content=f"{word} ")

    def with_structured_output(self, schema: type[MemoryDeltaExtraction]) -> RunnableLambda:
        assert schema is MemoryDeltaExtraction
        return RunnableLambda(lambda _msgs: self._delta)


@pytest.mark.integration
def test_postgres_restart_persistence_cross_session_recall_and_session_deletion() -> None:
    """Verify full persistence across fresh pools, cross-session recall, and safe deletion."""
    settings = Settings()
    user_id = f"pg_test_{uuid4().hex[:8]}"
    created_thread_ids: list[str] = []

    # ------------------------------------------------------------------
    # Phase 1: Session 1 — reveal preferences & confusion (Pool 1)
    # ------------------------------------------------------------------
    delta_1 = MemoryDelta(
        should_update=True,
        domain_levels={"distributed_systems": "beginner"},
        add_preferred_styles=["real-world analogies"],
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="struggling",
                confusion_details="Confused randomized election timeouts with heartbeats.",
            )
        ],
    )
    llm_1 = ScriptedLLM(
        reply="Think of Raft elections like a committee picking a chair.",
        delta=delta_1,
    )

    bundle_1 = create_persistence_bundle(settings)
    try:
        graph_1 = build_graph(
            bundle_1.checkpointer,
            bundle_1.store,
            settings=settings,
            llm_factory=lambda _s, *, model_name=None, streaming=False: llm_1,
        )
        service_1 = CompanionService(
            graph=graph_1,
            checkpointer=bundle_1.checkpointer,
            store=bundle_1.store,
            memory_repo=bundle_1.memory_repo,
            session_repo=bundle_1.session_repo,
            settings=settings,
            llm_factory=lambda _s, *, model_name=None, streaming=False: llm_1,
        )

        sess_1 = service_1.create_session(
            user_id=user_id,
            title="DDIA — Ch. 9 Session 1",
            book_or_topic="Designing Data-Intensive Applications",
            current_chapter="Chapter 9: Consensus",
        )
        created_thread_ids.append(sess_1.thread_id)

        events_1 = list(
            service_1.stream_chat(
                sess_1.thread_id,
                user_id,
                "I'm a beginner in distributed systems and confused by Raft timeouts.",
                auto_extract_memory=True,
            )
        )
        assert events_1[-1].type == "done"
        assert events_1[-1].current_concept == "Raft Leader Election"
        assert events_1[-1].memory_updated is True
    finally:
        bundle_1.close()

    # ------------------------------------------------------------------
    # Phase 2: Fresh ConnectionPool (simulating app restart) + Session 2
    # ------------------------------------------------------------------
    delta_2 = MemoryDelta(
        should_update=True,
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="understood",
                helpful_explanation="Committee quorum analogy: >50% majorities overlap.",
            )
        ],
    )
    llm_2 = ScriptedLLM(
        reply="Awesome—glad the committee quorum analogy clicked!",
        delta=delta_2,
    )

    bundle_2 = create_persistence_bundle(settings)
    try:
        graph_2 = build_graph(
            bundle_2.checkpointer,
            bundle_2.store,
            settings=settings,
            llm_factory=lambda _s, *, model_name=None, streaming=False: llm_2,
        )
        service_2 = CompanionService(
            graph=graph_2,
            checkpointer=bundle_2.checkpointer,
            store=bundle_2.store,
            memory_repo=bundle_2.memory_repo,
            session_repo=bundle_2.session_repo,
            settings=settings,
            llm_factory=lambda _s, *, model_name=None, streaming=False: llm_2,
        )

        # Verify Session 1 survived restart in PostgreSQL
        reloaded_1 = service_2.get_session_detail(sess_1.thread_id)
        assert len(reloaded_1.messages) == 2
        assert reloaded_1.current_concept == "Raft Leader Election"

        # Create Session 2 (new thread_id) and verify long-term memory recall
        sess_2 = service_2.create_session(
            user_id=user_id,
            title="DDIA — Ch. 9 Session 2",
            book_or_topic="Designing Data-Intensive Applications",
            current_chapter="Chapter 9: Consensus",
        )
        created_thread_ids.append(sess_2.thread_id)

        events_2 = list(
            service_2.stream_chat(
                sess_2.thread_id,
                user_id,
                "Oh, that committee quorum analogy makes total sense now!",
                auto_extract_memory=True,
            )
        )
        assert events_2[-1].type == "done"
        assert events_2[-1].memory_updated is True

        # Session 2's tutor system prompt received Session 1's long-term memory from PostgresStore
        assert llm_2.seen_system_prompts
        assert "Preferred explanation styles: real-world analogies" in llm_2.seen_system_prompts[0]
        assert "[STRUGGLING] Raft Leader Election" in llm_2.seen_system_prompts[0]

        # Verify topic transitioned cleanly in PostgresStore
        topics = service_2.list_topics(user_id)
        assert len(topics) == 1
        raft = topics[0]
        assert raft.status == "understood"
        assert raft.confusion_details == "Confused randomized election timeouts with heartbeats."
        assert raft.helpful_explanation == "Committee quorum analogy: >50% majorities overlap."
        assert raft.source_thread_ids == [sess_1.thread_id, sess_2.thread_id]
        assert raft.times_revisited == 2

        # Delete Session 1: removes sessions row + PostgresSaver checkpoints, keeps PostgresStore
        service_2.delete_session(sess_1.thread_id)
        created_thread_ids.remove(sess_1.thread_id)

        with pytest.raises(SessionNotFoundError):
            service_2.get_session_detail(sess_1.thread_id)

        # Verify checkpoints for sess_1 are actually gone from PostgresSaver
        deleted_snapshot = graph_2.get_state(
            {"configurable": {"thread_id": sess_1.thread_id, "user_id": user_id}}
        )
        assert not deleted_snapshot.values

        # Long-term memory & soft provenance in PostgresStore are untouched
        profile_after = service_2.get_profile(user_id)
        assert profile_after.domain_levels == {"distributed_systems": "beginner"}
        assert profile_after.last_updated_thread_id == sess_1.thread_id
        topics_after = service_2.list_topics(user_id)
        assert len(topics_after) == 1
        assert topics_after[0].source_thread_ids == [sess_1.thread_id, sess_2.thread_id]
    finally:
        # Clean up isolated test data from local PostgreSQL
        for tid in created_thread_ids:
            bundle_2.checkpointer.delete_thread(tid)
            bundle_2.session_repo.delete(tid)
        bundle_2.memory_repo.reset_profile(user_id)
        for topic in bundle_2.memory_repo.list_topics(user_id):
            bundle_2.memory_repo.delete_topic(user_id, topic.slug)
        bundle_2.close()


@pytest.mark.integration
def test_fastapi_lifespan_connects_to_postgres_and_passes_health() -> None:
    """Verify FastAPI lifespan initializes PersistenceBundle against real PostgreSQL."""
    from fastapi.testclient import TestClient

    from reading_companion.api import create_app

    user_id = f"pg_api_{uuid4().hex[:8]}"
    created_tid: str | None = None

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}

        resp = client.post(
            f"/users/{user_id}/sessions",
            json={
                "title": "Postgres Health Session",
                "book_or_topic": "DDIA",
                "current_chapter": "Chapter 1",
            },
        )
        assert resp.status_code == 201
        created_tid = resp.json()["thread_id"]

        listed = client.get(f"/users/{user_id}/sessions").json()
        assert len(listed) == 1
        assert listed[0]["thread_id"] == created_tid

        assert client.delete(f"/sessions/{created_tid}").status_code == 204
        assert client.get(f"/users/{user_id}/sessions").json() == []
