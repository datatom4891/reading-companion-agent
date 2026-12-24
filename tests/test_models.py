"""Unit tests for domain models and LangGraph state definitions."""

from datetime import UTC, datetime

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph
from pydantic import ValidationError

from reading_companion.models import (
    ChatEvent,
    ChatMessage,
    CompanionState,
    LearnerProfile,
    MemoryApplyResult,
    MemoryDelta,
    SessionDetail,
    StudySession,
    TopicMemory,
    TopicUpdate,
)


def test_companion_state_works_with_langgraph_add_messages() -> None:
    def echo_node(state: CompanionState) -> dict:
        return {"messages": [AIMessage(content=f"Studying {state['book_or_topic']}")]}

    builder = StateGraph(CompanionState)
    builder.add_node("echo", echo_node)
    builder.set_entry_point("echo")
    builder.set_finish_point("echo")
    graph = builder.compile()

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Explain Raft")],
            "book_or_topic": "DDIA",
            "current_chapter": "Chapter 9",
            "current_concept": "Raft Leader Election",
        }
    )

    assert len(result["messages"]) == 2
    assert isinstance(result["messages"][0], HumanMessage)
    assert isinstance(result["messages"][1], AIMessage)
    assert result["messages"][1].content == "Studying DDIA"
    assert result["current_chapter"] == "Chapter 9"
    assert result["current_concept"] == "Raft Leader Election"


def test_learner_profile_defaults_and_json_roundtrip() -> None:
    now = datetime(2026, 12, 22, 20, 15, tzinfo=UTC)
    first = LearnerProfile(updated_at=now)
    second = LearnerProfile(updated_at=now)

    # Ensure default factories do not share mutable containers across instances
    first.preferred_styles.append("analogies")
    first.domain_levels["python"] = "advanced"
    assert second.preferred_styles == []
    assert second.domain_levels == {}
    assert second.avoid_styles == []
    assert second.learning_goals == []
    assert second.last_updated_thread_id is None

    # JSON round-trip (simulating PostgresStore JSONB serialization)
    first.last_updated_thread_id = "sess_9f3c2a1b"
    payload = first.model_dump(mode="json")
    restored = LearnerProfile.model_validate(payload)
    assert restored == first
    assert restored.updated_at == now


def test_topic_memory_defaults_status_validation_and_json_roundtrip() -> None:
    now = datetime(2026, 12, 22, 20, 15, tzinfo=UTC)
    topic = TopicMemory(
        slug="raft-leader-election",
        topic="Raft Leader Election",
        book_or_subject="DDIA — Ch. 9",
        confusion_details="Unsure why split votes resolve.",
        source_thread_ids=["sess_9f3c2a1b"],
        updated_at=now,
    )

    assert topic.status == "struggling"
    assert topic.helpful_explanation is None
    assert topic.times_revisited == 1

    restored = TopicMemory.model_validate(topic.model_dump(mode="json"))
    assert restored == topic

    with pytest.raises(ValidationError):
        TopicMemory(
            slug="raft",
            topic="Raft",
            status="mastered",  # type: ignore[arg-type]
            updated_at=now,
        )


def test_memory_delta_and_topic_update_defaults_and_validation() -> None:
    noop = MemoryDelta()
    assert noop.should_update is False
    assert noop.domain_levels == {}
    assert noop.add_preferred_styles == []
    assert noop.add_avoid_styles == []
    assert noop.add_learning_goals == []
    assert noop.topic_updates == []

    delta = MemoryDelta(
        should_update=True,
        domain_levels={"distributed_systems": "beginner"},
        add_preferred_styles=["real-world analogies"],
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="understood",
                helpful_explanation="Committee quorum analogy",
            )
        ],
    )
    restored = MemoryDelta.model_validate_json(delta.model_dump_json())
    assert restored == delta
    assert restored.topic_updates[0].confusion_details is None

    with pytest.raises(ValidationError):
        TopicUpdate(topic="Raft", status="invalid")  # type: ignore[arg-type]


def test_study_session_and_session_detail_roundtrip() -> None:
    created = datetime(2026, 12, 22, 19, 45, tzinfo=UTC)
    active = datetime(2026, 12, 22, 20, 22, tzinfo=UTC)

    session = StudySession(
        thread_id="sess_9f3c2a1b",
        user_id="default_user",
        title="DDIA — Ch. 9 Consensus",
        book_or_topic="Designing Data-Intensive Applications",
        created_at=created,
        last_active_at=active,
    )
    assert session.current_chapter == ""

    detail = SessionDetail(
        session=session,
        current_concept="Raft Leader Election",
        messages=[
            ChatMessage(role="human", content="Why randomized timeouts?"),
            ChatMessage(role="ai", content="To break symmetry during split votes."),
        ],
    )

    restored = SessionDetail.model_validate(detail.model_dump(mode="json"))
    assert restored == detail

    with pytest.raises(ValidationError):
        ChatMessage(role="system", content="not allowed")  # type: ignore[arg-type]


def test_memory_apply_result_defaults() -> None:
    empty = MemoryApplyResult()
    assert empty.updated is False
    assert empty.profile_updated is False
    assert empty.updated_topic_slugs == []

    result = MemoryApplyResult(
        updated=True,
        profile_updated=True,
        updated_topic_slugs=["raft-leader-election"],
    )
    assert MemoryApplyResult.model_validate(result.model_dump(mode="json")) == result


def test_default_utc_timestamps_and_times_revisited_bound() -> None:
    profile = LearnerProfile()
    topic = TopicMemory(slug="raft", topic="Raft")
    session = StudySession(
        thread_id="sess_1",
        user_id="default_user",
        title="DDIA",
        book_or_topic="DDIA",
    )

    assert profile.updated_at.tzinfo == UTC
    assert topic.updated_at.tzinfo == UTC
    assert session.created_at.tzinfo == UTC
    assert session.last_active_at.tzinfo == UTC

    with pytest.raises(ValidationError):
        TopicMemory(slug="raft", topic="Raft", times_revisited=0)


def test_chat_event_variants_and_validation() -> None:
    token_event = ChatEvent(type="token", content="Hello ")
    done_event = ChatEvent(
        type="done",
        current_concept="Raft Leader Election",
        memory_updated=True,
    )
    error_event = ChatEvent(type="error", detail="Upstream timeout")

    assert token_event.content == "Hello "
    assert done_event.memory_updated is True
    assert error_event.detail == "Upstream timeout"

    with pytest.raises(ValidationError):
        ChatEvent(type="ping")  # type: ignore[arg-type]
