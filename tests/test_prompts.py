"""Unit tests for Tutor and Memory Extractor prompt builders."""

from datetime import UTC, datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from reading_companion.agent.prompts import (
    build_extractor_messages,
    build_tutor_system_prompt,
    format_book_or_subject,
    select_topics_for_prompt,
)
from reading_companion.models import CompanionState, LearnerProfile, TopicMemory


def _empty_state(**overrides) -> CompanionState:
    base: CompanionState = {
        "messages": [],
        "book_or_topic": "",
        "current_chapter": "",
        "current_concept": "",
    }
    base.update(overrides)
    return base


def test_select_topics_prioritizes_status_then_recency_and_caps_at_15() -> None:
    base = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    topics = [
        # 8 understood (oldest -> newest)
        *[
            TopicMemory(
                slug=f"understood-{i}",
                topic=f"Understood {i}",
                status="understood",
                updated_at=base + timedelta(minutes=i),
            )
            for i in range(8)
        ],
        # 4 learning
        *[
            TopicMemory(
                slug=f"learning-{i}",
                topic=f"Learning {i}",
                status="learning",
                updated_at=base + timedelta(minutes=i),
            )
            for i in range(4)
        ],
        # 10 struggling
        *[
            TopicMemory(
                slug=f"struggling-{i}",
                topic=f"Struggling {i}",
                status="struggling",
                updated_at=base + timedelta(minutes=i),
            )
            for i in range(10)
        ],
    ]

    selected = select_topics_for_prompt(topics)

    assert len(selected) == 15
    assert [t.status for t in selected] == ["struggling"] * 10 + ["learning"] * 4 + ["understood"]
    assert selected[0].slug == "struggling-9"
    assert selected[9].slug == "struggling-0"
    assert selected[10].slug == "learning-3"
    assert selected[14].slug == "understood-7"
    assert select_topics_for_prompt([], limit=15) == []
    assert select_topics_for_prompt(topics, limit=0) == []


def test_format_book_or_subject() -> None:
    assert (
        format_book_or_subject(_empty_state(book_or_topic="DDIA", current_chapter="Chapter 9"))
        == "DDIA — Chapter 9"
    )
    assert format_book_or_subject(_empty_state(book_or_topic="DDIA")) == "DDIA"
    assert format_book_or_subject(_empty_state()) is None


def test_tutor_prompt_omits_empty_sections_for_new_user() -> None:
    prompt = build_tutor_system_prompt(
        _empty_state(book_or_topic="DDIA"),
        LearnerProfile(),
        [],
    )

    assert "## Current Study Session" in prompt
    assert "- Book / Topic: DDIA" in prompt
    assert "Chapter / Section" not in prompt
    assert "Current Concept" not in prompt
    assert "## Learner Profile (Long-Term Memory)" not in prompt
    assert "## Relevant Past Topics (Long-Term Memory)" not in prompt
    assert "## Teaching Guidelines" in prompt


def test_tutor_prompt_renders_profile_and_topics_as_compact_markdown() -> None:
    now = datetime(2026, 12, 22, 20, 0, tzinfo=UTC)
    profile = LearnerProfile(
        domain_levels={"python": "advanced", "distributed_systems": "beginner"},
        preferred_styles=["real-world analogies", "concise explanations"],
        avoid_styles=["formal mathematical proofs"],
        learning_goals=["Build intuition for distributed consensus"],
    )
    topics = [
        TopicMemory(
            slug="raft-leader-election",
            topic="Raft Leader Election",
            book_or_subject="DDIA — Ch. 9",
            status="struggling",
            confusion_details="Confused randomized election timeouts with heartbeats.",
            updated_at=now,
        ),
        TopicMemory(
            slug="snapshot-isolation",
            topic="Snapshot Isolation",
            book_or_subject="DDIA — Ch. 7",
            status="understood",
            helpful_explanation="Photo of a whiteboard at a single moment.",
            updated_at=now - timedelta(hours=1),
        ),
    ]
    state = _empty_state(
        book_or_topic="Designing Data-Intensive Applications",
        current_chapter="Chapter 9: Consistency and Consensus",
        current_concept="Raft Leader Election",
    )

    prompt = build_tutor_system_prompt(state, profile, topics)

    assert "distributed_systems (beginner), python (advanced)" in prompt
    assert "Preferred explanation styles: real-world analogies, concise explanations" in prompt
    assert "Styles to avoid: formal mathematical proofs" in prompt
    assert "Learning goals: Build intuition for distributed consensus" in prompt
    assert (
        "- [STRUGGLING] Raft Leader Election (DDIA — Ch. 9) — Confusion: "
        "Confused randomized election timeouts with heartbeats."
    ) in prompt
    assert (
        "- [UNDERSTOOD] Snapshot Isolation (DDIA — Ch. 7) — What clicked: "
        "Photo of a whiteboard at a single moment."
    ) in prompt
    # Ensure raw internal metadata isn't leaked
    assert "raft-leader-election" not in prompt
    assert "source_thread_ids" not in prompt


def test_extractor_messages_splits_last_6_messages_into_4_prior_and_2_latest() -> None:
    messages = [
        SystemMessage(content="Should be ignored"),
        HumanMessage(content="Turn 0 user (outside 6-message window)"),
        AIMessage(content="Turn 0 ai (outside 6-message window)"),
        HumanMessage(content="Turn 1 user"),
        AIMessage(content="Turn 1 ai"),
        HumanMessage(content="Turn 2 user: try an analogy"),
        AIMessage(content="Turn 2 ai: committee quorum analogy"),
        HumanMessage(content="Turn 3 user: oh that clicks now!"),
        AIMessage(content="Turn 3 ai: great!"),
    ]
    state = _empty_state(
        messages=messages,
        book_or_topic="DDIA",
        current_chapter="Chapter 9",
    )
    profile = LearnerProfile(preferred_styles=["analogies"])
    topics = [TopicMemory(slug="raft-leader-election", topic="Raft Leader Election")]

    built = build_extractor_messages(state, profile, topics)

    assert len(built) == 2
    assert isinstance(built[0], SystemMessage)
    assert isinstance(built[1], HumanMessage)

    human_text = built[1].content
    assert isinstance(human_text, str)
    assert "- Raft Leader Election [struggling]" in human_text
    assert "Preferred explanation styles: analogies" in human_text

    # Turn 0 must be excluded (beyond last 6 dialogue messages)
    assert "Turn 0 user" not in human_text
    assert "Turn 0 ai" not in human_text
    assert "Should be ignored" not in human_text

    prior_section, latest_section = human_text.split("## Latest Turn to Evaluate (last 2 messages)")
    assert "Turn 1 user" in prior_section
    assert "Turn 2 ai: committee quorum analogy" in prior_section
    assert "Turn 3 user" not in prior_section

    assert "User: Turn 3 user: oh that clicks now!" in latest_section
    assert "Assistant: Turn 3 ai: great!" in latest_section
    assert "Turn 2 user" not in latest_section
