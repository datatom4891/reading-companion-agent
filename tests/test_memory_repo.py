"""Unit tests for MemoryRepository using InMemoryStore."""

from datetime import UTC, datetime, timedelta

from langgraph.store.memory import InMemoryStore

from reading_companion.models import (
    LearnerProfile,
    MemoryDelta,
    TopicMemory,
    TopicUpdate,
)
from reading_companion.persistence.memory_repo import MemoryRepository, slugify


def _make_repo() -> MemoryRepository:
    return MemoryRepository(InMemoryStore())


def test_slugify_normalizes_topic_names() -> None:
    assert slugify("Raft Leader Election") == "raft-leader-election"
    assert slugify("  TCP 3-Way Handshake!  ") == "tcp-3-way-handshake"
    assert slugify("ACID / Snapshot_Isolation") == "acid-snapshot-isolation"
    assert slugify("   ") == "untitled-topic"


def test_profile_get_save_and_reset() -> None:
    repo = _make_repo()

    # Missing profile returns a clean empty default
    initial = repo.get_profile("user_1")
    assert initial.domain_levels == {}
    assert initial.preferred_styles == []
    assert initial.avoid_styles == []
    assert initial.learning_goals == []
    assert initial.last_updated_thread_id is None

    saved = repo.save_profile(
        "user_1",
        LearnerProfile(
            domain_levels={"python": "advanced"},
            preferred_styles=["analogies"],
            avoid_styles=["formal proofs"],
            learning_goals=["master consensus"],
            last_updated_thread_id="sess_1",
        ),
    )
    loaded = repo.get_profile("user_1")
    assert loaded == saved
    assert loaded.domain_levels == {"python": "advanced"}
    assert loaded.last_updated_thread_id == "sess_1"

    repo.reset_profile("user_1")
    after_reset = repo.get_profile("user_1")
    assert after_reset.domain_levels == {}
    assert after_reset.preferred_styles == []


def test_topic_crud_ordering_and_pagination() -> None:
    repo = _make_repo()
    base_time = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)

    # Insert >100 topics to verify pagination beyond BaseStore's default limit=10
    for i in range(105):
        topic = TopicMemory(
            slug=f"topic-{i:03d}",
            topic=f"Topic {i:03d}",
            status="learning",
            updated_at=base_time + timedelta(minutes=i),
        )
        # Write directly to control updated_at ordering deterministically
        repo._store.put(("user_1", "topics"), topic.slug, topic.model_dump(mode="json"))

    all_topics = repo.list_topics("user_1")
    assert len(all_topics) == 105
    assert all_topics[0].slug == "topic-104"
    assert all_topics[-1].slug == "topic-000"

    fetched = repo.get_topic("user_1", "Topic 050")
    assert fetched is not None
    assert fetched.slug == "topic-050"

    repo.delete_topic("user_1", "topic-050")
    assert repo.get_topic("user_1", "topic-050") is None
    assert len(repo.list_topics("user_1")) == 104


def test_user_namespace_isolation() -> None:
    repo = _make_repo()

    repo.save_profile("alice", LearnerProfile(preferred_styles=["visual diagrams"]))
    repo.save_topic("alice", TopicMemory(slug="raft", topic="Raft"))

    assert repo.get_profile("bob").preferred_styles == []
    assert repo.list_topics("bob") == []


def test_apply_delta_noop_when_should_update_is_false() -> None:
    repo = _make_repo()
    delta = MemoryDelta(
        should_update=False,
        domain_levels={"python": "advanced"},
        add_preferred_styles=["analogies"],
        topic_updates=[TopicUpdate(topic="Raft", status="struggling")],
    )

    result = repo.apply_delta("user_1", delta, book_or_subject="DDIA", thread_id="sess_1")

    assert result.updated is False
    assert result.profile_updated is False
    assert result.updated_topic_slugs == []
    assert repo.get_profile("user_1").domain_levels == {}
    assert repo.list_topics("user_1") == []


def test_apply_delta_merges_profile_with_dedup_and_provenance() -> None:
    repo = _make_repo()

    first_delta = MemoryDelta(
        should_update=True,
        domain_levels={"Distributed Systems": "beginner", "Python": "advanced"},
        add_preferred_styles=["Real-world analogies", "concise explanations"],
        add_avoid_styles=["dense math proofs"],
        add_learning_goals=["Understand consensus"],
    )
    res1 = repo.apply_delta("user_1", first_delta, thread_id="sess_1")
    assert res1.updated is True
    assert res1.profile_updated is True

    profile = repo.get_profile("user_1")
    assert profile.domain_levels == {
        "distributed_systems": "beginner",
        "python": "advanced",
    }
    assert profile.preferred_styles == ["Real-world analogies", "concise explanations"]
    assert profile.avoid_styles == ["dense math proofs"]
    assert profile.learning_goals == ["Understand consensus"]
    assert profile.last_updated_thread_id == "sess_1"

    # Re-applying identical values (with different casing/whitespace) is a no-op
    dup_delta = MemoryDelta(
        should_update=True,
        domain_levels={"distributed-systems": "beginner"},
        add_preferred_styles=["  real-world analogies  "],
        add_avoid_styles=["DENSE MATH PROOFS"],
        add_learning_goals=["understand consensus"],
    )
    res2 = repo.apply_delta("user_1", dup_delta, thread_id="sess_2")
    assert res2.updated is False
    assert res2.profile_updated is False
    assert repo.get_profile("user_1").last_updated_thread_id == "sess_1"

    # Updating a domain level or adding a new style updates profile and provenance
    upgrade_delta = MemoryDelta(
        should_update=True,
        domain_levels={"distributed_systems": "intermediate"},
        add_preferred_styles=["Python code examples"],
    )
    res3 = repo.apply_delta("user_1", upgrade_delta, thread_id="sess_3")
    assert res3.updated is True
    assert res3.profile_updated is True
    updated_profile = repo.get_profile("user_1")
    assert updated_profile.domain_levels["distributed_systems"] == "intermediate"
    assert updated_profile.preferred_styles == [
        "Real-world analogies",
        "concise explanations",
        "Python code examples",
    ]
    assert updated_profile.last_updated_thread_id == "sess_3"


def test_apply_delta_enforces_helpful_explanation_gate_and_preserves_confusion() -> None:
    repo = _make_repo()

    # Session 1: struggling — LLM tries to include helpful_explanation, which must be ignored
    struggle_delta = MemoryDelta(
        should_update=True,
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="struggling",
                confusion_details="Confused randomized election timeouts with heartbeats.",
                helpful_explanation="Premature analogy that should be ignored",
            )
        ],
    )
    res1 = repo.apply_delta(
        "user_1",
        struggle_delta,
        book_or_subject="DDIA — Chapter 9",
        thread_id="sess_1",
    )
    assert res1.updated is True
    assert res1.profile_updated is False
    assert res1.updated_topic_slugs == ["raft-leader-election"]

    topic1 = repo.get_topic("user_1", "raft-leader-election")
    assert topic1 is not None
    assert topic1.status == "struggling"
    assert topic1.confusion_details == "Confused randomized election timeouts with heartbeats."
    assert topic1.helpful_explanation is None
    assert topic1.book_or_subject == "DDIA — Chapter 9"
    assert topic1.source_thread_ids == ["sess_1"]
    assert topic1.times_revisited == 1

    # Session 2: breakthrough — status becomes "understood" with helpful_explanation,
    # while original confusion_details is preserved and thread_id is appended
    understood_delta = MemoryDelta(
        should_update=True,
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="understood",
                confusion_details=None,
                helpful_explanation="Committee quorum analogy: >50% majorities must overlap.",
            )
        ],
    )
    res2 = repo.apply_delta(
        "user_1",
        understood_delta,
        book_or_subject="DDIA — Chapter 9",
        thread_id="sess_2",
    )
    assert res2.updated is True
    assert res2.updated_topic_slugs == ["raft-leader-election"]

    topic2 = repo.get_topic("user_1", "raft-leader-election")
    assert topic2 is not None
    assert topic2.status == "understood"
    assert topic2.confusion_details == "Confused randomized election timeouts with heartbeats."
    assert topic2.helpful_explanation == "Committee quorum analogy: >50% majorities must overlap."
    assert topic2.source_thread_ids == ["sess_1", "sess_2"]
    assert topic2.times_revisited == 2

    # Same thread revisiting again does not duplicate thread_id in source_thread_ids
    revisit_delta = MemoryDelta(
        should_update=True,
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="understood",
                helpful_explanation=None,
            )
        ],
    )
    repo.apply_delta("user_1", revisit_delta, thread_id="sess_2")
    topic3 = repo.get_topic("user_1", "raft-leader-election")
    assert topic3 is not None
    assert topic3.source_thread_ids == ["sess_1", "sess_2"]
    assert topic3.times_revisited == 3
    assert topic3.helpful_explanation == "Committee quorum analogy: >50% majorities must overlap."


def test_apply_delta_ignores_helpful_explanation_when_learning() -> None:
    repo = _make_repo()
    delta = MemoryDelta(
        should_update=True,
        topic_updates=[
            TopicUpdate(
                topic="Snapshot Isolation",
                status="learning",
                confusion_details="Still checking write skew edge cases.",
                helpful_explanation="Should not be saved yet",
            )
        ],
    )

    repo.apply_delta("user_1", delta, book_or_subject="DDIA — Ch. 7", thread_id="sess_1")
    topic = repo.get_topic("user_1", "snapshot-isolation")
    assert topic is not None
    assert topic.status == "learning"
    assert topic.helpful_explanation is None
