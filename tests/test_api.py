"""FastAPI endpoint tests using TestClient and an in-memory CompanionService."""

import json

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from reading_companion.agent.graph import build_graph
from reading_companion.api import create_app
from reading_companion.config import Settings
from reading_companion.models import MemoryDelta, TopicUpdate
from reading_companion.persistence.memory_repo import MemoryRepository
from reading_companion.service import CompanionService
from tests.test_service import FakeStreamingLLM, InMemorySessionRepository


def _build_test_client(
    *,
    reply: str = "Think of Raft like a committee voting for a chair.",
    delta: MemoryDelta | None = None,
) -> TestClient:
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
    return TestClient(create_app(service=service))


def _parse_sse(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_type = ""
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_type = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_str = line.removeprefix("data:").strip()
        if event_type and data_str:
            events.append((event_type, json.loads(data_str)))
    return events


def test_health_and_session_lifecycle_endpoints() -> None:
    with _build_test_client() as client:
        assert client.get("/health").json() == {"status": "ok"}

        # Create session
        create_resp = client.post(
            "/users/alice/sessions",
            json={
                "title": "DDIA Ch. 9",
                "book_or_topic": "Designing Data-Intensive Applications",
                "current_chapter": "Chapter 9",
            },
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        thread_id = created["thread_id"]

        # List sessions
        list_resp = client.get("/users/alice/sessions")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == 1

        # Update session context
        patch_resp = client.patch(
            f"/sessions/{thread_id}",
            json={
                "title": "DDIA Ch. 9 — Consensus",
                "current_concept": "Raft Leader Election",
            },
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["title"] == "DDIA Ch. 9 — Consensus"

        # Get session detail
        detail_resp = client.get(f"/sessions/{thread_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["current_concept"] == "Raft Leader Election"
        assert detail["messages"] == []

        # Delete session
        del_resp = client.delete(f"/sessions/{thread_id}")
        assert del_resp.status_code == 204
        assert client.get(f"/sessions/{thread_id}").status_code == 404


def test_chat_sse_streaming_and_memory_inspector_endpoints() -> None:
    delta = MemoryDelta(
        should_update=True,
        domain_levels={"distributed_systems": "beginner"},
        add_preferred_styles=["real-world analogies"],
        topic_updates=[
            TopicUpdate(
                topic="Raft Leader Election",
                status="struggling",
                confusion_details="Unsure how split votes break.",
            )
        ],
    )

    with _build_test_client(delta=delta) as client:
        session = client.post(
            "/users/alice/sessions",
            json={
                "title": "DDIA Ch. 9",
                "book_or_topic": "DDIA",
                "current_chapter": "Chapter 9",
            },
        ).json()
        thread_id = session["thread_id"]

        # Stream chat via SSE
        chat_resp = client.post(
            f"/sessions/{thread_id}/chat",
            json={
                "user_id": "alice",
                "message": "I'm a beginner in distributed systems; explain Raft.",
                "auto_extract_memory": True,
            },
        )
        assert chat_resp.status_code == 200
        assert chat_resp.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse(chat_resp.text)
        token_text = "".join(data["content"] for ev, data in events if ev == "token")
        done_events = [data for ev, data in events if ev == "done"]

        assert "committee" in token_text
        assert len(done_events) == 1
        assert done_events[0]["current_concept"] == "Raft Leader Election"
        assert done_events[0]["memory_updated"] is True

        # Verify profile & topics via Memory Inspector endpoints
        profile = client.get("/users/alice/memory/profile").json()
        assert profile["domain_levels"] == {"distributed_systems": "beginner"}
        assert profile["preferred_styles"] == ["real-world analogies"]
        assert profile["last_updated_thread_id"] == thread_id

        topics = client.get("/users/alice/memory/topics").json()
        assert len(topics) == 1
        assert topics[0]["slug"] == "raft-leader-election"
        assert topics[0]["source_thread_ids"] == [thread_id]

        # Delete session — long-term memory stays intact
        assert client.delete(f"/sessions/{thread_id}").status_code == 204
        assert len(client.get("/users/alice/memory/topics").json()) == 1

        # Manual profile & topic editing + reset/delete
        profile["avoid_styles"] = ["dense math proofs"]
        put_prof = client.put("/users/alice/memory/profile", json=profile)
        assert put_prof.status_code == 200
        assert put_prof.json()["avoid_styles"] == ["dense math proofs"]

        assert client.delete("/users/alice/memory/profile").status_code == 204
        assert client.get("/users/alice/memory/profile").json()["preferred_styles"] == []

        topic = topics[0]
        topic["status"] = "understood"
        topic["helpful_explanation"] = "Committee quorum analogy"
        put_topic = client.put("/users/alice/memory/topics/raft-leader-election", json=topic)
        assert put_topic.status_code == 200
        assert put_topic.json()["status"] == "understood"

        assert client.delete("/users/alice/memory/topics/raft-leader-election").status_code == 204
        assert client.get("/users/alice/memory/topics").json() == []


def test_manual_extract_memory_endpoint_and_404_handling() -> None:
    delta = MemoryDelta(
        should_update=True,
        add_learning_goals=["Learn consensus algorithms"],
    )

    with _build_test_client(delta=delta) as client:
        assert (
            client.post(
                "/sessions/missing/chat",
                json={"user_id": "alice", "message": "Hi"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/sessions/missing/extract-memory",
                json={"user_id": "alice"},
            ).status_code
            == 404
        )

        session = client.post(
            "/users/alice/sessions",
            json={"title": "DDIA", "book_or_topic": "DDIA"},
        ).json()
        thread_id = session["thread_id"]

        client.post(
            f"/sessions/{thread_id}/chat",
            json={
                "user_id": "alice",
                "message": "My goal is to learn consensus algorithms.",
                "auto_extract_memory": False,
            },
        )
        assert client.get("/users/alice/memory/profile").json()["learning_goals"] == []

        ext_resp = client.post(
            f"/sessions/{thread_id}/extract-memory",
            json={"user_id": "alice"},
        )
        assert ext_resp.status_code == 200
        assert ext_resp.json()["updated"] is True
        assert ext_resp.json()["profile_updated"] is True
        assert client.get("/users/alice/memory/profile").json()["learning_goals"] == [
            "Learn consensus algorithms"
        ]
