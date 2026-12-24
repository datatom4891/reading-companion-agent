"""Unit tests for the LangGraph workflow using MemorySaver and InMemoryStore."""

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from reading_companion.agent import graph as graph_module
from reading_companion.agent.graph import (
    DomainLevelUpdate,
    MemoryDeltaExtraction,
    UpdateMemoryNode,
    build_graph,
    init_model,
)
from reading_companion.config import Settings
from reading_companion.models import MemoryDelta, TopicUpdate
from reading_companion.persistence.memory_repo import MemoryRepository


class FakeChatModel:
    """Minimal fake chat model recording calls for tutor and structured extraction."""

    def __init__(
        self,
        *,
        tutor_replies: list[str] | None = None,
        deltas: list[MemoryDelta | Exception] | None = None,
    ) -> None:
        self._tutor_replies = list(tutor_replies or ["Here is a clear explanation."])
        self._deltas = list(deltas or [MemoryDelta(should_update=False)])
        self.tutor_calls: list[list[BaseMessage]] = []
        self.extractor_calls: list[list[BaseMessage]] = []

    def invoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
        del config
        self.tutor_calls.append(list(messages))
        text = self._tutor_replies.pop(0) if len(self._tutor_replies) > 1 else self._tutor_replies[0]
        return AIMessage(content=text)

    def stream(self, messages: list[BaseMessage], config: Any = None) -> Iterator[AIMessageChunk]:
        del config
        self.tutor_calls.append(list(messages))
        text = self._tutor_replies.pop(0) if len(self._tutor_replies) > 1 else self._tutor_replies[0]
        for word in text.split(" "):
            yield AIMessageChunk(content=f"{word} ")

    def with_structured_output(self, schema: type[MemoryDeltaExtraction]) -> RunnableLambda:
        assert schema is MemoryDeltaExtraction

        def _extract(messages: list[BaseMessage]) -> MemoryDelta:
            self.extractor_calls.append(list(messages))
            next_item = self._deltas.pop(0) if len(self._deltas) > 1 else self._deltas[0]
            if isinstance(next_item, Exception):
                raise next_item
            return next_item

        return RunnableLambda(_extract)


def _test_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "openai",
        "llm_model": "gpt-5.4-mini",
        "llm_api_key": "sk-test-key",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_graph_runs_tutor_and_update_memory_and_updates_current_concept() -> None:
    checkpointer = MemorySaver()
    store = InMemoryStore()
    settings = _test_settings()

    fake_llm = FakeChatModel(
        tutor_replies=["Think of Raft votes like a committee needing a majority."],
        deltas=[
            MemoryDelta(
                should_update=True,
                domain_levels={"distributed_systems": "beginner"},
                add_preferred_styles=["real-world analogies"],
                topic_updates=[
                    TopicUpdate(
                        topic="Raft Leader Election",
                        status="struggling",
                        confusion_details="Unsure why split votes resolve with randomized timeouts.",
                    )
                ],
            )
        ],
    )

    def factory(_settings: Settings, *, model_name: str | None = None, streaming: bool = False):
        del model_name, streaming
        return fake_llm

    graph = build_graph(checkpointer, store, settings=settings, llm_factory=factory)
    config = {"configurable": {"thread_id": "sess_1", "user_id": "alice"}}

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="I'm new to distributed systems and confused by Raft timeouts.")],
            "book_or_topic": "DDIA",
            "current_chapter": "Chapter 9",
            "current_concept": "",
        },
        config=config,
    )

    assert len(result["messages"]) == 2
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["current_concept"] == "Raft Leader Election"

    repo = MemoryRepository(store)
    profile = repo.get_profile("alice")
    assert profile.domain_levels == {"distributed_systems": "beginner"}
    assert profile.preferred_styles == ["real-world analogies"]
    assert profile.last_updated_thread_id == "sess_1"

    topic = repo.get_topic("alice", "raft-leader-election")
    assert topic is not None
    assert topic.status == "struggling"
    assert topic.book_or_subject == "DDIA — Chapter 9"
    assert topic.source_thread_ids == ["sess_1"]


def test_cross_thread_long_term_memory_recall_and_breakthrough() -> None:
    checkpointer = MemorySaver()
    store = InMemoryStore()
    settings = _test_settings()

    fake_llm = FakeChatModel(
        tutor_replies=[
            "Let's use a committee quorum analogy for Raft.",
            "Glad the committee quorum analogy clicked!",
        ],
        deltas=[
            MemoryDelta(
                should_update=True,
                add_preferred_styles=["analogies"],
                topic_updates=[
                    TopicUpdate(
                        topic="Raft Leader Election",
                        status="struggling",
                        confusion_details="Confused split votes with heartbeats.",
                    )
                ],
            ),
            MemoryDelta(
                should_update=True,
                topic_updates=[
                    TopicUpdate(
                        topic="Raft Leader Election",
                        status="understood",
                        helpful_explanation="Committee quorum analogy: majorities overlap.",
                    )
                ],
            ),
        ],
    )

    graph = build_graph(
        checkpointer,
        store,
        settings=settings,
        llm_factory=lambda _s, *, model_name=None, streaming=False: fake_llm,
    )

    # Session 1: reveal preference + confusion
    graph.invoke(
        {
            "messages": [HumanMessage(content="Explain Raft with analogies, I'm confused.")],
            "book_or_topic": "DDIA",
            "current_chapter": "Chapter 9",
            "current_concept": "",
        },
        config={"configurable": {"thread_id": "sess_1", "user_id": "alice"}},
    )

    # Session 2: brand-new thread_id for same user_id — must inject Session 1 long-term memory
    result_s2 = graph.invoke(
        {
            "messages": [HumanMessage(content="Oh, that committee quorum analogy makes sense now!")],
            "book_or_topic": "DDIA",
            "current_chapter": "Chapter 9",
            "current_concept": "",
        },
        config={"configurable": {"thread_id": "sess_2", "user_id": "alice"}},
    )

    # Short-term history in Session 2 is isolated (only Session 2's 2 messages)
    assert len(result_s2["messages"]) == 2

    # Session 2's tutor system prompt received Session 1's long-term memory
    session_2_system_prompt = fake_llm.tutor_calls[1][0].content
    assert isinstance(session_2_system_prompt, str)
    assert "Preferred explanation styles: analogies" in session_2_system_prompt
    assert "[STRUGGLING] Raft Leader Election" in session_2_system_prompt

    # Topic transitioned to understood across threads with original confusion preserved
    topic = MemoryRepository(store).get_topic("alice", "raft-leader-election")
    assert topic is not None
    assert topic.status == "understood"
    assert topic.confusion_details == "Confused split votes with heartbeats."
    assert topic.helpful_explanation == "Committee quorum analogy: majorities overlap."
    assert topic.source_thread_ids == ["sess_1", "sess_2"]
    assert topic.times_revisited == 2


def test_auto_extract_memory_false_skips_node_and_manual_extraction_works() -> None:
    checkpointer = MemorySaver()
    store = InMemoryStore()
    settings = _test_settings()

    fake_llm = FakeChatModel(
        tutor_replies=["Quick answer without extraction."],
        deltas=[
            MemoryDelta(
                should_update=True,
                add_learning_goals=["Master distributed consensus"],
            )
        ],
    )
    def factory(_s: Settings, *, model_name: str | None = None, streaming: bool = False):
        del model_name, streaming
        return fake_llm
    graph = build_graph(checkpointer, store, settings=settings, llm_factory=factory)
    config = {
        "configurable": {
            "thread_id": "sess_manual",
            "user_id": "alice",
            "auto_extract_memory": False,
        }
    }

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="My goal is to master distributed consensus.")],
            "book_or_topic": "DDIA",
            "current_chapter": "Chapter 9",
            "current_concept": "",
        },
        config=config,
    )

    assert len(fake_llm.extractor_calls) == 0
    assert MemoryRepository(store).get_profile("alice").learning_goals == []

    # Manual extraction via shared UpdateMemoryNode.extract_and_apply
    updater = UpdateMemoryNode(settings, llm_factory=factory)
    apply_result, latest_concept = updater.extract_and_apply(result, config, store)

    assert apply_result.updated is True
    assert apply_result.profile_updated is True
    assert latest_concept is None
    assert MemoryRepository(store).get_profile("alice").learning_goals == [
        "Master distributed consensus"
    ]


def test_update_memory_failure_does_not_crash_chat_turn() -> None:
    checkpointer = MemorySaver()
    store = InMemoryStore()
    settings = _test_settings()

    fake_llm = FakeChatModel(
        tutor_replies=["Your answer still arrives safely."],
        deltas=[RuntimeError("Transient LLM outage")],
    )
    graph = build_graph(
        checkpointer,
        store,
        settings=settings,
        llm_factory=lambda _s, *, model_name=None, streaming=False: fake_llm,
    )
    config = {"configurable": {"thread_id": "sess_err", "user_id": "alice"}}

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Explain Paxos")],
            "book_or_topic": "DDIA",
            "current_chapter": "Chapter 9",
            "current_concept": "Consensus",
        },
        config=config,
    )

    assert result["messages"][-1].content == "Your answer still arrives safely."
    assert result["current_concept"] == "Consensus"
    assert MemoryRepository(store).list_topics("alice") == []


def test_init_model_openai_uses_api_key_without_leaking_ollama_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_chat_openai(**kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    import langchain_openai

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", fake_chat_openai)

    settings = _test_settings(
        llm_provider="openai",
        llm_model="gpt-5.4-mini",
        llm_api_key="sk-secret-value",
        llm_url="http://localhost:11434",
    )

    init_model(settings, model_name="gpt-5.4-mini", streaming=True)

    assert captured == {
        "model": "gpt-5.4-mini",
        "streaming": True,
        "api_key": "sk-secret-value",
    }
    assert "base_url" not in captured
    assert "temperature" not in captured


def test_init_model_passes_streaming_and_model_override_to_factory() -> None:
    checkpointer = MemorySaver()
    store = InMemoryStore()
    settings = _test_settings()
    fake_llm = FakeChatModel()
    seen_calls: list[tuple[str | None, bool]] = []

    def recording_factory(
        _settings: Settings,
        *,
        model_name: str | None = None,
        streaming: bool = False,
    ) -> FakeChatModel:
        seen_calls.append((model_name, streaming))
        return fake_llm

    graph = build_graph(checkpointer, store, settings=settings, llm_factory=recording_factory)
    graph.invoke(
        {
            "messages": [HumanMessage(content="Hello")],
            "book_or_topic": "DDIA",
            "current_chapter": "",
            "current_concept": "",
        },
        config={
            "configurable": {
                "thread_id": "sess_cfg",
                "user_id": "alice",
                "model_name": "gpt-5.4",
            }
        },
    )

    assert seen_calls == [("gpt-5.4", True), ("gpt-5.4", False)]
    # Keep module imported cleanly
    assert graph_module.DEFAULT_USER_ID == "default_user"


def test_memory_delta_extraction_schema_is_openai_strict_compliant() -> None:
    """Every object node in OpenAI's strict JSON schema must set additionalProperties=False."""
    from openai.lib._pydantic import to_strict_json_schema

    schema = to_strict_json_schema(MemoryDeltaExtraction)

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False, f"Non-strict object node: {node}"
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(schema)

    converted = MemoryDeltaExtraction(
        should_update=True,
        domain_levels=[DomainLevelUpdate(domain="python", level="advanced")],
    ).to_memory_delta()
    assert converted.domain_levels == {"python": "advanced"}
