"""CompanionService orchestration layer between API and agent/persistence."""

import logging
from collections.abc import Iterator, Sequence
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from reading_companion.agent.graph import LLMFactory, UpdateMemoryNode, init_model
from reading_companion.config import Settings
from reading_companion.models import (
    ChatEvent,
    ChatMessage,
    CompanionState,
    LearnerProfile,
    MemoryApplyResult,
    SessionDetail,
    StudySession,
    TopicMemory,
    utc_now,
)
from reading_companion.persistence.memory_repo import MemoryRepository
from reading_companion.persistence.session_repo import SessionRepository

logger = logging.getLogger(__name__)


class SessionNotFoundError(LookupError):
    """Raised when a requested study session thread_id does not exist."""

    def __init__(self, thread_id: str) -> None:
        super().__init__(f"Study session not found: {thread_id}")
        self.thread_id = thread_id


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return "" if content is None else str(content)


def _to_chat_messages(messages: Sequence[AnyMessage]) -> list[ChatMessage]:
    converted: list[ChatMessage] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            converted.append(ChatMessage(role="human", content=_extract_text_content(msg.content)))
        elif isinstance(msg, AIMessage):
            converted.append(ChatMessage(role="ai", content=_extract_text_content(msg.content)))
    return converted


class CompanionService:
    """Single business-orchestration boundary over LangGraph, Checkpointer, Store, and Sessions."""

    def __init__(
        self,
        *,
        graph: CompiledStateGraph,
        checkpointer: BaseCheckpointSaver,
        store: BaseStore,
        memory_repo: MemoryRepository,
        session_repo: SessionRepository,
        settings: Settings,
        llm_factory: LLMFactory = init_model,
    ) -> None:
        self._graph = graph
        self._checkpointer = checkpointer
        self._store = store
        self._memory_repo = memory_repo
        self._session_repo = session_repo
        self._settings = settings
        self._memory_updater = UpdateMemoryNode(settings, llm_factory=llm_factory)

    @staticmethod
    def _build_config(
        thread_id: str,
        user_id: str,
        *,
        auto_extract_memory: bool = True,
        model_name: str | None = None,
    ) -> RunnableConfig:
        configurable: dict[str, Any] = {
            "thread_id": thread_id,
            "user_id": user_id,
            "auto_extract_memory": auto_extract_memory,
        }
        if model_name and model_name.strip():
            configurable["model_name"] = model_name.strip()
        return {"configurable": configurable}

    def _memory_fingerprint(self, user_id: str) -> tuple[Any, ...]:
        """Deterministic snapshot of a user's long-term memory for change detection."""
        profile = self._memory_repo.get_profile(user_id)
        topics = self._memory_repo.list_topics(user_id)
        profile_sig = (
            tuple(sorted(profile.domain_levels.items())),
            tuple(profile.preferred_styles),
            tuple(profile.avoid_styles),
            tuple(profile.learning_goals),
            profile.last_updated_thread_id,
        )
        topics_sig = tuple(
            sorted(
                (
                    topic.slug,
                    topic.status,
                    topic.confusion_details,
                    topic.helpful_explanation,
                    topic.times_revisited,
                    tuple(topic.source_thread_ids),
                )
                for topic in topics
            )
        )
        return (profile_sig, topics_sig)

    def _get_state_values(self, thread_id: str, user_id: str) -> dict[str, Any]:
        snapshot = self._graph.get_state(self._build_config(thread_id, user_id))
        if snapshot is None or not snapshot.values:
            return {}
        return dict(snapshot.values)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def create_session(
        self,
        user_id: str,
        title: str,
        book_or_topic: str,
        current_chapter: str = "",
    ) -> StudySession:
        now = utc_now()
        session = StudySession(
            thread_id=f"sess_{uuid4().hex[:8]}",
            user_id=user_id.strip(),
            title=title.strip(),
            book_or_topic=book_or_topic.strip(),
            current_chapter=current_chapter.strip(),
            created_at=now,
            last_active_at=now,
        )
        return self._session_repo.create(session)

    def list_sessions(self, user_id: str) -> list[StudySession]:
        return self._session_repo.list_by_user(user_id)

    def get_session_detail(self, thread_id: str) -> SessionDetail:
        session = self._session_repo.get(thread_id)
        if session is None:
            raise SessionNotFoundError(thread_id)

        values = self._get_state_values(thread_id, session.user_id)
        messages = _to_chat_messages(values.get("messages", []))
        current_concept = str(values.get("current_concept") or "")
        return SessionDetail(
            session=session,
            current_concept=current_concept,
            messages=messages,
        )

    def update_session_context(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        book_or_topic: str | None = None,
        current_chapter: str | None = None,
        current_concept: str | None = None,
    ) -> StudySession:
        existing = self._session_repo.get(thread_id)
        if existing is None:
            raise SessionNotFoundError(thread_id)

        updated = self._session_repo.update_context(
            thread_id,
            title=title.strip() if title is not None else None,
            book_or_topic=book_or_topic.strip() if book_or_topic is not None else None,
            current_chapter=current_chapter.strip() if current_chapter is not None else None,
        )
        if updated is None:
            raise SessionNotFoundError(thread_id)

        state_patch: dict[str, Any] = {}
        if book_or_topic is not None:
            state_patch["book_or_topic"] = updated.book_or_topic
        if current_chapter is not None:
            state_patch["current_chapter"] = updated.current_chapter
        if current_concept is not None:
            state_patch["current_concept"] = current_concept.strip()

        if state_patch:
            # Ensure required non-message context keys are present even on a brand-new thread
            current_values = self._get_state_values(thread_id, updated.user_id)
            merged_state = {
                "book_or_topic": current_values.get("book_or_topic", updated.book_or_topic),
                "current_chapter": current_values.get("current_chapter", updated.current_chapter),
                "current_concept": current_values.get("current_concept", ""),
                **state_patch,
            }
            self._graph.update_state(
                self._build_config(thread_id, updated.user_id),
                merged_state,
            )

        return updated

    def delete_session(self, thread_id: str) -> None:
        """Delete short-term thread checkpoints and session row; preserve long-term memory."""
        existing = self._session_repo.get(thread_id)
        if existing is None:
            raise SessionNotFoundError(thread_id)

        self._checkpointer.delete_thread(thread_id)
        self._session_repo.delete(thread_id)

    # ------------------------------------------------------------------
    # Chat & memory extraction
    # ------------------------------------------------------------------

    def stream_chat(
        self,
        thread_id: str,
        user_id: str,
        message: str,
        *,
        auto_extract_memory: bool = True,
        model_name: str | None = None,
    ) -> Iterator[ChatEvent]:
        """Stream tutor tokens for a turn, then emit a final done event with updated state."""
        session = self._session_repo.get(thread_id)
        if session is None:
            raise SessionNotFoundError(thread_id)

        run_config = self._build_config(
            thread_id,
            user_id,
            auto_extract_memory=auto_extract_memory,
            model_name=model_name,
        )
        existing_values = self._get_state_values(thread_id, user_id)
        before_fingerprint = self._memory_fingerprint(user_id)

        input_state: CompanionState = {
            "messages": [HumanMessage(content=message)],
            "book_or_topic": session.book_or_topic,
            "current_chapter": session.current_chapter,
            "current_concept": str(existing_values.get("current_concept") or ""),
        }

        try:
            for message_chunk, metadata in self._graph.stream(
                input_state,
                config=run_config,
                stream_mode="messages",
            ):
                if metadata.get("langgraph_node") != "tutor":
                    continue
                text = _extract_text_content(getattr(message_chunk, "content", None))
                if text:
                    yield ChatEvent(type="token", content=text)

            self._session_repo.touch(thread_id)
            updated_values = self._get_state_values(thread_id, user_id)
            after_fingerprint = self._memory_fingerprint(user_id)

            yield ChatEvent(
                type="done",
                current_concept=str(updated_values.get("current_concept") or ""),
                memory_updated=after_fingerprint != before_fingerprint,
            )
        except Exception as exc:
            logger.exception("Chat streaming failed for thread_id=%s", thread_id)
            yield ChatEvent(type="error", detail=str(exc))

    def extract_memory_now(
        self,
        thread_id: str,
        user_id: str,
        *,
        model_name: str | None = None,
    ) -> MemoryApplyResult:
        """Manually run memory extraction against the active thread's state."""
        session = self._session_repo.get(thread_id)
        if session is None:
            raise SessionNotFoundError(thread_id)

        run_config = self._build_config(
            thread_id,
            user_id,
            auto_extract_memory=False,
            model_name=model_name,
        )
        values = self._get_state_values(thread_id, user_id)
        state: CompanionState = {
            "messages": list(values.get("messages", [])),
            "book_or_topic": str(values.get("book_or_topic") or session.book_or_topic),
            "current_chapter": str(values.get("current_chapter") or session.current_chapter),
            "current_concept": str(values.get("current_concept") or ""),
        }

        result, latest_concept = self._memory_updater.extract_and_apply(
            state,
            run_config,
            self._store,
        )
        if latest_concept:
            self._graph.update_state(run_config, {"current_concept": latest_concept})
        return result

    # ------------------------------------------------------------------
    # Long-term memory inspector pass-throughs
    # ------------------------------------------------------------------

    def get_profile(self, user_id: str) -> LearnerProfile:
        return self._memory_repo.get_profile(user_id)

    def update_profile(self, user_id: str, profile: LearnerProfile) -> LearnerProfile:
        return self._memory_repo.save_profile(user_id, profile)

    def reset_profile(self, user_id: str) -> None:
        self._memory_repo.reset_profile(user_id)

    def list_topics(self, user_id: str) -> list[TopicMemory]:
        return self._memory_repo.list_topics(user_id)

    def upsert_topic(self, user_id: str, topic: TopicMemory) -> TopicMemory:
        return self._memory_repo.save_topic(user_id, topic)

    def delete_topic(self, user_id: str, slug: str) -> None:
        self._memory_repo.delete_topic(user_id, slug)
