"""LangGraph StateGraph definition (TutorNode, UpdateMemoryNode, and init_model)."""

import logging
from typing import Any, Literal, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from reading_companion.agent.prompts import (
    build_extractor_messages,
    build_tutor_system_prompt,
    format_book_or_subject,
)
from reading_companion.config import Settings
from reading_companion.models import (
    CompanionState,
    MemoryApplyResult,
    MemoryDelta,
    TopicUpdate,
)
from reading_companion.persistence.memory_repo import MemoryRepository

logger = logging.getLogger(__name__)

DEFAULT_USER_ID = "default_user"


class DomainLevelUpdate(BaseModel):
    """Single domain-to-level pair compatible with OpenAI strict JSON Schema."""

    domain: str
    level: str


class MemoryDeltaExtraction(BaseModel):
    """OpenAI strict-schema-compatible wrapper for LLM MemoryDelta extraction.

    OpenAI's ``json_schema`` strict mode requires ``additionalProperties: false`` on
    every object, which rejects arbitrary ``dict[str, str]`` fields. Representing
    ``domain_levels`` as a list of ``DomainLevelUpdate`` pairs keeps the wire schema
    100% strict-mode compliant while converting cleanly into ``MemoryDelta``.
    """

    should_update: bool = False
    domain_levels: list[DomainLevelUpdate] = Field(default_factory=list)
    add_preferred_styles: list[str] = Field(default_factory=list)
    add_avoid_styles: list[str] = Field(default_factory=list)
    add_learning_goals: list[str] = Field(default_factory=list)
    topic_updates: list[TopicUpdate] = Field(default_factory=list)

    def to_memory_delta(self) -> MemoryDelta:
        return MemoryDelta(
            should_update=self.should_update,
            domain_levels={entry.domain: entry.level for entry in self.domain_levels},
            add_preferred_styles=self.add_preferred_styles,
            add_avoid_styles=self.add_avoid_styles,
            add_learning_goals=self.add_learning_goals,
            topic_updates=self.topic_updates,
        )


class LLMFactory(Protocol):
    """Callable contract for constructing a chat model from Settings."""

    def __call__(
        self,
        settings: Settings,
        *,
        model_name: str | None = None,
        streaming: bool = False,
    ) -> BaseChatModel: ...


def init_model(
    settings: Settings,
    *,
    model_name: str | None = None,
    streaming: bool = False,
) -> BaseChatModel:
    """Instantiate a provider-agnostic chat model from application Settings.

    Uses ``langchain.chat_models.init_chat_model`` when ``langchain`` is installed,
    and otherwise dispatches directly to the configured provider integration package.
    Does not hardcode ``temperature`` so GPT-5 series models use their supported defaults.
    """
    resolved_model = (model_name or settings.llm_model).strip()
    provider = settings.llm_provider
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    base_url = str(settings.llm_url).rstrip("/") if settings.llm_url else None

    kwargs: dict[str, Any] = {}
    if provider in {"openai", "anthropic"}:
        kwargs["streaming"] = streaming
        if api_key:
            kwargs["api_key"] = api_key
    elif provider == "ollama" and base_url:
        kwargs["base_url"] = base_url

    try:
        from langchain.chat_models import init_chat_model
    except ImportError:
        init_chat_model = None

    if init_chat_model is not None:
        return init_chat_model(model=resolved_model, model_provider=provider, **kwargs)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=resolved_model, **kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ImportError(
                "LLM_PROVIDER='anthropic' requires `langchain-anthropic` (run `uv add langchain-anthropic`)."
            ) from exc
        return ChatAnthropic(model=resolved_model, **kwargs)

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ImportError(
                "LLM_PROVIDER='ollama' requires `langchain-ollama` (run `uv add langchain-ollama`)."
            ) from exc
        return ChatOllama(model=resolved_model, **kwargs)

    raise ValueError(f"Unsupported llm_provider: {provider!r}")


class TutorNode:
    """Graph node that injects long-term memory into the system prompt and generates a reply.

    Instances are stateless across requests and safe to share concurrently in FastAPI.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        llm_factory: LLMFactory = init_model,
    ) -> None:
        self._settings = settings
        self._llm_factory = llm_factory

    def __call__(
        self,
        state: CompanionState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ) -> dict[str, Any]:
        configurable = config.get("configurable", {})
        user_id = configurable.get("user_id", DEFAULT_USER_ID)
        model_name = configurable.get("model_name")

        repo = MemoryRepository(store)
        profile = repo.get_profile(user_id)
        topics = repo.list_topics(user_id)

        system_prompt = build_tutor_system_prompt(state, profile, topics)
        llm = self._llm_factory(self._settings, model_name=model_name, streaming=True)
        response = llm.invoke(
            [SystemMessage(content=system_prompt), *state["messages"]],
            config=config,
        )
        return {"messages": [response]}


class UpdateMemoryNode:
    """Graph node that extracts a MemoryDelta from recent turns and merges it into BaseStore.

    Also exposes ``extract_and_apply`` so manual extraction shares identical logic.
    Instances are stateless across requests and safe to share concurrently in FastAPI.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        llm_factory: LLMFactory = init_model,
    ) -> None:
        self._settings = settings
        self._llm_factory = llm_factory

    def extract_and_apply(
        self,
        state: CompanionState,
        config: RunnableConfig,
        store: BaseStore,
    ) -> tuple[MemoryApplyResult, str | None]:
        """Run structured MemoryDelta extraction and persist updates to BaseStore.

        Returns ``(apply_result, latest_extracted_concept)``.
        """
        if not state.get("messages"):
            return MemoryApplyResult(updated=False), None

        configurable = config.get("configurable", {})
        user_id = configurable.get("user_id", DEFAULT_USER_ID)
        thread_id = configurable.get("thread_id")
        model_name = configurable.get("model_name")

        repo = MemoryRepository(store)
        profile = repo.get_profile(user_id)
        topics = repo.list_topics(user_id)

        extractor_messages = build_extractor_messages(state, profile, topics)
        llm = self._llm_factory(self._settings, model_name=model_name, streaming=False)
        structured_llm = llm.with_structured_output(MemoryDeltaExtraction)
        raw_delta = structured_llm.invoke(extractor_messages, config=config)
        if isinstance(raw_delta, MemoryDeltaExtraction):
            delta = raw_delta.to_memory_delta()
        elif isinstance(raw_delta, MemoryDelta):
            delta = raw_delta
        else:
            delta = MemoryDeltaExtraction.model_validate(raw_delta).to_memory_delta()

        result = repo.apply_delta(
            user_id,
            delta,
            book_or_subject=format_book_or_subject(state),
            thread_id=thread_id,
        )

        latest_concept: str | None = None
        if delta.should_update and delta.topic_updates:
            candidate = delta.topic_updates[-1].topic.strip()
            if candidate:
                latest_concept = candidate

        return result, latest_concept

    def __call__(
        self,
        state: CompanionState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ) -> dict[str, Any]:
        try:
            _result, latest_concept = self.extract_and_apply(state, config, store)
        except Exception:
            logger.warning(
                "Memory extraction failed; continuing turn without updating memory.",
                exc_info=True,
            )
            return {}

        if latest_concept:
            return {"current_concept": latest_concept}
        return {}


def route_after_tutor(
    state: CompanionState,
    config: RunnableConfig,
) -> Literal["update_memory", "__end__"]:
    """Route to update_memory when auto_extract_memory is enabled (default True)."""
    del state  # routing depends strictly on runtime config
    configurable = config.get("configurable", {})
    if configurable.get("auto_extract_memory", True):
        return "update_memory"
    return END


def build_graph(
    checkpointer: BaseCheckpointSaver | None,
    store: BaseStore | None,
    *,
    settings: Settings,
    llm_factory: LLMFactory = init_model,
) -> CompiledStateGraph:
    """Build and compile the two-node Reading Companion LangGraph workflow."""
    tutor_node = TutorNode(settings, llm_factory=llm_factory)
    update_memory_node = UpdateMemoryNode(settings, llm_factory=llm_factory)

    builder = StateGraph(CompanionState)
    builder.add_node("tutor", tutor_node)
    builder.add_node("update_memory", update_memory_node)

    builder.add_edge(START, "tutor")
    builder.add_conditional_edges(
        "tutor",
        route_after_tutor,
        {"update_memory": "update_memory", END: END},
    )
    builder.add_edge("update_memory", END)

    return builder.compile(checkpointer=checkpointer, store=store)
