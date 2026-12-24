"""FastAPI application, lifespan management, and REST/SSE endpoints."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from reading_companion.agent.graph import DEFAULT_USER_ID, build_graph
from reading_companion.config import get_settings
from reading_companion.models import (
    ChatEvent,
    LearnerProfile,
    MemoryApplyResult,
    SessionDetail,
    StudySession,
    TopicMemory,
)
from reading_companion.persistence.db import create_persistence_bundle
from reading_companion.service import CompanionService, SessionNotFoundError


class CreateSessionRequest(BaseModel):
    title: str = Field(min_length=1)
    book_or_topic: str = Field(min_length=1)
    current_chapter: str = ""


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    book_or_topic: str | None = None
    current_chapter: str | None = None
    current_concept: str | None = None


class ChatRequest(BaseModel):
    user_id: str = Field(default=DEFAULT_USER_ID, min_length=1)
    message: str = Field(min_length=1)
    auto_extract_memory: bool = True
    model_name: str | None = None


class ExtractMemoryRequest(BaseModel):
    user_id: str = Field(default=DEFAULT_USER_ID, min_length=1)
    model_name: str | None = None


def _format_sse(event: ChatEvent) -> str:
    if event.type == "token":
        payload = {"content": event.content or ""}
    elif event.type == "done":
        payload = {
            "current_concept": event.current_concept or "",
            "memory_updated": bool(event.memory_updated),
        }
    else:
        payload = {"detail": event.detail or "Unknown error"}
    return f"event: {event.type}\ndata: {json.dumps(payload)}\n\n"


def get_service(request: Request) -> CompanionService:
    return request.app.state.service


ServiceDep = Annotated[CompanionService, Depends(get_service)]


def create_app(service: CompanionService | None = None) -> FastAPI:
    """Create the FastAPI application, wiring PostgreSQL persistence in lifespan by default."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
            app.state.bundle = None
            yield
            return

        settings = get_settings()
        bundle = create_persistence_bundle(settings)
        try:
            graph = build_graph(bundle.checkpointer, bundle.store, settings=settings)
            app.state.bundle = bundle
            app.state.service = CompanionService(
                graph=graph,
                checkpointer=bundle.checkpointer,
                store=bundle.store,
                memory_repo=bundle.memory_repo,
                session_repo=bundle.session_repo,
                settings=settings,
            )
            yield
        finally:
            bundle.close()

    app = FastAPI(
        title="Personal Reading & Learning Companion API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is not None:
            try:
                with bundle.pool.connection() as conn, conn.cursor() as cur:
                    cur.execute("SELECT 1")
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Database unavailable: {exc}",
                ) from exc
        return {"status": "ok"}

    # ------------------------------------------------------------------
    # Study Sessions
    # ------------------------------------------------------------------

    @app.get("/users/{user_id}/sessions", response_model=list[StudySession])
    def list_sessions(user_id: str, svc: ServiceDep) -> list[StudySession]:
        return svc.list_sessions(user_id)

    @app.post(
        "/users/{user_id}/sessions",
        response_model=StudySession,
        status_code=status.HTTP_201_CREATED,
    )
    def create_session(
        user_id: str,
        payload: CreateSessionRequest,
        svc: ServiceDep,
    ) -> StudySession:
        return svc.create_session(
            user_id=user_id,
            title=payload.title,
            book_or_topic=payload.book_or_topic,
            current_chapter=payload.current_chapter,
        )

    @app.get("/sessions/{thread_id}", response_model=SessionDetail)
    def get_session(thread_id: str, svc: ServiceDep) -> SessionDetail:
        try:
            return svc.get_session_detail(thread_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.patch("/sessions/{thread_id}", response_model=StudySession)
    def update_session(
        thread_id: str,
        payload: UpdateSessionRequest,
        svc: ServiceDep,
    ) -> StudySession:
        try:
            return svc.update_session_context(
                thread_id,
                title=payload.title,
                book_or_topic=payload.book_or_topic,
                current_chapter=payload.current_chapter,
                current_concept=payload.current_concept,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.delete("/sessions/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_session(thread_id: str, svc: ServiceDep) -> Response:
        try:
            svc.delete_session(thread_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # ------------------------------------------------------------------
    # Chat (SSE) & Manual Memory Extraction
    # ------------------------------------------------------------------

    @app.post("/sessions/{thread_id}/chat")
    def chat_stream(
        thread_id: str,
        payload: ChatRequest,
        svc: ServiceDep,
    ) -> StreamingResponse:
        # Validate session existence upfront so missing threads return HTTP 404 cleanly
        try:
            svc.get_session_detail(thread_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        def event_stream() -> Iterator[str]:
            for event in svc.stream_chat(
                thread_id=thread_id,
                user_id=payload.user_id,
                message=payload.message,
                auto_extract_memory=payload.auto_extract_memory,
                model_name=payload.model_name,
            ):
                yield _format_sse(event)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/sessions/{thread_id}/extract-memory", response_model=MemoryApplyResult)
    def extract_memory(
        thread_id: str,
        payload: ExtractMemoryRequest,
        svc: ServiceDep,
    ) -> MemoryApplyResult:
        try:
            return svc.extract_memory_now(
                thread_id=thread_id,
                user_id=payload.user_id,
                model_name=payload.model_name,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Long-Term Memory Inspector
    # ------------------------------------------------------------------

    @app.get("/users/{user_id}/memory/profile", response_model=LearnerProfile)
    def get_profile(user_id: str, svc: ServiceDep) -> LearnerProfile:
        return svc.get_profile(user_id)

    @app.put("/users/{user_id}/memory/profile", response_model=LearnerProfile)
    def update_profile(
        user_id: str,
        profile: LearnerProfile,
        svc: ServiceDep,
    ) -> LearnerProfile:
        return svc.update_profile(user_id, profile)

    @app.delete("/users/{user_id}/memory/profile", status_code=status.HTTP_204_NO_CONTENT)
    def reset_profile(user_id: str, svc: ServiceDep) -> Response:
        svc.reset_profile(user_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/users/{user_id}/memory/topics", response_model=list[TopicMemory])
    def list_topics(user_id: str, svc: ServiceDep) -> list[TopicMemory]:
        return svc.list_topics(user_id)

    @app.put("/users/{user_id}/memory/topics/{slug}", response_model=TopicMemory)
    def upsert_topic(
        user_id: str,
        slug: str,
        topic: TopicMemory,
        svc: ServiceDep,
    ) -> TopicMemory:
        return svc.upsert_topic(user_id, topic.model_copy(update={"slug": slug}))

    @app.delete("/users/{user_id}/memory/topics/{slug}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_topic(user_id: str, slug: str, svc: ServiceDep) -> Response:
        svc.delete_topic(user_id, slug)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()
