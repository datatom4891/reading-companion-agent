"""HTTP and SSE client for communicating with the FastAPI backend.

Intentionally imports only stdlib + httpx (no LangGraph, OpenAI, or PostgreSQL).
"""

import json
from collections.abc import Iterator
from contextlib import suppress
from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""


class ApiClient:
    """Thin synchronous HTTP/SSE client targeting the Reading Companion FastAPI server."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
        )

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.is_success:
            return
        detail = response.text
        with suppress(ValueError):
            body = response.json()
            if isinstance(body, dict) and "detail" in body:
                detail = str(body["detail"])
        raise ApiClientError(f"API error {response.status_code}: {detail}")

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health(self) -> bool:
        try:
            with self._client() as client:
                resp = client.get("/health", timeout=5.0)
            return resp.is_success
        except httpx.HTTPError:
            return False

    # ------------------------------------------------------------------
    # Study Sessions
    # ------------------------------------------------------------------

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        with self._client() as client:
            resp = client.get(f"/users/{user_id}/sessions")
        self._raise_for_status(resp)
        return resp.json()

    def create_session(
        self,
        user_id: str,
        *,
        title: str,
        book_or_topic: str,
        current_chapter: str = "",
    ) -> dict[str, Any]:
        payload = {
            "title": title,
            "book_or_topic": book_or_topic,
            "current_chapter": current_chapter,
        }
        with self._client() as client:
            resp = client.post(f"/users/{user_id}/sessions", json=payload)
        self._raise_for_status(resp)
        return resp.json()

    def get_session_detail(self, thread_id: str) -> dict[str, Any]:
        with self._client() as client:
            resp = client.get(f"/sessions/{thread_id}")
        self._raise_for_status(resp)
        return resp.json()

    def update_session(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        book_or_topic: str | None = None,
        current_chapter: str | None = None,
        current_concept: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if title is not None:
            payload["title"] = title
        if book_or_topic is not None:
            payload["book_or_topic"] = book_or_topic
        if current_chapter is not None:
            payload["current_chapter"] = current_chapter
        if current_concept is not None:
            payload["current_concept"] = current_concept

        with self._client() as client:
            resp = client.patch(f"/sessions/{thread_id}", json=payload)
        self._raise_for_status(resp)
        return resp.json()

    def delete_session(self, thread_id: str) -> None:
        with self._client() as client:
            resp = client.delete(f"/sessions/{thread_id}")
        self._raise_for_status(resp)

    # ------------------------------------------------------------------
    # Chat (SSE) & Manual Memory Extraction
    # ------------------------------------------------------------------

    def stream_chat(
        self,
        thread_id: str,
        *,
        user_id: str,
        message: str,
        auto_extract_memory: bool = True,
        model_name: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream SSE events from POST /sessions/{thread_id}/chat.

        Yields dicts with ``type`` in ``{"token", "done", "error"}`` plus event fields.
        """
        payload: dict[str, Any] = {
            "user_id": user_id,
            "message": message,
            "auto_extract_memory": auto_extract_memory,
        }
        if model_name:
            payload["model_name"] = model_name

        with (
            self._client() as client,
            client.stream("POST", f"/sessions/{thread_id}/chat", json=payload) as resp,
        ):
            if not resp.is_success:
                resp.read()
                self._raise_for_status(resp)

            event_type = ""
            data_lines: list[str] = []

            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line:
                    if event_type and data_lines:
                        data = json.loads("\n".join(data_lines))
                        yield {"type": event_type, **data}
                    event_type = ""
                    data_lines = []
                    continue

                if line.startswith("event:"):
                    event_type = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data_lines.append(line.removeprefix("data:").strip())

            if event_type and data_lines:
                data = json.loads("\n".join(data_lines))
                yield {"type": event_type, **data}

    def extract_memory(
        self,
        thread_id: str,
        *,
        user_id: str,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"user_id": user_id}
        if model_name:
            payload["model_name"] = model_name
        with self._client() as client:
            resp = client.post(f"/sessions/{thread_id}/extract-memory", json=payload)
        self._raise_for_status(resp)
        return resp.json()

    # ------------------------------------------------------------------
    # Long-Term Memory Inspector
    # ------------------------------------------------------------------

    def get_profile(self, user_id: str) -> dict[str, Any]:
        with self._client() as client:
            resp = client.get(f"/users/{user_id}/memory/profile")
        self._raise_for_status(resp)
        return resp.json()

    def update_profile(self, user_id: str, profile: dict[str, Any]) -> dict[str, Any]:
        with self._client() as client:
            resp = client.put(f"/users/{user_id}/memory/profile", json=profile)
        self._raise_for_status(resp)
        return resp.json()

    def reset_profile(self, user_id: str) -> None:
        with self._client() as client:
            resp = client.delete(f"/users/{user_id}/memory/profile")
        self._raise_for_status(resp)

    def list_topics(self, user_id: str) -> list[dict[str, Any]]:
        with self._client() as client:
            resp = client.get(f"/users/{user_id}/memory/topics")
        self._raise_for_status(resp)
        return resp.json()

    def upsert_topic(self, user_id: str, slug: str, topic: dict[str, Any]) -> dict[str, Any]:
        with self._client() as client:
            resp = client.put(f"/users/{user_id}/memory/topics/{slug}", json=topic)
        self._raise_for_status(resp)
        return resp.json()

    def delete_topic(self, user_id: str, slug: str) -> None:
        with self._client() as client:
            resp = client.delete(f"/users/{user_id}/memory/topics/{slug}")
        self._raise_for_status(resp)
