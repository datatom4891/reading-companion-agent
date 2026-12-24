"""Unit tests for the Streamlit thin ApiClient (REST + SSE + layering boundary)."""

import ast
import json
from pathlib import Path

import httpx
import pytest

from reading_companion.ui.client import ApiClient, ApiClientError


def test_ui_layer_never_imports_langgraph_openai_or_postgres() -> None:
    """Enforce AGENT.md thin-UI boundary via AST inspection of ui/*.py."""
    forbidden_roots = {
        "langgraph",
        "langchain",
        "langchain_core",
        "langchain_openai",
        "openai",
        "psycopg",
        "psycopg_pool",
    }
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "reading_companion" / "ui"

    for py_file in ui_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots, (
                        f"{py_file.name} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots, (
                    f"{py_file.name} imports from forbidden module {node.module}"
                )


def test_api_client_rest_and_sse_streaming() -> None:
    sse_payload = (
        'event: token\ndata: {"content": "Hello "}\n\n'
        'event: token\ndata: {"content": "world!"}\n\n'
        'event: done\ndata: {"current_concept": "Raft", "memory_updated": true}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/users/alice/sessions" and request.method == "POST":
            body = json.loads(request.content.decode())
            return httpx.Response(
                201,
                json={"thread_id": "sess_1", "user_id": "alice", **body},
            )
        if request.url.path == "/sessions/sess_1/chat" and request.method == "POST":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_payload.encode(),
            )
        if request.url.path == "/sessions/missing":
            return httpx.Response(404, json={"detail": "Study session not found: missing"})
        return httpx.Response(404, json={"detail": "not found"})

    client = ApiClient("http://testserver", transport=httpx.MockTransport(handler))

    assert client.health() is True
    created = client.create_session(
        "alice",
        title="DDIA",
        book_or_topic="Designing Data-Intensive Applications",
    )
    assert created["thread_id"] == "sess_1"

    events = list(
        client.stream_chat(
            "sess_1",
            user_id="alice",
            message="Explain Raft",
            auto_extract_memory=True,
        )
    )
    assert events == [
        {"type": "token", "content": "Hello "},
        {"type": "token", "content": "world!"},
        {"type": "done", "current_concept": "Raft", "memory_updated": True},
    ]

    with pytest.raises(ApiClientError, match="404"):
        client.get_session_detail("missing")


def test_empty_domain_levels_dataframe_works_with_streamlit_data_editor() -> None:
    """Empty domain_levels must use string/object dtype so TextColumn doesn't reject float64."""
    from streamlit.testing.v1 import AppTest

    from reading_companion.ui.app import _df_to_domain_levels, _domain_levels_to_df

    def _script() -> None:
        import streamlit as st

        from reading_companion.ui.app import DOMAIN_LEVEL_OPTIONS, _domain_levels_to_df

        st.data_editor(
            _domain_levels_to_df({}),
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "domain": st.column_config.TextColumn("Domain", required=True),
                "level": st.column_config.SelectboxColumn(
                    "Level",
                    options=DOMAIN_LEVEL_OPTIONS,
                    default="beginner",
                    required=True,
                ),
            },
        )

    at = AppTest.from_function(_script).run()
    assert not at.exception

    populated = _domain_levels_to_df({"python": "advanced", "raft": "beginner"})
    assert _df_to_domain_levels(populated) == {"python": "advanced", "raft": "beginner"}
