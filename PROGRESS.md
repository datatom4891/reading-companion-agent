# Implementation Progress — Personal Reading / Learning Companion

Track implementation milestones for `01-reading-companion/`. Update checkboxes as each milestone is implemented and verified.

---

## Milestone 0: System Design & Project Shell
- [x] Finalize domain models ([DOMAIN_MODELS.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/DOMAIN_MODELS.md))
- [x] Finalize All-PostgreSQL persistence layer ([PERSISTENCE_LAYER.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/PERSISTENCE_LAYER.md))
- [x] Finalize LangGraph workflow & prompts ([WORKFLOW_AND_PROMPTS.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/WORKFLOW_AND_PROMPTS.md))
- [x] Finalize `CompanionService`, FastAPI & Streamlit UI design ([API_AND_UI.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/API_AND_UI.md))
- [x] Generate project shell, `pyproject.toml`, `.env.example`, and stub modules

---

## Milestone 1: Environment, Config & Domain Models
- [x] Run `uv sync` to install dependencies into `.venv`
- [x] Create local PostgreSQL database (`createdb reading_companion`) and local `.env` from `.env.example`
- [x] Implement `src/reading_companion/config.py` (`Settings` loading `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_URL`, `DATABASE_URL`, `API_BASE_URL`)
- [x] Implement `src/reading_companion/models.py`:
  - [x] `CompanionState` (`TypedDict` with `add_messages`)
  - [x] `LearnerProfile` (with `last_updated_thread_id`)
  - [x] `TopicMemory` (with `source_thread_ids`)
  - [x] `TopicUpdate` & `MemoryDelta`
  - [x] `StudySession`
  - [x] Helper DTOs (`MemoryApplyResult`, `SessionDetail`, `ChatEvent`)

---

## Milestone 2: Persistence Layer
- [x] Implement `src/reading_companion/persistence/db.py`:
  - [x] Shared `psycopg_pool.ConnectionPool` (`autocommit=True`, `prepare_threshold=0`, `row_factory=dict_row`)
  - [x] `PersistenceBundle` initializing `PostgresSaver`, `PostgresStore`, `MemoryRepository`, and `SessionRepository`
- [x] Implement `src/reading_companion/persistence/memory_repo.py` (`MemoryRepository` over `BaseStore`):
  - [x] `get_profile`, `save_profile`, `reset_profile`
  - [x] `list_topics`, `get_topic`, `save_topic`, `delete_topic`
  - [x] Deterministic `apply_delta(...)` (slugify, dedupe, `helpful_explanation` gating, preserve `confusion_details`, stamp provenance & UTC timestamps)
- [x] Implement `src/reading_companion/persistence/session_repo.py` (`SessionRepository`):
  - [x] `setup` (`sessions` table + `idx_sessions_user_active` index)
  - [x] `create`, `get`, `list_by_user`, `update_context`, `touch`, `delete`
- [x] Write & pass unit tests in `tests/test_memory_repo.py` (using `InMemoryStore`) and `tests/test_session_repo.py`

---

## Milestone 3: LangGraph Agent & Prompts
- [x] Implement `src/reading_companion/agent/prompts.py`:
  - [x] Topic prioritization & 15-topic cap helper (`struggling` → `learning` → recent `understood`)
  - [x] Compact Markdown Tutor System Prompt builder (omits empty sections cleanly)
  - [x] Memory Extractor prompt builder with last-6-messages split (`4 prior context` + `2 latest turn`) and existing topic names
- [x] Implement `src/reading_companion/agent/graph.py`:
  - [x] `TutorNode` callable class (provider-agnostic `init_model`, streaming enabled, no hardcoded unsupported `temperature`)
  - [x] `route_after_tutor` conditional edge (`auto_extract_memory`, default `True`)
  - [x] `UpdateMemoryNode` callable class (`with_structured_output(MemoryDelta)`, fail-safe `try/except`, auto-updates `current_concept`)
  - [x] Reusable manual extraction helper (`UpdateMemoryNode.extract_and_apply`) shared with `CompanionService`
  - [x] `build_graph(checkpointer, store)` factory
- [x] Write & pass unit tests in `tests/test_graph.py` (using `MemorySaver`, `InMemoryStore`, and mocked LLM)

---

## Milestone 4: Service Layer (`CompanionService`)
- [x] Implement `src/reading_companion/service.py`:
  - [x] Session lifecycle (`create_session`, `list_sessions`, `get_session_detail`, `update_session_context` syncing `graph.update_state`, `delete_session` removing thread checkpoints + session row while preserving `PostgresStore`)
  - [x] Chat & extraction (`stream_chat` filtering `"tutor"` tokens + touching `last_active_at` + emitting `done`, `extract_memory_now`)
  - [x] Memory Inspector pass-throughs (`get_profile`, `update_profile`, `reset_profile`, `list_topics`, `upsert_topic`, `delete_topic`)
- [x] Write & pass unit tests in `tests/test_service.py`

---

## Milestone 5: FastAPI Backend
- [x] Implement `src/reading_companion/api.py`:
  - [x] `lifespan` context manager managing `ConnectionPool` startup/setup and clean shutdown
  - [x] Health endpoint (`GET /health`)
  - [x] Session endpoints (`GET/POST /users/{user_id}/sessions`, `GET/PATCH/DELETE /sessions/{thread_id}`)
  - [x] Streaming chat SSE endpoint (`POST /sessions/{thread_id}/chat`) and manual extraction (`POST /sessions/{thread_id}/extract-memory`)
  - [x] Memory Inspector endpoints (`GET/PUT/DELETE /users/{user_id}/memory/profile`, `GET /users/{user_id}/memory/topics`, `PUT/DELETE /users/{user_id}/memory/topics/{slug}`)
- [x] Write & pass endpoint tests in `tests/test_api.py` (using FastAPI `TestClient`)

---

## Milestone 6: Streamlit Thin UI
- [x] Implement `src/reading_companion/ui/client.py` (`httpx` `ApiClient` for REST + SSE parsing)
- [x] Implement `src/reading_companion/ui/app.py`:
  - [x] Sidebar: `user_id`, `model_name` (`gpt-5.4-mini`), `auto_extract_memory` toggle
  - [x] Sidebar: "+ New Study Session" form, clickable session list, delete action
  - [x] Sidebar: Live Memory Inspector (Profile tab + Topics tab with status badges, edit/delete, and `source_thread_ids` navigation / archived fallback)
  - [x] Main pane: Active session context bar (inline edit + manual extract button when auto-extract is off) and streaming chat window (`st.write_stream`)
- [x] Write & pass thin-client & layering boundary tests in `tests/test_ui_client.py`

---

## Milestone 7: End-to-End & PostgreSQL Verification
- [x] Write & pass `tests/test_postgres_integration.py` against local PostgreSQL (`PostgresSaver`, `PostgresStore`, `SessionRepository`, FastAPI `lifespan`, restart persistence, session deletion preserving long-term memory)
- [x] Run FastAPI (`uvicorn`) + Streamlit locally and verify end-to-end flow with live LLM:
  - [x] Session 1: reveal background, style preference, and confusion → verify `LearnerProfile` & `TopicMemory` appear in Memory Inspector
  - [x] Session 1 breakthrough: confirm understanding → verify `status` flips to `"understood"`, `helpful_explanation` populates, and `confusion_details` is preserved
  - [x] Session 2 (new `thread_id`): verify companion adapts immediately using long-term memory from Session 1
  - [x] Delete Session 1: verify checkpoints & session row are removed while long-term memory remains intact
- [x] Update `PROJECT_IDEAS.md` checklist item #1 once verified
