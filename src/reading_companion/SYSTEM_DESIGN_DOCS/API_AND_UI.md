# Service Layer, FastAPI, Streamlit UI & Project Structure — Personal Reading / Learning Companion

Authoritative service, API, UI, and layout specification for **Project 1: Personal Reading / Learning Companion** (`01-reading-companion/`). Complements [DOMAIN_MODELS.md](./DOMAIN_MODELS.md), [PERSISTENCE_LAYER.md](./PERSISTENCE_LAYER.md), and [WORKFLOW_AND_PROMPTS.md](./WORKFLOW_AND_PROMPTS.md) and serves as a shared reference for both human developers and coding agents.

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    User(["User"]) --> ST["Streamlit Thin UI\n(ui/app.py)"]
    ST --> Client["ApiClient (httpx)\n(ui/client.py)"]
    Client -->|"REST JSON + SSE"| API["FastAPI App + lifespan\n(api.py)"]
    API --> Service["CompanionService\n(service.py)"]
    Service --> Graph["LangGraph Agent\n(agent/graph.py)"]
    Service --> MemRepo["MemoryRepository\n(persistence/memory_repo.py)"]
    Service --> SessRepo["SessionRepository\n(persistence/session_repo.py)"]
    Graph --> Saver["PostgresSaver"]
    Graph --> Store["PostgresStore"]
    MemRepo --> Store
    Saver --> PG[("PostgreSQL\nreading_companion")]
    Store --> PG
    SessRepo --> PG
```

**Separation of concerns:**
- **Streamlit (`ui/`)** never imports LangGraph, OpenAI, or PostgreSQL. It communicates exclusively with FastAPI over HTTP/SSE via `ApiClient`.
- **FastAPI (`api.py`)** handles HTTP validation, SSE framing, dependency wiring, and `ConnectionPool` lifecycle (`lifespan`). It delegates all business logic to `CompanionService`.
- **`CompanionService` (`service.py`)** is the single orchestration boundary over the compiled LangGraph agent, `PostgresSaver`, `MemoryRepository`, and `SessionRepository`.

---

## 2. Service Layer — `CompanionService`

`CompanionService` holds references to `graph`, `checkpointer` (`PostgresSaver`), `memory_repo` (`MemoryRepository`), `session_repo` (`SessionRepository`), and default `model_name`.

### 2.1 Session Operations
- `create_session(user_id: str, title: str, book_or_topic: str, current_chapter: str = "") -> StudySession`
  - Generates a unique `thread_id` (e.g., `sess_<uuid8>`), stamps UTC `created_at` / `last_active_at`, and persists via `session_repo.create(...)`.
- `list_sessions(user_id: str) -> list[StudySession]`
  - Returns all past sessions for the user sorted by `last_active_at DESC`.
- `get_session_detail(thread_id: str) -> SessionDetail`
  - Fetches `StudySession` from `session_repo` and reads the latest `CompanionState` (`messages`, `current_concept`) from `graph.get_state(...)` in `PostgresSaver`.
- `update_session_context(thread_id: str, *, title: str | None = None, book_or_topic: str | None = None, current_chapter: str | None = None, current_concept: str | None = None) -> StudySession`
  - Updates `sessions` metadata via `session_repo.update_context(...)` and syncs reading context (`book_or_topic`, `current_chapter`, `current_concept`) into the LangGraph thread state via `graph.update_state(...)`.
- `delete_session(thread_id: str) -> None`
  - Calls `checkpointer.delete_thread(thread_id)` and `session_repo.delete(thread_id)`. Leaves `PostgresStore` long-term memory (including soft provenance `thread_id` references) untouched.

### 2.2 Chat & Memory Extraction Operations
- `stream_chat(thread_id: str, user_id: str, message: str, *, auto_extract_memory: bool = True, model_name: str | None = None) -> Iterator[ChatEvent]`
  - Loads `StudySession` to ensure `book_or_topic` and `current_chapter` are passed on turn input.
  - Streams tokens from `graph.stream(..., stream_mode="messages")`, yielding `ChatEvent(type="token", content=...)` strictly for chunks emitted by the `"tutor"` node.
  - Once the graph run finishes (including `update_memory` when `auto_extract_memory=True`), calls `session_repo.touch(thread_id)`, reads updated `current_concept` from `graph.get_state(...)`, and yields `ChatEvent(type="done", current_concept=..., memory_updated=...)`.
- `extract_memory_now(thread_id: str, user_id: str, *, model_name: str | None = None) -> MemoryApplyResult`
  - Runs the shared memory extraction helper against the thread's latest state and applies any delta to `PostgresStore` (used when `auto_extract_memory=False`).

### 2.3 Long-Term Memory Inspector Operations
- `get_profile(user_id: str) -> LearnerProfile`
- `update_profile(user_id: str, profile: LearnerProfile) -> LearnerProfile`
- `reset_profile(user_id: str) -> None`
- `list_topics(user_id: str) -> list[TopicMemory]`
- `upsert_topic(user_id: str, topic: TopicMemory) -> TopicMemory`
- `delete_topic(user_id: str, slug: str) -> None`

---

## 3. FastAPI Backend (`api.py`)

### 3.1 Lifespan & Concurrency
- Uses FastAPI's `lifespan` context manager to:
  1. Open the shared `psycopg_pool.ConnectionPool` (`autocommit=True`, `prepare_threshold=0`, `row_factory=dict_row`).
  2. Call `checkpointer.setup()`, `store.setup()`, and `session_repo.setup()`.
  3. Compile the LangGraph agent and attach `CompanionService` to `app.state.service`.
  4. Close the pool cleanly on shutdown.
- Route handlers and SSE generators are regular synchronous `def` functions so FastAPI executes them on its worker threadpool cleanly alongside synchronous `psycopg_pool`, `PostgresSaver`, and `PostgresStore`.

### 3.2 REST & SSE Endpoints

| Method & Path | Purpose | Response |
|---|---|---|
| `GET /health` | Liveness and DB readiness check | `{"status": "ok"}` |
| `GET /users/{user_id}/sessions` | List past study sessions (`last_active_at DESC`) | `list[StudySession]` |
| `POST /users/{user_id}/sessions` | Create a new study session | `StudySession` (`201`) |
| `GET /sessions/{thread_id}` | Fetch session metadata + chat history + `current_concept` | `SessionDetail` |
| `PATCH /sessions/{thread_id}` | Update `title`, `book_or_topic`, `current_chapter`, or `current_concept` | `StudySession` |
| `DELETE /sessions/{thread_id}` | Delete `sessions` row + `PostgresSaver` checkpoints (preserves long-term memory) | `204 No Content` |
| `POST /sessions/{thread_id}/chat` | Send a user message and stream tutor tokens via SSE | `text/event-stream` |
| `POST /sessions/{thread_id}/extract-memory` | Trigger manual memory extraction for the active thread | `MemoryApplyResult` |
| `GET /users/{user_id}/memory/profile` | Retrieve `LearnerProfile` | `LearnerProfile` |
| `PUT /users/{user_id}/memory/profile` | Update `LearnerProfile` manually from inspector | `LearnerProfile` |
| `DELETE /users/{user_id}/memory/profile` | Reset `LearnerProfile` to empty defaults | `204 No Content` |
| `GET /users/{user_id}/memory/topics` | List all `TopicMemory` records for the user | `list[TopicMemory]` |
| `PUT /users/{user_id}/memory/topics/{slug}` | Edit a `TopicMemory` record manually | `TopicMemory` |
| `DELETE /users/{user_id}/memory/topics/{slug}` | Delete a single `TopicMemory` record | `204 No Content` |

### 3.3 SSE Event Contract (`POST /sessions/{thread_id}/chat`)
Request body:
```json
{
  "user_id": "default_user",
  "message": "Why does Raft need randomized election timeouts?",
  "auto_extract_memory": true,
  "model_name": "gpt-5.4-mini"
}
```

Streamed SSE events:
```text
event: token
data: {"content": "Think of two people "}

event: token
data: {"content": "trying to talk at the exact same moment..."}

event: done
data: {"current_concept": "Raft Leader Election", "memory_updated": true}
```

On error:
```text
event: error
data: {"detail": "Error description"}
```

---

## 4. Streamlit Thin Client (`ui/client.py` + `ui/app.py`)

### 4.1 `ApiClient` (`ui/client.py`)
- Thin `httpx` wrapper targeting `API_BASE_URL` (default `http://localhost:8000`).
- Provides typed helper methods mirroring the REST endpoints plus an SSE stream parser (`stream_chat(...)`) yielding text chunks for `st.write_stream(...)` and returning the final `done` payload.

### 4.2 UI Layout (`ui/app.py`)
- **Sidebar:**
  1. **Settings:** `user_id` (default `"default_user"`), OpenAI model (`gpt-5.4-mini`), and `auto_extract_memory` toggle (default `True`).
  2. **Study Sessions:**
     - `"+ New Study Session"` form (`title`, `book_or_topic`, `current_chapter`).
     - Clickable list of past sessions (most recent first) to switch/resume threads, with a delete button per session.
  3. **Live Memory Inspector (2 tabs):**
     - **Profile:** Displays `domain_levels`, `preferred_styles`, `avoid_styles`, `learning_goals`, and `last_updated_thread_id`, with inline edit/save and reset buttons.
     - **Topics:** Displays `TopicMemory` cards with status badges (`[STRUGGLING]`, `[LEARNING]`, `[UNDERSTOOD]`), `confusion_details`, `helpful_explanation`, `times_revisited`, and provenance `source_thread_ids` (clickable if the session still exists; labeled *"archived session"* if deleted), plus edit/delete controls.
- **Main Pane:**
  1. **Session Context Bar:** Displays `book_or_topic`, `current_chapter`, and `current_concept` with inline editing (`PATCH /sessions/{thread_id}`), plus a manual *"Extract memories now"* button when `auto_extract_memory` is toggled off.
  2. **Chat Window:** Renders checkpointed history from `GET /sessions/{thread_id}`, streams new replies live via `st.write_stream(...)`, and reruns on `done` so `current_concept` and the Memory Inspector update immediately.

---

## 5. Project Directory Structure

```text
01-reading-companion/
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
├── src/
│   └── reading_companion/
│       ├── SYSTEM_DESIGN_DOCS/
│       │   ├── DOMAIN_MODELS.md
│       │   ├── PERSISTENCE_LAYER.md
│       │   ├── WORKFLOW_AND_PROMPTS.md
│       │   └── API_AND_UI.md
│       ├── __init__.py
│       ├── config.py
│       ├── models.py
│       ├── persistence/
│       │   ├── __init__.py
│       │   ├── db.py
│       │   ├── memory_repo.py
│       │   └── session_repo.py
│       ├── agent/
│       │   ├── __init__.py
│       │   ├── prompts.py
│       │   └── graph.py
│       ├── service.py
│       ├── api.py
│       └── ui/
│           ├── __init__.py
│           ├── client.py
│           └── app.py
└── tests/
    ├── test_memory_repo.py
    ├── test_graph.py
    ├── test_api.py
    └── test_postgres_integration.py
```

---

## 6. Dependencies & Running Locally

- **Backend & Agent:** `langgraph`, `langgraph-checkpoint-postgres`, `psycopg[binary]`, `psycopg-pool`, `langchain-core`, `langchain-openai`, `pydantic`, `python-dotenv`, `fastapi`, `uvicorn[standard]`
- **Frontend:** `streamlit`, `httpx`
- **Dev / Tests:** `pytest`
- **Local processes (2 terminals):**
  1. API: `uv run uvicorn reading_companion.api:app --reload --port 8000`
  2. UI: `uv run streamlit run src/reading_companion/ui/app.py`
