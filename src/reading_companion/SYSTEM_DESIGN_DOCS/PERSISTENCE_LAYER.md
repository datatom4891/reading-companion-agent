# Persistence Layer — Personal Reading / Learning Companion

Authoritative persistence specification for **Project 1: Personal Reading / Learning Companion** (`01-reading-companion/`). Complements [DOMAIN_MODELS.md](./DOMAIN_MODELS.md) and serves as a shared reference for both human developers and coding agents.

---

## 1. Architecture Overview

All persistence lives inside a **single dedicated local PostgreSQL database** (default database name: `reading_companion`, configured via `DATABASE_URL`) accessed through one shared, thread-safe `psycopg_pool.ConnectionPool`.

```mermaid
flowchart TD
    UI["Streamlit Thin UI (ui/app.py)"] -->|"HTTP / SSE"| API["FastAPI App + lifespan (api.py)"]
    API --> Service["CompanionService (service.py)"]
    Service --> Graph["Compiled LangGraph Agent"]
    Service --> SessionRepo["SessionRepository"]
    Service --> MemRepo["MemoryRepository (typed facade)"]

    Graph -->|"short-term thread state"| Saver["PostgresSaver (Checkpointer)"]
    Graph -->|"injected store: BaseStore"| MemRepo
    MemRepo -->|"BaseStore API (get/put/search/delete)"| Store["PostgresStore (BaseStore)"]

    Service -->|"delete_session()"| SessionRepo
    Service -->|"delete_session()"| Saver

    Saver --> Pool["psycopg_pool.ConnectionPool\n(autocommit=True, row_factory=dict_row)"]
    Store --> Pool
    SessionRepo --> Pool

    Pool --> PG[("PostgreSQL DB: reading_companion\n• checkpoints / checkpoint_blobs / checkpoint_writes\n• store (JSONB)\n• sessions")]
```

| Layer | Class / Package | Owned Tables | Responsibility |
|---|---|---|---|
| Connection pool | `psycopg_pool.ConnectionPool` | — | Thread-safe connection pooling shared across all persistence components |
| Short-term memory | `PostgresSaver` (`langgraph-checkpoint-postgres`) | `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` | Persists `CompanionState` snapshots per `thread_id` |
| Long-term agent memory | `PostgresStore` (`langgraph-checkpoint-postgres`) | `store`, `store_migrations` | Persists `LearnerProfile` and `TopicMemory` as JSONB under `(user_id, category)` namespaces |
| Agent memory facade | `MemoryRepository` (local code) | *(none — wraps `BaseStore`)* | Pydantic serialization, deterministic `MemoryDelta` merging, provenance stamping |
| App / UI session metadata | `SessionRepository` (local code) | `sessions` | Lists, creates, updates, and deletes `StudySession` sidebar records |

### Persistence Module Map (`src/reading_companion/persistence/`)
- **`db.py`** — Startup factory / wiring layer for PostgreSQL (not queried directly). Opens the shared `ConnectionPool`, instantiates and sets up `PostgresSaver`, `PostgresStore`, `MemoryRepository`, and `SessionRepository` inside a single `PersistenceBundle`, and closes the pool on shutdown.
- **`memory_repo.py`** — Typed facade over LangGraph's `BaseStore` (`PostgresStore` in prod, `InMemoryStore` in unit tests). Handles `LearnerProfile` / `TopicMemory` serialization, deterministic `MemoryDelta` merging, and provenance stamping.
- **`session_repo.py`** — Repository for the PostgreSQL `sessions` table backing sidebar session history. Accessed exclusively through `CompanionService` (never imported directly by Streamlit) so session deletion coordinates cleanly with `PostgresSaver.delete_thread(thread_id)`.

---

## 2. Database & Connection Pool Configuration

### 2.1 Environment Configuration
One dedicated database name inside the local PostgreSQL instance keeps Project 1's tables isolated from other local projects and future projects in `PROJECT_IDEAS.md`:

```bash
# One-time local setup
createdb reading_companion
```

```env
# .env
DATABASE_URL=postgresql://<user>:<password>@localhost:5432/reading_companion
```

### 2.2 Connection Pool Requirements
Both `PostgresSaver` and `PostgresStore` require `psycopg` connections configured with **`autocommit=True`** and **`row_factory=dict_row`**:

```python
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

pool = ConnectionPool(
    conninfo=database_url,
    max_size=10,
    kwargs={
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    },
)
```

- **`autocommit=True`**: Required by `PostgresSaver.setup()` / `PostgresStore.setup()` (which run DDL / concurrent index operations) and avoids idle-in-transaction locks during graph execution.
- **`row_factory=dict_row`**: Required by `langgraph-checkpoint-postgres`, which reads columns by dictionary key.
- **`prepare_threshold=0`**: Avoids prepared-statement name collisions across pooled connections.

### 2.3 Startup & FastAPI `lifespan` Management
Because FastAPI owns the backend process (see [API_AND_UI.md](./API_AND_UI.md)), pool setup and teardown happen cleanly inside FastAPI's `lifespan` context manager:
1. Build a `PersistenceBundle` holding `pool`, `checkpointer`, `store`, `memory_repo`, and `session_repo`.
2. Call `checkpointer.setup()`, `store.setup()`, and `session_repo.setup()` **once** on startup.
3. Compile the LangGraph agent, instantiate `CompanionService`, and attach it to `app.state.service`.
4. Close `pool` cleanly on shutdown.

---

## 3. Short-Term Persistence — `PostgresSaver`

- **Initialization:**
  ```python
  from langgraph.checkpoint.postgres import PostgresSaver

  checkpointer = PostgresSaver(pool)
  checkpointer.setup()
  ```
- **How it is used:**
  - **Save automatically:** Compiling the graph with `graph.compile(checkpointer=checkpointer, store=store)` automatically checkpoints `CompanionState` after each superstep under `config={"configurable": {"thread_id": thread_id, "user_id": user_id}}`.
  - **Load a past session:** Calling `graph.get_state(config)` returns the latest `CompanionState` (including full `messages`, `book_or_topic`, `current_chapter`, `current_concept`) when the user clicks a session in the sidebar.
  - **Delete a session's history:** Calling `checkpointer.delete_thread(thread_id)` removes all checkpoint rows for that thread.

---

## 4. Long-Term Agent Memory — `PostgresStore` & `MemoryRepository`

### 4.1 `PostgresStore`
- **Initialization:**
  ```python
  from langgraph.store.postgres import PostgresStore

  store = PostgresStore(pool)
  store.setup()
  ```
- **Strict boundary:** Only agent memory namespaces live in `PostgresStore`:
  - `(user_id, "profile")` → key `"default"` → `LearnerProfile`
  - `(user_id, "topics")` → key `<slug>` → `TopicMemory`
- **LangGraph injection:** Because the graph is compiled with `store=store`, LangGraph automatically injects `store: BaseStore` into graph nodes that declare it.

### 4.2 `MemoryRepository` *(Typed Facade over `BaseStore`)*
`BaseStore` stores raw `dict[str, Any]` payloads. `MemoryRepository` wraps **`BaseStore`** (not `PostgresStore` specifically) so both the LangGraph nodes and the Streamlit Memory Inspector share one validated API—and unit tests can swap in `InMemoryStore` with zero PostgreSQL dependency.

**Interface:**
```python
class MemoryRepository:
    def __init__(self, store: BaseStore) -> None: ...

    # LearnerProfile — (user_id, "profile") / "default"
    def get_profile(self, user_id: str) -> LearnerProfile: ...
    def save_profile(self, user_id: str, profile: LearnerProfile) -> LearnerProfile: ...
    def reset_profile(self, user_id: str) -> None: ...

    # TopicMemory — (user_id, "topics") / <slug>
    def list_topics(self, user_id: str) -> list[TopicMemory]: ...
    def get_topic(self, user_id: str, slug: str) -> TopicMemory | None: ...
    def save_topic(self, user_id: str, topic: TopicMemory) -> TopicMemory: ...
    def delete_topic(self, user_id: str, slug: str) -> None: ...

    # Deterministic merge of LLM extraction output
    def apply_delta(
        self,
        user_id: str,
        delta: MemoryDelta,
        *,
        book_or_subject: str | None = None,
        thread_id: str | None = None,
    ) -> MemoryApplyResult: ...
```

**Key behaviors enforced inside `MemoryRepository`:**
- `get_profile(user_id)` returns an empty default `LearnerProfile` (with current UTC timestamp) if no record exists yet, so callers never have to handle `None`.
- Serialization uses `model.model_dump(mode="json")` on write and `Model.model_validate(item.value)` on read so `datetime` fields serialize cleanly as ISO-8601 strings in JSONB.
- `apply_delta(...)` implements all deterministic merge rules from [DOMAIN_MODELS.md](./DOMAIN_MODELS.md):
  - Short-circuits when `delta.should_update` is `False`.
  - Normalizes `slug` deterministically from `TopicUpdate.topic`.
  - Enforces the `helpful_explanation` invariant (ignored unless `status == "understood"`).
  - Preserves existing `confusion_details` when transitioning `"struggling"` → `"understood"`.
  - Stamps `last_updated_thread_id` on `LearnerProfile` (when profile fields change) and appends `thread_id` (deduplicated) to `TopicMemory.source_thread_ids`.
  - Increments `times_revisited` and updates `updated_at` in UTC.

---

## 5. App / UI Session Metadata — `SessionRepository`

### 5.1 PostgreSQL Schema
```sql
CREATE TABLE IF NOT EXISTS sessions (
    thread_id       TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    title           TEXT NOT NULL,
    book_or_topic   TEXT NOT NULL,
    current_chapter TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_active
    ON sessions (user_id, last_active_at DESC);
```

### 5.2 Interface
```python
class SessionRepository:
    def __init__(self, pool: ConnectionPool) -> None: ...

    def setup(self) -> None: ...
    def create(self, session: StudySession) -> StudySession: ...
    def get(self, thread_id: str) -> StudySession | None: ...
    def list_by_user(self, user_id: str) -> list[StudySession]: ...
    def update_context(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        book_or_topic: str | None = None,
        current_chapter: str | None = None,
    ) -> StudySession | None: ...
    def touch(self, thread_id: str) -> None: ...
    def delete(self, thread_id: str) -> bool: ...
```

### 5.3 Coordinated Session Deletion Contract
Deleting a study session from the UI must keep `sessions` and `PostgresSaver` in sync while **never modifying long-term agent memory**:

```python
def delete_session(
    thread_id: str,
    *,
    session_repo: SessionRepository,
    checkpointer: PostgresSaver,
) -> None:
    checkpointer.delete_thread(thread_id)
    session_repo.delete(thread_id)
```

- **Deleted:** `sessions` row + all `PostgresSaver` checkpoint rows for `thread_id`.
- **Preserved:** All `LearnerProfile` and `TopicMemory` records in `PostgresStore` remain intact, including their soft provenance references (`last_updated_thread_id`, `source_thread_ids`). The UI treats any referenced `thread_id` that no longer exists in `sessions` as an archived/deleted session rather than raising an error.

---

## 6. Dependencies & Testing Strategy

### 6.1 Required Persistence Packages
When updating `01-reading-companion/pyproject.toml`, replace `langgraph-checkpoint-sqlite` with:
- `langgraph-checkpoint-postgres>=2.0.0`
- `psycopg[binary]>=3.2.0`
- `psycopg-pool>=3.2.0`

### 6.2 Two-Tier Testing Strategy
1. **Fast Unit Tests (no PostgreSQL needed):**
   - Pass LangGraph's `InMemoryStore` into `MemoryRepository` and `MemorySaver` into the compiled graph.
   - Verify all `MemoryDelta` merge rules, slug normalization, `helpful_explanation` gating, provenance stamping, and multi-thread long-term recall in milliseconds.
2. **PostgreSQL Integration Tests (local Postgres):**
   - Target a test database (or isolated `user_id` / `thread_id` cleanup) using `PostgresSaver`, `PostgresStore`, and `SessionRepository`.
   - Verify full persistence across fresh `ConnectionPool` instances (simulating app restarts) and verify that `delete_session()` removes both the `sessions` row and checkpoints while leaving `PostgresStore` intact.
