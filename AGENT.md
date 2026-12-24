# AGENT.md — Personal Reading / Learning Companion (`01-reading-companion`)

Instructions and architectural rules for AI coding agents working in this project.

---

## 1. Read First Before Making Changes
Always consult the authoritative system design docs and current progress checklist before writing or modifying code:

1. [PROGRESS.md](./PROGRESS.md) — Current implementation milestones and completion state. Update checkboxes as you complete tasks.
2. [DOMAIN_MODELS.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/DOMAIN_MODELS.md) — Schemas, storage boundaries, namespaces, provenance fields, and deterministic merge rules.
3. [PERSISTENCE_LAYER.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/PERSISTENCE_LAYER.md) — All-PostgreSQL persistence (`PostgresSaver`, `PostgresStore`, `MemoryRepository`, `SessionRepository`).
4. [WORKFLOW_AND_PROMPTS.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/WORKFLOW_AND_PROMPTS.md) — LangGraph `StateGraph`, `tutor` & `update_memory` nodes, prompts, streaming contract.
5. [API_AND_UI.md](./src/reading_companion/SYSTEM_DESIGN_DOCS/API_AND_UI.md) — `CompanionService`, FastAPI REST/SSE routes, Streamlit thin client, folder layout.

---

## 2. Architectural Boundaries & Non-Negotiable Invariants

### Layering
- **Strict dependency flow:** `ui/` (Streamlit + `httpx`) → `api.py` (FastAPI) → `service.py` (`CompanionService`) → `agent/` (LangGraph) & `persistence/` (Repos).
- **Thin UI rule:** `src/reading_companion/ui/` must **never** import LangGraph, OpenAI, or PostgreSQL/psycopg. All backend interaction goes through `ui/client.py` over HTTP/SSE.
- **Thin API rule:** `api.py` handles HTTP schemas, SSE framing, and `lifespan` pool management only. All business orchestration belongs in `CompanionService`.

### Persistence & Memory Purity
- **Persistence module roles (`src/reading_companion/persistence/`):**
  - `db.py` is the PostgreSQL startup factory (`ConnectionPool` + `PersistenceBundle`), not queried directly.
  - `memory_repo.py` is the typed facade over LangGraph `BaseStore` (`LearnerProfile`, `TopicMemory`, `apply_delta`).
  - `session_repo.py` is the repository for the PostgreSQL `sessions` table, called only via `CompanionService` (never directly from `ui/`).
- **`BaseStore` (`PostgresStore`) is strictly agent memory:**
  - `(user_id, "profile")` / `"default"` → `LearnerProfile` (1 per user)
  - `(user_id, "topics")` / `<slug>` → `TopicMemory` (0..N per user)
  - Never store `StudySession` or UI metadata in `BaseStore`; `StudySession` lives in the dedicated PostgreSQL `sessions` table (`SessionRepository`).
- **Program `MemoryRepository` against `BaseStore`**, not `PostgresStore` directly, so fast unit tests run against `InMemoryStore` with zero database dependency.
- **`psycopg_pool.ConnectionPool` settings:** Always configure `autocommit=True`, `prepare_threshold=0`, and `row_factory=dict_row` (required by `langgraph-checkpoint-postgres`).
- **Coordinated session deletion:** Deleting a session removes its `sessions` row **and** calls `checkpointer.delete_thread(thread_id)`, while leaving `PostgresStore` long-term memory untouched.
- **Soft provenance references:** `LearnerProfile.last_updated_thread_id` and `TopicMemory.source_thread_ids` are soft references (not SQL foreign keys). The UI must gracefully handle deleted `thread_id`s (e.g., show as archived/deleted).

### Domain Model & Extraction Rules
- **No `notes` field** on `LearnerProfile` (and no `add_notes` on `MemoryDelta`).
- **LLM vs. Code ownership:** `TopicUpdate` contains only the 4 LLM-extracted fields (`topic`, `status`, `confusion_details`, `helpful_explanation`). Python code exclusively owns `slug`, `book_or_subject`, `source_thread_ids`, `times_revisited`, `updated_at`, and `LearnerProfile.last_updated_thread_id`.
- **`helpful_explanation` gate:** Enforced both in the extraction prompt and deterministically in Python (`MemoryRepository.apply_delta`) — only applied when `status == "understood"`.
- **Preserve `confusion_details`:** Transitioning an existing topic from `"struggling"` → `"understood"` must keep its prior `confusion_details` when the new update's `confusion_details` is `None`.
- **`update_memory` node behavior:**
  - Evaluates the **last 6 messages**, split into up to 4 prior context messages and the latest 2 messages.
  - Passes existing topic names so the LLM reuses exact names instead of creating duplicate slugs.
  - Auto-updates `CompanionState.current_concept` when a `TopicUpdate` is extracted.
  - Fails safely (`try/except` with logging) so extraction errors never crash a chat turn.
- **OpenAI model (`gpt-5.4-mini`):** Use `langchain-openai` (`ChatOpenAI`). Do not hardcode custom `temperature` overrides that GPT-5 series models may reject.

---

## 3. Coding & Documentation Conventions
- Python `>=3.11`, managed via `uv` (`pyproject.toml`).
- Use UTC timezone-aware timestamps (`datetime.now(timezone.utc)`) everywhere.
- Use **relative paths only** in all Markdown documentation files (never machine-specific absolute paths or `file://` URLs).
- Keep FastAPI routes and SSE generators synchronous (`def`) so FastAPI runs them on its worker threadpool cleanly alongside synchronous `psycopg_pool`, `PostgresSaver`, and `PostgresStore`.

---

## 4. Common Commands (run from `01-reading-companion/`)
- **Install dependencies:** `uv sync`
- **Create local DB (one-time):** `createdb reading_companion`
- **Run unit tests (no Postgres required):** `uv run pytest -m "not integration"` (or `uv run pytest tests/test_memory_repo.py tests/test_graph.py tests/test_api.py`)
- **Run FastAPI backend:** `uv run uvicorn reading_companion.api:app --reload --port 8000`
- **Run Streamlit UI:** `uv run streamlit run src/reading_companion/ui/app.py`
