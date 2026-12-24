# Personal Reading & Learning Companion

---

## Overview (Non-Technical)

### What Is It?
A **personal AI study tutor with a real memory**—one that actually remembers *how you learn*, *what you already know*, and *which concepts tripped you up*, even when you start a brand-new reading session days later.

### How It's Different from a Normal AI Chat
With a regular AI chat, every new conversation starts from scratch—you constantly have to re-explain *"I'm a beginner at this, please skip the heavy math and use everyday analogies."*

This companion works more like a **private tutor who keeps two things**:

1. **A bookmark for each study session (Short-Term Memory)**
   - Each book or chapter gets its own saved conversation, so you can close the app, come back tomorrow, and pick up right where you left off without losing the thread.
2. **A personal notebook about *you* (Long-Term Memory)**
   - Quietly in the background as you chat, the tutor takes notes on:
     - **Your background** across different subjects (e.g., experienced in one area, brand-new to another).
     - **How you like things explained** (e.g., loves real-world analogies, dislikes dense formulas).
     - **Concepts you struggled with**—and, once something finally clicks, **the exact analogy that made it make sense**.

### What That Feels Like in Practice
Suppose you're reading a tough chapter on Monday and get stuck on an idea until the tutor shares an analogy that finally clicks.

When you open a **brand-new session** on Friday for a completely different chapter—even if you deleted Monday's chat—the tutor already knows your preferred style, avoids explanations you dislike, and can connect new ideas back to the analogies that worked for you before.

Best of all, **nothing is hidden**: you can open the tutor's notebook right in the sidebar at any time to see what it remembered, edit anything, or clear it out.

---

## Technical Details & Setup

### Architecture at a Glance
Built as a hands-on LangGraph memory project with strict separation of concerns:

- **Thin UI (`Streamlit` + `httpx`):** Chat streaming over SSE, study-session switcher, and a live Memory Inspector (`Profile` modal + `Topics` cards) with zero LangGraph, LLM, or database imports.
- **API & Service Layer (`FastAPI` + `CompanionService`):** REST + SSE endpoints, connection-pool lifecycle (`lifespan`), and business orchestration.
- **Agent (`LangGraph`):** Two-node `StateGraph` (`tutor` → `update_memory`) using provider-agnostic `init_model` (defaulting to OpenAI `gpt-5.4-mini`, configurable for Anthropic or Ollama) with OpenAI strict-schema structured extraction and fail-safe error handling.
- **Persistence (`PostgreSQL`):**
  - `PostgresSaver` for per-`thread_id` short-term checkpoints
  - `PostgresStore` (`BaseStore`) strictly for long-term agent memory (`LearnerProfile` and `TopicMemory` with soft `thread_id` provenance)
  - Dedicated `sessions` table (`SessionRepository`) for UI sidebar metadata

### System Design Documentation
- [Domain Models](./src/reading_companion/SYSTEM_DESIGN_DOCS/DOMAIN_MODELS.md)
- [Persistence Layer](./src/reading_companion/SYSTEM_DESIGN_DOCS/PERSISTENCE_LAYER.md)
- [LangGraph Workflow & Prompts](./src/reading_companion/SYSTEM_DESIGN_DOCS/WORKFLOW_AND_PROMPTS.md)
- [Service Layer, FastAPI & Streamlit UI](./src/reading_companion/SYSTEM_DESIGN_DOCS/API_AND_UI.md)
- [Implementation Progress](./PROGRESS.md)

### Option A: Run with Docker Compose (Recommended)

Runs PostgreSQL (`pgvector/pgvector:pg16`), FastAPI, and Streamlit together with zero local DB setup:

```bash
cp .env.example .env
# Edit .env and set your LLM_API_KEY (and optional LLM_PROVIDER / LLM_MODEL)

docker compose up --build
```

- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Containerized PostgreSQL:** exposed on host port `5433` by default (`POSTGRES_HOST_PORT`) so it won't collide with a native Postgres server on `5432`. Persistent data is stored in the `pgdata` Docker volume.
- **Note:** `.env` is excluded via `.dockerignore` and injected only at runtime via `env_file`. `DATABASE_URL` and `API_BASE_URL` are automatically overridden inside Compose so the same `.env` works for both Docker and native local dev.

To stop containers while keeping your stored memory:
```bash
docker compose down
```

### Option B: Run Locally (Native Python + Local PostgreSQL)

#### 1. Prerequisites
- Python `>=3.11` and `uv`
- Local PostgreSQL instance running on `localhost:5432`
- OpenAI API key (or Anthropic / local Ollama if configured via `LLM_PROVIDER`)

#### 2. Setup
```bash
uv sync
createdb reading_companion
cp .env.example .env
# Edit .env with your LLM_API_KEY and DATABASE_URL
```

#### 3. Run Locally (2 terminals)

**Terminal 1 — FastAPI backend (Swagger docs at `http://localhost:8000/docs`):**
```bash
uv run uvicorn --app-dir src reading_companion.api:app --reload --port 8000
```

**Terminal 2 — Streamlit thin UI (`http://localhost:8501`):**
```bash
uv run streamlit run src/reading_companion/ui/app.py
```

### Tests & Linting
```bash
# Fast unit tests (no PostgreSQL or live LLM required)
uv run pytest -m "not integration" -v

# PostgreSQL integration tests (requires local reading_companion DB)
uv run pytest -m integration -v

# Lint
uv run ruff check src tests
```
