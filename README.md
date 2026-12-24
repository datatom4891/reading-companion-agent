# 01 — Personal Reading / Learning Companion

Hands-on LangGraph memory project featuring short-term thread persistence (`PostgresSaver`), long-term user memory (`PostgresStore`), a FastAPI backend (`CompanionService`), and a Streamlit thin UI.

## System Design Documentation
- [Domain Models](./src/reading_companion/SYSTEM_DESIGN_DOCS/DOMAIN_MODELS.md)
- [Persistence Layer](./src/reading_companion/SYSTEM_DESIGN_DOCS/PERSISTENCE_LAYER.md)
- [LangGraph Workflow & Prompts](./src/reading_companion/SYSTEM_DESIGN_DOCS/WORKFLOW_AND_PROMPTS.md)
- [Service Layer, FastAPI & Streamlit UI](./src/reading_companion/SYSTEM_DESIGN_DOCS/API_AND_UI.md)
- [Implementation Progress](./PROGRESS.md)

---

## Option A: Run with Docker Compose (Recommended)

Runs PostgreSQL (`pgvector/pgvector:pg16`), FastAPI, and Streamlit together with zero local DB setup:

```bash
cd 01-reading-companion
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

---

## Option B: Run Locally (Native Python + Local PostgreSQL)

### 1. Prerequisites
- Python `>=3.11` and `uv`
- Local PostgreSQL instance running on `localhost:5432`
- OpenAI API key (or Anthropic / local Ollama if configured via `LLM_PROVIDER`)

### 2. Setup
```bash
cd 01-reading-companion
uv sync
createdb reading_companion
cp .env.example .env
# Edit .env with your LLM_API_KEY and DATABASE_URL
```

### 3. Run Locally (2 terminals)

**Terminal 1 — FastAPI backend (Swagger docs at `http://localhost:8000/docs`):**
```bash
uv run uvicorn --app-dir src reading_companion.api:app --reload --port 8000
```

**Terminal 2 — Streamlit thin UI (`http://localhost:8501`):**
```bash
uv run streamlit run src/reading_companion/ui/app.py
```

---

## Tests & Linting
```bash
# Fast unit tests (no PostgreSQL or live LLM required)
uv run pytest -m "not integration" -v

# PostgreSQL integration tests (requires local reading_companion DB)
uv run pytest -m integration -v

# Lint
uv run ruff check src tests
```
