# Domain Models — Personal Reading / Learning Companion

Authoritative data-model specification for **Project 1: Personal Reading / Learning Companion** (`01-reading-companion/`). Designed to serve as a shared reference for both human developers and coding agents.

---

## 1. Architecture Overview & Storage Boundaries

The system separates **short-term conversation state**, **long-term agent memory**, **ephemeral LLM extraction payloads**, and **UI session metadata** into distinct models and storage layers—all backed by a single local PostgreSQL database:

| Model | Layer | Storage Backend | Key / Namespace | Cardinality |
|---|---|---|---|---|
| `CompanionState` | Short-term graph state | `PostgresSaver` (LangGraph Checkpointer) | `thread_id` | 1 active state chain per study session |
| `LearnerProfile` | Long-term agent memory | `PostgresStore` (`BaseStore`) | Namespace `(user_id, "profile")`, Key `"default"` | 1 per user |
| `TopicMemory` | Long-term agent memory | `PostgresStore` (`BaseStore`) | Namespace `(user_id, "topics")`, Key `<slug>` | 0..N per user (1 per concept) |
| `MemoryDelta` / `TopicUpdate` | LLM extraction DTO | Ephemeral (in-memory during `update_memory` node) | — | 1 per turn |
| `StudySession` | App / UI metadata | Dedicated `sessions` PostgreSQL table *(not in `BaseStore`)* | Primary key `thread_id` | 0..N per user |
| `MemoryApplyResult` / `ChatMessage` / `SessionDetail` / `ChatEvent` | Service & API DTOs | Ephemeral (HTTP JSON / SSE payloads) | — | Per request / SSE event |

> **Core boundary:** `BaseStore` (`PostgresStore`) holds **strictly agent memory** (`LearnerProfile` and `TopicMemory`). UI/app metadata (`StudySession`) lives in its own PostgreSQL `sessions` table, and per-thread conversation checkpoints (`CompanionState`) live in `PostgresSaver`.

---

## 2. How the Models Relate to One Another

```mermaid
flowchart TD
    UI["Streamlit Sidebar"] -->|lists & selects| Session["StudySession (sessions table)"]
    Session -->|"passes thread_id"| State["CompanionState (PostgresSaver)"]

    Profile["LearnerProfile\nStore: (user_id, 'profile') / 'default'"] -->|"read on every turn"| Tutor["tutor Node"]
    Topics["TopicMemory (0..N)\nStore: (user_id, 'topics') / slug"] -->|"read on every turn"| Tutor
    State -->|"messages + book/chapter context"| Tutor

    Tutor -->|"appends AIMessage"| State
    State -->|"latest turn + context + thread_id"| Extractor["update_memory Node"]
    Topics -->|"existing topic names (for slug reuse)"| Extractor
    Extractor -->|"LLM structured output"| Delta["MemoryDelta + TopicUpdate (ephemeral)"]

    Delta -->|"deterministic Python merge\n(+ sets last_updated_thread_id)"| Profile
    Delta -->|"deterministic Python upsert\n(derives slug, book, counts, source_thread_ids, timestamps)"| Topics
```

**Key relationships:**
- `StudySession.thread_id` links a UI sidebar entry directly to a LangGraph checkpoint thread (`CompanionState`) in `PostgresSaver`.
- `CompanionState.book_or_topic` (and `current_chapter`) provides session context that code automatically attaches to `TopicMemory.book_or_subject` when saving new topic memories.
- `TopicMemory.source_thread_ids` and `LearnerProfile.last_updated_thread_id` store **soft provenance references** back to the originating `thread_id`(s) from `config["configurable"]["thread_id"]`. They are intentionally *not* SQL foreign keys so deleting a past session and its checkpoints never deletes long-term memory.
- `TopicUpdate` is the strict **LLM-generated subset** of `TopicMemory`. Python merge logic transforms each `TopicUpdate` into a full `TopicMemory` by populating code-owned fields (`slug`, `book_or_subject`, `source_thread_ids`, `times_revisited`, `updated_at`) and enforcing invariants.
- `MemoryDelta` bundles both `LearnerProfile` patches and `TopicUpdate` items into a **single structured LLM call** per turn.

---

## 3. Model Specifications

### 3.1 `CompanionState` *(Short-Term Thread State)*

**Purpose:** Tracks the active conversation and current reading location within a single study session (`thread_id`) so follow-up questions keep context across turns and survive app restarts.

**Storage:** Persisted automatically by LangGraph's `PostgresSaver`, keyed by `thread_id`.

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class CompanionState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    book_or_topic: str
    current_chapter: str
    current_concept: str
```

| Field | Type | Purpose |
|---|---|---|
| `messages` | `Annotated[list[AnyMessage], add_messages]` | Full turn-by-turn message history for this session (appended via LangGraph's `add_messages` reducer). |
| `book_or_topic` | `str` | Active book, paper, or subject being studied in this thread. |
| `current_chapter` | `str` | Current chapter or section within `book_or_topic` (empty string if not applicable). |
| `current_concept` | `str` | Specific concept currently being discussed in the session. |

**Example:**
```json
{
  "messages": [
    {"type": "human", "content": "Why does Raft use randomized election timeouts?"},
    {"type": "ai", "content": "Think of two people trying to speak at the exact same moment on a call..."}
  ],
  "book_or_topic": "Designing Data-Intensive Applications",
  "current_chapter": "Chapter 9: Consistency and Consensus",
  "current_concept": "Raft Leader Election"
}
```

---

### 3.2 `LearnerProfile` *(Long-Term Agent Memory — Profile Pattern)*

**Purpose:** Stores durable, cross-session facts about *how the user learns* and *what they already know* across domains. Injected into the system prompt on every turn so explanations adapt immediately—even in a brand-new study thread.

**Storage:** `PostgresStore` (`BaseStore`) at namespace `(user_id, "profile")`, fixed key `"default"` (**1 record per user**).

```python
from datetime import datetime
from pydantic import BaseModel, Field


class LearnerProfile(BaseModel):
    domain_levels: dict[str, str] = Field(default_factory=dict)
    preferred_styles: list[str] = Field(default_factory=list)
    avoid_styles: list[str] = Field(default_factory=list)
    learning_goals: list[str] = Field(default_factory=list)
    last_updated_thread_id: str | None = None
    updated_at: datetime
```

| Field | Type | Owner | Purpose |
|---|---|---|---|
| `domain_levels` | `dict[str, str]` | LLM (merged by code) | Per-domain background knowledge (e.g., advanced in Python, beginner in distributed systems). Avoids forcing a single global skill level. |
| `preferred_styles` | `list[str]` | LLM (merged by code) | Explanation styles that work well for the user (e.g., analogies, code snippets, Socratic questions). |
| `avoid_styles` | `list[str]` | LLM (merged by code) | Explanation styles the user dislikes or finds unhelpful (e.g., dense math proofs). |
| `learning_goals` | `list[str]` | LLM (merged by code) | High-level reading or learning objectives across sessions. |
| `last_updated_thread_id` | `str \| None` | Code | Soft provenance reference to the `thread_id` that most recently updated the profile (`None` if edited manually in the UI or never updated by a thread). |
| `updated_at` | `datetime` | Code | UTC timestamp of the last profile update. |

> **Design note:** Intentionally omits a free-form `notes` field to prevent small local models from dumping noisy, session-specific chatter into the profile.

**Example:**
```json
{
  "domain_levels": {
    "python": "advanced",
    "distributed_systems": "beginner",
    "sql": "intermediate"
  },
  "preferred_styles": [
    "real-world analogies",
    "concise explanations",
    "Python pseudocode examples"
  ],
  "avoid_styles": [
    "formal mathematical proofs"
  ],
  "learning_goals": [
    "Build strong intuition for distributed consensus and replication"
  ],
  "last_updated_thread_id": "sess_9f3c2a1b",
  "updated_at": "2026-12-22T20:15:00Z"
}
```

---

### 3.3 `TopicMemory` *(Long-Term Agent Memory — Collection Pattern)*

**Purpose:** Tracks individual concepts the user has struggled with, is actively learning, or has mastered across sessions—preserving *what* confused them, *which explanation* eventually made it click, and *which session(s)* produced the memory.

**Storage:** `PostgresStore` (`BaseStore`) at namespace `(user_id, "topics")`, key `<slug>` (**0..N records per user**, one document per concept).

```python
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class TopicMemory(BaseModel):
    slug: str
    topic: str
    book_or_subject: str | None = None
    status: Literal["struggling", "learning", "understood"] = "struggling"
    confusion_details: str | None = None
    helpful_explanation: str | None = None
    source_thread_ids: list[str] = Field(default_factory=list)
    times_revisited: int = 1
    updated_at: datetime
```

| Field | Type | Owner | Purpose |
|---|---|---|---|
| `slug` | `str` | Code | Normalized key in `BaseStore` (e.g., `"raft-leader-election"`), deterministically derived from `topic`. |
| `topic` | `str` | LLM | Human-readable concept name. |
| `book_or_subject` | `str \| None` | Code | Source context populated from `CompanionState` (e.g., `"Designing Data-Intensive Applications — Ch. 9"`). |
| `status` | `"struggling" \| "learning" \| "understood"` | LLM | Current mastery state for the concept. |
| `confusion_details` | `str \| None` | LLM | Specific misconception or sticking point. Preserved when transitioning to `"understood"`. |
| `helpful_explanation` | `str \| None` | LLM *(gated by code)* | Analogy or mental model that resolved the confusion. **Only populated when `status == "understood"`.** |
| `source_thread_ids` | `list[str]` | Code | Deduplicated soft references to `thread_id`s where this topic was learned or revisited. Survives session deletion. |
| `times_revisited` | `int` | Code | Count of times this topic was updated/revisited across turns or sessions. |
| `updated_at` | `datetime` | Code | UTC timestamp of the last update. |

**Example A — Initial struggle (Session 1: `sess_9f3c2a1b`):**
```json
{
  "slug": "raft-leader-election",
  "topic": "Raft Leader Election",
  "book_or_subject": "Designing Data-Intensive Applications — Chapter 9: Consistency and Consensus",
  "status": "struggling",
  "confusion_details": "Confused randomized election timeouts with heartbeat intervals; unsure why two candidates cannot both win in the same term.",
  "helpful_explanation": null,
  "source_thread_ids": ["sess_9f3c2a1b"],
  "times_revisited": 1,
  "updated_at": "2026-12-22T20:15:00Z"
}
```

**Example B — Resolved in a later session (Session 2: `sess_4b7e11d0`, `status` → `"understood"`):**
```json
{
  "slug": "raft-leader-election",
  "topic": "Raft Leader Election",
  "book_or_subject": "Designing Data-Intensive Applications — Chapter 9: Consistency and Consensus",
  "status": "understood",
  "confusion_details": "Confused randomized election timeouts with heartbeat intervals; unsure why two candidates cannot both win in the same term.",
  "helpful_explanation": "Committee quorum analogy: requiring >50% of votes in a term means any two majorities must overlap by at least one voter, and each node only votes once per term.",
  "source_thread_ids": ["sess_9f3c2a1b", "sess_4b7e11d0"],
  "times_revisited": 2,
  "updated_at": "2026-12-23T14:10:00Z"
}
```

---

### 3.4 `TopicUpdate` & `MemoryDelta` *(LLM Extraction Output DTOs)*

**Purpose:**
- `MemoryDelta` is the single structured JSON payload returned by the LLM in the `update_memory` node after a turn. Instead of rewriting the full profile (which risks dropping prior data on smaller local models), the LLM outputs only **changes**, and deterministic Python code applies them to `BaseStore`.
- `TopicUpdate` is the LLM-facing subset of `TopicMemory` containing only the 4 semantic fields observed in conversation; code fills in `slug`, `book_or_subject`, `source_thread_ids`, `times_revisited`, and `updated_at`.

**Storage:** Ephemeral (never persisted directly; consumed by the Python merge step).

```python
from typing import Literal
from pydantic import BaseModel, Field


class TopicUpdate(BaseModel):
    topic: str
    status: Literal["struggling", "learning", "understood"]
    confusion_details: str | None = None
    helpful_explanation: str | None = None  # only applied when status == "understood"


class MemoryDelta(BaseModel):
    should_update: bool = False
    domain_levels: dict[str, str] = Field(default_factory=dict)
    add_preferred_styles: list[str] = Field(default_factory=list)
    add_avoid_styles: list[str] = Field(default_factory=list)
    add_learning_goals: list[str] = Field(default_factory=list)
    topic_updates: list[TopicUpdate] = Field(default_factory=list)
```

**Deterministic merge rules (enforced in Python):**
1. If `should_update` is `False`, perform no writes to `BaseStore`.
2. If any profile fields changed (`domain_levels`, `add_preferred_styles`, `add_avoid_styles`, `add_learning_goals`):
   - Upsert `domain_levels` by normalized domain key.
   - Append list items with case-insensitive deduplication.
   - Set `last_updated_thread_id = thread_id` (from `RunnableConfig`) and `updated_at = datetime.now(timezone.utc)`.
3. For each `TopicUpdate`:
   - Derive `slug = slugify(update.topic)`.
   - If `update.status != "understood"`, ignore `update.helpful_explanation` (do not set it).
   - If a `TopicMemory` with `slug` already exists: increment `times_revisited`, update `status`, preserve existing `confusion_details` if the new one is `None` (or update if provided), append `thread_id` to `source_thread_ids` if not already present, and set `helpful_explanation` when `status == "understood"`.
   - If new: populate `book_or_subject` from `CompanionState` (`book_or_topic` + `current_chapter`), set `source_thread_ids = [thread_id]` (when `thread_id` is provided), set `times_revisited = 1`.
   - Always stamp `updated_at = datetime.now(timezone.utc)`.

**Example A — Routine turn (no new memory):**
```json
{
  "should_update": false,
  "domain_levels": {},
  "add_preferred_styles": [],
  "add_avoid_styles": [],
  "add_learning_goals": [],
  "topic_updates": []
}
```

**Example B — Turn revealing background + confusion:**
```json
{
  "should_update": true,
  "domain_levels": {
    "distributed_systems": "beginner"
  },
  "add_preferred_styles": [
    "real-world analogies"
  ],
  "add_avoid_styles": [],
  "add_learning_goals": [],
  "topic_updates": [
    {
      "topic": "Raft Leader Election",
      "status": "struggling",
      "confusion_details": "Confused randomized election timeouts with heartbeat intervals; unsure why two candidates cannot both win in the same term.",
      "helpful_explanation": null
    }
  ]
}
```

---

### 3.5 `StudySession` *(App / UI Session Metadata)*

**Purpose:** Powers the Streamlit sidebar list of past study sessions so a user can browse, switch between, and resume previous reading threads from where they left off.

**Storage:** Dedicated `sessions` table in PostgreSQL (intentionally kept out of `BaseStore` so `BaseStore` remains strictly agent memory).

```python
from datetime import datetime
from pydantic import BaseModel


class StudySession(BaseModel):
    thread_id: str
    user_id: str
    title: str
    book_or_topic: str
    current_chapter: str = ""
    created_at: datetime
    last_active_at: datetime
```

| Field | Type | Purpose |
|---|---|---|
| `thread_id` | `str` | Primary key; matches the LangGraph `thread_id` passed to `PostgresSaver`. |
| `user_id` | `str` | Owner of the study session (used to scope sidebar sessions and `BaseStore` namespaces). |
| `title` | `str` | Human-readable sidebar label (e.g., `"DDIA — Ch. 9 Consensus"`). |
| `book_or_topic` | `str` | Book or topic associated with this session (used to initialize/update `CompanionState`). |
| `current_chapter` | `str` | Current chapter label shown in the UI and synced to `CompanionState`. |
| `created_at` | `datetime` | UTC timestamp (`TIMESTAMPTZ`) when the session was created. |
| `last_active_at` | `datetime` | UTC timestamp (`TIMESTAMPTZ`) updated on each turn to sort recent sessions first in the sidebar. |

**Example:**
```json
{
  "thread_id": "sess_9f3c2a1b",
  "user_id": "default_user",
  "title": "DDIA — Ch. 9 Consensus",
  "book_or_topic": "Designing Data-Intensive Applications",
  "current_chapter": "Chapter 9: Consistency and Consensus",
  "created_at": "2026-12-22T19:45:00Z",
  "last_active_at": "2026-12-22T20:22:00Z"
}
```

---

### 3.6 Service & API Helper DTOs *(Ephemeral Layer Contracts)*

These models form the typed contracts between `persistence`, `CompanionService`, FastAPI (`api.py`), and Streamlit (`ui/`)—see [API_AND_UI.md](./API_AND_UI.md). They are never persisted directly and ensure the Streamlit UI never imports LangChain or LangGraph message types.

#### A. `MemoryApplyResult`
**Purpose:** Returned by `MemoryRepository.apply_delta(...)` and `POST /sessions/{thread_id}/extract-memory` to report whether long-term memory actually changed and which records were written.

```python
class MemoryApplyResult(BaseModel):
    updated: bool = False
    profile_updated: bool = False
    updated_topic_slugs: list[str] = Field(default_factory=list)
```

| Field | Type | Purpose |
|---|---|---|
| `updated` | `bool` | `True` if either `LearnerProfile` or at least one `TopicMemory` was written; `False` on no-op or duplicate turns. |
| `profile_updated` | `bool` | `True` if `LearnerProfile` changed and was saved to `(user_id, "profile") / "default"`. |
| `updated_topic_slugs` | `list[str]` | Slugs created or updated in `(user_id, "topics")`. |

**Example:**
```json
{
  "updated": true,
  "profile_updated": true,
  "updated_topic_slugs": ["raft-leader-election"]
}
```

#### B. `ChatMessage` & `SessionDetail`
**Purpose:** Returned by `CompanionService.get_session_detail(thread_id)` and `GET /sessions/{thread_id}` when resuming a past study session from the sidebar. Combines `StudySession` metadata from PostgreSQL `sessions` with the checkpointed `current_concept` and conversation history from `PostgresSaver` (translated from LangChain `AnyMessage` objects into plain `ChatMessage` items).

```python
class ChatMessage(BaseModel):
    role: Literal["human", "ai"]
    content: str


class SessionDetail(BaseModel):
    session: StudySession
    current_concept: str = ""
    messages: list[ChatMessage] = Field(default_factory=list)
```

| Field | Type | Purpose |
|---|---|---|
| `ChatMessage.role` | `"human" \| "ai"` | Message sender role (maps cleanly to Streamlit chat bubbles). |
| `ChatMessage.content` | `str` | Plain text message body. |
| `SessionDetail.session` | `StudySession` | Sidebar metadata row from the `sessions` table. |
| `SessionDetail.current_concept` | `str` | Latest `current_concept` from `CompanionState` in `PostgresSaver`. |
| `SessionDetail.messages` | `list[ChatMessage]` | Ordered conversation history for `thread_id`. |

**Example:**
```json
{
  "session": {
    "thread_id": "sess_9f3c2a1b",
    "user_id": "default_user",
    "title": "DDIA — Ch. 9 Consensus",
    "book_or_topic": "Designing Data-Intensive Applications",
    "current_chapter": "Chapter 9: Consistency and Consensus",
    "created_at": "2026-12-22T19:45:00Z",
    "last_active_at": "2026-12-22T20:22:00Z"
  },
  "current_concept": "Raft Leader Election",
  "messages": [
    {"role": "human", "content": "Why does Raft use randomized election timeouts?"},
    {"role": "ai", "content": "Think of two people trying to speak at the exact same moment on a call..."}
  ]
}
```

#### C. `ChatEvent`
**Purpose:** Yielded by `CompanionService.stream_chat(...)` and serialized by FastAPI (`POST /sessions/{thread_id}/chat`) into Server-Sent Events (SSE) for Streamlit's `ApiClient`.

```python
class ChatEvent(BaseModel):
    type: Literal["token", "done", "error"]
    content: str | None = None
    current_concept: str | None = None
    memory_updated: bool | None = None
    detail: str | None = None
```

| Field | Type | Used When | Purpose |
|---|---|---|---|
| `type` | `"token" \| "done" \| "error"` | Always | Maps directly to the SSE `event:` name. |
| `content` | `str \| None` | `type == "token"` | Incremental text chunk streamed from the `"tutor"` node. |
| `current_concept` | `str \| None` | `type == "done"` | Latest `CompanionState.current_concept` after `update_memory` completes. |
| `memory_updated` | `bool \| None` | `type == "done"` | Signals whether long-term memory changed so the UI refreshes the Memory Inspector. |
| `detail` | `str \| None` | `type == "error"` | Human-readable error message when streaming fails. |

**Examples:**
```json
{"type": "token", "content": "Think of two people ", "current_concept": null, "memory_updated": null, "detail": null}
```
```json
{"type": "done", "content": null, "current_concept": "Raft Leader Election", "memory_updated": true, "detail": null}
```
```json
{"type": "error", "content": null, "current_concept": null, "memory_updated": null, "detail": "OpenAI API request timed out"}
```
