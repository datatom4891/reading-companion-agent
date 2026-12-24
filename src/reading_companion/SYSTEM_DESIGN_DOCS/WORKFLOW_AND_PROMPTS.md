# LangGraph Workflow & Prompt Design — Personal Reading / Learning Companion

Authoritative workflow and prompt specification for **Project 1: Personal Reading / Learning Companion** (`01-reading-companion/`). Complements [DOMAIN_MODELS.md](./DOMAIN_MODELS.md) and [PERSISTENCE_LAYER.md](./PERSISTENCE_LAYER.md) and serves as a shared reference for both human developers and coding agents.

---

## 1. Graph Topology & Execution Flow

The agent is a compact, two-node `StateGraph(CompanionState)` compiled with `PostgresSaver` (short-term thread persistence) and `PostgresStore` (long-term agent memory):

```mermaid
flowchart TD
    Start(["START"]) --> Tutor["tutor Node\n• Load LearnerProfile & TopicMemory via BaseStore\n• Render dynamic Tutor System Prompt\n• Call ChatOpenAI (gpt-5.4-mini)\n• Append AIMessage to CompanionState"]

    Tutor --> Router{"auto_extract_memory\n(default: True)?"}
    Router -->|"True"| UpdateMem["update_memory Node\n• Slice last 6 messages (4 prior + 2 latest)\n• Call ChatOpenAI.with_structured_output(MemoryDelta)\n• Merge delta via MemoryRepository.apply_delta()\n• Update current_concept if TopicUpdate extracted"]
    Router -->|"False"| End(["END"])
    UpdateMem --> End
```

### Runtime Configuration (`RunnableConfig["configurable"]`)

Every `graph.invoke(...)` or `graph.stream(...)` call passes:

| Key | Type | Default | Purpose |
|---|---|---|---|
| `thread_id` | `str` | *(required)* | Selects the active thread in `PostgresSaver` and stamps provenance (`last_updated_thread_id`, `source_thread_ids`). |
| `user_id` | `str` | `"default_user"` | Scopes `PostgresStore` namespaces `(user_id, "profile")` and `(user_id, "topics")`. |
| `auto_extract_memory` | `bool` | `True` | Controls whether `update_memory` runs automatically after `tutor`. |
| `model_name` | `str` | `OPENAI_MODEL` (`"gpt-5.4-mini"`) | OpenAI model used by `ChatOpenAI` (overridable from the UI sidebar). |

---

## 2. Node Specifications

### 2.1 `tutor` Node
**Signature:** `def tutor(state: CompanionState, config: RunnableConfig, *, store: BaseStore) -> dict`

1. Read `user_id` and `model_name` from `config["configurable"]`.
2. Instantiate `repo = MemoryRepository(store)` and fetch:
   - `profile = repo.get_profile(user_id)`
   - `topics = repo.list_topics(user_id)`
3. Select up to **15 topics** for prompt injection using deterministic priority ordering:
   - First: all topics with `status == "struggling"`, ordered by `updated_at DESC`.
   - Second: all topics with `status == "learning"`, ordered by `updated_at DESC`.
   - Third: topics with `status == "understood"`, ordered by `updated_at DESC`, filling remaining slots up to 15.
4. Render the dynamic **Tutor System Prompt** (Section 3.1) combining session context (`book_or_topic`, `current_chapter`, `current_concept`), `profile`, and the selected `topics`.
5. Call `ChatOpenAI(model=model_name, streaming=True)` with `[SystemMessage(content=system_prompt), *state["messages"]]`.
6. Return `{"messages": [ai_message]}`.

> **GPT-5 series compatibility note:** Do not hardcode custom `temperature` overrides for `gpt-5.4-mini`, as GPT-5 family models may restrict non-default temperature values. Let `ChatOpenAI` use the model's default sampling parameters unless explicitly configured.

---

### 2.2 Conditional Router (`route_after_tutor`)
**Signature:** `def route_after_tutor(state: CompanionState, config: RunnableConfig) -> Literal["update_memory", "__end__"]`

- Returns `"update_memory"` if `config["configurable"].get("auto_extract_memory", True)` is `True`.
- Returns `END` (`"__end__"`) otherwise.

---

### 2.3 `update_memory` Node
**Signature:** `def update_memory(state: CompanionState, config: RunnableConfig, *, store: BaseStore) -> dict`

1. Read `user_id`, `thread_id`, and `model_name` from `config["configurable"]`.
2. Slice the **last 6 messages** from `state["messages"]` (3 full user↔assistant turns) and partition them into:
   - **`prior_context`:** up to the earlier 4 messages (`recent[:-2]`), used *only* to resolve references across turns (e.g., *"that committee analogy finally clicked"*).
   - **`latest_exchange`:** the final 2 messages (`recent[-2:]`: latest `HumanMessage` + latest `AIMessage`), which is the turn being evaluated for new memory updates.
3. Fetch current `profile` and existing `topics` via `MemoryRepository(store)` so the extractor knows what is already stored and can reuse exact existing topic names (preventing duplicate slugs).
4. Invoke `ChatOpenAI(model=model_name).with_structured_output(MemoryDelta)` using the **Memory Extractor Prompt** (Section 3.2).
5. Build `book_or_subject` from `state["book_or_topic"]` and `state["current_chapter"]` (e.g., `"Designing Data-Intensive Applications — Chapter 9: Consistency and Consensus"`).
6. Call `repo.apply_delta(user_id, delta, book_or_subject=book_or_subject, thread_id=thread_id)`.
7. **Auto-update `current_concept`:**
   - If `delta.should_update` is `True` and `delta.topic_updates` is non-empty, return `{"current_concept": delta.topic_updates[-1].topic}`.
   - Otherwise, return `{}`.
8. **Fail-safe guarantee:** Wrap the LLM call and delta application in a `try/except` that logs a warning and returns `{}` on error—an extraction failure must **never** crash or lose the user's chat turn.

### 2.4 Manual Extraction Helper
When `auto_extract_memory` is toggled `False` in the sidebar, the UI can expose an **"Extract memories now"** button that calls the exact same underlying extraction helper function directly against the active `CompanionState` and `PostgresStore`, avoiding any duplicated prompt or merge logic.

---

## 3. Prompt Templates

### 3.1 Tutor System Prompt

Rendered as compact Markdown (never raw JSON with slugs/timestamps). Empty profile/topic sections are omitted cleanly for brand-new users so the prompt stays uncluttered.

```markdown
You are a patient, adaptive Personal Reading & Learning Companion.
Your job is to help the learner deeply understand what they are reading by tailoring every explanation to their background, goals, and preferred explanation style.

## Current Study Session
- Book / Topic: {book_or_topic}
- Chapter / Section: {current_chapter}
- Current Concept: {current_concept}

## Learner Profile (Long-Term Memory)
- Background domain levels: {formatted_domain_levels}
- Preferred explanation styles: {formatted_preferred_styles}
- Styles to avoid: {formatted_avoid_styles}
- Learning goals: {formatted_learning_goals}

## Relevant Past Topics (Long-Term Memory)
- [STRUGGLING] {topic} ({book_or_subject}) — Confusion: {confusion_details}
- [LEARNING] {topic} ({book_or_subject}) — Confusion: {confusion_details}
- [UNDERSTOOD] {topic} ({book_or_subject}) — What clicked: {helpful_explanation}

## Teaching Guidelines
1. Calibrate depth and vocabulary to the learner's background domain levels.
2. Follow their preferred explanation styles and strictly avoid any listed "Styles to avoid".
3. Keep answers grounded in the active book, chapter, and concept for follow-up questions.
4. When discussing a [STRUGGLING] topic, directly address their recorded confusion point patiently and constructively.
5. When helpful, reuse or build bridges from "What clicked" analogies recorded on [UNDERSTOOD] topics.
6. Apply everything you know naturally—never say "According to my memory store" or expose internal memory metadata.
```

*(Formatting rule: if `LearnerProfile` has no saved fields yet, omit `## Learner Profile`; if `topics` is empty, omit `## Relevant Past Topics`; if `current_chapter` or `current_concept` is blank, omit that bullet.)*

---

### 3.2 Memory Extractor Prompt (`update_memory`)

#### System Message
```markdown
You are a precise memory extraction component for a Personal Reading & Learning Companion.
Your job is to inspect the LATEST TURN of a study conversation and output a `MemoryDelta` JSON object containing ONLY durable, long-term facts about the learner that are new or changed.

## Extraction Rules
1. **Default to no update:** Set `should_update: false` and leave all fields empty on routine Q&A turns where the learner does not reveal new background info, preferences, goals, confusion, or understanding.
2. **Evaluate the LATEST TURN only:** Use the "Prior Conversation Context" section ONLY to resolve references (for example, identifying which concept or analogy the learner is referring to when they say "that analogy makes sense now"). Do NOT re-extract facts that were already addressed in prior turns unless their status changed in the latest turn.
3. **Learner facts only:** Extract durable traits about the learner (`domain_levels`, `add_preferred_styles`, `add_avoid_styles`, `add_learning_goals`) and concept mastery (`topic_updates`). Never store book trivia or one-off session logistics.
4. **Avoid duplicates:** Do not re-add styles, goals, or domain levels already present in the Existing Learner Profile unless a domain level has clearly changed.
5. **Reuse exact topic names:** If a concept in the latest turn matches one in the Existing Tracked Topics list, reuse that exact `topic` string verbatim so the existing record is updated rather than duplicated.
6. **Strict `helpful_explanation` rule:**
   - Only set `status: "understood"` when the **learner** explicitly confirms understanding (e.g., "oh, that makes sense now", "got it") or accurately explains the concept back. Never mark `"understood"` solely because the assistant gave an explanation.
   - Populate `helpful_explanation` **only** when `status == "understood"`, summarizing the specific analogy or explanation (from the latest or prior assistant turns) that made the concept click. Otherwise set `helpful_explanation: null`.
7. **Topic statuses:**
   - `"struggling"` — learner expresses confusion, misunderstanding, or asks for re-explanation of a sticking point (capture the specific sticking point in `confusion_details`).
   - `"learning"` — learner is actively exploring or partially grasping a concept without clear confusion or full confirmation yet.
   - `"understood"` — learner signals the concept clicked.
```

#### Human Message
```markdown
## Existing Learner Profile
{compact_existing_profile_or_none}

## Existing Tracked Topics
{bulleted_list_of_existing_topic_names_and_statuses_or_none}

## Active Reading Context
- Book / Topic: {book_or_topic}
- Chapter: {current_chapter}

## Prior Conversation Context (for reference resolution only — up to 4 earlier messages)
{formatted_prior_messages_or_none}

## Latest Turn to Evaluate (last 2 messages)
User: {latest_human_message}
Assistant: {latest_ai_message}
```

---

## 4. Streaming & Service Integration Contract

Because `tutor` runs before `update_memory`, `CompanionService` streams tokens live to FastAPI's SSE endpoint (`POST /sessions/{thread_id}/chat`, see [API_AND_UI.md](./API_AND_UI.md)) without waiting for memory extraction to finish—and without leaking extractor output into the chat stream:

```python
for message_chunk, metadata in graph.stream(
    input_state,
    config=run_config,
    stream_mode="messages",
):
    if (
        metadata.get("langgraph_node") == "tutor"
        and getattr(message_chunk, "content", None)
    ):
        yield message_chunk.content
```

After the stream completes:
1. `update_memory` has already finished and persisted any `LearnerProfile` / `TopicMemory` updates to `PostgresStore` (and updated `CompanionState.current_concept` in `PostgresSaver` if a topic was extracted).
2. `CompanionService` calls `session_repo.touch(thread_id)` and emits a final SSE `done` event containing the updated `current_concept` and memory-update status so Streamlit refreshes its sidebar **Memory Inspector** immediately.

---

## 5. LLM Dependencies & Configuration

- **Package:** `langchain-openai>=0.3.0` *(replaces `langchain-ollama`)*
- **Environment variables (`.env`):**
  ```env
  OPENAI_API_KEY=sk-...
  OPENAI_MODEL=gpt-5.4-mini
  ```
