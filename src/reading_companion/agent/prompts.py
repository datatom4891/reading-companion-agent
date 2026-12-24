"""Tutor and memory extraction prompt builders."""

from collections.abc import Sequence

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from reading_companion.models import (
    CompanionState,
    LearnerProfile,
    TopicMemory,
    TopicStatus,
)

MAX_PROMPT_TOPICS = 15
MAX_EXTRACTOR_MESSAGES = 6

_STATUS_PRIORITY: dict[TopicStatus, int] = {
    "struggling": 0,
    "learning": 1,
    "understood": 2,
}

_TUTOR_INTRO = (
    "You are a patient, adaptive Personal Reading & Learning Companion.\n"
    "Your job is to help the learner deeply understand what they are reading by tailoring "
    "every explanation to their background, goals, and preferred explanation style."
)

_TUTOR_GUIDELINES = """## Teaching Guidelines
1. Calibrate depth and vocabulary to the learner's background domain levels.
2. Follow their preferred explanation styles and strictly avoid any listed "Styles to avoid".
3. Keep answers grounded in the active book, chapter, and concept for follow-up questions.
4. When discussing a [STRUGGLING] topic, directly address their recorded confusion point patiently and constructively.
5. When helpful, reuse or build bridges from "What clicked" analogies recorded on [UNDERSTOOD] topics.
6. Apply everything you know naturally—never say "According to my memory store" or expose internal memory metadata."""

EXTRACTOR_SYSTEM_PROMPT = """You are a precise memory extraction component for a Personal Reading & Learning Companion.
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
   - `"understood"` — learner signals the concept clicked."""


def select_topics_for_prompt(
    topics: Sequence[TopicMemory],
    *,
    limit: int = MAX_PROMPT_TOPICS,
) -> list[TopicMemory]:
    """Prioritize struggling -> learning -> understood topics and cap for prompt budget."""
    if limit <= 0 or not topics:
        return []
    by_recency = sorted(topics, key=lambda topic: topic.updated_at, reverse=True)
    prioritized = sorted(by_recency, key=lambda topic: _STATUS_PRIORITY[topic.status])
    return prioritized[:limit]


def format_book_or_subject(state: CompanionState) -> str | None:
    """Format book_or_topic and current_chapter into a single human-readable label."""
    book = (state.get("book_or_topic") or "").strip()
    chapter = (state.get("current_chapter") or "").strip()
    if book and chapter:
        return f"{book} — {chapter}"
    return book or chapter or None


def _format_profile_lines(profile: LearnerProfile) -> list[str]:
    lines: list[str] = []
    if profile.domain_levels:
        domains = ", ".join(
            f"{domain} ({level})" for domain, level in sorted(profile.domain_levels.items())
        )
        lines.append(f"- Background domain levels: {domains}")
    if profile.preferred_styles:
        lines.append(f"- Preferred explanation styles: {', '.join(profile.preferred_styles)}")
    if profile.avoid_styles:
        lines.append(f"- Styles to avoid: {', '.join(profile.avoid_styles)}")
    if profile.learning_goals:
        lines.append(f"- Learning goals: {'; '.join(profile.learning_goals)}")
    return lines


def _format_topic_line(topic: TopicMemory) -> str:
    tag = topic.status.upper()
    source = f" ({topic.book_or_subject})" if topic.book_or_subject else ""
    base = f"- [{tag}] {topic.topic}{source}"

    if topic.status == "understood" and topic.helpful_explanation:
        return f"{base} — What clicked: {topic.helpful_explanation}"
    if topic.confusion_details:
        return f"{base} — Confusion: {topic.confusion_details}"
    return base


def _message_text(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def _format_dialogue(messages: Sequence[AnyMessage]) -> str:
    if not messages:
        return "(none)"
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "User"
        elif isinstance(msg, AIMessage):
            role = "Assistant"
        else:
            role = msg.type.capitalize()
        lines.append(f"{role}: {_message_text(msg)}")
    return "\n".join(lines)


def build_tutor_system_prompt(
    state: CompanionState,
    profile: LearnerProfile,
    topics: Sequence[TopicMemory],
    *,
    max_topics: int = MAX_PROMPT_TOPICS,
) -> str:
    """Build the compact Markdown Tutor System Prompt, omitting empty memory sections."""
    sections: list[str] = [_TUTOR_INTRO]

    session_lines: list[str] = []
    book = (state.get("book_or_topic") or "").strip()
    chapter = (state.get("current_chapter") or "").strip()
    concept = (state.get("current_concept") or "").strip()
    if book:
        session_lines.append(f"- Book / Topic: {book}")
    if chapter:
        session_lines.append(f"- Chapter / Section: {chapter}")
    if concept:
        session_lines.append(f"- Current Concept: {concept}")
    if session_lines:
        sections.append("## Current Study Session\n" + "\n".join(session_lines))

    profile_lines = _format_profile_lines(profile)
    if profile_lines:
        sections.append("## Learner Profile (Long-Term Memory)\n" + "\n".join(profile_lines))

    selected_topics = select_topics_for_prompt(topics, limit=max_topics)
    if selected_topics:
        topic_lines = [_format_topic_line(topic) for topic in selected_topics]
        sections.append("## Relevant Past Topics (Long-Term Memory)\n" + "\n".join(topic_lines))

    sections.append(_TUTOR_GUIDELINES)
    return "\n\n".join(sections)


def build_extractor_messages(
    state: CompanionState,
    profile: LearnerProfile,
    topics: Sequence[TopicMemory],
    *,
    window_size: int = MAX_EXTRACTOR_MESSAGES,
) -> list[BaseMessage]:
    """Build [SystemMessage, HumanMessage] for MemoryDelta extraction using the last 6 messages."""
    profile_lines = _format_profile_lines(profile)
    existing_profile = "\n".join(profile_lines) if profile_lines else "(none)"

    if topics:
        existing_topics = "\n".join(f"- {topic.topic} [{topic.status}]" for topic in topics)
    else:
        existing_topics = "(none)"

    context_lines: list[str] = []
    book = (state.get("book_or_topic") or "").strip()
    chapter = (state.get("current_chapter") or "").strip()
    if book:
        context_lines.append(f"- Book / Topic: {book}")
    if chapter:
        context_lines.append(f"- Chapter: {chapter}")
    active_context = "\n".join(context_lines) if context_lines else "(none)"

    dialogue = [
        msg for msg in state.get("messages", []) if isinstance(msg, (HumanMessage, AIMessage))
    ]
    recent = dialogue[-window_size:] if window_size > 0 else []
    prior_messages = recent[:-2] if len(recent) > 2 else []
    latest_messages = recent[-2:] if recent else []

    human_prompt = "\n\n".join(
        [
            f"## Existing Learner Profile\n{existing_profile}",
            f"## Existing Tracked Topics\n{existing_topics}",
            f"## Active Reading Context\n{active_context}",
            (
                "## Prior Conversation Context (for reference resolution only — up to 4 earlier messages)\n"
                f"{_format_dialogue(prior_messages)}"
            ),
            f"## Latest Turn to Evaluate (last 2 messages)\n{_format_dialogue(latest_messages)}",
        ]
    )

    return [
        SystemMessage(content=EXTRACTOR_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]
