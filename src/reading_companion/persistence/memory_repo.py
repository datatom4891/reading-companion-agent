"""Typed MemoryRepository facade over LangGraph BaseStore."""

import re

from langgraph.store.base import BaseStore

from reading_companion.models import (
    LearnerProfile,
    MemoryApplyResult,
    MemoryDelta,
    TopicMemory,
    utc_now,
)

PROFILE_CATEGORY = "profile"
PROFILE_KEY = "default"
TOPICS_CATEGORY = "topics"
_SEARCH_PAGE_SIZE = 100


def slugify(text: str) -> str:
    """Convert a topic name into a normalized BaseStore key."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "untitled-topic"


def _normalize_domain_key(domain: str) -> str:
    """Normalize domain names so minor casing/spacing variations upsert cleanly."""
    return re.sub(r"[\s-]+", "_", domain.strip().lower()).strip("_")


def _append_unique_case_insensitive(
    existing: list[str],
    additions: list[str],
) -> tuple[list[str], bool]:
    """Append non-empty additions without case-insensitive duplicates."""
    result = list(existing)
    seen = {item.strip().lower() for item in result if item.strip()}
    changed = False

    for raw in additions:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            result.append(cleaned)
            seen.add(key)
            changed = True

    return result, changed


class MemoryRepository:
    """Typed agent-memory repository wrapping LangGraph's BaseStore interface.

    Stores strictly agent memory under:
      - (user_id, "profile") / "default" -> LearnerProfile
      - (user_id, "topics")  / <slug>    -> TopicMemory
    """

    def __init__(self, store: BaseStore) -> None:
        self._store = store

    @staticmethod
    def _profile_namespace(user_id: str) -> tuple[str, str]:
        return (user_id, PROFILE_CATEGORY)

    @staticmethod
    def _topics_namespace(user_id: str) -> tuple[str, str]:
        return (user_id, TOPICS_CATEGORY)

    # ------------------------------------------------------------------
    # LearnerProfile — (user_id, "profile") / "default"
    # ------------------------------------------------------------------

    def get_profile(self, user_id: str) -> LearnerProfile:
        """Return the user's LearnerProfile, or a fresh empty default if none exists."""
        item = self._store.get(self._profile_namespace(user_id), PROFILE_KEY)
        if item is None:
            return LearnerProfile()
        return LearnerProfile.model_validate(item.value)

    def save_profile(self, user_id: str, profile: LearnerProfile) -> LearnerProfile:
        """Persist a LearnerProfile with a fresh UTC timestamp."""
        updated = profile.model_copy(update={"updated_at": utc_now()})
        self._store.put(
            self._profile_namespace(user_id),
            PROFILE_KEY,
            updated.model_dump(mode="json"),
        )
        return updated

    def reset_profile(self, user_id: str) -> None:
        """Delete the stored LearnerProfile for a user."""
        self._store.delete(self._profile_namespace(user_id), PROFILE_KEY)

    # ------------------------------------------------------------------
    # TopicMemory — (user_id, "topics") / <slug>
    # ------------------------------------------------------------------

    def list_topics(self, user_id: str) -> list[TopicMemory]:
        """Return all TopicMemory records for a user, ordered by updated_at DESC."""
        namespace = self._topics_namespace(user_id)
        topics: list[TopicMemory] = []
        offset = 0

        while True:
            batch = self._store.search(namespace, limit=_SEARCH_PAGE_SIZE, offset=offset)
            if not batch:
                break
            topics.extend(TopicMemory.model_validate(item.value) for item in batch)
            if len(batch) < _SEARCH_PAGE_SIZE:
                break
            offset += len(batch)

        topics.sort(key=lambda t: t.updated_at, reverse=True)
        return topics

    def get_topic(self, user_id: str, slug: str) -> TopicMemory | None:
        """Fetch a single TopicMemory by slug, or None if not found."""
        item = self._store.get(self._topics_namespace(user_id), slugify(slug))
        if item is None:
            return None
        return TopicMemory.model_validate(item.value)

    def save_topic(self, user_id: str, topic: TopicMemory) -> TopicMemory:
        """Persist a TopicMemory with a normalized slug and fresh UTC timestamp."""
        normalized_slug = slugify(topic.slug or topic.topic)
        updated = topic.model_copy(update={"slug": normalized_slug, "updated_at": utc_now()})
        self._store.put(
            self._topics_namespace(user_id),
            normalized_slug,
            updated.model_dump(mode="json"),
        )
        return updated

    def delete_topic(self, user_id: str, slug: str) -> None:
        """Delete a single TopicMemory record by slug."""
        self._store.delete(self._topics_namespace(user_id), slugify(slug))

    # ------------------------------------------------------------------
    # Deterministic delta merge
    # ------------------------------------------------------------------

    def apply_delta(
        self,
        user_id: str,
        delta: MemoryDelta,
        *,
        book_or_subject: str | None = None,
        thread_id: str | None = None,
    ) -> MemoryApplyResult:
        """Deterministically merge an LLM-extracted MemoryDelta into BaseStore."""
        if not delta.should_update:
            return MemoryApplyResult(updated=False)

        now = utc_now()
        profile_updated = self._merge_profile_delta(
            user_id=user_id,
            delta=delta,
            thread_id=thread_id,
            now=now,
        )
        updated_topic_slugs = self._merge_topic_deltas(
            user_id=user_id,
            delta=delta,
            book_or_subject=book_or_subject,
            thread_id=thread_id,
            now=now,
        )

        return MemoryApplyResult(
            updated=profile_updated or bool(updated_topic_slugs),
            profile_updated=profile_updated,
            updated_topic_slugs=updated_topic_slugs,
        )

    def _merge_profile_delta(
        self,
        *,
        user_id: str,
        delta: MemoryDelta,
        thread_id: str | None,
        now,
    ) -> bool:
        profile = self.get_profile(user_id)
        changed = False

        domain_levels = dict(profile.domain_levels)
        for raw_domain, raw_level in delta.domain_levels.items():
            domain_key = _normalize_domain_key(raw_domain)
            level_val = raw_level.strip()
            if not domain_key or not level_val:
                continue
            if domain_levels.get(domain_key) != level_val:
                domain_levels[domain_key] = level_val
                changed = True

        preferred_styles, pref_changed = _append_unique_case_insensitive(
            profile.preferred_styles,
            delta.add_preferred_styles,
        )
        avoid_styles, avoid_changed = _append_unique_case_insensitive(
            profile.avoid_styles,
            delta.add_avoid_styles,
        )
        learning_goals, goals_changed = _append_unique_case_insensitive(
            profile.learning_goals,
            delta.add_learning_goals,
        )
        changed = changed or pref_changed or avoid_changed or goals_changed

        if not changed:
            return False

        updated_profile = profile.model_copy(
            update={
                "domain_levels": domain_levels,
                "preferred_styles": preferred_styles,
                "avoid_styles": avoid_styles,
                "learning_goals": learning_goals,
                "last_updated_thread_id": (
                    thread_id if thread_id is not None else profile.last_updated_thread_id
                ),
                "updated_at": now,
            }
        )
        self._store.put(
            self._profile_namespace(user_id),
            PROFILE_KEY,
            updated_profile.model_dump(mode="json"),
        )
        return True

    def _merge_topic_deltas(
        self,
        *,
        user_id: str,
        delta: MemoryDelta,
        book_or_subject: str | None,
        thread_id: str | None,
        now,
    ) -> list[str]:
        updated_slugs: list[str] = []
        cleaned_book = book_or_subject.strip() if book_or_subject and book_or_subject.strip() else None

        for topic_update in delta.topic_updates:
            topic_name = topic_update.topic.strip()
            if not topic_name:
                continue

            slug = slugify(topic_name)
            existing = self.get_topic(user_id, slug)

            incoming_confusion = (
                topic_update.confusion_details.strip()
                if topic_update.confusion_details and topic_update.confusion_details.strip()
                else None
            )
            # Enforce invariant: helpful_explanation is only accepted when status == "understood".
            incoming_helpful = (
                topic_update.helpful_explanation.strip()
                if (
                    topic_update.status == "understood"
                    and topic_update.helpful_explanation
                    and topic_update.helpful_explanation.strip()
                )
                else None
            )

            if existing is not None:
                source_thread_ids = list(existing.source_thread_ids)
                if thread_id and thread_id not in source_thread_ids:
                    source_thread_ids.append(thread_id)

                # Preserve original confusion_details if the update doesn't provide new ones
                confusion_details = (
                    incoming_confusion
                    if incoming_confusion is not None
                    else existing.confusion_details
                )
                helpful_explanation = (
                    incoming_helpful
                    if incoming_helpful is not None
                    else existing.helpful_explanation
                )
                topic_record = TopicMemory(
                    slug=slug,
                    topic=existing.topic,
                    book_or_subject=existing.book_or_subject or cleaned_book,
                    status=topic_update.status,
                    confusion_details=confusion_details,
                    helpful_explanation=helpful_explanation,
                    source_thread_ids=source_thread_ids,
                    times_revisited=existing.times_revisited + 1,
                    updated_at=now,
                )
            else:
                topic_record = TopicMemory(
                    slug=slug,
                    topic=topic_name,
                    book_or_subject=cleaned_book,
                    status=topic_update.status,
                    confusion_details=incoming_confusion,
                    helpful_explanation=incoming_helpful,
                    source_thread_ids=[thread_id] if thread_id else [],
                    times_revisited=1,
                    updated_at=now,
                )

            self._store.put(
                self._topics_namespace(user_id),
                slug,
                topic_record.model_dump(mode="json"),
            )
            if slug not in updated_slugs:
                updated_slugs.append(slug)

        return updated_slugs
