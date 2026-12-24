"""Streamlit thin UI entrypoint for the Personal Reading & Learning Companion.

Communicates exclusively with the FastAPI backend via ApiClient (no LangGraph,
OpenAI, or PostgreSQL imports).
"""

import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from reading_companion.ui.client import ApiClient, ApiClientError

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
DEFAULT_MODEL_NAME = os.getenv("LLM_MODEL", "gpt-5.4-mini")

STATUS_BADGES = {
    "struggling": "🔴 STRUGGLING",
    "learning": "🟡 LEARNING",
    "understood": "🟢 UNDERSTOOD",
}
STATUS_OPTIONS = ["struggling", "learning", "understood"]
DOMAIN_LEVEL_OPTIONS = ["beginner", "intermediate", "advanced"]


def _domain_levels_to_df(domain_levels: dict[str, str]) -> pd.DataFrame:
    items = sorted(domain_levels.items())
    return pd.DataFrame(
        {
            "domain": pd.Series([domain for domain, _ in items], dtype="object"),
            "level": pd.Series([level for _, level in items], dtype="object"),
        }
    )


def _df_to_domain_levels(df: pd.DataFrame) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for _, row in df.iterrows():
        raw_domain = row.get("domain")
        raw_level = row.get("level")
        if pd.isna(raw_domain) or pd.isna(raw_level):
            continue
        domain = str(raw_domain).strip()
        level = str(raw_level).strip()
        if domain and level:
            parsed[domain] = level
    return parsed


def _remove_draft_item(field_key: str, index: int) -> None:
    draft = st.session_state.get("profile_draft")
    if isinstance(draft, dict) and field_key in draft:
        items = list(draft[field_key])
        if 0 <= index < len(items):
            items.pop(index)
            draft[field_key] = items


def _render_draft_list_section(
    user_id: str,
    field_key: str,
    heading: str,
    add_button_label: str,
) -> None:
    st.markdown(f"**{heading}**")
    items: list[str] = st.session_state["profile_draft"][field_key]

    if not items:
        st.caption("None added yet.")
    else:
        for idx, item in enumerate(items):
            col_text, col_del = st.columns([6, 1], vertical_alignment="center")
            with col_text:
                st.markdown(f"- {item}")
            with col_del:
                st.button(
                    "✕",
                    key=f"dlg_del_{user_id}_{field_key}_{idx}",
                    help=f"Remove '{item}'",
                    on_click=_remove_draft_item,
                    args=(field_key, idx),
                )

    with st.form(
        key=f"dlg_add_{user_id}_{field_key}",
        clear_on_submit=True,
        enter_to_submit=False,
        border=False,
    ):
        add_col, btn_col = st.columns([5, 2], vertical_alignment="bottom")
        with add_col:
            new_value = st.text_input(
                heading,
                key=f"dlg_input_{user_id}_{field_key}",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button(
                add_button_label,
                use_container_width=True,
            )

    if submitted:
        cleaned = new_value.strip()
        if cleaned:
            existing_lower = {entry.lower() for entry in items}
            if cleaned.lower() not in existing_lower:
                items.append(cleaned)
                st.session_state["profile_draft"][field_key] = items
        st.rerun(scope="fragment")


@st.dialog("Edit Learner Profile", width="large")
def _open_profile_editor(
    client: ApiClient,
    user_id: str,
    profile: dict[str, Any],
) -> None:
    if "profile_draft" not in st.session_state:
        st.session_state["profile_draft"] = {
            "preferred_styles": list(profile.get("preferred_styles", [])),
            "avoid_styles": list(profile.get("avoid_styles", [])),
            "learning_goals": list(profile.get("learning_goals", [])),
        }

    domain_levels: dict[str, str] = dict(profile.get("domain_levels", {}))
    level_options = list(DOMAIN_LEVEL_OPTIONS)
    for existing_level in domain_levels.values():
        if existing_level and existing_level not in level_options:
            level_options.append(existing_level)

    st.markdown("**Domain levels**")
    edited_domains = st.data_editor(
        _domain_levels_to_df(domain_levels),
        key=f"dialog_domain_editor_{user_id}_{profile.get('updated_at', '')}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "domain": st.column_config.TextColumn("Domain", required=True),
            "level": st.column_config.SelectboxColumn(
                "Level",
                options=level_options,
                default="beginner",
                required=True,
            ),
        },
    )

    st.divider()
    _render_draft_list_section(
        user_id,
        "preferred_styles",
        "Preferred explanation styles",
        "+ Add style",
    )

    st.divider()
    _render_draft_list_section(
        user_id,
        "avoid_styles",
        "Styles to avoid",
        "+ Add style",
    )

    st.divider()
    _render_draft_list_section(
        user_id,
        "learning_goals",
        "Learning goals",
        "+ Add goal",
    )

    st.divider()
    save_col, cancel_col = st.columns([1, 1])
    with save_col:
        save_clicked = st.button(
            "Save Profile",
            key=f"dlg_save_{user_id}",
            type="primary",
            use_container_width=True,
        )
    with cancel_col:
        cancel_clicked = st.button(
            "Cancel",
            key=f"dlg_cancel_{user_id}",
            use_container_width=True,
        )

    if cancel_clicked:
        st.session_state.pop("profile_draft", None)
        st.rerun()

    if save_clicked:
        draft = st.session_state.get("profile_draft", {})
        updated_payload = {
            **profile,
            "domain_levels": _df_to_domain_levels(edited_domains),
            "preferred_styles": list(draft.get("preferred_styles", [])),
            "avoid_styles": list(draft.get("avoid_styles", [])),
            "learning_goals": list(draft.get("learning_goals", [])),
        }
        try:
            client.update_profile(user_id, updated_payload)
            st.session_state.pop("profile_draft", None)
            st.toast("Profile saved.")
            st.rerun()
        except ApiClientError as exc:
            st.error(str(exc))


def _render_provenance_links(
    thread_ids: list[str],
    sessions_by_id: dict[str, dict[str, Any]],
    *,
    key_prefix: str,
) -> None:
    if not thread_ids:
        return
    st.caption("Source sessions:")
    for idx, tid in enumerate(thread_ids):
        sess = sessions_by_id.get(tid)
        if sess is not None:
            if st.button(
                f"↩ {sess['title']}",
                key=f"{key_prefix}_jump_{idx}_{tid}",
                use_container_width=True,
            ):
                st.session_state["active_thread_id"] = tid
                st.rerun()
        else:
            st.caption(f"• `{tid}` *(archived session)*")


def _render_memory_inspector(
    client: ApiClient,
    user_id: str,
    sessions_by_id: dict[str, dict[str, Any]],
) -> None:
    st.subheader("Long-Term Memory")
    profile_tab, topics_tab = st.tabs(["Profile", "Topics"])

    with profile_tab:
        try:
            profile = client.get_profile(user_id)
        except ApiClientError as exc:
            st.error(str(exc))
            profile = None

        if profile is not None:
            domain_levels: dict[str, str] = dict(profile.get("domain_levels", {}))
            preferred_styles: list[str] = list(profile.get("preferred_styles", []))
            avoid_styles: list[str] = list(profile.get("avoid_styles", []))
            learning_goals: list[str] = list(profile.get("learning_goals", []))

            st.markdown("**Domain levels**")
            if domain_levels:
                for domain, level in sorted(domain_levels.items()):
                    st.markdown(f"- `{domain}` — **{level}**")
            else:
                st.caption("None recorded yet.")

            st.markdown("**Preferred styles**")
            if preferred_styles:
                st.markdown(" ".join(f"`{style}`" for style in preferred_styles))
            else:
                st.caption("None recorded yet.")

            st.markdown("**Styles to avoid**")
            if avoid_styles:
                st.markdown(" ".join(f"`{style}`" for style in avoid_styles))
            else:
                st.caption("None recorded yet.")

            st.markdown("**Learning goals**")
            if learning_goals:
                for goal in learning_goals:
                    st.markdown(f"- {goal}")
            else:
                st.caption("None recorded yet.")

            last_tid = profile.get("last_updated_thread_id")
            if last_tid:
                _render_provenance_links(
                    [last_tid],
                    sessions_by_id,
                    key_prefix="profile_prov",
                )

            edit_col, reset_col = st.columns([1, 1])
            with edit_col:
                if st.button(
                    "Edit Profile",
                    key=f"edit_profile_{user_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state["profile_draft"] = {
                        "preferred_styles": list(preferred_styles),
                        "avoid_styles": list(avoid_styles),
                        "learning_goals": list(learning_goals),
                    }
                    _open_profile_editor(client, user_id, profile)
            with reset_col:
                if st.button(
                    "Reset",
                    key=f"reset_profile_{user_id}",
                    use_container_width=True,
                ):
                    try:
                        client.reset_profile(user_id)
                        st.toast("Profile reset.")
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))

    with topics_tab:
        try:
            topics = client.list_topics(user_id)
        except ApiClientError as exc:
            st.error(str(exc))
            topics = []

        if not topics:
            st.caption("No tracked topics yet. Chat about a concept to populate memory.")
            return

        for topic in topics:
            slug = topic["slug"]
            badge = STATUS_BADGES.get(topic.get("status", "struggling"), topic.get("status", ""))
            header = f"{badge} · {topic['topic']}"

            with st.expander(header, expanded=False):
                if topic.get("book_or_subject"):
                    st.caption(f"Source: {topic['book_or_subject']}")
                st.caption(f"Revisited: {topic.get('times_revisited', 1)}x")

                if topic.get("confusion_details"):
                    st.markdown(f"**Confusion:** {topic['confusion_details']}")
                if topic.get("helpful_explanation"):
                    st.markdown(f"**What clicked:** {topic['helpful_explanation']}")

                _render_provenance_links(
                    topic.get("source_thread_ids", []),
                    sessions_by_id,
                    key_prefix=f"topic_{slug}",
                )

                with st.form(key=f"edit_topic_{user_id}_{slug}", enter_to_submit=False):
                    current_status = topic.get("status", "struggling")
                    status_idx = (
                        STATUS_OPTIONS.index(current_status)
                        if current_status in STATUS_OPTIONS
                        else 0
                    )
                    new_status = st.selectbox("Status", STATUS_OPTIONS, index=status_idx)
                    new_confusion = st.text_area(
                        "Confusion details",
                        value=topic.get("confusion_details") or "",
                        height=68,
                    )
                    new_helpful = st.text_area(
                        "Helpful explanation (when understood)",
                        value=topic.get("helpful_explanation") or "",
                        height=68,
                    )
                    save_topic = st.form_submit_button("Save Topic", use_container_width=True)

                if save_topic:
                    updated_topic = {
                        **topic,
                        "status": new_status,
                        "confusion_details": new_confusion.strip() or None,
                        "helpful_explanation": new_helpful.strip() or None,
                    }
                    try:
                        client.upsert_topic(user_id, slug, updated_topic)
                        st.toast(f"Updated '{topic['topic']}'.")
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))

                if st.button(
                    "Delete Topic",
                    key=f"delete_topic_{user_id}_{slug}",
                    use_container_width=True,
                ):
                    try:
                        client.delete_topic(user_id, slug)
                        st.toast(f"Deleted '{topic['topic']}'.")
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))


def main() -> None:
    st.set_page_config(
        page_title="Personal Reading & Learning Companion",
        page_icon="📚",
        layout="wide",
    )

    api_base_url = st.session_state.get("api_base_url", DEFAULT_API_BASE_URL)
    client = ApiClient(api_base_url)

    # ------------------------------------------------------------------
    # Sidebar: Settings, Study Sessions & Live Memory Inspector
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("📚 Reading Companion")

        if not client.health():
            st.error(
                f"Cannot reach FastAPI backend at `{api_base_url}`.\n\n"
                "Start it with:\n`uv run uvicorn --app-dir src reading_companion.api:app --reload --port 8000`"
            )
            st.stop()

        with st.expander("Settings", expanded=False):
            prev_user_id = st.session_state.get("user_id", "default_user")
            user_id = (
                st.text_input("User ID", value=prev_user_id).strip() or "default_user"
            )
            if user_id != prev_user_id:
                st.session_state["user_id"] = user_id
                st.session_state["active_thread_id"] = None
                st.rerun()
            st.session_state["user_id"] = user_id

            model_name = (
                st.text_input(
                    "Model name",
                    value=st.session_state.get("model_name", DEFAULT_MODEL_NAME),
                ).strip()
                or DEFAULT_MODEL_NAME
            )
            st.session_state["model_name"] = model_name

            auto_extract = st.toggle(
                "Auto-extract memories after each turn",
                value=st.session_state.get("auto_extract_memory", True),
            )
            st.session_state["auto_extract_memory"] = auto_extract

        user_id = st.session_state.get("user_id", "default_user")
        model_name = st.session_state.get("model_name", DEFAULT_MODEL_NAME)
        auto_extract = st.session_state.get("auto_extract_memory", True)

        st.divider()
        st.subheader("Study Sessions")

        with st.expander("+ New Study Session", expanded=False):
            with st.form(
                "new_session_form",
                clear_on_submit=True,
                enter_to_submit=False,
            ):
                new_title = st.text_input("Session title")
                new_book = st.text_input("Book / Topic")
                new_chapter = st.text_input("Chapter / Section (optional)")
                create_clicked = st.form_submit_button("Start Session", use_container_width=True)

            if create_clicked:
                if not new_title.strip() or not new_book.strip():
                    st.warning("Please enter both a session title and a book/topic.")
                else:
                    try:
                        created = client.create_session(
                            user_id,
                            title=new_title.strip(),
                            book_or_topic=new_book.strip(),
                            current_chapter=new_chapter.strip(),
                        )
                        st.session_state["active_thread_id"] = created["thread_id"]
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))

        try:
            sessions = client.list_sessions(user_id)
        except ApiClientError as exc:
            st.error(str(exc))
            sessions = []

        sessions_by_id = {sess["thread_id"]: sess for sess in sessions}

        active_thread_id: str | None = st.session_state.get("active_thread_id")
        if active_thread_id not in sessions_by_id:
            active_thread_id = sessions[0]["thread_id"] if sessions else None
            st.session_state["active_thread_id"] = active_thread_id

        if not sessions:
            st.caption("No study sessions yet. Create one above to start reading.")
        else:
            for sess in sessions:
                tid = sess["thread_id"]
                is_active = tid == active_thread_id
                col_select, col_delete = st.columns([5, 1])
                with col_select:
                    label = f"**{sess['title']}**" if is_active else sess["title"]
                    if st.button(
                        label,
                        key=f"select_{tid}",
                        use_container_width=True,
                        type="primary" if is_active else "secondary",
                    ):
                        st.session_state["active_thread_id"] = tid
                        st.rerun()
                with col_delete:
                    if st.button("🗑️", key=f"del_{tid}", help="Delete session (keeps long-term memory)"):
                        try:
                            client.delete_session(tid)
                            if st.session_state.get("active_thread_id") == tid:
                                st.session_state["active_thread_id"] = None
                            st.toast("Session deleted; long-term memory preserved.")
                            st.rerun()
                        except ApiClientError as exc:
                            st.error(str(exc))

        st.divider()
        _render_memory_inspector(client, user_id, sessions_by_id)

    # ------------------------------------------------------------------
    # Main Pane: Active Session Context Bar + Streaming Chat Window
    # ------------------------------------------------------------------
    if not active_thread_id:
        st.header("Welcome to your Reading & Learning Companion")
        st.write(
            "Create a **New Study Session** in the sidebar to begin. "
            "Your short-term conversation is saved per session (`PostgresSaver`), "
            "while your learner profile and topic notes persist across sessions (`PostgresStore`)."
        )
        return

    try:
        detail = client.get_session_detail(active_thread_id)
    except ApiClientError as exc:
        st.error(str(exc))
        return

    session = detail["session"]
    current_concept = detail.get("current_concept", "")
    messages = detail.get("messages", [])

    header_col, action_col = st.columns([4, 1])
    with header_col:
        st.header(session["title"])
        context_bits = [f"**Book / Topic:** {session['book_or_topic']}"]
        if session.get("current_chapter"):
            context_bits.append(f"**Chapter:** {session['current_chapter']}")
        if current_concept:
            context_bits.append(f"**Concept:** {current_concept}")
        st.caption("  •  ".join(context_bits))

    with action_col:
        if not auto_extract and st.button(
            "Extract memories now",
            use_container_width=True,
        ):
            try:
                res = client.extract_memory(
                    active_thread_id,
                    user_id=user_id,
                    model_name=model_name,
                )
                if res.get("updated"):
                    st.toast("Long-term memory updated!")
                else:
                    st.toast("No new long-term memories detected.")
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))

    with st.expander("Edit session context", expanded=False):
        with st.form(key=f"edit_ctx_{active_thread_id}", enter_to_submit=False):
            edit_title = st.text_input("Title", value=session["title"])
            edit_book = st.text_input("Book / Topic", value=session["book_or_topic"])
            edit_chapter = st.text_input("Chapter / Section", value=session.get("current_chapter", ""))
            edit_concept = st.text_input("Current Concept", value=current_concept)
            save_ctx = st.form_submit_button("Update Context")

        if save_ctx:
            try:
                client.update_session(
                    active_thread_id,
                    title=edit_title,
                    book_or_topic=edit_book,
                    current_chapter=edit_chapter,
                    current_concept=edit_concept,
                )
                st.toast("Session context updated.")
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))

    st.divider()

    for msg in messages:
        role = "user" if msg["role"] == "human" else "assistant"
        with st.chat_message(role):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a question about what you're reading...")
    if user_prompt:
        with st.chat_message("user"):
            st.markdown(user_prompt)

        done_info: dict[str, Any] = {}
        stream_error: str | None = None

        def token_stream() -> Iterator[str]:
            nonlocal done_info, stream_error
            try:
                for event in client.stream_chat(
                    active_thread_id,
                    user_id=user_id,
                    message=user_prompt,
                    auto_extract_memory=auto_extract,
                    model_name=model_name,
                ):
                    ev_type = event.get("type")
                    if ev_type == "token":
                        yield event.get("content", "")
                    elif ev_type == "done":
                        done_info = event
                    elif ev_type == "error":
                        stream_error = event.get("detail", "Streaming error")
            except ApiClientError as exc:
                stream_error = str(exc)

        with st.chat_message("assistant"):
            st.write_stream(token_stream())

        if stream_error:
            st.error(stream_error)
        else:
            if done_info.get("memory_updated"):
                st.toast("Long-term memory updated!")
            st.rerun()


if __name__ == "__main__":
    main()
