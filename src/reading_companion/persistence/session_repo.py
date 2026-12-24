"""SessionRepository for PostgreSQL StudySession metadata."""

from typing import Any

from psycopg_pool import ConnectionPool

from reading_companion.models import StudySession, utc_now

_CREATE_SESSIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    thread_id       TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    title           TEXT NOT NULL,
    book_or_topic   TEXT NOT NULL,
    current_chapter TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_CREATE_SESSIONS_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_sessions_user_active
    ON sessions (user_id, last_active_at DESC);
"""


def _row_to_session(row: dict[str, Any]) -> StudySession:
    return StudySession.model_validate(row)


class SessionRepository:
    """Data-access repository for StudySession records in the PostgreSQL sessions table.

    Kept strictly separate from BaseStore so BaseStore holds only agent memory.
    """

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def setup(self) -> None:
        """Create the sessions table and index if they do not exist."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(_CREATE_SESSIONS_TABLE_SQL)
            cur.execute(_CREATE_SESSIONS_INDEX_SQL)

    def create(self, session: StudySession) -> StudySession:
        """Insert a new StudySession row and return the persisted record."""
        sql = """
            INSERT INTO sessions (
                thread_id,
                user_id,
                title,
                book_or_topic,
                current_chapter,
                created_at,
                last_active_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING
                thread_id,
                user_id,
                title,
                book_or_topic,
                current_chapter,
                created_at,
                last_active_at
        """
        params = (
            session.thread_id,
            session.user_id,
            session.title,
            session.book_or_topic,
            session.current_chapter,
            session.created_at,
            session.last_active_at,
        )
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        return _row_to_session(row)

    def get(self, thread_id: str) -> StudySession | None:
        """Fetch a StudySession by thread_id, or None if not found."""
        sql = """
            SELECT
                thread_id,
                user_id,
                title,
                book_or_topic,
                current_chapter,
                created_at,
                last_active_at
            FROM sessions
            WHERE thread_id = %s
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (thread_id,))
            row = cur.fetchone()
        return _row_to_session(row) if row is not None else None

    def list_by_user(self, user_id: str) -> list[StudySession]:
        """List all StudySessions for a user ordered by most recently active first."""
        sql = """
            SELECT
                thread_id,
                user_id,
                title,
                book_or_topic,
                current_chapter,
                created_at,
                last_active_at
            FROM sessions
            WHERE user_id = %s
            ORDER BY last_active_at DESC
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (user_id,))
            rows = cur.fetchall()
        return [_row_to_session(row) for row in rows]

    def update_context(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        book_or_topic: str | None = None,
        current_chapter: str | None = None,
    ) -> StudySession | None:
        """Update editable session metadata fields and bump last_active_at."""
        assignments: list[str] = []
        params: list[Any] = []

        if title is not None:
            assignments.append("title = %s")
            params.append(title)
        if book_or_topic is not None:
            assignments.append("book_or_topic = %s")
            params.append(book_or_topic)
        if current_chapter is not None:
            assignments.append("current_chapter = %s")
            params.append(current_chapter)

        if not assignments:
            return self.get(thread_id)

        assignments.append("last_active_at = %s")
        params.append(utc_now())
        params.append(thread_id)

        sql = f"""
            UPDATE sessions
            SET {", ".join(assignments)}
            WHERE thread_id = %s
            RETURNING
                thread_id,
                user_id,
                title,
                book_or_topic,
                current_chapter,
                created_at,
                last_active_at
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            row = cur.fetchone()
        return _row_to_session(row) if row is not None else None

    def touch(self, thread_id: str) -> None:
        """Update last_active_at to current UTC time."""
        sql = "UPDATE sessions SET last_active_at = %s WHERE thread_id = %s"
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (utc_now(), thread_id))

    def delete(self, thread_id: str) -> bool:
        """Delete a session row by thread_id. Returns True if a row was deleted."""
        sql = "DELETE FROM sessions WHERE thread_id = %s"
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (thread_id,))
            return cur.rowcount > 0
