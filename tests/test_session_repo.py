"""Unit tests for SessionRepository and PersistenceBundle wiring."""

from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Self
from unittest.mock import MagicMock

import pytest

from reading_companion.config import Settings
from reading_companion.models import StudySession
from reading_companion.persistence import db as db_module
from reading_companion.persistence.session_repo import SessionRepository


class FakeCursor:
    """Minimal cursor recording executed SQL/params and returning scripted rows."""

    def __init__(
        self,
        *,
        fetchone_result: dict[str, Any] | None = None,
        fetchall_result: list[dict[str, Any]] | None = None,
        rowcount: int = 1,
    ) -> None:
        self.executed: list[tuple[str, Any]] = []
        self._fetchone_result = fetchone_result
        self._fetchall_result = fetchall_result or []
        self.rowcount = rowcount

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))

    def fetchone(self) -> dict[str, Any] | None:
        return self._fetchone_result

    def fetchall(self) -> list[dict[str, Any]]:
        return self._fetchall_result

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class FakeConnection:
    def __init__(self, cursor: FakeCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> FakeCursor:
        return self._cursor


class FakePool:
    def __init__(self, cursor: FakeCursor) -> None:
        self._conn = FakeConnection(cursor)

    @contextmanager
    def connection(self):
        yield self._conn


def _sample_session_row() -> dict[str, Any]:
    now = datetime(2026, 12, 22, 20, 0, tzinfo=UTC)
    return {
        "thread_id": "sess_1",
        "user_id": "default_user",
        "title": "DDIA — Ch. 9",
        "book_or_topic": "Designing Data-Intensive Applications",
        "current_chapter": "Chapter 9",
        "created_at": now,
        "last_active_at": now,
    }


def test_session_repo_setup_creates_table_and_index() -> None:
    cur = FakeCursor()
    repo = SessionRepository(FakePool(cur))  # type: ignore[arg-type]

    repo.setup()

    assert len(cur.executed) == 2
    assert "CREATE TABLE IF NOT EXISTS sessions" in cur.executed[0][0]
    assert "CREATE INDEX IF NOT EXISTS idx_sessions_user_active" in cur.executed[1][0]


def test_session_repo_create_get_list_touch_delete() -> None:
    row = _sample_session_row()
    session = StudySession.model_validate(row)

    # create
    cur_create = FakeCursor(fetchone_result=row)
    repo_create = SessionRepository(FakePool(cur_create))  # type: ignore[arg-type]
    created = repo_create.create(session)
    assert created == session
    assert "INSERT INTO sessions" in cur_create.executed[0][0]

    # get (found & missing)
    cur_get = FakeCursor(fetchone_result=row)
    assert SessionRepository(FakePool(cur_get)).get("sess_1") == session  # type: ignore[arg-type]
    cur_miss = FakeCursor(fetchone_result=None)
    assert SessionRepository(FakePool(cur_miss)).get("missing") is None  # type: ignore[arg-type]

    # list_by_user
    cur_list = FakeCursor(fetchall_result=[row])
    listed = SessionRepository(FakePool(cur_list)).list_by_user("default_user")  # type: ignore[arg-type]
    assert listed == [session]
    assert "ORDER BY last_active_at DESC" in cur_list.executed[0][0]

    # touch
    cur_touch = FakeCursor()
    SessionRepository(FakePool(cur_touch)).touch("sess_1")  # type: ignore[arg-type]
    assert "UPDATE sessions SET last_active_at" in cur_touch.executed[0][0]
    assert cur_touch.executed[0][1][1] == "sess_1"

    # delete
    cur_del = FakeCursor(rowcount=1)
    assert SessionRepository(FakePool(cur_del)).delete("sess_1") is True  # type: ignore[arg-type]
    cur_del_miss = FakeCursor(rowcount=0)
    assert SessionRepository(FakePool(cur_del_miss)).delete("missing") is False  # type: ignore[arg-type]


def test_session_repo_update_context_partial_and_noop() -> None:
    row = _sample_session_row()
    updated_row = {**row, "title": "DDIA — Ch. 9 Updated", "current_chapter": "Chapter 9.2"}

    cur_update = FakeCursor(fetchone_result=updated_row)
    repo = SessionRepository(FakePool(cur_update))  # type: ignore[arg-type]
    updated = repo.update_context(
        "sess_1",
        title="DDIA — Ch. 9 Updated",
        current_chapter="Chapter 9.2",
    )

    assert updated is not None
    assert updated.title == "DDIA — Ch. 9 Updated"
    assert updated.current_chapter == "Chapter 9.2"
    sql, params = cur_update.executed[0]
    assert "title = %s" in sql
    assert "current_chapter = %s" in sql
    assert "book_or_topic = %s" not in sql
    assert params[-1] == "sess_1"

    # No fields provided falls back to SELECT via get()
    cur_noop = FakeCursor(fetchone_result=row)
    repo_noop = SessionRepository(FakePool(cur_noop))  # type: ignore[arg-type]
    fetched = repo_noop.update_context("sess_1")
    assert fetched is not None
    assert "SELECT" in cur_noop.executed[0][0]


def test_create_persistence_bundle_runs_setup_and_closes_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        db_auto_setup=True,
    )

    fake_pool = MagicMock()
    fake_saver = MagicMock()
    fake_store = MagicMock()
    fake_session_repo = MagicMock()

    monkeypatch.setattr(db_module, "create_connection_pool", lambda _s: fake_pool)
    monkeypatch.setattr(db_module, "PostgresSaver", lambda _p: fake_saver)
    monkeypatch.setattr(db_module, "PostgresStore", lambda _p: fake_store)
    monkeypatch.setattr(db_module, "SessionRepository", lambda _p: fake_session_repo)

    bundle = db_module.create_persistence_bundle(settings)

    fake_saver.setup.assert_called_once()
    fake_store.setup.assert_called_once()
    fake_session_repo.setup.assert_called_once()
    bundle.close()
    fake_pool.close.assert_called_once()

    # If setup fails, pool is closed before propagating the exception
    failing_pool = MagicMock()
    failing_saver = MagicMock()
    failing_saver.setup.side_effect = RuntimeError("db unavailable")
    monkeypatch.setattr(db_module, "create_connection_pool", lambda _s: failing_pool)
    monkeypatch.setattr(db_module, "PostgresSaver", lambda _p: failing_saver)

    with pytest.raises(RuntimeError, match="db unavailable"):
        db_module.create_persistence_bundle(settings)
    failing_pool.close.assert_called_once()
