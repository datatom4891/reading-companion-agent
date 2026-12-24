"""PostgreSQL ConnectionPool and PersistenceBundle setup."""

from dataclasses import dataclass

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from reading_companion.config import Settings
from reading_companion.persistence.memory_repo import MemoryRepository
from reading_companion.persistence.session_repo import SessionRepository


@dataclass
class PersistenceBundle:
    """Holds all initialized PostgreSQL persistence resources for the application."""

    pool: ConnectionPool
    checkpointer: PostgresSaver
    store: PostgresStore
    memory_repo: MemoryRepository
    session_repo: SessionRepository

    def close(self) -> None:
        """Close the underlying PostgreSQL connection pool."""
        self.pool.close()


def create_connection_pool(settings: Settings) -> ConnectionPool:
    """Create a thread-safe psycopg3 ConnectionPool configured for LangGraph."""
    return ConnectionPool(
        conninfo=settings.postgres_uri,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        open=True,
    )


def create_persistence_bundle(settings: Settings) -> PersistenceBundle:
    """Initialize the shared pool, PostgresSaver, PostgresStore, and repositories."""
    pool = create_connection_pool(settings)
    try:
        checkpointer = PostgresSaver(pool)
        store = PostgresStore(pool)
        memory_repo = MemoryRepository(store)
        session_repo = SessionRepository(pool)

        if settings.db_auto_setup:
            checkpointer.setup()
            store.setup()
            session_repo.setup()

        return PersistenceBundle(
            pool=pool,
            checkpointer=checkpointer,
            store=store,
            memory_repo=memory_repo,
            session_repo=session_repo,
        )
    except Exception:
        pool.close()
        raise
