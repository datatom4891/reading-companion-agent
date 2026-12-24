"""Unit tests for application configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from reading_companion.config import Settings, get_settings

CONFIG_ENV_VARS = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_URL",
    "DATABASE_URL",
    "API_BASE_URL",
    "DB_POOL_MIN_SIZE",
    "DB_POOL_MAX_SIZE",
    "DB_AUTO_SETUP",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate tests from host environment variables and lru_cache state."""
    for var in CONFIG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_default_settings_for_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-default")
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "openai"
    assert settings.llm_model == "gpt-5.4-mini"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-test-default"
    assert settings.llm_url is None
    assert settings.postgres_uri == "postgresql://localhost:5432/reading_companion"
    assert settings.fastapi_base_url == "http://localhost:8000"
    assert settings.db_pool_min_size == 1
    assert settings.db_pool_max_size == 10
    assert settings.db_auto_setup is True


def test_ollama_allows_missing_api_key_and_supports_llm_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("LLM_URL", "http://localhost:11434")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "ollama"
    assert settings.llm_model == "qwen3.5:4b"
    assert settings.llm_api_key is None
    assert str(settings.llm_url) == "http://localhost:11434/"


def test_env_var_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-4-5")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret-123")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/reading_companion")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9000/")
    monkeypatch.setenv("DB_POOL_MIN_SIZE", "2")
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "20")
    monkeypatch.setenv("DB_AUTO_SETUP", "false")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "anthropic"
    assert settings.llm_model == "claude-sonnet-4-5"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-test-secret-123"
    assert "sk-test-secret-123" not in repr(settings.llm_api_key)
    assert settings.postgres_uri == "postgresql://user:pass@localhost:5432/reading_companion"
    assert settings.fastapi_base_url == "http://127.0.0.1:9000"
    assert settings.db_pool_min_size == 2
    assert settings.db_pool_max_size == 20
    assert settings.db_auto_setup is False


def test_loads_from_env_file_and_ignores_extra_vars(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        (
            "LLM_PROVIDER=ollama\n"
            "LLM_MODEL=qwen3.5:4b\n"
            "LLM_URL=http://localhost:11434\n"
            "DATABASE_URL=postgresql://dev:pw@localhost:5432/reading_companion\n"
            "API_BASE_URL=http://localhost:8080/\n"
            "UNRELATED_EXTRA_VAR=ignored\n"
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.llm_provider == "ollama"
    assert settings.llm_model == "qwen3.5:4b"
    assert str(settings.llm_url) == "http://localhost:11434/"
    assert settings.postgres_uri == "postgresql://dev:pw@localhost:5432/reading_companion"
    assert settings.fastapi_base_url == "http://localhost:8080"


def test_project_env_file_loads_independent_of_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Path(__file__)-anchored env_file resolves even outside project root."""
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.llm_provider == "openai"
    assert settings.llm_model == "gpt-5.4-mini"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value().strip() != ""
    assert settings.database_url.scheme in {"postgresql", "postgres"}


def test_openai_requires_non_empty_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="LLM_API_KEY must be set"):
        Settings(_env_file=None)

    monkeypatch.setenv("LLM_API_KEY", "   ")
    with pytest.raises(ValidationError, match="LLM_API_KEY must be set"):
        Settings(_env_file=None)


def test_openai_requires_non_empty_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    monkeypatch.setenv("LLM_MODEL", "   ")

    with pytest.raises(ValidationError, match="LLM_MODEL must be specified"):
        Settings(_env_file=None)


def test_database_url_rejects_driver_suffix_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://localhost:5432/reading_companion")

    with pytest.raises(ValidationError, match="DATABASE_URL must use"):
        Settings(_env_file=None)


def test_pool_min_size_cannot_exceed_max_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    monkeypatch.setenv("DB_POOL_MIN_SIZE", "10")
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "5")

    with pytest.raises(ValidationError, match="db_pool_min_size"):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("env_var", "bad_value"),
    [
        ("LLM_PROVIDER", "invalid_provider"),
        ("DATABASE_URL", "mysql://localhost:3306/reading_companion"),
        ("API_BASE_URL", "not-a-valid-url"),
        ("LLM_URL", "not-a-valid-url"),
        ("DB_POOL_MIN_SIZE", "0"),
        ("DB_POOL_MAX_SIZE", "0"),
    ],
)
def test_invalid_values_raise_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    bad_value: str,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    monkeypatch.setenv(env_var, bad_value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_caches_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")

    first = get_settings()
    monkeypatch.setenv("LLM_MODEL", "different-model")
    second = get_settings()

    assert first is second
    assert second.llm_model == "gpt-5.4-mini"

    get_settings.cache_clear()
    third = get_settings()
    assert third is not first
    assert third.llm_model == "different-model"
