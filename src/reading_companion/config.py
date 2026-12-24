"""Environment and application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, PostgresDsn, SecretStr, model_validator 
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    llm_provider: Literal["openai", "anthropic","ollama"] = "openai"
    llm_model: str = "gpt-5.4-mini"
    llm_api_key: SecretStr | None = None
    llm_url: HttpUrl | None = None
    database_url: PostgresDsn = Field(default="postgresql://localhost:5432/reading_companion")

    api_base_url: HttpUrl = Field(default="http://localhost:8000")

    # Optional Postgres pool settings
    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)
    db_auto_setup: bool = True


    @model_validator(mode="after")
    def validate_config(self) -> "Settings":
        # 1. Validate LLM provider requirements
        if self.llm_provider in ["openai","anthropic"]:
            if not self.llm_api_key or not self.llm_api_key.get_secret_value().strip():
                raise ValueError("LLM_API_KEY must be set and non-empty when LLM_PROVIDER='openai'")
            if not self.llm_model.strip():
                raise ValueError("LLM_MODEL must be specified when LLM_PROVIDER='openai'")

        # 2. Validate Postgres URI scheme for psycopg3 (LangGraph PostgresSaver/Store)
        if self.database_url.scheme not in {"postgresql", "postgres"}:
            raise ValueError(
                f"DATABASE_URL must use 'postgresql://' or 'postgres://' for LangGraph, got '{self.database_url.scheme}://'"
            )

        # 3. Validate connection pool bounds
        if self.db_pool_min_size > self.db_pool_max_size:
            raise ValueError(
                f"db_pool_min_size ({self.db_pool_min_size}) cannot exceed db_pool_max_size ({self.db_pool_max_size})"
            )

        return self

    @property
    def postgres_uri(self)  -> str:
        return str(self.database_url)
    

    @property
    def fastapi_base_url(self) -> str:
        return str(self.api_base_url).rstrip("/")
    

@lru_cache
def get_settings() -> Settings:
    return Settings()