"""Runtime configuration for the ReproLab backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven settings for extraction, storage, and API CORS."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    google_api_key: str | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")

    reprolab_llm_provider: Literal["auto", "heuristic", "gemini", "anthropic", "openai"] = Field(
        default="auto",
        validation_alias="REPROLAB_LLM_PROVIDER",
    )
    reprolab_gemini_model: str = Field(
        default="gemini-2.5-flash",
        validation_alias="REPROLAB_GEMINI_MODEL",
    )
    reprolab_anthropic_model: str = Field(
        default="claude-sonnet-4-5",
        validation_alias="REPROLAB_ANTHROPIC_MODEL",
    )
    reprolab_openai_model: str = Field(
        default="gpt-4o",
        validation_alias="REPROLAB_OPENAI_MODEL",
    )
    reprolab_artifacts_dir: Path = Field(
        default=Path(".reprolab_artifacts"),
        validation_alias="REPROLAB_ARTIFACTS_DIR",
    )
    reprolab_cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000",
        validation_alias="REPROLAB_CORS_ORIGINS",
    )

    @property
    def effective_gemini_key(self) -> str | None:
        return self.gemini_api_key or self.google_api_key or None

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.reprolab_cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
