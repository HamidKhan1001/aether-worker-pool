"""Application configuration for the Aether Worker Pool.

Settings are loaded from environment variables (and optionally a .env file)
via Pydantic BaseSettings. A module-level singleton is exposed through the
``get_settings`` function which caches the result with ``functools.lru_cache``
to avoid redundant I/O on repeated calls.
"""

from __future__ import annotations

import functools
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime configuration for the worker pool service.

    All fields are sourced from environment variables. Override defaults by
    exporting the corresponding environment variable before starting the
    service, or by placing a ``.env`` file in the working directory.

    Attributes:
        REDIS_URL: Full Redis connection URL (e.g. ``redis://localhost:6379/0``).
        ANTHROPIC_API_KEY: Secret API key for the Anthropic Claude service.
        MODEL: Claude model identifier to use for LLM inference.
        MAX_TOKENS: Maximum token budget for each LLM completion.
        MAX_CONCURRENT_WORKERS: Upper bound on simultaneously active worker coroutines.
        QUEUE_POLL_INTERVAL_MS: Milliseconds between consecutive Redis poll cycles.
        LOG_LEVEL: Python logging level string (DEBUG / INFO / WARNING / ERROR).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # --- Infrastructure ---
    REDIS_URL: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL",
    )

    # --- Anthropic ---
    ANTHROPIC_API_KEY: str = Field(
        ...,
        description="Anthropic API key (required)",
    )
    MODEL: str = Field(
        default="claude-sonnet-4-6",
        description="Claude model identifier",
    )
    MAX_TOKENS: int = Field(
        default=1024,
        description="Maximum tokens per LLM completion",
        ge=1,
        le=8192,
    )

    # --- Concurrency ---
    MAX_CONCURRENT_WORKERS: int = Field(
        default=5,
        description="Maximum number of concurrent worker coroutines",
        ge=1,
        le=100,
    )

    # --- Polling ---
    QUEUE_POLL_INTERVAL_MS: int = Field(
        default=200,
        description="Milliseconds between Redis queue polls",
        ge=10,
        le=60_000,
    )

    # --- Observability ---
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging verbosity level",
    )

    @field_validator("REDIS_URL")
    @classmethod
    def validate_redis_url(cls, v: str) -> str:
        """Ensure the Redis URL uses a recognised scheme."""
        if not (v.startswith("redis://") or v.startswith("rediss://")):
            raise ValueError("REDIS_URL must start with redis:// or rediss://")
        return v

    @property
    def queue_poll_interval_seconds(self) -> float:
        """Return the poll interval converted to seconds."""
        return self.QUEUE_POLL_INTERVAL_MS / 1000.0


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings singleton.

    The first call parses and validates the environment; subsequent calls
    return the already-constructed object without any I/O.

    Returns:
        A fully validated :class:`Settings` instance.

    Raises:
        pydantic_settings.ValidationError: If required environment variables
            are missing or values fail validation.
    """
    return Settings()  # type: ignore[call-arg]
