"""Shared pytest fixtures for the aether-worker-pool test suite."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from models.job import Job, JobResult, JobStatus


# ---------------------------------------------------------------------------
# Redis fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_redis() -> AsyncMock:
    """Return a fully-mocked async Redis client.

    All Redis methods are pre-configured as :class:`~unittest.mock.AsyncMock`
    instances so that tests can freely configure return values or assert calls
    without requiring a live Redis server.
    """
    client = AsyncMock()

    # Commonly used commands
    client.keys = AsyncMock(return_value=[])
    client.rpop = AsyncMock(return_value=None)
    client.lpush = AsyncMock(return_value=1)
    client.expire = AsyncMock(return_value=True)
    client.ping = AsyncMock(return_value=True)
    client.close = AsyncMock()
    client.aclose = AsyncMock()

    # Pipeline support
    pipeline_mock = AsyncMock()
    pipeline_mock.lpush = AsyncMock(return_value=pipeline_mock)
    pipeline_mock.expire = AsyncMock(return_value=pipeline_mock)
    pipeline_mock.execute = AsyncMock(return_value=[1, True])
    client.pipeline = MagicMock(return_value=pipeline_mock)

    return client


# ---------------------------------------------------------------------------
# Anthropic client fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_anthropic_response() -> MagicMock:
    """Return a mock Anthropic API response object."""
    content_block = MagicMock()
    content_block.text = (
        "**Key Insights**\n"
        "- The workspace contains a well-structured async Python service.\n\n"
        "**Detected Patterns**\n"
        "- Use of asyncio with Redis for distributed work queues.\n\n"
        "**Recommended Actions**\n"
        "- Add integration tests for the Redis polling loop."
    )

    usage = MagicMock()
    usage.input_tokens = 256
    usage.output_tokens = 128
    usage.cache_read_input_tokens = 0
    usage.cache_creation_input_tokens = 0

    response = MagicMock()
    response.content = [content_block]
    response.usage = usage
    response.model = "claude-sonnet-4-6"
    response.stop_reason = "end_turn"

    return response


@pytest.fixture
def mock_anthropic_client(mock_anthropic_response: MagicMock) -> AsyncMock:
    """Return a mocked :class:`anthropic.AsyncAnthropic` client.

    The ``beta.prompt_caching.messages.create`` path is wired to return
    :func:`mock_anthropic_response` by default.
    """
    client = AsyncMock()

    # Wire the prompt-caching beta path used by LLMWorker.
    client.beta = MagicMock()
    client.beta.prompt_caching = MagicMock()
    client.beta.prompt_caching.messages = AsyncMock()
    client.beta.prompt_caching.messages.create = AsyncMock(return_value=mock_anthropic_response)

    return client


# ---------------------------------------------------------------------------
# Job / JobResult fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_job() -> Job:
    """Return a minimal valid :class:`~models.job.Job` instance."""
    return Job(
        id=uuid.UUID("12345678-1234-5678-1234-567812345678"),
        session_id="test-session-001",
        source_app="aether-test",
        payloads=[
            {
                "type": "code",
                "content": "def greet(name: str) -> str:\n    return f'Hello, {name}'",
                "language": "python",
                "file": "greet.py",
            },
            {
                "type": "log",
                "content": "INFO:root:Application started successfully",
            },
        ],
        status=JobStatus.PENDING,
        created_at=datetime(2026, 6, 8, 12, 0, 0, tzinfo=timezone.utc),
    )


@pytest.fixture
def sample_job_result(sample_job: Job) -> JobResult:
    """Return a :class:`~models.job.JobResult` corresponding to ``sample_job``."""
    return JobResult(
        job_id=sample_job.id,
        session_id=sample_job.session_id,
        summary="Test summary from mock LLM response.",
        token_count=384,
        latency_ms=750.0,
    )


# ---------------------------------------------------------------------------
# Settings override
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def override_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inject safe test defaults for all required environment variables."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key-placeholder")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    # Clear lru_cache so each test gets a fresh Settings instance.
    from core.config import get_settings

    get_settings.cache_clear()
