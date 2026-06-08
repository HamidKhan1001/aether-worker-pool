"""Unit tests for the Aether Worker Pool core components.

Test coverage:
- LLMWorker.process() — happy path and retry logic
- ContextProcessor.extract_content() — various payload shapes
- ResultPublisher.publish_result() — Redis interaction
- Retry exhaustion on repeated API errors
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, call, patch

import anthropic
import pytest
import pytest_asyncio

from models.job import Job, JobResult, JobStatus
from processors.context_processor import ContextProcessor
from processors.result_publisher import ResultPublisher
from workers.llm_worker import LLMWorker


# ===========================================================================
# LLMWorker.process() — happy path
# ===========================================================================


class TestLLMWorkerProcess:
    """Tests for the primary :meth:`LLMWorker.process` execution path."""

    @pytest.mark.asyncio
    async def test_process_returns_job_result(
        self,
        mock_redis: AsyncMock,
        mock_anthropic_client: AsyncMock,
        sample_job: Job,
    ) -> None:
        """process() should return a populated JobResult on success."""
        worker = LLMWorker(
            redis_client=mock_redis,
            anthropic_client=mock_anthropic_client,
        )

        result = await worker.process(sample_job)

        assert isinstance(result, JobResult)
        assert result.job_id == sample_job.id
        assert result.session_id == sample_job.session_id
        assert result.summary != ""
        assert result.token_count > 0
        assert result.latency_ms >= 0.0

    @pytest.mark.asyncio
    async def test_process_calls_anthropic_with_correct_model(
        self,
        mock_redis: AsyncMock,
        mock_anthropic_client: AsyncMock,
        sample_job: Job,
    ) -> None:
        """process() must invoke the API with the configured model identifier."""
        worker = LLMWorker(
            redis_client=mock_redis,
            anthropic_client=mock_anthropic_client,
        )

        await worker.process(sample_job)

        mock_anthropic_client.beta.prompt_caching.messages.create.assert_called_once()
        call_kwargs = mock_anthropic_client.beta.prompt_caching.messages.create.call_args.kwargs
        assert call_kwargs["model"] == "claude-sonnet-4-6"

    @pytest.mark.asyncio
    async def test_process_publishes_result_to_redis(
        self,
        mock_redis: AsyncMock,
        mock_anthropic_client: AsyncMock,
        sample_job: Job,
    ) -> None:
        """process() must push the result to the session-scoped Redis list."""
        worker = LLMWorker(
            redis_client=mock_redis,
            anthropic_client=mock_anthropic_client,
        )

        await worker.process(sample_job)

        # The pipeline's lpush should have been called once.
        pipeline = mock_redis.pipeline.return_value
        pipeline.lpush.assert_called_once()
        pushed_key: str = pipeline.lpush.call_args.args[0]
        assert pushed_key == f"aether:worker:results:{sample_job.session_id}"

    @pytest.mark.asyncio
    async def test_process_includes_cache_control_in_system_prompt(
        self,
        mock_redis: AsyncMock,
        mock_anthropic_client: AsyncMock,
        sample_job: Job,
    ) -> None:
        """The system prompt must carry cache_control to enable prompt caching."""
        worker = LLMWorker(
            redis_client=mock_redis,
            anthropic_client=mock_anthropic_client,
        )

        await worker.process(sample_job)

        call_kwargs = mock_anthropic_client.beta.prompt_caching.messages.create.call_args.kwargs
        system_blocks = call_kwargs["system"]
        assert isinstance(system_blocks, list)
        assert len(system_blocks) >= 1
        first_block = system_blocks[0]
        assert "cache_control" in first_block
        assert first_block["cache_control"]["type"] == "ephemeral"


# ===========================================================================
# LLMWorker retry logic
# ===========================================================================


class TestLLMWorkerRetry:
    """Tests for exponential-backoff retry behaviour."""

    @pytest.mark.asyncio
    async def test_retries_on_rate_limit_error(
        self,
        mock_redis: AsyncMock,
        mock_anthropic_response: MagicMock,
        sample_job: Job,
    ) -> None:
        """process() should retry on HTTP 429 and eventually succeed."""
        rate_limit_error = anthropic.RateLimitError(
            message="rate limited",
            response=MagicMock(status_code=429),
            body={},
        )

        # Fail twice, then succeed.
        mock_create = AsyncMock(
            side_effect=[rate_limit_error, rate_limit_error, mock_anthropic_response]
        )

        client = AsyncMock()
        client.beta = MagicMock()
        client.beta.prompt_caching = MagicMock()
        client.beta.prompt_caching.messages = AsyncMock()
        client.beta.prompt_caching.messages.create = mock_create

        worker = LLMWorker(redis_client=mock_redis, anthropic_client=client)

        with patch("workers.llm_worker.asyncio.sleep", new_callable=AsyncMock):
            result = await worker.process(sample_job)

        assert isinstance(result, JobResult)
        assert mock_create.call_count == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_retries_exhausted(
        self,
        mock_redis: AsyncMock,
        sample_job: Job,
    ) -> None:
        """process() must propagate the exception when all attempts fail."""
        rate_limit_error = anthropic.RateLimitError(
            message="rate limited",
            response=MagicMock(status_code=429),
            body={},
        )

        mock_create = AsyncMock(side_effect=rate_limit_error)

        client = AsyncMock()
        client.beta = MagicMock()
        client.beta.prompt_caching = MagicMock()
        client.beta.prompt_caching.messages = AsyncMock()
        client.beta.prompt_caching.messages.create = mock_create

        worker = LLMWorker(redis_client=mock_redis, anthropic_client=client)

        with patch("workers.llm_worker.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(anthropic.RateLimitError):
                await worker.process(sample_job)

        assert mock_create.call_count == 3

    @pytest.mark.asyncio
    async def test_does_not_retry_on_auth_error(
        self,
        mock_redis: AsyncMock,
        sample_job: Job,
    ) -> None:
        """process() must not retry non-retryable errors (e.g. 401 auth failure)."""
        auth_error = anthropic.AuthenticationError(
            message="invalid api key",
            response=MagicMock(status_code=401),
            body={},
        )

        mock_create = AsyncMock(side_effect=auth_error)

        client = AsyncMock()
        client.beta = MagicMock()
        client.beta.prompt_caching = MagicMock()
        client.beta.prompt_caching.messages = AsyncMock()
        client.beta.prompt_caching.messages.create = mock_create

        worker = LLMWorker(redis_client=mock_redis, anthropic_client=client)

        with pytest.raises(anthropic.AuthenticationError):
            await worker.process(sample_job)

        # Should have given up immediately — only 1 attempt.
        assert mock_create.call_count == 1


# ===========================================================================
# ContextProcessor
# ===========================================================================


class TestContextProcessor:
    """Tests for :class:`~processors.context_processor.ContextProcessor`."""

    def test_extract_content_single_payload(self) -> None:
        """extract_content() should label a single payload block correctly."""
        processor = ContextProcessor()
        payloads = [{"type": "code", "content": "print('hello')", "language": "python"}]

        result = processor.extract_content(payloads)

        assert "[CODE 1]" in result
        assert "language=python" in result
        assert "print('hello')" in result

    def test_extract_content_multiple_payloads(self) -> None:
        """extract_content() should produce multiple labelled sections."""
        processor = ContextProcessor()
        payloads = [
            {"type": "code", "content": "x = 1"},
            {"type": "log", "content": "INFO started"},
            {"type": "diff", "content": "+added line"},
        ]

        result = processor.extract_content(payloads)

        assert "[CODE 1]" in result
        assert "[LOG 2]" in result
        assert "[DIFF 3]" in result

    def test_extract_content_empty_payloads(self) -> None:
        """extract_content() should return an empty string for empty input."""
        processor = ContextProcessor()
        assert processor.extract_content([]) == ""

    def test_extract_content_missing_content_key(self) -> None:
        """extract_content() should not raise when 'content' key is absent."""
        processor = ContextProcessor()
        payloads = [{"type": "code"}]
        result = processor.extract_content(payloads)
        assert "<empty>" in result

    def test_extract_content_unknown_type_uses_content_label(self) -> None:
        """extract_content() should fall back to CONTENT label for unknown types."""
        processor = ContextProcessor()
        payloads = [{"type": "widget", "content": "some data"}]
        result = processor.extract_content(payloads)
        assert "[CONTENT 1]" in result

    def test_build_prompt_wraps_content(self) -> None:
        """build_prompt() should embed the content string inside the prompt."""
        processor = ContextProcessor()
        result = processor.build_prompt("my workspace content")
        assert "my workspace content" in result
        assert "Key Insights" in result
        assert "Detected Patterns" in result
        assert "Recommended Actions" in result

    def test_build_prompt_empty_content(self) -> None:
        """build_prompt() should return a fallback message for empty content."""
        processor = ContextProcessor()
        result = processor.build_prompt("   ")
        assert "No workspace context" in result

    def test_estimate_tokens_basic(self) -> None:
        """estimate_tokens() should return approximately len(text) / 4."""
        processor = ContextProcessor()
        text = "a" * 400
        assert processor.estimate_tokens(text) == 100

    def test_estimate_tokens_empty(self) -> None:
        """estimate_tokens() should return 0 for empty input."""
        processor = ContextProcessor()
        assert processor.estimate_tokens("") == 0


# ===========================================================================
# ResultPublisher
# ===========================================================================


class TestResultPublisher:
    """Tests for :class:`~processors.result_publisher.ResultPublisher`."""

    @pytest.mark.asyncio
    async def test_publish_result_pushes_to_correct_key(
        self,
        mock_redis: AsyncMock,
        sample_job_result: JobResult,
    ) -> None:
        """publish_result() must LPUSH to aether:worker:results:{session_id}."""
        publisher = ResultPublisher(redis_client=mock_redis)

        await publisher.publish_result(sample_job_result)

        pipeline = mock_redis.pipeline.return_value
        pipeline.lpush.assert_called_once()
        key_arg = pipeline.lpush.call_args.args[0]
        assert key_arg == f"aether:worker:results:{sample_job_result.session_id}"

    @pytest.mark.asyncio
    async def test_publish_result_sets_ttl(
        self,
        mock_redis: AsyncMock,
        sample_job_result: JobResult,
    ) -> None:
        """publish_result() must set an expiry on the result list."""
        publisher = ResultPublisher(redis_client=mock_redis)

        await publisher.publish_result(sample_job_result)

        pipeline = mock_redis.pipeline.return_value
        pipeline.expire.assert_called_once()

    @pytest.mark.asyncio
    async def test_publish_result_payload_is_valid_json(
        self,
        mock_redis: AsyncMock,
        sample_job_result: JobResult,
    ) -> None:
        """publish_result() must push valid JSON-encoded data."""
        publisher = ResultPublisher(redis_client=mock_redis)

        await publisher.publish_result(sample_job_result)

        pipeline = mock_redis.pipeline.return_value
        raw_payload: str = pipeline.lpush.call_args.args[1]
        parsed = json.loads(raw_payload)

        assert parsed["session_id"] == sample_job_result.session_id
        assert parsed["token_count"] == sample_job_result.token_count

    @pytest.mark.asyncio
    async def test_publish_metric_includes_ts_ms(
        self,
        mock_redis: AsyncMock,
    ) -> None:
        """publish_metric() must inject ts_ms when absent."""
        publisher = ResultPublisher(redis_client=mock_redis)

        await publisher.publish_metric({"metric_name": "test_metric", "value": 42})

        mock_redis.lpush.assert_called_once()
        raw_payload: str = mock_redis.lpush.call_args.args[1]
        parsed = json.loads(raw_payload)

        assert "ts_ms" in parsed
        assert parsed["ts_ms"] > 0

    @pytest.mark.asyncio
    async def test_publish_result_reraises_redis_error(
        self,
        mock_redis: AsyncMock,
        sample_job_result: JobResult,
    ) -> None:
        """publish_result() must re-raise Redis errors after logging."""
        from redis import RedisError

        pipeline = mock_redis.pipeline.return_value
        pipeline.execute = AsyncMock(side_effect=RedisError("connection lost"))

        publisher = ResultPublisher(redis_client=mock_redis)

        with pytest.raises(RedisError):
            await publisher.publish_result(sample_job_result)
